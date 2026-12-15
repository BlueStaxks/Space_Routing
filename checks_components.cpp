// Component tests for the universal route search: Lambert (textbook case), the backward swarm and
// brake around Mars against a 2-body hyperbola, and the matcher on synthetic crossings.
#include "checks.h"
#include "search.h"
#include "lambert.h"
#include <cstdio>
#include <cstdarg>
#include <cmath>
#include <algorithm>

static std::string fmt(const char* f, ...) {
    char buf[2048];
    va_list ap; va_start(ap, f); vsnprintf(buf, sizeof(buf), f, ap); va_end(ap);
    return buf;
}
static const double kPi = 3.14159265358979323846;

// Curtis, Orbital Mechanics for Engineering Students, example 5.2 (km, s).
int checkLambert(std::string& report) {
    double3 r1 = make_double3(5000, 10000, 2100), r2 = make_double3(-14600, 2500, 7000);
    double3 v1, v2;
    bool ok = lambert(r1, r2, 3600.0, 398600.0, true, make_double3(0, 0, 1), v1, v2);
    double3 e1 = make_double3(-5.9925, 1.9254, 3.2456), e2 = make_double3(-3.3125, -4.1966, -0.38529);
    double d1 = ok ? norm(v1 - e1) : 1e9, d2 = ok ? norm(v2 - e2) : 1e9;
    bool pass = ok && d1 < 1e-3 && d2 < 1e-3;   // the book gives 4 to 5 digits
    report = fmt("Lambert, Curtis example 5.2: v1 (%.4f, %.4f, %.4f), v2 (%.4f, %.4f, %.5f) km/s\n"
                 "  vs the book: %.2e and %.2e km/s  %s (limit 1 m/s, the book's rounding)\n",
                 v1.x, v1.y, v1.z, v2.x, v2.y, v2.z, d1, d2, pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

// Backward flight from the target orbit out to a sphere, compared with the 2-body hyperbola around
// the target: speed at the sphere (vis-viva), time from periapsis, periapsis radius recovered from
// the crossing state, and the orbit plane (tilt gamma). Needs a target beside the origin (Mars) and an
// ephemeris covering t2. The sphere is shrunk to 50 Mm so the run is short and the Sun's tide on the
// hyperbola stays below a few cm/s.
int checkTargetArrival(const Ephemeris& eph, const MissionConfig& cfg0, int f0, std::string& report) {
    MissionConfig cfg = cfg0;
    cfg.targetSphereRadius = 50.0;
    ShipForceNear f{ eph.hostNav() };
    Basis B = arrivalBasis(eph, cfg, f0);
    double mu = G_CONST * eph.mass[cfg.targetId], rp = cfg.targetOrbitRadius, R = cfg.targetSphereRadius;
    double vc = sqrt(mu / rp);
    double t2 = f0 * eph.dt + 0.8 * (eph.numFrames - 1 - f0) * eph.dt;
    double worstV = 0, worstT = 0, worstRp = 0, worstAng = 0;
    int n = 0, bad = 0;
    const double dvs[3] = { 2.0e-3, 2.6e-3, 4.0e-3 };          // v-infinity about 2.5, 3.6, 5.6 km/s
    const double gas[3] = { -20.0, 0.0, 35.0 };                 // tilt, degrees
    for (double dv : dvs) for (double gd : gas) for (int dir = -1; dir <= 1; dir += 2) {
        double th = 0.7 + 1.3 * n, ga = gd * kPi / 180;
        NearState F = navSample(f.nav, t2);
        ShipState a = arrivalState(B, F.p[f.nav.target], F.v[f.nav.target], rp, vc, t2, th, dv, dir, ga);
        double3 rho0 = a.r - F.p[f.nav.target], v0 = a.v - F.v[f.nav.target];
        CrossingRecord c;
        flyBackward(f, cfg, a, f0 * eph.dt, c, TraceSink{}, nullptr);
        n++;
        if (c.status != PS_SPHERE) { bad++; continue; }
        double vp = vc + dv;
        double vExp = sqrt(vp * vp - 2 * mu * (1 / rp - 1 / R));
        double e = rp * vp * vp / mu - 1, ah = rp / (e - 1);
        double Fh = acosh((1 + R / ah) / e);
        double tExp = sqrt(ah * ah * ah / mu) * (e * sinh(Fh) - Fh);
        // Periapsis radius from the crossing state (the brake point the refine would aim at).
        double3 h = cross(c.rho, c.rhoDot);
        double eps = 0.5 * dot(c.rhoDot, c.rhoDot) - mu / norm(c.rho);
        double ee = sqrt(1 + 2 * eps * dot(h, h) / (mu * mu));
        double rpGot = dot(h, h) / mu / (1 + ee);
        double ang = acos(fmin(1.0, dot(unit(h), unit(cross(rho0, v0))))) * 180 / kPi;
        worstV = fmax(worstV, fabs(norm(c.rhoDot) - vExp));
        worstT = fmax(worstT, fabs((t2 - c.t) - tExp));
        worstRp = fmax(worstRp, fabs(rpGot - rp));
        worstAng = fmax(worstAng, ang);
    }
    bool pass = bad == 0 && worstV * 1e6 < 0.5 && worstT < 60 && worstRp * 1e3 < 1.0 && worstAng < 0.05;
    report = fmt("%s arrival, backward to a %.0f Mm sphere: %d paths (v-inf 2.5 to 5.6 km/s, tilt -20 to +35 deg, both directions)\n"
                 "  vs 2-body hyperbola: speed %.4f m/s, time %.1f s, periapsis radius %.4f km, orbit plane %.4f deg; %d did not exit  %s\n"
                 "  (limits 0.5 m/s, 60 s, 1 km, 0.05 deg: the Sun and planets perturb the hyperbola a little)\n",
                 targetName(cfg), R, n, worstV * 1e6, worstT, worstRp * 1e3, worstAng, bad, pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

// Matcher on synthetic crossings: identical pairs match; a pair apart out of the plane by twice the
// z tolerance does not; within tolerance in every feature matches; of two partners the shorter
// flight wins.
int checkMatcher(const Ephemeris& eph, const MissionConfig& cfg0, int f0, std::string& report) {
    MissionConfig cfg = cfg0;
    cfg.matchTolZ = cfg.matchTolPos;
    Basis B = searchBasis(eph, cfg, f0);
    double R = cfg.targetSphereRadius, T0 = f0 * eph.dt;
    auto rec = [&](double phi, double z, double vr, double vt, double vz, double t, double tag) {
        CrossingRecord r = {};
        double rin = sqrt(fmax(0.0, R * R - z * z));
        double3 radial = cos(phi) * B.U + sin(phi) * B.V, along = cross(B.n, radial);
        r.rho = rin * radial + z * B.n;
        r.rhoDot = vr * radial + vt * along + vz * B.n;
        r.t = t; r.k0 = t + 3600; r.k1 = tag; r.status = PS_SPHERE;
        return r;
    };
    SwarmResult fw, bw;
    double tp = cfg.matchTolPos, tv = cfg.matchTolVel, tt = cfg.matchTolTime;
    double t = T0 + 40 * 3600;
    // 1: identical.
    fw.hits.push_back(rec(0.3, 0, -1e-3, 0.2e-3, 0, t, 1)); bw.hits.push_back(rec(0.3, 0, -1e-3, 0.2e-3, 0, t, 1));
    // 2: out of plane by 2 z tolerances (same in-plane features): must not match.
    fw.hits.push_back(rec(1.5, 0.3 * R, -1e-3, 0.2e-3, 0, t, 2)); bw.hits.push_back(rec(1.5, 0.3 * R + 2 * tp, -1e-3, 0.2e-3, 0, t, 2));
    // 3: within half a tolerance in every feature.
    fw.hits.push_back(rec(2.5, 0.1 * R, -1e-3, 0.3e-3, 0.1e-3, t, 3));
    bw.hits.push_back(rec(2.5 + 0.5 * tp / R, 0.1 * R + 0.5 * tp, -1e-3 + 0.5 * tv, 0.3e-3 - 0.5 * tv, 0.1e-3 + 0.2 * tv, t + 0.5 * tt, 3));
    // 4: two partners; the one arriving earlier (k0) must win.
    fw.hits.push_back(rec(-2.0, -0.2 * R, -1e-3, -0.1e-3, 0, t, 4));
    CrossingRecord late = rec(-2.0, -0.2 * R, -1e-3, -0.1e-3, 0, t, 41); late.k0 += 7200; bw.hits.push_back(late);
    bw.hits.push_back(rec(-2.0, -0.2 * R, -1e-3, -0.1e-3, 0, t, 4));
    MatchResult m = matchSwarms(eph, cfg, f0, fw, bw, 64, 0);
    bool got[5] = {}, wrong = false;
    for (auto& s : m.seeds) {
        int a = (int)s.fwd.k1, b = (int)s.bwd.k1;
        if (a == b && a >= 1 && a <= 4) got[a] = true; else wrong = true;
    }
    bool pass = got[1] && !got[2] && got[3] && got[4] && !wrong && m.seeds.size() == 3;
    report = fmt("matcher on synthetic crossings: %zu seeds; identical %s, 2 z-tolerances apart %s, half a tolerance apart %s,\n"
                 "  shorter flight of two partners %s  %s\n",
                 m.seeds.size(), got[1] ? "matched" : "MISSED", got[2] ? "MATCHED (wrong)" : "rejected",
                 got[3] ? "matched" : "MISSED", got[4] ? "chosen" : "NOT chosen", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

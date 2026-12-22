// Headless engine checks (CPU). They call the same force model, step and step rule as the GPU.
#include "checks.h"
#include "nbody.cuh"
#include "propagator.cuh"
#include "solar_system_data.h"
#include "text.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <vector>

// Departure state on the parking orbit at frame f0.
static void parkingDeparture(const Ephemeris& eph, const MissionConfig& cfg, int f0, double theta, double dv1, double beta,
                             ShipState& out) {
    double3 U, V, n;
    eph.planeBasis(f0, cfg, U, V, n);
    const NavFrame& F = eph.nav[f0];
    double vCirc = sqrt(G_CONST * eph.mass[cfg.earthId] / cfg.parkingRadius);
    double3 radial = cos(theta) * U + sin(theta) * V;
    double3 tang = -sin(theta) * U + cos(theta) * V;
    double3 pushDir = cos(beta) * tang + sin(beta) * n;
    out.t = f0 * eph.dt;
    out.r = F.p[NB_EARTH] + cfg.parkingRadius * radial;
    out.v = F.v[NB_EARTH] + vCirc * tang + dv1 * pushDir;
}

// ---------------------------------------------------------------------------
// kepler: ship around Earth alone (Earth moving uniformly, no Sun, Moon or far bodies).
// ---------------------------------------------------------------------------
static int keplerAround(const Ephemeris& eph, const MissionConfig& cfg, int bodyId, const char* bodyName, double r0,
                        std::string& report);

int checkKepler(const Ephemeris& eph, const MissionConfig& cfg, std::string& report) {
    int rc = keplerAround(eph, cfg, cfg.earthId, "LEO", cfg.parkingRadius, report);
    if (cfg.targetId != cfg.moonId) {
        std::string r2;
        rc |= keplerAround(eph, cfg, cfg.targetId, "the Mars orbit", cfg.targetOrbitRadius, r2);
        report += r2;
    }
    return rc;
}

// Ship around one body alone (moving uniformly), on a circular orbit of radius r0.
static int keplerAround(const Ephemeris& eph, const MissionConfig& cfg, int bodyId, const char* bodyName, double r0,
                        std::string& report) {
    const int frames = (int)(86400.0 / eph.dt) + 200;   // one day plus margin
    std::vector<NavFrame> tab(frames);
    double3 p0 = eph.bodyPos(bodyId, 0), v0 = (1.0 / eph.dt) * (eph.bodyPos(bodyId, 1) - eph.bodyPos(bodyId, 0));
    if (bodyId == cfg.earthId) { p0 = eph.nav[0].p[NB_EARTH]; v0 = eph.nav[0].v[NB_EARTH]; }
    for (int i = 0; i < frames; i++) {
        NavFrame& F = tab[i];
        double t = i * eph.dt;
        F.p[NB_SUN] = make_double3(0, 0, 0);   F.v[NB_SUN] = make_double3(0, 0, 0);
        F.p[NB_EARTH] = p0 + t * v0;          F.v[NB_EARTH] = v0;
        F.p[NB_MOON] = p0 + make_double3(1e6, 0, 0) + t * v0; F.v[NB_MOON] = v0;   // far away, massless
        F.bP = F.p[NB_EARTH]; F.bV = v0; F.aFar = make_double3(0, 0, 0);
        for (int k = 0; k < 6; k++) F.g[k] = 0;
    }
    NavTable T = eph.hostNav();
    T.frames = tab.data(); T.numFrames = frames;
    T.nNear = 3; T.target = NB_MOON;
    T.mass[NB_SUN] = 0; T.mass[NB_MOON] = 0; T.useFarField = 0;
    T.mass[NB_EARTH] = eph.mass[bodyId]; T.spin[NB_EARTH] = eph.spin[bodyId];   // the central body sits in the Earth slot
    ShipForceNear f{ T };

    double GM = G_CONST * T.mass[NB_EARTH];
    // Circular orbit tilted out of the ecliptic so Lense-Thirring is not trivially zero.
    double3 rad = make_double3(1, 0, 0), tan_ = unit(make_double3(0, 0.3, 1));
    ShipState s;
    s.t = 0; s.r = p0 + r0 * rad; s.v = v0 + sqrt(GM / r0) * tan_;
    auto energy = [&](const ShipState& q) {
        double3 rr = q.r - (p0 + q.t * v0), vv = q.v - v0;
        return 0.5 * dot(vv, vv) - GM / norm(rr);
    };
    ShipState start = s;
    double E0 = energy(s);
    double tEnd = 86400.0;
    // fixedH = 0: the step rule (the production setting). Otherwise a fixed step, for comparison
    // (sub-frame steps put RK4 stages between stored frames, so they interpolate the ephemeris).
    auto fly = [&](double fixedH, int& steps, double& maxDr, double& finalDrift) {
        ShipState q = start; steps = 0; maxDr = 0; double maxDrift = 0;
        NearState at = navSample(T, q.t);
        while (q.t < tEnd - 1e-9) {
            double h = fixedH > 0 ? fixedH : chooseStep(T, at, q, 1, cfg.stepEta, cfg.stepMaxK, 0.0, tEnd);
            rk4Step(f, q, at, h); steps++;
            maxDrift = fmax(maxDrift, fabs((energy(q) - E0) / E0));
            maxDr = fmax(maxDr, fabs(norm(q.r - (p0 + q.t * v0)) - r0));
        }
        finalDrift = (energy(q) - E0) / E0;
        return maxDrift;
    };
    int steps; double maxDr, fin;
    double maxDrift = fly(0.0, steps, maxDr, fin);
    double period = 2 * kPi * sqrt(r0 * r0 * r0 / GM);
    bool pass = maxDrift < 1e-9;
    report = fmt("kepler: 1 day in %s (%.1f orbits), step rule gives %d steps of %.0f s (the shortest allowed)\n"
                 "  max relative energy drift %.3e (limit 1e-9)  %s   (end of day: %+.3e)\n"
                 "  max radius change %.3f m\n",
                 bodyName, tEnd / period, steps, tEnd / steps, maxDrift, pass ? "PASS" : "FAIL", fin, maxDr * 1e6);
    for (double hh : { 10.0, 5.0 }) {
        int st; double dr, fd;
        double md = fly(hh, st, dr, fd);
        report += fmt("  for comparison, fixed %2.0f s steps: max drift %.3e, radius change %.3f m\n", hh, md, dr * 1e6);
    }
    return pass ? 0 : 1;
}

// A representative translunar arc from frame 0 for roundtrip and forcesplit.
static void testArc(const Ephemeris& eph, const MissionConfig& cfg, ShipState& s) {
    // Departure opposite the Moon's position 3 days later, so the apogee side faces it.
    double3 U, V, n;
    eph.planeBasis(0, cfg, U, V, n);
    int f3 = std::min(eph.numFrames - 1, (int)lround(3 * 86400.0 / eph.dt));
    double3 m3 = eph.bodyPos(cfg.moonId, f3) - eph.bodyPos(cfg.earthId, f3);
    double phiMoon = atan2(dot(m3, V), dot(m3, U));
    parkingDeparture(eph, cfg, 0, phiMoon + kPi, 3.15e-3, 0.0, s);
}

// ---------------------------------------------------------------------------
// roundtrip: 3 days forward then 3 days backward.
// ---------------------------------------------------------------------------
int checkRoundTrip(const Ephemeris& eph, const MissionConfig& cfg, std::string& report) {
    ShipForceNear f{ eph.hostNav() };
    ShipState s0; testArc(eph, cfg, s0);
    ShipState s = s0;
    double T = 3 * 86400.0;
    bool ok = propagateTo(f, s, s0.t + T, cfg.stepEta, cfg.stepMaxK);
    ShipState mid = s;
    ok = ok && propagateTo(f, s, s0.t, cfg.stepEta, cfg.stepMaxK);
    double dr = norm(s.r - s0.r) * 1e6, dv = norm(s.v - s0.v) * 1e6;
    const NearState at = navSample(f.nav, mid.t);
    const double rE = norm(mid.r - at.p[NB_EARTH]), rM = norm(mid.r - at.p[f.nav.target]);
    bool pass = ok && dr < 10.0;
    report = fmt("roundtrip: LEO push 3.15 km/s, 3 days forward (ends %.1f Mm from Earth, %.1f Mm from Moon), 3 days back\n"
                 "  position error %.4f m (limit 10 m)  %s\n  velocity error %.3e m/s\n",
                 rE, rM, dr, pass ? "PASS" : "FAIL", dv);
    return pass ? 0 : 1;
}

// ---------------------------------------------------------------------------
// forcesplit: near/far split against the full 29-body sum over the same arc.
// ---------------------------------------------------------------------------
int checkForceSplit(const Ephemeris& eph, const MissionConfig& cfg, std::string& report) {
    ShipForceNear fn{ eph.hostNav() };
    ShipForceFull ff{ eph.hostNav(), eph.hostFull() };
    ShipState a; testArc(eph, cfg, a);
    ShipState b = a;
    double maxDr = 0, t0 = a.t;
    for (int k = 1; k <= 12; k++) {         // every 6 h for 3 days
        double tt = t0 + k * 21600.0;
        propagateTo(fn, a, tt, cfg.stepEta, cfg.stepMaxK);
        propagateTo(ff, b, tt, cfg.stepEta, cfg.stepMaxK);
        maxDr = fmax(maxDr, norm(a.r - b.r));
    }
    // Same arc with no far field at all, to show the split is doing work.
    ShipForceNear f0{ eph.hostNav() }; f0.nav.useFarField = 0;
    ShipState c; testArc(eph, cfg, c);
    propagateTo(f0, c, t0 + 3 * 86400.0, cfg.stepEta, cfg.stepMaxK);
    double noFar = norm(c.r - b.r);
    bool pass = maxDr * 1e6 < 10.0;
    report = fmt("forcesplit: 3-day translunar arc, near/far split vs full 29-body sum\n"
                 "  max position difference %.4f m (limit 10 m)  %s\n"
                 "  (dropping the far field entirely: %.1f m)\n",
                 maxDr * 1e6, pass ? "PASS" : "FAIL", noFar * 1e6);
    // End of the arc, full sum, to compare ephemerides stored at different frame steps.
    report += fmt("  arc end (full sum, %g s frames): %.9f %.9f %.9f Mm\n", eph.dt, b.r.x, b.r.y, b.r.z);
    if (cfg.targetId == cfg.moonId) return pass ? 0 : 1;

    // Mars trip: the same near set (Sun, Earth, Moon, Mars, Venus, Jupiter, Saturn, Mercury + far
    // field at the Earth-Moon barycentre) in deep space and near Mars, 3 days each, against the full
    // sum. The Moon trip's set (Sun, Earth, Moon + far field) is shown beside it.
    Ephemeris moonSet;
    moonSet.numBodies = eph.numBodies; moonSet.numFrames = eph.numFrames; moonSet.dt = eph.dt;
    moonSet.pos = eph.pos; moonSet.mass = eph.mass; moonSet.spin = eph.spin;
    MissionConfig mc = cfg; setTarget(mc, TARGET_MOON);
    moonSet.buildNav(mc);
    auto compare = [&](const char* name, ShipState s0, double limitKm) {
        ShipForceNear near{ eph.hostNav() }, old{ moonSet.hostNav() };
        ShipForceFull full{ eph.hostNav(), eph.hostFull() };
        ShipState a = s0, b = s0, c = s0;
        double worst = 0, worstOld = 0, closeT = 1e300;
        for (int k = 1; k <= 12; k++) {
            double tt = s0.t + k * 21600.0;
            bool ok = propagateTo(near, a, tt, cfg.stepEta, cfg.stepMaxK) && propagateTo(full, b, tt, cfg.stepEta, cfg.stepMaxK)
                      && propagateTo(old, c, tt, cfg.stepEta, cfg.stepMaxK);
            if (!ok) break;
            worst = fmax(worst, norm(a.r - b.r)); worstOld = fmax(worstOld, norm(c.r - b.r));
            double3 rt, vt; relativeTo(navSample(near.nav, b.t), b, near.nav.target, rt, vt);
            closeT = fmin(closeT, norm(rt));
        }
        bool p = worst * 1e3 < limitKm;
        report += fmt("  %s: max difference %.3f km (limit %.0f km)  %s   (Moon-trip set: %.1f km; closest to Mars %.0f Mm)\n",
                      name, worst * 1e3, limitKm, p ? "PASS" : "FAIL", worstOld * 1e3, closeT);
        return p;
    };
    report += "forcesplit, Mars set (Sun Earth Moon Mars Venus Jupiter Saturn Mercury exact, the rest at the Earth-Moon barycentre):\n";
    const NavFrame& F = eph.nav[0];
    double3 E = F.p[NB_EARTH], Ev = F.v[NB_EARTH];
    double3 sunDir = unit(E - F.p[NB_SUN]);
    // Deep space: 30 Gm (0.2 AU) outside Earth's orbit, 3 km/s faster than Earth.
    ShipState d; d.t = 0; d.r = E + 30000.0 * sunDir; d.v = Ev + 3e-3 * unit(Ev);
    bool p1 = compare("deep space (0.2 AU from Earth)", d, 1.0);
    // Near Mars: 600 Mm out, falling in at 2.65 km/s with a 5 Mm aim offset (periapsis about 1.8 Mm up).
    double3 M = F.p[eph.hostNav().target], Mv = F.v[eph.hostNav().target];
    double3 u = unit(cross(Mv, make_double3(0, 1, 0)));
    double3 side = unit(cross(u, make_double3(0, 1, 0)));
    ShipState m; m.t = 0; m.r = M + 600.0 * u + 5.0 * side; m.v = Mv - 2.65e-3 * u;
    bool p2 = compare("near Mars (flyby through 600 Mm)", m, 1.0);
    // Cruise steps: the same two arcs with the Mars step cap (up to 2 * stepMaxK * 10 s) against the
    // Moon cap (640 s), same force. Shows what the long steps cost in accuracy and save in steps.
    auto steps = [&](ShipState s0, int maxK, ShipState& out) {
        ShipForceNear f{ eph.hostNav() };
        ShipState s = s0; int n = 0; double tEnd = s0.t + 3 * 86400.0;
        NearState at = navSample(f.nav, s.t);
        while (s.t < tEnd - 1e-9) { double h = chooseStep(f.nav, at, s, 1, cfg.stepEta, maxK, s0.t, tEnd); if (h == 0) break; rk4Step(f, s, at, h); n++; }
        out = s; return n;
    };
    bool p3 = true;
    for (int k = 0; k < 2; k++) {
        ShipState s0 = k == 0 ? d : m, a, b;
        int nLong = steps(s0, cfg.stepMaxK, a), nShort = steps(s0, 32, b);
        double diff = norm(a.r - b.r) * 1e3;
        p3 = p3 && diff < 1.0;
        report += fmt("  step cap %.0f s vs 640 s, %s: %d vs %d steps over 3 days, difference %.4f km (limit 1 km)  %s\n",
                      2.0 * cfg.stepMaxK * kStepBase, k == 0 ? "deep space" : "near Mars", nLong, nShort, diff, diff < 1.0 ? "PASS" : "FAIL");
    }
    return (pass && p1 && p2 && p3) ? 0 : 1;
}

// ---------------------------------------------------------------------------
// planes: the parking-plane rule (component test). Universal rule vs the original Moon rule,
// and for Mars the tilt of the departure plane against Earth's and Mars's orbital planes.
// ---------------------------------------------------------------------------
int checkPlanes(const Ephemeris& eph, const MissionConfig& cfg, std::string& report) {
    const double deg = 180.0 / kPi;
    auto basis = [&](int rule, int target, double3& U, double3& V, double3& n) {
        MissionConfig c = cfg; c.planeRule = rule; c.targetId = target;
        eph.planeBasis(0, c, U, V, n);
    };
    FullEphem E = eph.hostFull();
    auto orbitNormal = [&](int body, int center) {
        double3 p, v, pc, vc; fullFrameState(E, body, 0, p, v); fullFrameState(E, center, 0, pc, vc);
        return unit(cross(p - pc, v - vc));
    };
    double3 U0, V0, n0, U1, V1, n1, U2, V2, n2;
    basis(0, cfg.moonId, U0, V0, n0);
    basis(1, cfg.moonId, U1, V1, n1);
    basis(1, 4, U2, V2, n2);
    double3 nEarth = orbitNormal(cfg.earthId, cfg.sunId), nMars = orbitNormal(4, cfg.sunId);
    double moonDiff = acos(fmin(1.0, dot(n0, n1))) * deg;
    double marsToEarth = acos(fmin(1.0, fabs(dot(n2, nEarth)))) * deg;
    double3 pS, vS, pE, vE; fullFrameState(E, cfg.sunId, 0, pS, vS); fullFrameState(E, cfg.earthId, 0, pE, vE);
    bool pass = moonDiff < 1.0 && fabs(dot(U1, n1)) < 1e-12 && fabs(norm(V1) - 1) < 1e-12 &&
                marsToEarth < 1e-6 && norm(U2 - unit(pE - pS)) < 1e-12;
    report = fmt("planes: parking plane rules at frame 0\n"
                 "  Moon: universal rule (relative motion at T0) vs original rule (positions now and 3 days later): %.4f deg apart"
                 " (limit 1 deg)  %s\n"
                 "  Mars (same parent, the Sun): base plane = Earth's orbit plane, %.2e deg off it, tilt axis along Sun to Earth;"
                 " Mars's orbit plane is %.3f deg from it\n",
                 moonDiff, pass ? "PASS" : "FAIL", marsToEarth, acos(fmin(1.0, fabs(dot(n2, nMars)))) * deg);
    return pass ? 0 : 1;
}

// ---------------------------------------------------------------------------
// mercury: Sun + Mercury only, perihelion advance per orbit.
// ---------------------------------------------------------------------------
struct SunPull {
    int mode;        // 0 Newton only, 1 force model, 2 original signs
    double mSun;
    double3 spin;
    struct Bodies {};
    HD void sample(double, Bodies&) const {}
    HD double3 accel(const Bodies&, double3 r, double3 v) const {
        double3 z = make_double3(0, 0, 0);
        if (mode == 0) return relativisticTerms(r, v, z, z, mSun, spin).newton;
        if (mode == 1) return calculateRelativisticAccel(r, v, z, z, mSun, spin);
        return calculateRelativisticAccelOldSign(r, v, z, z, mSun, spin);
    }
};

static double perihelionAdvance(int mode, double mSun, double3 spin, int orbits, double& periodOut) {
    const double a = 57909.05, e = 0.205630;     // Mm
    double GM = G_CONST * mSun;
    double rp = a * (1 - e);
    double vp = sqrt(GM * (1 + e) / rp);
    // Orbit in the ecliptic (x-z plane, OpenGL y up); start at perihelion on +x.
    ShipState s; s.t = 0; s.r = make_double3(rp, 0, 0); s.v = make_double3(0, 0, -vp);
    double period = 2 * kPi * sqrt(a * a * a / GM);
    periodOut = period;
    const int perOrbit = 20000;
    double h = period / perOrbit;
    SunPull f{ mode, mSun, spin };
    SunPull::Bodies sun;
    std::vector<double> angles;
    double prevRv = dot(s.r, s.v);
    for (int i = 0; i < orbits * perOrbit + perOrbit / 2; i++) {
        ShipState p = s;
        rk4Step(f, s, sun, h);
        double rv = dot(s.r, s.v);
        if (prevRv < 0 && rv >= 0) {
            double u = locateRadialZero(p.r, p.v, s.r, s.v, h);
            double3 q, w; hermite(p.r, p.v, s.r, s.v, h, u, q, w);
            angles.push_back(atan2(-q.z, q.x));
        }
        prevRv = rv;
    }
    if (angles.size() < 2) return 0;
    // Unwrap and fit: advance per orbit = (last - first) / (count - 1).
    double first = 0.0;   // started exactly at perihelion, angle 0
    double last = angles.back();
    return (last - first) / (double)angles.size();
}

int checkMercury(std::string& report) {
    double mSun = 1988500.0;
    double3 spin = make_double3(0, 0, 0);   // Sun's spin only adds ~1e-3 of the effect; leave it out
    double P;
    int orbits = 20;
    double newton = perihelionAdvance(0, mSun, spin, orbits, P);
    double fixed = perihelionAdvance(1, mSun, spin, orbits, P) - newton;
    double old = perihelionAdvance(2, mSun, spin, orbits, P) - newton;
    double a = 57909.05, e = 0.205630;
    double expect = 6 * kPi * G_CONST * mSun / (C_SPEED * C_SPEED * a * (1 - e * e));
    double arcsecPerCentury = fixed * (100 * 365.25 * 86400.0 / P) * 180 / kPi * 3600;
    bool pass = fabs(fixed - expect) < 0.02 * expect;
    report = fmt("mercury: Sun + Mercury, %d orbits, RK4 %d steps/orbit, Newton-only drift %.2e rad/orbit removed\n"
                 "  expected  %+.4e rad/orbit (+43 arcsec/century)\n"
                 "  fixed     %+.4e rad/orbit = %+.2f arcsec/century  %s (limit 2%%)\n"
                 "  old signs %+.4e rad/orbit (the original code)\n",
                 orbits, 20000, newton, expect, fixed, arcsecPerCentury, pass ? "PASS" : "FAIL", old);
    return pass ? 0 : 1;
}

// One body of a Horizons file: "id name x y z vx vy vz" (Mm, Mm/s). False for any other line.
struct HorizonsRow { int id; std::string name; double3 p, v; };
static bool parseHorizonsRow(const std::string& line, HorizonsRow& r) {
    std::istringstream ss(line);
    return (ss >> r.id >> r.name >> r.p.x >> r.p.y >> r.p.z >> r.v.x >> r.v.y >> r.v.z) && r.id >= 0 && r.id < NUM_BODIES;
}

// =====================================================================
// --check horizons: 7 days of the live N-body physics vs JPL Horizons
// =====================================================================
int checkHorizons(const std::string& bodyFile, const std::string& horizonsFile, std::string& report) {
    char buf[512];
    report = "check horizons: " + bodyFile + " run 7 days (10 s steps) vs " + horizonsFile + "\n";
    BodySet b;
    if (!loadBodyFile(bodyFile, b)) { report += "  cannot read the body file  FAIL\n"; return 1; }
    std::ifstream in(horizonsFile);
    if (!in) { report += "  cannot read the Horizons file  FAIL\n"; return 1; }
    double3 ref[NUM_BODIES], refV[NUM_BODIES]; std::string names[NUM_BODIES]; int got = 0;
    for (std::string line; std::getline(in, line); ) {
        if (line.empty() || line[0] == '#') continue;
        HorizonsRow r;
        if (!parseHorizonsRow(line, r)) continue;
        ref[r.id] = r.p; refV[r.id] = r.v; names[r.id] = r.name; got++;
    }
    if (got != NUM_BODIES) { report += "  Horizons file incomplete  FAIL\n"; return 1; }
    double3 pos[NUM_BODIES], vel[NUM_BODIES];
    for (int i = 0; i < NUM_BODIES; i++) { pos[i] = b.pos[i]; vel[i] = b.vel[i]; }
    const double T = 7 * 86400.0;
    if (!runNBody(b, pos, vel, 60480, 10.0)) { report += "  GPU run failed  FAIL\n"; return 1; }
    // Back to the barycentric frame Horizons uses (the loader removed the 29-body mean velocity).
    for (int i = 0; i < NUM_BODIES; i++) { pos[i] = pos[i] + T * b.removedVel; vel[i] = vel[i] + b.removedVel; }
    const int parent[NUM_BODIES] = { -1, -1, -1, -1, -1, -1, -1, -1, -1, 3, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 8 };
    report += "  body       error vs Horizons   relative to parent (moons)\n";
    for (int i = 0; i < NUM_BODIES; i++) {
        double e = norm(pos[i] - ref[i]) * 1000.0;   // km
        if (parent[i] >= 0) {
            int p = parent[i];
            double3 rel = pos[i] - pos[p], relRef = ref[i] - ref[p];
            double er = norm(rel - relRef) * 1000.0;
            double along = norm(relRef) * 1000.0;
            snprintf(buf, sizeof(buf), "  %-9s  %12.3f km     %12.3f km of %.0f km orbit radius (%.2e)\n",
                     names[i].c_str(), e, er, along, er / along);
        } else snprintf(buf, sizeof(buf), "  %-9s  %12.3f km\n", names[i].c_str(), e);
        report += buf;
    }
    double3 rel = pos[9] - pos[3], relRef = ref[9] - ref[3];
    double moonErr = norm(rel - relRef) * 1000.0;
    double3 relV = vel[9] - vel[3], relVRef = refV[9] - refV[3];
    snprintf(buf, sizeof(buf), "  Moon relative to Earth after 7 days: %.3f km, %.3f mm/s (flag above 10 km)  %s\n",
             moonErr, norm(relV - relVRef) * 1e9, moonErr <= 10.0 ? "PASS" : "FLAG");
    report += buf;
    return moonErr <= 10.0 ? 0 : 1;
}

// ---------------------------------------------------------------------------
// horizons-at: the saved ephemeris against JPL Horizons at a later date (fetch_horizons_at.py),
// for a few bodies: positions, and the Moon relative to Earth.
// ---------------------------------------------------------------------------
int checkHorizonsAt(const Ephemeris& eph, const std::string& bodyFile, const std::string& horizonsFile, std::string& report) {
    char buf[512];
    BodySet b;
    if (!loadBodyFile(bodyFile, b)) { report = "horizons-at: cannot read the body file  FAIL\n"; return 1; }
    std::ifstream in(horizonsFile);
    if (!in) { report = "horizons-at: cannot read " + horizonsFile + "  FAIL\n"; return 1; }
    double days = -1;
    std::vector<int> ids; std::vector<std::string> names; std::vector<double3> ref;
    for (std::string line; std::getline(in, line); ) {
        if (line.empty()) continue;
        if (line[0] == '#') { size_t p = line.find("epoch + "); if (p != std::string::npos) days = atof(line.c_str() + p + 8); continue; }
        HorizonsRow r;
        if (!parseHorizonsRow(line, r)) continue;
        ids.push_back(r.id); names.push_back(r.name); ref.push_back(r.p);
    }
    double T = days * 86400.0;
    if (days < 0 || T > (eph.numFrames - 1) * eph.dt + 1e-6) { report = "horizons-at: date outside the ephemeris  FAIL\n"; return 1; }
    FullEphem E = eph.hostFull();
    report = fmt("ephemeris vs JPL Horizons at T0 + %.3f days (%s)\n  body       position error\n", days, horizonsFile.c_str());
    double3 pos[NUM_BODIES];
    for (size_t k = 0; k < ids.size(); k++) {
        double3 p, v; fullSample(E, ids[k], T, p, v);
        pos[ids[k]] = p + T * b.removedVel;
        snprintf(buf, sizeof(buf), "  %-9s  %12.1f km\n", names[k].c_str(), norm(pos[ids[k]] - ref[k]) * 1000.0);
        report += buf;
    }
    int iE = -1, iM = -1;
    for (size_t k = 0; k < ids.size(); k++) { if (ids[k] == 3) iE = (int)k; if (ids[k] == 9) iM = (int)k; }
    if (iE >= 0 && iM >= 0) {
        double e = norm((pos[9] - pos[3]) - (ref[iM] - ref[iE])) * 1000.0;
        snprintf(buf, sizeof(buf), "  Moon relative to Earth: %.1f km of %.0f km\n", e, norm(ref[iM] - ref[iE]) * 1000.0);
        report += buf;
    }
    return 0;
}

// Numerical checks of the physics.
#include "checks.h"
#include "body_sum.h"
#include "force_model.cuh"
#include "nbody.cuh"
#include "solar_system_data.h"
#include "text.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <vector>

// ---------------------------------------------------------------------------
// mercury: Sun + Mercury only, perihelion advance per orbit.
// ---------------------------------------------------------------------------
struct SunPull {
    int mode;        // 0 Newton only, 1 force model, 2 original signs
    double mSun;
    double3 spin;
    double3 accel(double3 r, double3 v) const {
        double3 z = make_double3(0, 0, 0);
        if (mode == 0) return relativisticTerms(r, v, z, z, mSun, spin).newton;
        if (mode == 1) return calculateRelativisticAccel(r, v, z, z, mSun, spin);
        return calculateRelativisticAccelOldSign(r, v, z, z, mSun, spin);
    }
    // One RK4 step.
    void step(ShipState& s, double h) const {
        const double hh = 0.5 * h;
        const double3 a1 = accel(s.r, s.v);
        const double3 r2 = s.r + hh * s.v, v2 = s.v + hh * a1, a2 = accel(r2, v2);
        const double3 r3 = s.r + hh * v2, v3 = s.v + hh * a2, a3 = accel(r3, v3);
        const double3 r4 = s.r + h * v3, v4 = s.v + h * a3, a4 = accel(r4, v4);
        s.r = s.r + (h / 6.0) * (s.v + 2.0 * v2 + 2.0 * v3 + v4);
        s.v = s.v + (h / 6.0) * (a1 + 2.0 * a2 + 2.0 * a3 + a4);
        s.t = s.t + h;
    }
};

// Where p . v = 0 (the perihelion) on a step whose ends have it with opposite signs: s in [0, 1] along the step, by
// cubic Hermite.
static double radialZero(double3 p0, double3 v0, double3 p1, double3 v1, double h) {
    double lo = 0.0, hi = 1.0, g0 = dot(p0, v0);
    for (int it = 0; it < 60; it++) {
        const double m = 0.5 * (lo + hi);
        double3 p, v;
        hermite(p0, v0, p1, v1, h, m, p, v);
        const double g = dot(p, v);
        if ((g < 0) == (g0 < 0)) { lo = m; g0 = g; } else hi = m;
    }
    return 0.5 * (lo + hi);
}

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
    std::vector<double> angles;
    double prevRv = dot(s.r, s.v);
    for (int i = 0; i < orbits * perOrbit + perOrbit / 2; i++) {
        ShipState p = s;
        f.step(s, h);
        double rv = dot(s.r, s.v);
        if (prevRv < 0 && rv >= 0) {
            double u = radialZero(p.r, p.v, s.r, s.v, h);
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

// ---------------------------------------------------------------------------
// bodysum
// ---------------------------------------------------------------------------
// Random ship states near and far from every body, at stored frames, between them and at both ends of
// the file. Every body's sampled state, the pull and the step rule's r^3/GM from body_sum.h against the
// plain force model (all bodies, the flattened planets' J2), compared bit by bit.
int checkBodySum(const Ephemeris& eph, std::string& report) {
    const FullEphem E = eph.view();
    const char* names[3] = { "scalar", "AVX2", "AVX-512" };
    const int samples = 200000;
    const double tEnd = (E.numFrames - 1) * E.dt;
    report.clear();
    bool pass = true;
    for (int level = 0; level <= BodySum::bestLevel(); level++) {
        const BodySum F(E, kAllFlat, level);
        std::mt19937_64 rng(1);
        auto u = [&]() { return std::uniform_real_distribution<double>(0, 1)(rng); };
        BodiesAt b;
        long long wrong[3] = {};
        for (int n = 0; n < samples; n++) {
            double t = u() * tEnd;
            if (n % 4 == 1) t = floor(t / E.dt) * E.dt;
            if (n % 16 == 2) t = u() * 2 * E.dt;
            if (n % 16 == 6) t = tEnd - u() * 2 * E.dt;
            if (n % 1024 == 3) t = tEnd;
            F.sample(t, b);
            const int by = (int)(u() * E.numBodies);
            const double3 away = make_double3(u() - 0.5, u() - 0.5, u() - 0.5);
            const double3 r = b.pos(by) + pow(10.0, u() * 6) * away;
            const double3 v = b.vel(by) + 0.05 * make_double3(u() - 0.5, u() - 0.5, u() - 0.5);
            double3 a = make_double3(0, 0, 0);
            double tau2 = 1e300;
            for (int j = 0; j < E.numBodies; j++) {
                double3 p, w;
                fullSample(E, j, t, p, w);
                const double3 q = b.pos(j), x = b.vel(j), d = r - p;
                if (memcmp(&p, &q, sizeof p) || memcmp(&w, &x, sizeof w)) wrong[0]++;
                a += calculateRelativisticAccel(r, v, p, w, E.mass[j], E.spin[j]);
                for (int k = 0; k < kFlattened; k++) {
                    const Flattened f = flattened(k);
                    if (j == f.body) a += oblateJ2Accel(d, unit(E.spin[j]), G_CONST * E.mass[j], f.J2, f.R);
                }
                const double r2 = dot(d, d);
                tau2 = fmin(tau2, r2 * sqrt(r2) / (G_CONST * E.mass[j]));
            }
            double tau2F;
            const double3 aF = F.accel(b, r, v, &tau2F);
            if (memcmp(&a, &aF, sizeof a)) wrong[1]++;
            if (memcmp(&tau2, &tau2F, sizeof tau2)) wrong[2]++;
        }
        const bool ok = !wrong[0] && !wrong[1] && !wrong[2];
        pass = pass && ok;
        report += fmt("Body sum, %s, %d random states: %lld body states, %lld pulls, %lld step rules differ from the plain force model  %s\n", names[level],
                      samples, wrong[0], wrong[1], wrong[2], ok ? "PASS" : "FAIL (must be 0)");
    }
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
    FullEphem E = eph.view();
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

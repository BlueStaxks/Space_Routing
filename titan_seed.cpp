// --titan-seed: flies the route designer's Earth-loop route to Titan in the full force model and closes it.
// CPU, all 29 bodies exact (1.5PN) plus Saturn's flattening (J2) on the ship. Instant pushes.
//
// The route is three arcs joined at two meeting points (multiple shooting):
//   A  forward from the push point on the parking orbit (day t0) to the deep-space push (day td)
//   B  from the closest point of the Earth pass (day t2): backward to td, forward to the midpoint tm
//   C  backward from the closest point at Titan (day tA, on the circular orbit's radius) to tm
// Unknowns (13): A departure v-inf (3) and the parking plane's turn about it (1); B the closest point's
// direction (2), the turn of the pass plane (1), its radius and speed (2); C the closest point's direction
// (2), the turn of the arrival plane (1) and the speed there (1). Conditions (9): A and B meet at td
// (position; the velocity jump is the deep-space push), B and C meet at tm (position and velocity).
// Damped Gauss-Newton with the least change; then the limits are checked.
#include "titan_seed.h"
#include "ephemeris.h"
#include "force_model.cuh"
#include "solar_system_data.h"
#include <cstdio>
#include <cmath>
#include <vector>
#include <string>
#include <fstream>
#include <sstream>
#include <map>
#include <thread>
#include <chrono>
#include <algorithm>
#include <array>

namespace {

constexpr int kSun = 0, kEarth = 3, kMoon = 9, kSaturn = 6, kTitan = 16;
const double3 kNorth = { 0, 1, 0 };

struct TitanForce {
    FullEphem full;
    double3 satPole;
    double accelCalls = 0;
    void accel(double t, double3 r, double3 v, double3& a) const {
        a = make_double3(0, 0, 0);
        for (int j = 0; j < full.numBodies; j++) {
            double3 p, w;
            fullSample(full, j, t, p, w);
            a += calculateRelativisticAccel(r, v, p, w, full.mass[j], full.spin[j]);
            if (j == kSaturn) a += oblateJ2Accel(r - p, satPole, G_CONST * full.mass[j], SATURN_J2, SATURN_J2_R);
        }
    }
    // Step rule: h = eta * min_j sqrt(r_j^3 / GM_j) over every body, at most hMax, at least 1 s.
    double step(double t, double3 r, double eta, double hMax) const {
        double tau2 = 1e300;
        for (int j = 0; j < full.numBodies; j++) {
            double3 p, w;
            fullSample(full, j, t, p, w);
            double3 d = r - p;
            double r2 = dot(d, d);
            tau2 = fmin(tau2, r2 * sqrt(r2) / (G_CONST * full.mass[j]));
        }
        return fmax(1.0, fmin(hMax, eta * sqrt(tau2)));
    }
};

struct St { double t; double3 r, v; };

// RK4 with the step rule until exactly tEnd (either direction).
St fly(const TitanForce& F, St s, double tEnd, double eta, double hMax, long long* steps = nullptr, std::vector<St>* track = nullptr, double trackEvery = 0) {
    int dir = tEnd >= s.t ? 1 : -1;
    double lastTrack = s.t;
    if (track) track->push_back(s);
    while (dir * (tEnd - s.t) > 1e-9) {
        double h = F.step(s.t, s.r, eta, hMax);
        if (dir * (s.t + dir * h - tEnd) > 0) h = dir * (tEnd - s.t);
        double hs = dir * h, hh = 0.5 * hs;
        double3 a1, a2, a3, a4;
        F.accel(s.t, s.r, s.v, a1);
        double3 r2 = s.r + hh * s.v, v2 = s.v + hh * a1; F.accel(s.t + hh, r2, v2, a2);
        double3 r3 = s.r + hh * v2, v3 = s.v + hh * a2;  F.accel(s.t + hh, r3, v3, a3);
        double3 r4 = s.r + hs * v3, v4 = s.v + hs * a3;  F.accel(s.t + hs, r4, v4, a4);
        s.r = s.r + (hs / 6.0) * (s.v + 2.0 * v2 + 2.0 * v3 + v4);
        s.v = s.v + (hs / 6.0) * (a1 + 2.0 * a2 + 2.0 * a3 + a4);
        s.t += hs;
        if (steps) (*steps)++;
        if (track && fabs(s.t - lastTrack) >= trackEvery) { track->push_back(s); lastTrack = s.t; }
    }
    s.t = tEnd;
    if (track) track->push_back(s);
    return s;
}

void perp(double3 u, double3& e1, double3& e2) {
    e1 = cross(u, kNorth);
    if (norm(e1) < 1e-9) e1 = cross(u, make_double3(1, 0, 0));
    e1 = unit(e1); e2 = cross(u, e1);
}
double3 dirOf(double lon, double lat) { return make_double3(cos(lat) * cos(lon), sin(lat), cos(lat) * sin(lon)); }
void anglesOf(double3 p, double& lon, double& lat) { lat = asin(fmax(-1.0, fmin(1.0, p.y))); lon = atan2(p.z, p.x); }

struct Seed {
    double jdLeave, jdMiddle, jdPass, jdArrive;
    double3 leaveVinf, middleDv, earthIn, earthOut, saturnIn;   // km/s
    double passAltKm = 300;
};

bool readSeed(const std::string& path, Seed& s) {
    std::ifstream in(path);
    if (!in) { printf("Cannot read %s\n", path.c_str()); return false; }
    std::map<std::string, std::vector<double>> kv;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ss(line); std::string k; ss >> k; double x; std::vector<double> v;
        while (ss >> x) v.push_back(x);
        kv[k] = v;
    }
    auto v3 = [&](const char* k) { auto& v = kv[k]; return v.size() == 3 ? make_double3(v[0], v[1], v[2]) : make_double3(0, 0, 0); };
    if (!kv.count("jd_leave") || !kv.count("jd_arrive")) { printf("%s: not a seed file\n", path.c_str()); return false; }
    s.jdLeave = kv["jd_leave"][0]; s.jdMiddle = kv["jd_middle"][0]; s.jdPass = kv["jd_earth_pass"][0]; s.jdArrive = kv["jd_arrive"][0];
    s.leaveVinf = v3("leave_vinf"); s.middleDv = v3("middle_dv"); s.earthIn = v3("earth_vinf_in");
    s.earthOut = v3("earth_vinf_out"); s.saturnIn = v3("saturn_vinf_in");
    if (kv.count("earth_pass_alt_km")) s.passAltKm = kv["earth_pass_alt_km"][0];
    return true;
}

// Small dense solve (Gaussian elimination with pivoting), n <= 16.
bool solveLinear(std::vector<double> A, std::vector<double> b, int n, std::vector<double>& x) {
    for (int c = 0; c < n; c++) {
        int p = c;
        for (int r = c + 1; r < n; r++) if (fabs(A[r * n + c]) > fabs(A[p * n + c])) p = r;
        if (fabs(A[p * n + c]) < 1e-300) return false;
        if (p != c) { for (int k = 0; k < n; k++) std::swap(A[c * n + k], A[p * n + k]); std::swap(b[c], b[p]); }
        for (int r = c + 1; r < n; r++) {
            double f = A[r * n + c] / A[c * n + c];
            for (int k = c; k < n; k++) A[r * n + k] -= f * A[c * n + k];
            b[r] -= f * b[c];
        }
    }
    x.assign(n, 0);
    for (int r = n - 1; r >= 0; r--) {
        double s = b[r];
        for (int k = r + 1; k < n; k++) s -= A[r * n + k] * x[k];
        x[r] = s / A[r * n + r];
    }
    return true;
}

struct Chain {
    const TitanForce* F;
    double t0, td, t2, tm, tA;          // s since frame 0
    double parkR, rTitanOrbit;          // Mm
    double muE, muT;                    // Mm^3/s^2
    double eta = 0.012, hMax = 10240;
    // Body states at the fixed event times.
    St body(int j, double t) const { St s; s.t = t; fullSample(F->full, j, t, s.r, s.v); return s; }

    St departure(const double* x, double* push) const {
        St E = body(kEarth, t0);
        double3 vinf = make_double3(x[0], x[1], x[2]);
        double v = norm(vinf); double3 u = (1.0 / v) * vinf;
        double3 e1, e2; perp(u, e1, e2);
        double3 n = cos(x[3]) * e1 + sin(x[3]) * e2;
        double e = 1 + parkR * v * v / muE;
        double a = -sqrt(1 - 1 / (e * e)), b = e - 1 / e, m = sqrt(a * a + b * b); a /= m; b /= m;
        double3 p = a * u - b * cross(n, u);
        double3 q = cross(n, p);
        double vp = sqrt(v * v + 2 * muE / parkR);
        if (push) *push = vp - sqrt(muE / parkR);
        St s; s.t = t0; s.r = E.r + parkR * p; s.v = E.v + vp * q; return s;
    }
    St periapsis(int j, double t, double lon, double lat, double chi, double rp, double vp) const {
        St B = body(j, t);
        double3 p = dirOf(lon, lat), f1, f2; perp(p, f1, f2);
        double3 q = cos(chi) * f1 + sin(chi) * f2;
        St s; s.t = t; s.r = B.r + rp * p; s.v = B.v + vp * q; return s;
    }
    St pass(const double* x) const { return periapsis(kEarth, t2, x[4], x[5], x[6], x[7], x[8]); }
    St arrival(const double* x) const { return periapsis(kTitan, tA, x[9], x[10], x[11], rTitanOrbit, x[12]); }

    // Residuals: 3 position (Mm) at td, 3 position (Mm) and 3 velocity (x 1e5 s -> Mm) at tm.
    void residual(const double* x, double* r, St* outA = nullptr, St* outBd = nullptr) const {
        St a = fly(*F, departure(x, nullptr), td, eta, hMax);
        St P = pass(x);
        St bd = fly(*F, P, td, eta, hMax);
        St bm = fly(*F, P, tm, eta, hMax);
        St cm = fly(*F, arrival(x), tm, eta, hMax);
        double3 d1 = a.r - bd.r, d2 = bm.r - cm.r, d3 = 1e5 * (bm.v - cm.v);
        r[0] = d1.x; r[1] = d1.y; r[2] = d1.z; r[3] = d2.x; r[4] = d2.y; r[5] = d2.z; r[6] = d3.x; r[7] = d3.y; r[8] = d3.z;
        if (outA) *outA = a;
        if (outBd) *outBd = bd;
    }
};

double rms(const double* r, int n) { double s = 0; for (int i = 0; i < n; i++) s += r[i] * r[i]; return sqrt(s / n); }

// Limits the instant pushes must meet so that the timed burns (10.5 m/s^2) still fit: the timed push from
// the parking orbit costs about 55 m/s more than the instant one (Mars trip: 5339.6 -> 5393.3 m/s), the
// Titan brake some tens of m/s. Middle push in deep space: no loss.
struct Limits { double push = 5.44e-3, middle = 1.49e-3, brake = 5.20e-3, passAlt = 0.3005; };

// y = x[13], then t0, td, t2 (s); tA and tm held. Residual: 9 joint misses (km) and 4 limit excesses (m/s, km).
constexpr int kNY = 16, kNR = 13;
struct Evaluation { double push, middle, brake, passAlt, au; double r[kNR]; };
Evaluation evaluate(const Chain& C0, const double* y, const Limits& L, double earthR) {
    Chain C = C0; C.t0 = y[13]; C.td = y[14]; C.t2 = y[15];
    Evaluation e;
    St a, bd; C.residual(y, e.r, &a, &bd);
    for (int i = 0; i < 9; i++) e.r[i] *= 1e3;
    C.departure(y, &e.push);
    e.middle = norm(bd.v - a.v);
    e.brake = y[12] - sqrt(C.muT / C.rTitanOrbit);
    e.passAlt = y[7] - earthR;
    e.au = norm(a.r - C.body(kSun, C.td).r) / 149597.8707;
    e.r[9] = 1e6 * fmax(0.0, e.push - L.push);
    e.r[10] = 1e6 * fmax(0.0, e.middle - L.middle);
    e.r[11] = 1e6 * fmax(0.0, e.brake - L.brake);
    e.r[12] = 1e3 * fmax(0.0, L.passAlt - e.passAlt);
    return e;
}

static const double kHy[kNY] = { 1e-7, 1e-7, 1e-7, 1e-4, 1e-6, 1e-6, 1e-6, 1e-4, 1e-7, 1e-6, 1e-6, 1e-6, 1e-7, 10, 10, 10 };
static const double kSc[kNY] = { 1e-3, 1e-3, 1e-3, 1, 0.01, 0.01, 0.01, 0.1, 1e-3, 0.01, 0.01, 0.01, 1e-3, 86400, 86400, 86400 };

// Newton on the 9 joint misses only (least scaled change over the 16 values), until under 1 m.
bool closeOnly(const Chain& C, double* y, const Limits& L, double earthR, int maxIt = 8) {
    for (int it = 0; it < maxIt; it++) {
        Evaluation e0 = evaluate(C, y, L, earthR);
        double m0 = rms(e0.r, 9);
        if (m0 < 1e-2) return true;   // 10 m: below this the step-size changes of the finite differences dominate
        double J[9][kNY];
        std::vector<std::thread> tp;
        for (int j = 0; j < kNY; j++) tp.emplace_back([&, j]() {
            double yy[kNY]; for (int i = 0; i < kNY; i++) yy[i] = y[i];
            yy[j] += kHy[j]; Evaluation e1 = evaluate(C, yy, L, earthR);
            for (int i = 0; i < 9; i++) J[i][j] = (e1.r[i] - e0.r[i]) / kHy[j];
        });
        for (auto& th : tp) th.join();
        std::vector<double> A(81, 0), b(9), z;
        for (int i = 0; i < 9; i++) for (int k = 0; k < 9; k++) for (int j = 0; j < kNY; j++) A[i * 9 + k] += J[i][j] * J[k][j] * kSc[j] * kSc[j];
        for (int i = 0; i < 9; i++) { A[i * 9 + i] *= 1 + 1e-10; b[i] = -e0.r[i]; }
        if (!solveLinear(A, b, 9, z)) return false;
        bool ok = false;
        for (double lam = 1; lam > 1e-3 && !ok; lam *= 0.5) {
            double yy[kNY];
            for (int j = 0; j < kNY; j++) { double d = 0; for (int i = 0; i < 9; i++) d += J[i][j] * z[i]; yy[j] = y[j] + lam * d * kSc[j] * kSc[j]; }
            Evaluation e1 = evaluate(C, yy, L, earthR);
            if (rms(e1.r, 9) < m0) { for (int j = 0; j < kNY; j++) y[j] = yy[j]; ok = true; }
        }
        if (!ok) return false;
    }
    Evaluation e = evaluate(C, y, L, earthR);
    return rms(e.r, 9) < 1e-2;
}

// Damped Gauss-Newton (least scaled change) on the 13 residuals over the 16 free values, arrival held.
// Each trial step is followed by a re-close of the joints; it is kept if the limit excess went down.
bool fitLimits(const Chain& C, double* y, const Limits& L, double earthR, int maxIt, double& finalNorm, bool verbose) {
    const double* hy = kHy; const double* sc = kSc;
    double mu = 1e-6;
    if (!closeOnly(C, y, L, earthR)) { finalNorm = 1e9; return false; }
    for (int it = 0; it < maxIt; it++) {
        Evaluation e0 = evaluate(C, y, L, earthR);
        double m0 = 0; for (int i = 0; i < kNR; i++) m0 += e0.r[i] * e0.r[i];
        finalNorm = sqrt(m0);
        if (verbose) printf("    fit %2d: %.4g | push %.4f middle %.4f brake %.4f pass %.1f km, joints %.3g km\n", it, finalNorm,
                            e0.push * 1e3, e0.middle * 1e3, e0.brake * 1e3, e0.passAlt * 1e3, rms(e0.r, 9));
        if (rms(e0.r, 9) < 1e-2 && e0.r[9] + e0.r[10] + e0.r[11] + e0.r[12] == 0) return true;   // 1 m, limits met
        double J[kNR][kNY];
        std::vector<std::thread> tp;
        for (int j = 0; j < kNY; j++) tp.emplace_back([&, j]() {
            double yy[kNY]; for (int i = 0; i < kNY; i++) yy[i] = y[i];
            yy[j] += hy[j]; Evaluation e1 = evaluate(C, yy, L, earthR);
            for (int i = 0; i < kNR; i++) J[i][j] = (e1.r[i] - e0.r[i]) / hy[j];
        });
        for (auto& th : tp) th.join();
        bool ok = false;
        for (int tries = 0; tries < 12 && !ok; tries++) {
            std::vector<double> A(kNR * kNR, 0), b(kNR), z;
            for (int i = 0; i < kNR; i++) for (int k = 0; k < kNR; k++) for (int j = 0; j < kNY; j++) A[i * kNR + k] += J[i][j] * J[k][j] * sc[j] * sc[j];
            double tr = 0; for (int i = 0; i < kNR; i++) tr += A[i * kNR + i];
            for (int i = 0; i < kNR; i++) { A[i * kNR + i] += mu * tr / kNR + 1e-12; b[i] = -e0.r[i]; }
            if (!solveLinear(A, b, kNR, z)) { mu *= 10; continue; }
            double yy[kNY];
            for (int j = 0; j < kNY; j++) { double d = 0; for (int i = 0; i < kNR; i++) d += J[i][j] * z[i]; yy[j] = y[j] + d * sc[j] * sc[j]; }
            if (!closeOnly(C, yy, L, earthR)) { mu *= 10; continue; }
            Evaluation e1 = evaluate(C, yy, L, earthR);
            double m1 = 0, x0 = 0; for (int i = 9; i < kNR; i++) { m1 += e1.r[i] * e1.r[i]; x0 += e0.r[i] * e0.r[i]; }
            if (m1 < x0) { for (int j = 0; j < kNY; j++) y[j] = yy[j]; ok = true; mu = fmax(1e-9, mu * 0.3); }
            else mu *= 10;
        }
        if (!ok) return false;
    }
    return false;
}

// Osculating incoming asymptote (v-inf vector) of a state relative to a body.
double3 incomingVinf(double3 rr, double3 vv, double mu) {
    double R = norm(rr), V2 = dot(vv, vv);
    double vinf2 = V2 - 2 * mu / R;
    if (vinf2 <= 0) return make_double3(0, 0, 0);
    double3 h = cross(rr, vv);
    double3 ev = (1.0 / mu) * ((V2 - mu / R) * rr - dot(rr, vv) * vv);
    double e = norm(ev);
    double3 eh = (1.0 / e) * ev, qh = unit(cross(h, ev));
    double s = sqrt(1 - 1 / (e * e)), c = e - 1 / e, m = sqrt(s * s + c * c);
    return sqrt(vinf2) * ((s / m) * eh + (c / m) * qh);
}

} // namespace

int runTitanSeed(const std::string& seedPath, const std::string& ephPath, const BodySet& bodies, const std::string& outDir) {
    Seed sd;
    if (!readSeed(seedPath, sd)) return 1;
    MissionConfig cfg;
    Ephemeris eph;
    if (!eph.load(ephPath, bodies.mass, bodies.spin, cfg)) return 1;
    const double jd0Tdb = bodies.epochJD + bodies.frame0OffsetSec / 86400.0;
    auto tOf = [&](double jdUtc) { return (jdUtc + tdbMinusUtc(jdUtc) / 86400.0 - jd0Tdb) * 86400.0; };
    auto dateOf = [&](double t) { return calendarAll(jd0Tdb + t / 86400.0); };

    TitanForce F; F.full = eph.hostFull();
    F.satPole = unit(bodies.spin[kSaturn]);
    Chain C; C.F = &F;
    C.t0 = tOf(sd.jdLeave); C.td = tOf(sd.jdMiddle); C.t2 = tOf(sd.jdPass); C.tA = tOf(sd.jdArrive);
    C.tm = 0.5 * (C.t2 + C.tA);
    C.parkR = cfg.parkingRadius;
    C.muE = G_CONST * bodies.mass[kEarth]; C.muT = G_CONST * bodies.mass[kTitan];
    C.rTitanOrbit = bodies.radius[kTitan] + 1.0;   // 1000 km
    const double muS = G_CONST * bodies.mass[kSaturn];
    printf("Seed %s on %s\n  leave %s\n  deep-space push %s\n  Earth pass %s\n  arrive %s\n", seedPath.c_str(), ephPath.c_str(),
           dateOf(C.t0).c_str(), dateOf(C.td).c_str(), dateOf(C.t2).c_str(), dateOf(C.tA).c_str());

    // Timing of one long flight.
    {
        long long n = 0; auto c0 = std::chrono::steady_clock::now();
        double xs[13] = {};
        St P = C.periapsis(kEarth, C.t2, 0, 0, 0, 7.0, 0.02);
        fly(F, P, C.t2 + 365 * 86400.0, C.eta, C.hMax, &n);
        printf("  one year of flight after an Earth pass: %lld steps, %.2f s\n", n,
               std::chrono::duration<double>(std::chrono::steady_clock::now() - c0).count());
        (void)xs;
    }

    // ---- Initial guess from the designer
    double x[13];
    const double k2m = 1e-3;   // km/s -> Mm/s
    x[0] = sd.leaveVinf.x * k2m; x[1] = sd.leaveVinf.y * k2m; x[2] = sd.leaveVinf.z * k2m; x[3] = 0.0;
    {
        double3 ui = unit(sd.earthIn), uo = unit(sd.earthOut);
        double3 p = unit(ui - uo), q = unit(ui + uo);
        anglesOf(p, x[4], x[5]);
        double3 f1, f2; perp(p, f1, f2);
        x[6] = atan2(dot(q, f2), dot(q, f1));
        x[7] = bodies.radius[kEarth] + sd.passAltKm * 1e-3;
        double v = norm(sd.earthOut) * k2m;
        x[8] = sqrt(v * v + 2 * C.muE / x[7]);
    }
    // C: scan Titan's phase (arrival time within half a Titan orbit) and the arrival plane so that the
    // backward flight leaves Saturn along the designer's incoming v-inf, then refine those 4 + time.
    {
        double3 want = k2m * sd.saturnIn;
        double best = 1e300; double bestT = C.tA, bx[4] = {};
        const double tS = 30 * 86400.0;
        auto miss = [&](double tA, const double* c) {
            Chain c2 = C; c2.tA = tA;
            double xx[13]; for (int i = 0; i < 13; i++) xx[i] = x[i];
            for (int i = 0; i < 4; i++) xx[9 + i] = c[i];
            St s = fly(F, c2.arrival(xx), tA - tS, C.eta, C.hMax);
            St S = c2.body(kSaturn, tA - tS);
            double3 vi = incomingVinf(s.r - S.r, s.v - S.v, muS);
            return norm(vi - want);
        };
        std::vector<std::thread> pool;
        const int nT = 64, nChi = 8;
        std::vector<double> res(nT * nChi, 1e300);
        std::vector<std::array<double, 4>> cand(nT * nChi);
        for (int w = 0; w < (int)std::thread::hardware_concurrency(); w++)
            pool.emplace_back([&, w]() {
                for (int k = w; k < nT * nChi; k += std::thread::hardware_concurrency()) {
                    int it = k / nChi, ic = k % nChi;
                    double tA = C.tA + (it - nT / 2) * (16.0 * 86400.0 / nT) ;
                    St T = C.body(kTitan, tA), S = C.body(kSaturn, tA);
                    double3 q = unit(T.v - S.v);              // along Titan's motion
                    double3 p0 = unit(T.r - S.r);             // away from Saturn
                    double rot = (ic - nChi / 2) * 0.15;      // turn of the closest point about q
                    double3 p = cos(rot) * p0 + sin(rot) * cross(q, p0);
                    double lon, lat; anglesOf(p, lon, lat);
                    double3 f1, f2; perp(p, f1, f2);
                    double chi = atan2(dot(q, f2), dot(q, f1));
                    double vrel = 6.45e-3;                    // a first guess of the speed relative to Titan (Mm/s)
                    double c[4] = { lon, lat, chi, sqrt(vrel * vrel + 2 * C.muT / C.rTitanOrbit) };
                    res[k] = miss(tA, c);
                    cand[k] = { c[0], c[1], c[2], c[3] };
                }
            });
        for (auto& th : pool) th.join();
        int kb = (int)(std::min_element(res.begin(), res.end()) - res.begin());
        best = res[kb]; bestT = C.tA + (kb / nChi - nT / 2) * (16.0 * 86400.0 / nT);
        for (int i = 0; i < 4; i++) bx[i] = cand[kb][i];
        printf("  Titan phase scan: arrival %s, v-inf miss %.3f km/s\n", dateOf(bestT).c_str(), best * 1e3);
        // Refine (lon, lat, chi, vp, tA) by damped Gauss-Newton on the 3 v-inf components.
        double y[5] = { bx[0], bx[1], bx[2], bx[3], bestT };
        const double hy[5] = { 1e-5, 1e-5, 1e-5, 1e-8, 60.0 };
        auto rv = [&](const double* yy, double* r3) {
            Chain c2 = C; c2.tA = yy[4];
            double xx[13]; for (int i = 0; i < 9; i++) xx[i] = x[i];
            for (int i = 0; i < 4; i++) xx[9 + i] = yy[i];
            St s = fly(F, c2.arrival(xx), yy[4] - tS, C.eta, C.hMax);
            St S = c2.body(kSaturn, yy[4] - tS);
            double3 d = 1e3 * (incomingVinf(s.r - S.r, s.v - S.v, muS) - want);
            r3[0] = d.x; r3[1] = d.y; r3[2] = d.z;
        };
        for (int it = 0; it < 30; it++) {
            double r0[3]; rv(y, r0);
            double m0 = sqrt(r0[0] * r0[0] + r0[1] * r0[1] + r0[2] * r0[2]);
            if (m0 < 1e-4) break;
            double J[3][5];
            std::vector<std::thread> tp;
            for (int j = 0; j < 5; j++) tp.emplace_back([&, j]() {
                double yy[5]; for (int i = 0; i < 5; i++) yy[i] = y[i];
                yy[j] += hy[j]; double r1[3]; rv(yy, r1);
                for (int i = 0; i < 3; i++) J[i][j] = (r1[i] - r0[i]) / hy[j];
            });
            for (auto& th : tp) th.join();
            // least change: dy = -W J^T (J W J^T)^-1 r, W = diag(hy^2) (scaled variables)
            std::vector<double> A(9, 0), b(3), z;
            for (int i = 0; i < 3; i++) for (int k = 0; k < 3; k++) for (int j = 0; j < 5; j++) A[i * 3 + k] += J[i][j] * J[k][j] * hy[j] * hy[j] / (hy[0] * hy[0]);
            for (int i = 0; i < 3; i++) b[i] = -r0[i];
            if (!solveLinear(A, b, 3, z)) break;
            double lam = 1.0;
            for (int tries = 0; tries < 8; tries++, lam *= 0.5) {
                double yy[5];
                for (int j = 0; j < 5; j++) { double d = 0; for (int i = 0; i < 3; i++) d += J[i][j] * z[i]; yy[j] = y[j] + lam * d * hy[j] * hy[j] / (hy[0] * hy[0]); }
                double r1[3]; rv(yy, r1);
                if (sqrt(r1[0] * r1[0] + r1[1] * r1[1] + r1[2] * r1[2]) < m0) { for (int j = 0; j < 5; j++) y[j] = yy[j]; break; }
            }
            printf("    arrival fit %d: v-inf miss %.4f km/s, arrival %s\n", it, m0, dateOf(y[4]).c_str());
        }
        for (int i = 0; i < 4; i++) x[9 + i] = y[i];
        C.tA = y[4];
        C.tm = 0.5 * (C.t2 + C.tA);
    }

    // ---- Close the chain: damped Gauss-Newton, least scaled change (13 unknowns, 9 conditions)
    const double hx[13] = { 1e-7, 1e-7, 1e-7, 1e-4, 1e-6, 1e-6, 1e-6, 1e-4, 1e-7, 1e-6, 1e-6, 1e-6, 1e-7 };
    const double sc[13] = { 1e-3, 1e-3, 1e-3, 1, 0.01, 0.01, 0.01, 0.1, 1e-3, 0.01, 0.01, 0.01, 1e-3 };   // typical sizes
    double r0[9];
    for (int it = 0; it < 40; it++) {
        C.residual(x, r0);
        double m0 = rms(r0, 9);
        double push; C.departure(x, &push);
        printf("  close %2d: miss rms %.6g km | push %.3f km/s, pass alt %.1f km, Titan speed %.3f km/s\n", it, m0 * 1e3, push * 1e3,
               (x[7] - bodies.radius[kEarth]) * 1e3, x[12] * 1e3);
        if (m0 < 1e-6) break;   // 1 m
        double J[9][13];
        std::vector<std::thread> tp;
        for (int j = 0; j < 13; j++) tp.emplace_back([&, j]() {
            double xx[13]; for (int i = 0; i < 13; i++) xx[i] = x[i];
            xx[j] += hx[j]; double r1[9]; C.residual(xx, r1);
            for (int i = 0; i < 9; i++) J[i][j] = (r1[i] - r0[i]) / hx[j];
        });
        for (auto& th : tp) th.join();
        std::vector<double> A(81, 0), b(9), z;
        for (int i = 0; i < 9; i++) for (int k = 0; k < 9; k++) for (int j = 0; j < 13; j++) A[i * 9 + k] += J[i][j] * J[k][j] * sc[j] * sc[j];
        for (int i = 0; i < 9; i++) { A[i * 9 + i] *= 1 + 1e-9; b[i] = -r0[i]; }
        if (!solveLinear(A, b, 9, z)) { printf("  singular\n"); break; }
        double lam = 1.0; bool ok = false;
        for (int tries = 0; tries < 10; tries++, lam *= 0.5) {
            double xx[13];
            for (int j = 0; j < 13; j++) { double d = 0; for (int i = 0; i < 9; i++) d += J[i][j] * z[i]; xx[j] = x[j] + lam * d * sc[j] * sc[j]; }
            double r1[9]; C.residual(xx, r1);
            if (rms(r1, 9) < m0) { for (int j = 0; j < 13; j++) x[j] = xx[j]; ok = true; break; }
        }
        if (!ok) { printf("  no step reduces the miss\n"); break; }
    }

    // ---- Limits: hold the arrival, free the rest (13 values + departure, middle push and pass times);
    // then move the arrival earlier while the limits still fit, or later until they do.
    Limits lim;
    double y[kNY];
    for (int i = 0; i < 13; i++) y[i] = x[i];
    y[13] = C.t0; y[14] = C.td; y[15] = C.t2;
    double nrm = 0;
    printf("\n  Limits for the instant pushes: push %.2f, middle %.2f, brake %.2f km/s, pass >= %.1f km\n", lim.push * 1e3, lim.middle * 1e3,
           lim.brake * 1e3, lim.passAlt * 1e3);
    bool fit = fitLimits(C, y, lim, bodies.radius[kEarth], 40, nrm, true);
    double yBest[kNY]; double tBest = -1;
    const double dT = 6 * 3600.0;
    if (fit) {
        for (int i = 0; i < kNY; i++) yBest[i] = y[i];
        tBest = C.tA;
        int fails = 0;
        while (fails < 3) {
            Chain c2 = C; c2.tA = tBest - dT;
            double yy[kNY]; for (int i = 0; i < kNY; i++) yy[i] = yBest[i];
            if (fitLimits(c2, yy, lim, bodies.radius[kEarth], 25, nrm, false)) {
                for (int i = 0; i < kNY; i++) yBest[i] = yy[i]; tBest = c2.tA; fails = 0;
                printf("  arrival %s fits\n", dateOf(tBest).c_str());
            } else { fails++; printf("  arrival %s: no fit (%.3g)\n", dateOf(c2.tA).c_str(), nrm); break; }
        }
    } else {
        printf("  arrival %s: no fit (%.3g); moving the arrival later\n", dateOf(C.tA).c_str(), nrm);
        for (int k = 1; k <= 80 && tBest < 0; k++) {
            Chain c2 = C; c2.tA = C.tA + k * dT;
            double yy[kNY]; for (int i = 0; i < kNY; i++) yy[i] = y[i];
            if (fitLimits(c2, yy, lim, bodies.radius[kEarth], 25, nrm, false)) {
                for (int i = 0; i < kNY; i++) yBest[i] = yy[i]; tBest = c2.tA;
                printf("  arrival %s fits\n", dateOf(tBest).c_str());
            } else {
                printf("  arrival %s: no fit (%.3g)\n", dateOf(c2.tA).c_str(), nrm);
                for (int i = 0; i < kNY; i++) y[i] = yy[i];   // continue from the closest attempt
            }
        }
    }
    if (tBest < 0) { printf("\nThe seed does not fit the limits.\n"); }
    else {
        for (int i = 0; i < 13; i++) x[i] = yBest[i];
        C.t0 = yBest[13]; C.td = yBest[14]; C.t2 = yBest[15]; C.tA = tBest;
    }

    // ---- Report
    St a, bd; C.residual(x, r0, &a, &bd);
    double push; C.departure(x, &push);
    double3 dsm = bd.v - a.v;
    St P = C.pass(x), T = C.arrival(x);
    double brake = x[12] - sqrt(C.muT / C.rTitanOrbit);
    St E2 = C.body(kEarth, C.t2);
    printf("\nSeed result (instant pushes, 29 bodies + Saturn J2):\n");
    printf("  miss at the joints: rms %.3f m\n", rms(r0, 9) * 1e6);
    printf("  leave     %s  push %.4f km/s (limit 5.5)\n", dateOf(C.t0).c_str(), push * 1e3);
    printf("  middle    %s  push %.4f km/s (limit 1.5), %.3f AU from the Sun\n", dateOf(C.td).c_str(), norm(dsm) * 1e3,
           norm(a.r - C.body(kSun, C.td).r) / 149597.8707);
    printf("  Earth     %s  closest %.1f km up (floor 300), %.3f km/s there, %.3f km/s far out\n", dateOf(C.t2).c_str(),
           (x[7] - bodies.radius[kEarth]) * 1e3, x[8] * 1e3, sqrt(x[8] * x[8] - 2 * C.muE / x[7]) * 1e3);
    printf("  Titan     %s  brake %.4f km/s (limit 5.25) into a %.0f km circular orbit\n", dateOf(C.tA).c_str(), brake * 1e3,
           (C.rTitanOrbit - bodies.radius[kTitan]) * 1e3);
    // One straight flight from the push to Titan with the two pushes, no joints: how far the instant route
    // lands from the closest point the chain asked for (the sensitivity the later fine-tune must handle).
    {
        St s0 = C.departure(x, nullptr);
        St s1 = fly(F, s0, C.td, C.eta, C.hMax);
        s1.v = s1.v + dsm;
        St s2 = fly(F, s1, C.t2, C.eta, C.hMax);
        St s3 = fly(F, s2, C.tA, C.eta, C.hMax);
        St Tt = C.body(kTitan, C.tA);
        printf("  straight flight: at the Earth pass %.3f km from the chain's closest point; at Titan %.1f km from it, %.0f km from Titan's centre\n",
               norm(s2.r - P.r) * 1e3, norm(s3.r - T.r) * 1e3, norm(s3.r - Tt.r) * 1e3);
    }
    (void)E2;
    if (FILE* f = fopen((outDir + "titan_seed.txt").c_str(), "w")) {
        fprintf(f, "# --titan-seed result: unknowns x[13] and event times (s since frame 0)\n");
        fprintf(f, "t0 %.6f\ntd %.6f\nt2 %.6f\ntm %.6f\ntA %.6f\n", C.t0, C.td, C.t2, C.tm, C.tA);
        for (int i = 0; i < 13; i++) fprintf(f, "x%d %.17g\n", i, x[i]);
        fprintf(f, "push_kms %.6f\nmiddle_kms %.6f\nbrake_kms %.6f\npass_alt_km %.3f\nmiss_m %.3f\n", push * 1e3, norm(dsm) * 1e3, brake * 1e3,
                (x[7] - bodies.radius[kEarth]) * 1e3, rms(r0, 9) * 1e6);
        fclose(f);
    }
    return 0;
}

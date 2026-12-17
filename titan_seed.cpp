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
#include "globals.h"
#include "titan_swarm_gpu.h"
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
#include <atomic>
#include <filesystem>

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

int runTitanSeed(const std::string& seedPath, const std::string& ephPath, const BodySet& bodies, const std::string& outDir, const TitanParams& tp,
                 const TitanStart* start) {
    setvbuf(stdout, nullptr, _IONBF, 0);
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
    if (start) { C.t0 = start->t0; C.td = start->td; C.t2 = start->t2; C.tm = start->tm; C.tA = start->tA; }
    C.parkR = bodies.radius[kEarth] + tp.parkAltKm * 1e-3;
    C.muE = G_CONST * bodies.mass[kEarth]; C.muT = G_CONST * bodies.mass[kTitan];
    C.rTitanOrbit = bodies.radius[kTitan] + tp.orbitAltKm * 1e-3;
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

    // ---- Initial guess: the swarm matcher's best triple, or else the designer's v-inf values
    double x[13];
    if (start) {
        for (int i = 0; i < 13; i++) x[i] = start->x[i];
        printf("  start: the swarm matcher's best triple (not the designer's v-inf values)\n");
    } else {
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
    }   // designer start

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
    // Instant limits with room for the timed burns (the timed push costs ~55 m/s more, the brake some tens).
    Limits lim;
    lim.push = (tp.pushKms - 0.06) * 1e-3; lim.middle = (tp.middleKms - 0.01) * 1e-3; lim.brake = (tp.brakeKms - 0.05) * 1e-3;
    lim.passAlt = (tp.passMinKm + 0.5) * 1e-3;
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
        // Earlier in steps of 6 h; after a step that does not fit, half the step, down to 20 minutes.
        double step = dT;
        while (step >= 1200.0) {
            Chain c2 = C; c2.tA = tBest - step;
            double yy[kNY]; for (int i = 0; i < kNY; i++) yy[i] = yBest[i];
            if (fitLimits(c2, yy, lim, bodies.radius[kEarth], 25, nrm, false)) {
                for (int i = 0; i < kNY; i++) yBest[i] = yy[i]; tBest = c2.tA;
                printf("  arrival %s fits\n", dateOf(tBest).c_str());
            } else { printf("  arrival %s: no fit (%.3g)\n", dateOf(c2.tA).c_str(), nrm); step *= 0.5; }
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
    printf("  leave     %s  push %.4f km/s (limit %g)\n", dateOf(C.t0).c_str(), push * 1e3, tp.pushKms);
    printf("  middle    %s  push %.4f km/s (limit 1.5), %.3f AU from the Sun\n", dateOf(C.td).c_str(), norm(dsm) * 1e3,
           norm(a.r - C.body(kSun, C.td).r) / 149597.8707);
    printf("  Earth     %s  closest %.1f km up (floor %g), %.3f km/s there, %.3f km/s far out\n", dateOf(C.t2).c_str(),
           (x[7] - bodies.radius[kEarth]) * 1e3, tp.passMinKm, x[8] * 1e3, sqrt(x[8] * x[8] - 2 * C.muE / x[7]) * 1e3);
    printf("  Titan     %s  brake %.4f km/s (limit %g) into a %.0f km circular orbit\n", dateOf(C.tA).c_str(), brake * 1e3, tp.brakeKms,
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
        fprintf(f, "from_swarm %d\nfits %d\n", start ? 1 : 0, tBest >= 0 ? 1 : 0);
        fprintf(f, "push_kms %.6f\nmiddle_kms %.6f\nbrake_kms %.6f\npass_alt_km %.3f\nmiss_m %.3f\n", push * 1e3, norm(dsm) * 1e3, brake * 1e3,
                (x[7] - bodies.radius[kEarth]) * 1e3, rms(r0, 9) * 1e6);
        fclose(f);
    }
    return 0;
}

// =====================================================================================================
// --titan-timed: the three burns as timed burns (constant engine acceleration, no mass loss), closed as a
// chain like the seed, then one straight flight from the parking orbit tuned on the middle push and the
// brake, then verified with 10 Titan orbits.
//   push    from the 185 km parking orbit, along the Earth-relative velocity
//   middle  fixed direction in space, centred on td
//   brake   against the Titan-relative velocity, ends on the circular orbit (radius, speed, no radial speed)
// Unknowns (16): ignition angle before the old push point, push burn time, two turns of the parking plane;
// middle push vector (3); Earth pass closest point (5); circular-orbit point at the brake cutoff (3) and
// brake burn time. Joints: position and velocity just after the middle push and at tm (12).
// =====================================================================================================
namespace {

template <class A> void rk4(const A& f, St& s, double h) {
    double hh = 0.5 * h; double3 a1, a2, a3, a4;
    f(s.t, s.r, s.v, a1);
    double3 r2 = s.r + hh * s.v, v2 = s.v + hh * a1; f(s.t + hh, r2, v2, a2);
    double3 r3 = s.r + hh * v2, v3 = s.v + hh * a2;  f(s.t + hh, r3, v3, a3);
    double3 r4 = s.r + h * v3, v4 = s.v + h * a3;    f(s.t + h, r4, v4, a4);
    s.r = s.r + (h / 6.0) * (s.v + 2.0 * v2 + 2.0 * v3 + v4);
    s.v = s.v + (h / 6.0) * (a1 + 2.0 * a2 + 2.0 * a3 + a4);
    s.t += h;
}

struct Thrust {
    const TitanForce* F; int body; double sgn, acc; bool fixedDir; double3 dir;
    void operator()(double t, double3 r, double3 v, double3& a) const {
        F->accel(t, r, v, a);
        double3 d = dir;
        if (!fixedDir) { double3 p, w; fullSample(F->full, body, t, p, w); d = unit(v - w); }
        a += (sgn * acc) * d;
    }
};
// dur (either sign) in equal steps of at most gBurnStep seconds.
double gBurnStep = 1.0;
St burn(const Thrust& T, St s, double dur, std::vector<St>* track = nullptr) {
    if (dur == 0) return s;
    int n = std::max(1, (int)ceil(fabs(dur) / gBurnStep - 1e-9));
    double h = dur / n, t0 = s.t;
    for (int i = 0; i < n; i++) { rk4(T, s, h); if (track && (i % 10 == 9 || i == n - 1)) track->push_back(s); }
    s.t = t0 + dur;
    return s;
}

double3 rotateAbout(double3 v, double3 k, double a) {   // Rodrigues, k unit
    return cos(a) * v + sin(a) * cross(k, v) + (dot(k, v) * (1 - cos(a))) * k;
}

constexpr int kTX = 16, kTY = 19, kTJ = 12, kTR = 16;
struct TLimits { double push = 5.4999e-3, middle = 1.4999e-3, brake = 5.2499e-3, passAlt = 0.3001; };

struct TChain {
    const TitanForce* F;
    double acc;
    double tI, td, t2, tm, tA;
    double parkR, rT, muE, muT;
    double3 p0, q0, n0;                   // parking plane basis (p0: old instant push point)
    St passGoal, ignGoal;                 // fine-tune aim points: the chain's Earth pass and brake ignition
    double eta = 0.012, hMax = 10240;
    St body(int j, double t) const { St s; s.t = t; fullSample(F->full, j, t, s.r, s.v); return s; }
    void basis(const double* x, double3& p, double3& q) const {
        p = rotateAbout(rotateAbout(p0, q0, x[3]), p0, x[2]);
        q = rotateAbout(rotateAbout(q0, q0, x[3]), p0, x[2]);
    }
    St ignition(const double* x) const {
        double3 p, q; basis(x, p, q);
        St E = body(kEarth, tI);
        double vc = sqrt(muE / parkR), a = x[0];
        St s; s.t = tI; s.r = E.r + parkR * (cos(a) * p - sin(a) * q); s.v = E.v + vc * (sin(a) * p + cos(a) * q);
        return s;
    }
    St afterPush(const double* x, std::vector<St>* tr = nullptr) const {
        Thrust T{ F, kEarth, 1.0, acc, false, {} };
        return burn(T, ignition(x), x[1], tr);
    }
    double middleTime(const double* x) const { return norm(make_double3(x[4], x[5], x[6])) / acc; }
    // From the push cutoff through the timed middle push to its cutoff.
    St throughMiddle(const double* x, St s, std::vector<St>* tr = nullptr, double trackEvery = 0) const {
        double3 dv = make_double3(x[4], x[5], x[6]);
        double tau = norm(dv) / acc;
        s = fly(*F, s, td - 0.5 * tau, eta, hMax, nullptr, tr, trackEvery);
        Thrust T{ F, 0, 1.0, acc, true, unit(dv) };
        return burn(T, s, tau, tr);
    }
    St pass(const double* x) const {
        St B = body(kEarth, t2);
        double3 p = dirOf(x[7], x[8]), f1, f2; perp(p, f1, f2);
        double3 q = cos(x[9]) * f1 + sin(x[9]) * f2;
        St s; s.t = t2; s.r = B.r + x[10] * p; s.v = B.v + x[11] * q; return s;
    }
    St orbitEnd(const double* x) const {      // on the circular Titan orbit at the brake cutoff
        St T = body(kTitan, tA);
        double3 p = dirOf(x[12], x[13]), f1, f2; perp(p, f1, f2);
        double3 q = cos(x[14]) * f1 + sin(x[14]) * f2;
        St s; s.t = tA; s.r = T.r + rT * p; s.v = T.v + sqrt(muT / rT) * q; return s;
    }
    St beforeBrake(const double* x, std::vector<St>* tr = nullptr) const {   // backward through the brake
        Thrust T{ F, kTitan, -1.0, acc, false, {} };
        return burn(T, orbitEnd(x), -x[15], tr);
    }
    void residual(const double* x, double* r, St* outA = nullptr) const {
        St a = throughMiddle(x, afterPush(x));
        St P = pass(x);
        St bj = fly(*F, P, a.t, eta, hMax);
        St bm = fly(*F, P, tm, eta, hMax);
        St cm = fly(*F, beforeBrake(x), tm, eta, hMax);
        double3 d[4] = { a.r - bj.r, 1e5 * (a.v - bj.v), bm.r - cm.r, 1e5 * (bm.v - cm.v) };
        for (int i = 0; i < 4; i++) { r[3 * i] = d[i].x; r[3 * i + 1] = d[i].y; r[3 * i + 2] = d[i].z; }
        if (outA) *outA = a;
    }
};

struct TEval { double push, middle, brake, passAlt; double r[kTR]; };
TEval tEvaluate(const TChain& C0, const double* y, const TLimits& L, double earthR) {
    TChain C = C0; C.tI = y[16]; C.td = y[17]; C.t2 = y[18];
    TEval e;
    C.residual(y, e.r);
    for (int i = 0; i < kTJ; i++) e.r[i] *= 1e3;   // km
    e.push = C.acc * y[1]; e.middle = norm(make_double3(y[4], y[5], y[6])); e.brake = C.acc * y[15]; e.passAlt = y[10] - earthR;
    e.r[12] = 1e6 * fmax(0.0, e.push - L.push);
    e.r[13] = 1e6 * fmax(0.0, e.middle - L.middle);
    e.r[14] = 1e6 * fmax(0.0, e.brake - L.brake);
    e.r[15] = 1e3 * fmax(0.0, L.passAlt - e.passAlt);
    return e;
}
static const double kTHy[kTY] = { 1e-6, 1e-2, 1e-7, 1e-7, 1e-7, 1e-7, 1e-7, 1e-6, 1e-6, 1e-6, 1e-4, 1e-7, 1e-6, 1e-6, 1e-6, 1e-2, 60, 60, 60 };
static const double kTSc[kTY] = { 1, 100, 0.1, 0.1, 1e-3, 1e-3, 1e-3, 0.01, 0.01, 0.01, 0.1, 1e-3, 0.01, 0.01, 0.01, 100, 86400, 86400, 86400 };

// Least scaled change Gauss-Newton on the first nr residuals (nr = 12: joints only; 16: with the limits).
// mu > 0: Levenberg damping. Returns the new norm of those residuals (km units), or -1 on failure.
double tStep(const TChain& C, double* y, const TLimits& L, double earthR, int nr, double mu, const TEval& e0) {
    static double J[kTR][kTY];
    std::vector<std::thread> tp;
    for (int j = 0; j < kTY; j++) tp.emplace_back([&, j]() {
        double yy[kTY]; for (int i = 0; i < kTY; i++) yy[i] = y[i];
        yy[j] = y[j] + kTHy[j]; TEval e1 = tEvaluate(C, yy, L, earthR);
        yy[j] = y[j] - kTHy[j]; TEval e2 = tEvaluate(C, yy, L, earthR);
        for (int i = 0; i < kTR; i++) J[i][j] = (e1.r[i] - e2.r[i]) / (2 * kTHy[j]);   // central: less step-rule noise
    });
    for (auto& th : tp) th.join();
    double m0 = 0; for (int i = 0; i < nr; i++) m0 += e0.r[i] * e0.r[i];
    std::vector<double> A(nr * nr, 0), b(nr), z;
    for (int i = 0; i < nr; i++) for (int k = 0; k < nr; k++) for (int j = 0; j < kTY; j++) A[i * nr + k] += J[i][j] * J[k][j] * kTSc[j] * kTSc[j];
    double tr = 0; for (int i = 0; i < nr; i++) tr += A[i * nr + i];
    for (int i = 0; i < nr; i++) { A[i * nr + i] += mu * tr / nr + 1e-12 * tr / nr; b[i] = -e0.r[i]; }
    if (!solveLinear(A, b, nr, z)) return -1;
    for (double lam = 1; lam > 1e-3; lam *= 0.5) {
        double yy[kTY];
        for (int j = 0; j < kTY; j++) { double d = 0; for (int i = 0; i < nr; i++) d += J[i][j] * z[i]; yy[j] = y[j] + lam * d * kTSc[j] * kTSc[j]; }
        if (yy[1] <= 0 || yy[15] <= 0) continue;
        TEval e1 = tEvaluate(C, yy, L, earthR);
        double m1 = 0; for (int i = 0; i < nr; i++) m1 += e1.r[i] * e1.r[i];
        if (m1 < m0) { for (int j = 0; j < kTY; j++) y[j] = yy[j]; return sqrt(m1); }
    }
    return -1;
}

bool tClose(const TChain& C, double* y, const TLimits& L, double earthR, int maxIt, bool verbose) {
    for (int it = 0; it < maxIt; it++) {
        TEval e0 = tEvaluate(C, y, L, earthR);
        double m = rms(e0.r, kTJ);
        if (verbose) printf("  close %2d: joints rms %.6g km | push %.4f middle %.4f brake %.4f km/s, pass %.1f km\n", it, m,
                            e0.push * 1e3, e0.middle * 1e3, e0.brake * 1e3, e0.passAlt * 1e3);
        if (m < 1e-2) return true;
        if (tStep(C, y, L, earthR, kTJ, 0, e0) < 0) return m < 5.0;   // stalled under 5 km: the one-flight fine-tune takes it from there
    }
    return rms(tEvaluate(C, y, L, earthR).r, kTJ) < 5.0;
}

bool tFit(const TChain& C, double* y, const TLimits& L, double earthR, int maxIt, bool verbose) {
    if (!tClose(C, y, L, earthR, 12, verbose)) return false;
    double mu = 1e-6;
    for (int it = 0; it < maxIt; it++) {
        TEval e0 = tEvaluate(C, y, L, earthR);
        double ex = 0; for (int i = kTJ; i < kTR; i++) ex += e0.r[i];
        if (verbose) printf("    fit %2d: excess %.4g | push %.4f middle %.4f brake %.4f, pass %.1f km\n", it, ex, e0.push * 1e3,
                            e0.middle * 1e3, e0.brake * 1e3, e0.passAlt * 1e3);
        if (ex == 0) return true;
        bool ok = false;
        for (int tries = 0; tries < 8 && !ok; tries++) {
            double yy[kTY]; for (int j = 0; j < kTY; j++) yy[j] = y[j];
            if (tStep(C, yy, L, earthR, kTR, mu, e0) < 0) { mu *= 10; continue; }
            if (!tClose(C, yy, L, earthR, 8, false)) { mu *= 10; continue; }
            TEval e1 = tEvaluate(C, yy, L, earthR);
            double ex1 = 0; for (int i = kTJ; i < kTR; i++) ex1 += e1.r[i];
            if (ex1 < ex) { for (int j = 0; j < kTY; j++) y[j] = yy[j]; ok = true; mu = fmax(1e-9, mu * 0.3); }
            else mu *= 10;
        }
        if (!ok) return false;
    }
    return false;
}

// ---- One straight flight: parking orbit -> push -> middle push -> Earth pass -> Titan -> brake -> orbits.
struct Shot {
    bool ok = false;
    St cut;               // brake cutoff
    double res[3] = {};   // radius - rT (Mm), radial speed x1e3 s, speed - circular x1e3 s (Mm)
    double passAlt = 0;   // closest Earth approach after the middle push (Mm above the surface)
    double tPass = 0;
    St atT2, atIgn;       // the ship at the chain's pass time and at the brake ignition
};
struct ShotParams { double3 dv; double tBrake, tau2; };   // middle push vector; brake ignition, burn time

// From pre (coasting, before the middle push ignition) through the middle push, the Earth pass and the brake.
Shot shoot(const TChain& C, St pre, const ShotParams& sp, double eta, double hMax, double earthR,
           std::vector<St>* track = nullptr, double trackEvery = 0) {
    Shot o;
    double tau = norm(sp.dv) / C.acc;
    St s = fly(*C.F, pre, C.td - 0.5 * tau, eta, hMax, nullptr, track, trackEvery);
    Thrust M{ C.F, 0, 1.0, C.acc, true, unit(sp.dv) };
    s = burn(M, s, tau, track);
    // Coast past the Earth pass, recording the closest approach (steps of at most 60 s near it).
    double best = 1e300, tb = 0;
    double tSeg = C.t2 - 2 * 86400.0;
    s = fly(*C.F, s, tSeg, eta, hMax, nullptr, track, trackEvery);
    bool at2 = false;
    while (s.t < C.t2 + 2 * 86400.0) {
        double h = fmin(C.F->step(s.t, s.r, eta, hMax), 60.0);
        if (!at2 && s.t + h >= C.t2) { h = C.t2 - s.t; at2 = true; }
        s = fly(*C.F, s, s.t + h, eta, hMax, nullptr, track, trackEvery);
        if (at2 && s.t == C.t2) o.atT2 = s;
        double d = norm(s.r - C.body(kEarth, s.t).r);
        if (d < best) { best = d; tb = s.t; }
    }
    o.passAlt = best - earthR; o.tPass = tb;
    s = fly(*C.F, s, sp.tBrake, eta, hMax, nullptr, track, trackEvery);
    o.atIgn = s;
    Thrust T{ C.F, kTitan, -1.0, C.acc, false, {} };
    s = burn(T, s, sp.tau2, track);
    St Ti = C.body(kTitan, s.t);
    double3 rho = s.r - Ti.r, rd = s.v - Ti.v;
    double r = norm(rho);
    o.res[0] = r - C.rT;
    o.res[1] = dot(rho, rd) / r * 1e3;
    o.res[2] = (norm(rd) - sqrt(C.muT / C.rT)) * 1e3;
    o.cut = s; o.ok = r > 2.5748;
    return o;
}

// Fine-tune of the middle push vector and the brake (ignition, burn time) so that the brake ends on the
// circular orbit: least-change Newton on 3 conditions over 5 values. Returns the last shot.
// fixBrake (the check at half the step sizes): the 3 conditions leave a 2-value family of solutions, so the
// brake timing is made 100 times stiffer and the fit moves to the nearest solution, mostly with the middle push.
Shot tune(const TChain& C, St pre, ShotParams& sp, double eta, double hMax, double earthR, bool verbose, bool fixBrake = false) {
    // Differences: the end state is linear only to about 0.1 um/s of middle push (1 um/s moves the brake
    // ignition 2 km and the orbit after the brake by hundreds of km), so the push is varied by 10 nm/s.
    const double hs[5] = { 1e-14, 1e-14, 1e-14, 1e-3, 1e-3 };
    const double hsAim = 1e-11;   // the aiming stages are linear at 10 um/s
    const double ss[5] = { 1e-12, 1e-12, 1e-12, fixBrake ? 1.0 : 100, fixBrake ? 1.0 : 100 };   // step scales: 1 um/s against 100 s of brake timing
    auto apply = [&](const ShotParams& p, const double* d, double lam) {
        ShotParams q = p; q.dv.x += lam * d[0]; q.dv.y += lam * d[1]; q.dv.z += lam * d[2]; q.tBrake += lam * d[3]; q.tau2 += lam * d[4]; return q; };
    Shot sh;
    // Aim first with the middle push alone: at the chain's Earth pass point (3 x 3 Newton), then across the
    // track at its brake ignition point (2 conditions, least change; being early or late along the track is
    // left to the brake ignition time, which the full fit moves). The full brake fit then starts close.
    for (int stage = 0; stage < 2; stage++) {
        const St& goal = stage == 0 ? C.passGoal : C.ignGoal;
        double3 w = unit(goal.v), p1, p2;
        p1 = unit(cross(w, fabs(w.z) < 0.9 ? make_double3(0, 0, 1) : make_double3(1, 0, 0))); p2 = cross(w, p1);
        const int m = stage == 0 ? 3 : 2;
        auto miss = [&](const ShotParams& q, double* r3) {
            Shot a = shoot(C, pre, q, eta, hMax, earthR);
            double3 d = 1e3 * ((stage == 0 ? a.atT2.r : a.atIgn.r) - goal.r);
            if (stage == 0) { r3[0] = d.x; r3[1] = d.y; r3[2] = d.z; }
            else { r3[0] = dot(d, p1); r3[1] = dot(d, p2); r3[2] = 0; }
        };
        for (int it = 0; it < 40; it++) {
            double r0[3]; miss(sp, r0);
            double m0 = sqrt(r0[0] * r0[0] + r0[1] * r0[1] + r0[2] * r0[2]);
            if (verbose) printf("  aim at the %s: miss %.4f km, middle push %.4f m/s\n", stage == 0 ? "Earth pass" : "brake ignition", m0,
                                norm(sp.dv) * 1e6);
            if (m0 < (stage == 0 ? 0.01 : 0.2)) break;
            double J[3][3];
            std::vector<std::thread> tp;
            for (int j = 0; j < 3; j++) tp.emplace_back([&, j]() {
                double d[5] = {}; d[j] = hsAim;
                double ra[3], rb[3]; miss(apply(sp, d, 1), ra); d[j] = -hsAim; miss(apply(sp, d, 1), rb);
                for (int i = 0; i < 3; i++) J[i][j] = (ra[i] - rb[i]) / (2 * hsAim);
            });
            for (auto& th : tp) th.join();
            std::vector<double> A(m * m, 0), b(m), y, z(3, 0);   // least change: z = J^T (J J^T)^-1 (-r)
            for (int i = 0; i < m; i++) { for (int k = 0; k < m; k++) for (int j = 0; j < 3; j++) A[i * m + k] += J[i][j] * J[k][j]; b[i] = -r0[i]; }
            if (!solveLinear(A, b, m, y)) break;
            for (int j = 0; j < 3; j++) for (int i = 0; i < m; i++) z[j] += J[i][j] * y[i];
            bool ok = false;
            for (double lam = 1; lam > 1e-4 && !ok; lam *= 0.5) {
                double d[5] = { z[0], z[1], z[2], 0, 0 };
                double r1[3]; miss(apply(sp, d, lam), r1);
                if (sqrt(r1[0] * r1[0] + r1[1] * r1[1] + r1[2] * r1[2]) < m0) { sp = apply(sp, d, lam); ok = true; }
            }
            if (!ok) break;
        }
    }
    int slow = 0;
    for (int it = 0; it < 40; it++) {
        sh = shoot(C, pre, sp, eta, hMax, earthR);
        double m0 = sqrt(sh.res[0] * sh.res[0] + sh.res[1] * sh.res[1] + sh.res[2] * sh.res[2]);
        if (verbose)
            printf("  fine-tune %2d: radius %+.4f km, radial %+.5f m/s, speed %+.5f m/s | middle %.4f m/s, brake %.4f m/s, pass %.2f km\n", it,
                   sh.res[0] * 1e3, sh.res[1] * 1e3, sh.res[2] * 1e3, norm(sp.dv) * 1e6, C.acc * sp.tau2 * 1e6, sh.passAlt * 1e3);
        if (sh.ok && fabs(sh.res[0]) < 1e-5 && fabs(sh.res[1]) < 1e-5 && fabs(sh.res[2]) < 1e-5) break;   // 1 cm, 1 cm/s
        double J[3][5];
        std::vector<std::thread> tp;
        for (int j = 0; j < 5; j++) tp.emplace_back([&, j]() {
            double d[5] = {}; d[j] = hs[j];
            Shot a = shoot(C, pre, apply(sp, d, 1), eta, hMax, earthR);
            d[j] = -hs[j];
            Shot b = shoot(C, pre, apply(sp, d, 1), eta, hMax, earthR);
            for (int i = 0; i < 3; i++) J[i][j] = (a.res[i] - b.res[i]) / (2 * hs[j]);
        });
        for (auto& th : tp) th.join();
        std::vector<double> A(9, 0), b(3), z;
        for (int i = 0; i < 3; i++) for (int k = 0; k < 3; k++) for (int j = 0; j < 5; j++) A[i * 3 + k] += J[i][j] * J[k][j] * ss[j] * ss[j];
        for (int i = 0; i < 3; i++) b[i] = -sh.res[i];
        if (!solveLinear(A, b, 3, z)) { if (verbose) printf("  fine-tune: singular\n"); break; }
        double d[5]; for (int j = 0; j < 5; j++) { d[j] = 0; for (int i = 0; i < 3; i++) d[j] += J[i][j] * z[i]; d[j] *= ss[j] * ss[j]; }
        bool ok = false;
        for (double lam = 1; lam > 1e-4 && !ok; lam *= 0.5) {
            ShotParams q = apply(sp, d, lam);
            Shot s1 = shoot(C, pre, q, eta, hMax, earthR);
            double m1 = sqrt(s1.res[0] * s1.res[0] + s1.res[1] * s1.res[1] + s1.res[2] * s1.res[2]);
            if (s1.ok && m1 < m0) { sp = q; ok = true; slow = m1 > 0.98 * m0 ? slow + 1 : 0; }
        }
        if (!ok) { if (verbose) printf("  fine-tune: no step reduces the miss\n"); break; }
        if (slow >= 3) { sh = shoot(C, pre, sp, eta, hMax, earthR); if (verbose) printf("  fine-tune: converged as far as the step size allows\n"); break; }
    }
    return sh;
}

} // namespace

int runTitanTimed(const std::string& seedResult, const std::string& ephPath, const BodySet& bodies, const std::string& outDir, const TitanParams& tp) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    std::map<std::string, double> kv;
    {
        std::ifstream in(seedResult);
        if (!in) { printf("Cannot read %s\n", seedResult.c_str()); return 1; }
        std::string k; double v; std::string line;
        while (std::getline(in, line)) { if (line.empty() || line[0] == '#') continue; std::istringstream ss(line); if (ss >> k >> v) kv[k] = v; }
    }
    MissionConfig cfg;
    Ephemeris eph;
    if (!eph.load(ephPath, bodies.mass, bodies.spin, cfg)) return 1;
    const double jd0Tdb = bodies.epochJD + bodies.frame0OffsetSec / 86400.0;
    auto dateOf = [&](double t) { return calendarAll(jd0Tdb + t / 86400.0); };
    TitanForce F; F.full = eph.hostFull(); F.satPole = unit(bodies.spin[kSaturn]);
    const double earthR = bodies.radius[kEarth];

    // Instant seed -> timed guesses.
    Chain S; S.F = &F;
    S.t0 = kv["t0"]; S.td = kv["td"]; S.t2 = kv["t2"]; S.tm = kv["tm"]; S.tA = kv["tA"];
    const bool fromSwarm = kv.count("from_swarm") && kv["from_swarm"] > 0.5;
    const char* how = fromSwarm ? "route found by the swarm search (unaimed swarms A, B, C, matched), closed and fine-tuned"
                                : "route found by the route designer and the fine-tune; swarm search not yet run";
    S.parkR = bodies.radius[kEarth] + tp.parkAltKm * 1e-3; S.muE = G_CONST * bodies.mass[kEarth]; S.muT = G_CONST * bodies.mass[kTitan];
    S.rTitanOrbit = bodies.radius[kTitan] + tp.orbitAltKm * 1e-3;
    double xs[13]; for (int i = 0; i < 13; i++) xs[i] = kv["x" + std::to_string(i)];
    St dep = S.departure(xs, nullptr);
    St a0, bd0; double r9[9]; S.residual(xs, r9, &a0, &bd0);
    double3 dsm = bd0.v - a0.v;
    St E0 = S.body(kEarth, S.t0);

    TChain C; C.F = &F; C.acc = tp.engineAccelMs2 * 1e-6;
    C.eta = 0.003;   // the step rule's 0.012 leaves ~1 km after an Earth pass at this speed; 0.003 leaves metres
    C.parkR = S.parkR; C.rT = S.rTitanOrbit; C.muE = S.muE; C.muT = S.muT;
    C.p0 = unit(dep.r - E0.r); C.n0 = unit(cross(dep.r - E0.r, dep.v - E0.v)); C.q0 = cross(C.n0, C.p0);
    C.td = S.td; C.t2 = S.t2; C.tm = S.tm;
    double pushInst = norm(dep.v - E0.v) - sqrt(C.muE / C.parkR);
    double x[kTX];
    x[1] = (pushInst + 0.055e-3) / C.acc;
    double w = sqrt(C.muE / C.parkR) / C.parkR;
    x[0] = 0.65 * w * x[1]; x[2] = 0; x[3] = 0;
    C.tI = S.t0 - x[0] / w;
    x[4] = dsm.x; x[5] = dsm.y; x[6] = dsm.z;
    for (int i = 0; i < 5; i++) x[7 + i] = xs[4 + i];
    {
        St T = S.arrival(xs), Ti = S.body(kTitan, S.tA);
        double3 p = unit(T.r - Ti.r), q = unit(T.v - Ti.v);
        double brakeInst = xs[12] - sqrt(C.muT / C.rT);
        x[15] = (brakeInst + 0.02e-3) / C.acc;
        double d = 0.28 * x[15] / 500.0;
        double3 p2 = cos(d) * p + sin(d) * q, q2 = cos(d) * q - sin(d) * p;
        anglesOf(p2, x[12], x[13]);
        double3 f1, f2; perp(p2, f1, f2);
        x[14] = atan2(dot(q2, f2), dot(q2, f1));
        C.tA = S.tA + 0.5 * x[15];
    }
    printf("Timed burns, engine %.1f m/s^2. Start: push %.1f s, middle %.1f s, brake %.1f s\n", C.acc * 1e6, x[1], C.middleTime(x), x[15]);

    // Departure alone first: ignition angle, burn time, plane turns and ignition time so that 3 days later
    // the ship is where the instant push put it (position and velocity, least squares).
    {
        const double tc = S.t0 + 3 * 86400.0;
        St ref = fly(F, dep, tc, C.eta, C.hMax);
        auto res = [&](const double* u, double* r6) {
            TChain c = C; c.tI = u[4];
            double xx[kTX]; for (int i = 0; i < kTX; i++) xx[i] = x[i];
            for (int i = 0; i < 4; i++) xx[i] = u[i];
            St s = fly(F, c.afterPush(xx), tc, C.eta, C.hMax);
            double3 d1 = s.r - ref.r, d2 = 1e5 * (s.v - ref.v);
            r6[0] = d1.x; r6[1] = d1.y; r6[2] = d1.z; r6[3] = d2.x; r6[4] = d2.y; r6[5] = d2.z;
        };
        double u[5] = { x[0], x[1], x[2], x[3], C.tI };
        const double hu[5] = { 1e-6, 1e-3, 1e-7, 1e-7, 1e-2 };
        for (int it = 0; it < 30; it++) {
            double r0[6]; res(u, r0);
            double m0 = rms(r0, 6);
            printf("  departure fit %2d: rms %.6g km (ignition angle %.4f rad, burn %.2f s)\n", it, m0 * 1e3, u[0], u[1]);
            if (m0 < 1e-6) break;
            double J[6][5];
            std::vector<std::thread> tp;
            for (int j = 0; j < 5; j++) tp.emplace_back([&, j]() {
                double uu[5]; for (int i = 0; i < 5; i++) uu[i] = u[i];
                uu[j] += hu[j]; double r1[6]; res(uu, r1);
                for (int i = 0; i < 6; i++) J[i][j] = (r1[i] - r0[i]) / hu[j];
            });
            for (auto& th : tp) th.join();
            std::vector<double> A(25, 0), b(5, 0), z;
            for (int j = 0; j < 5; j++) for (int k = 0; k < 5; k++) for (int i = 0; i < 6; i++) A[j * 5 + k] += J[i][j] * J[i][k];
            for (int j = 0; j < 5; j++) { A[j * 5 + j] *= 1 + 1e-9; for (int i = 0; i < 6; i++) b[j] -= J[i][j] * r0[i]; }
            if (!solveLinear(A, b, 5, z)) break;
            bool ok = false;
            for (double lam = 1; lam > 1e-4 && !ok; lam *= 0.5) {
                double uu[5]; for (int j = 0; j < 5; j++) uu[j] = u[j] + lam * z[j];
                double r1[6]; res(uu, r1);
                if (rms(r1, 6) < m0) { for (int j = 0; j < 5; j++) u[j] = uu[j]; ok = true; }
            }
            if (!ok) break;
        }
        for (int i = 0; i < 4; i++) x[i] = u[i];
        C.tI = u[4];
    }

    // Titan end likewise: orbit point at the cutoff, brake time and cutoff time so that 2 days before the
    // instant arrival the backward flight is where the instant arc is.
    {
        const double tc = S.tA - 2 * 86400.0;
        St ref = fly(F, S.arrival(xs), tc, C.eta, C.hMax);
        auto res = [&](const double* u, double* r6) {
            TChain c = C; c.tA = u[4];
            double xx[kTX]; for (int i = 0; i < kTX; i++) xx[i] = x[i];
            xx[12] = u[0]; xx[13] = u[1]; xx[14] = u[2]; xx[15] = u[3];
            St s = fly(F, c.beforeBrake(xx), tc, C.eta, C.hMax);
            double3 d1 = s.r - ref.r, d2 = 1e5 * (s.v - ref.v);
            r6[0] = d1.x; r6[1] = d1.y; r6[2] = d1.z; r6[3] = d2.x; r6[4] = d2.y; r6[5] = d2.z;
        };
        double u[5] = { x[12], x[13], x[14], x[15], C.tA };
        const double hu[5] = { 1e-7, 1e-7, 1e-7, 1e-3, 1e-2 };
        for (int it = 0; it < 30; it++) {
            double r0[6]; res(u, r0);
            double m0 = rms(r0, 6);
            printf("  Titan end fit %2d: rms %.6g km (brake %.2f s)\n", it, m0 * 1e3, u[3]);
            if (m0 < 1e-6) break;
            double J[6][5];
            std::vector<std::thread> tp;
            for (int j = 0; j < 5; j++) tp.emplace_back([&, j]() {
                double uu[5]; for (int i = 0; i < 5; i++) uu[i] = u[i];
                uu[j] += hu[j]; double r1[6]; res(uu, r1);
                for (int i = 0; i < 6; i++) J[i][j] = (r1[i] - r0[i]) / hu[j];
            });
            for (auto& th : tp) th.join();
            std::vector<double> A(25, 0), b(5, 0), z;
            for (int j = 0; j < 5; j++) for (int k = 0; k < 5; k++) for (int i = 0; i < 6; i++) A[j * 5 + k] += J[i][j] * J[i][k];
            for (int j = 0; j < 5; j++) { A[j * 5 + j] *= 1 + 1e-9; for (int i = 0; i < 6; i++) b[j] -= J[i][j] * r0[i]; }
            if (!solveLinear(A, b, 5, z)) break;
            bool ok = false;
            for (double lam = 1; lam > 1e-4 && !ok; lam *= 0.5) {
                double uu[5]; for (int j = 0; j < 5; j++) uu[j] = u[j] + lam * z[j];
                double r1[6]; res(uu, r1);
                if (rms(r1, 6) < m0) { for (int j = 0; j < 5; j++) u[j] = uu[j]; ok = true; }
            }
            if (!ok) break;
        }
        x[12] = u[0]; x[13] = u[1]; x[14] = u[2]; x[15] = u[3];
        C.tA = u[4];
    }
    {
        double r12[kTJ]; C.residual(x, r12);
        printf("  joints before closing: after the middle push %.0f km, %.3f m/s; at tm %.0f km, %.3f m/s\n",
               1e3 * norm(make_double3(r12[0], r12[1], r12[2])), 1e6 * 1e-5 * norm(make_double3(r12[3], r12[4], r12[5])),
               1e3 * norm(make_double3(r12[6], r12[7], r12[8])), 1e6 * 1e-5 * norm(make_double3(r12[9], r12[10], r12[11])));
    }

    TLimits L;
    L.push = tp.pushKms * 1e-3 - 1e-7; L.middle = tp.middleKms * 1e-3 - 1e-7; L.brake = tp.brakeKms * 1e-3 - 1e-7; L.passAlt = tp.passMinKm * 1e-3 + 1e-4;
    double y[kTY];
    for (int i = 0; i < kTX; i++) y[i] = x[i];
    y[16] = C.tI; y[17] = C.td; y[18] = C.t2;
    bool fit = tFit(C, y, L, earthR, 30, true);
    // Earliest arrival that still fits (6 h steps), or later until it does.
    const double dT = 6 * 3600.0;
    double yBest[kTY]; double tBest = -1;
    if (fit) {
        for (int i = 0; i < kTY; i++) yBest[i] = y[i];
        tBest = C.tA;
        for (;;) {
            TChain c2 = C; c2.tA = tBest - dT;
            double yy[kTY]; for (int i = 0; i < kTY; i++) yy[i] = yBest[i];
            if (tFit(c2, yy, L, earthR, 20, false)) { for (int i = 0; i < kTY; i++) yBest[i] = yy[i]; tBest = c2.tA; printf("  arrival %s fits\n", dateOf(tBest).c_str()); }
            else { printf("  arrival %s: no fit\n", dateOf(c2.tA).c_str()); break; }
        }
    } else {
        for (int k = 1; k <= 60 && tBest < 0; k++) {
            TChain c2 = C; c2.tA = C.tA + k * dT;
            double yy[kTY]; for (int i = 0; i < kTY; i++) yy[i] = y[i];
            if (tFit(c2, yy, L, earthR, 20, false)) { for (int i = 0; i < kTY; i++) yBest[i] = yy[i]; tBest = c2.tA; printf("  arrival %s fits\n", dateOf(tBest).c_str()); }
            else printf("  arrival %s: no fit\n", dateOf(c2.tA).c_str());
        }
    }
    if (tBest < 0) { printf("\nThe timed-burn chain does not fit the limits.\n"); return 2; }
    for (int i = 0; i < kTX; i++) x[i] = yBest[i];
    C.tI = yBest[16]; C.td = yBest[17]; C.t2 = yBest[18]; C.tA = tBest;
    TEval ec = tEvaluate(C, yBest, L, earthR);
    printf("\nTimed chain: joints %.3f m rms | push %.4f middle %.4f brake %.4f km/s, pass %.1f km\n", rms(ec.r, kTJ) * 1e3,
           ec.push * 1e3, ec.middle * 1e3, ec.brake * 1e3, ec.passAlt * 1e3);

    // ---- One straight flight from the parking orbit. The ship's state before the middle push comes from
    // the push as flown; the middle push vector and the brake are then tuned on that state (the middle push
    // is aimed from where the ship really is). Close Earth passes need small steps: the flight is flown at
    // eta 0.0015 (burns in 1 s steps) and, as a check, flown and tuned again at half the step sizes.
    auto flyAll = [&](double eta, double bstep, ShotParams& sp, Shot& sh, St& pre, double& lo, double& hi,
                      std::vector<St>* track, bool verbose, bool fixBrake) {
        gBurnStep = bstep;
        double hm = C.hMax;
        TChain c = C; c.eta = eta;
        if (track) track->push_back(c.ignition(x));
        St s = c.afterPush(x, track);
        pre = fly(F, s, C.td - 600.0, eta, hm, nullptr, track, 0.0);
        sh = tune(c, pre, sp, eta, hm, earthR, verbose, fixBrake);
        if (track) shoot(c, pre, sp, eta, hm, earthR, track, 0.0);
        // 10 Titan orbits after the cutoff.
        double period = 2 * 3.14159265358979323846 * sqrt(pow(C.rT, 3) / C.muT);
        St o = sh.cut; lo = 1e300; hi = 0;
        double tEnd = o.t + 10 * period;
        while (o.t < tEnd) {
            double h = fmin(F.step(o.t, o.r, eta, hm), tEnd - o.t);
            o = fly(F, o, o.t + h, eta, hm);
            double alt = norm(o.r - C.body(kTitan, o.t).r) - bodies.radius[kTitan];
            lo = fmin(lo, alt); hi = fmax(hi, alt);
            if (track) track->push_back(o);
        }
        gBurnStep = 1.0;
        return period;
    };
    C.passGoal = C.pass(x);
    C.ignGoal = C.beforeBrake(x);
    ShotParams sp1{ make_double3(x[4], x[5], x[6]), C.tA - x[15], x[15] };
    Shot v1; St pre1; double lo1, hi1;
    std::vector<St> track;
    printf("\nOne straight flight (eta 0.0015, burns in 1 s steps), fine-tune of the middle push and the brake:\n");
    double period = flyAll(0.0015, 1.0, sp1, v1, pre1, lo1, hi1, &track, true, false);
    ShotParams sp2 = sp1; Shot v2; St pre2; double lo2, hi2;
    printf("Check at half the step sizes (eta 0.00075, burns in 0.5 s steps; nearest solution):\n");
    flyAll(0.00075, 0.5, sp2, v2, pre2, lo2, hi2, nullptr, true, true);

    double push = C.acc * x[1], brake = C.acc * sp1.tau2, mid = norm(sp1.dv);
    double tauM = mid / C.acc;
    bool conv = norm(sp2.dv - sp1.dv) < 0.01e-6 && fabs(v2.passAlt - v1.passAlt) < 0.1e-3 && fabs(sp2.tBrake - sp1.tBrake) < 1.0;
    const double tol = 0.02;   // 20 km
    conv = conv && fabs(lo2 - tp.orbitAltKm * 1e-3) < tol && fabs(hi2 - tp.orbitAltKm * 1e-3) < tol;
    bool ok = v1.ok && v2.ok && push <= tp.pushKms * 1e-3 && mid <= tp.middleKms * 1e-3 && brake <= tp.brakeKms * 1e-3 && v1.passAlt >= tp.passMinKm * 1e-3 &&
              fabs(lo1 - tp.orbitAltKm * 1e-3) < tol && fabs(hi1 - tp.orbitAltKm * 1e-3) < tol && conv;
    printf("\nTimed-burn route, one straight flight in the full force model (29 bodies, 1.5PN, Saturn J2):\n");
    printf("  push    ignition %s, %.2f s, %.2f m/s (limit %g)\n", dateOf(C.tI).c_str(), x[1], push * 1e6, tp.pushKms * 1e3);
    printf("  middle  ignition %s, %.2f s, %.2f m/s (limit %g), %.3f AU from the Sun\n", dateOf(C.td - 0.5 * tauM).c_str(), tauM, mid * 1e6, tp.middleKms * 1e3,
           norm(pre1.r - C.body(kSun, pre1.t).r) / 149597.8707);
    printf("  Earth   closest %s, %.2f km up (floor %g)\n", dateOf(v1.tPass).c_str(), v1.passAlt * 1e3, tp.passMinKm);
    printf("  brake   ignition %s, %.2f s, %.2f m/s (limit %g)\n", dateOf(sp1.tBrake).c_str(), sp1.tau2, brake * 1e6, tp.brakeKms * 1e3);
    printf("  in orbit %s: radius error %.4f km, radial %.4f m/s, speed %.4f m/s\n", dateOf(v1.cut.t).c_str(), v1.res[0] * 1e3, v1.res[1] * 1e3,
           v1.res[2] * 1e3);
    printf("  10 Titan orbits (%.2f h each): altitude %.2f to %.2f km (allowed %g +- %.0f)\n", period / 3600, lo1 * 1e3, hi1 * 1e3, tp.orbitAltKm, tol * 1e3);
    printf("  half step sizes: middle push differs by %.4f mm/s, brake ignition by %.3f s, burn by %.3f s, pass altitude by %.4f km;"
           " 10 orbits %.2f to %.2f km\n", norm(sp2.dv - sp1.dv) * 1e9, sp2.tBrake - sp1.tBrake, sp2.tau2 - sp1.tau2, (v2.passAlt - v1.passAlt) * 1e3,
           lo2 * 1e3, hi2 * 1e3);
    printf("  %s\n", how);
    printf("  check: %s\n", ok ? "PASS" : "FAIL");
    if (FILE* f = fopen((outDir + "titan_route.txt").c_str(), "w")) {
        fprintf(f, "# Titan route, timed burns (times: s since frame 0 TDB; Mm, Mm/s). %s.\n", how);
        fprintf(f, "check %s\nengine_acc %.17g\nignition %.9f\n", ok ? "PASS" : "FAIL", C.acc, C.tI);
        for (int i = 0; i < 4; i++) fprintf(f, "dep%d %.17g\n", i, x[i]);
        fprintf(f, "p0 %.17g %.17g %.17g\nq0 %.17g %.17g %.17g\n", C.p0.x, C.p0.y, C.p0.z, C.q0.x, C.q0.y, C.q0.z);
        fprintf(f, "middle_centre %.9f\nmiddle_dv %.17g %.17g %.17g\nbrake_ignition %.9f\nbrake_s %.9f\n", C.td, sp1.dv.x, sp1.dv.y, sp1.dv.z,
                sp1.tBrake, sp1.tau2);
        fprintf(f, "push_ms %.4f\npush_s %.4f\nmiddle_ms %.4f\nmiddle_s %.4f\nbrake_ms %.4f\n", push * 1e6, x[1], mid * 1e6, tauM, brake * 1e6);
        fprintf(f, "parked_days %.3f\n", tp.parkedDays);
        fprintf(f, "earth_pass %.3f\npass_alt_km %.4f\ncutoff %.3f\norbit_alt_km %.3f %.3f\nhalf_step_orbit_alt_km %.3f %.3f\n", v1.tPass, v1.passAlt * 1e3,
                v1.cut.t, lo1 * 1e3, hi1 * 1e3, lo2 * 1e3, hi2 * 1e3);
        fclose(f);
    }
    // ---- Files for the viewer (same layout as the Moon and Mars routes):
    //   route.bin        int frames, then the ship's position at every ephemeris frame (parking orbit before
    //                    the push; after the 10 verified orbits the flight goes on around Titan to the end)
    //   route_swarm.bin  the route line from the flight's own steps (finer than the 600 s frames) and the three burns
    //   route_info.txt   the numbers the viewer shows
    {
        std::vector<St> pts = track;
        std::stable_sort(pts.begin(), pts.end(), [](const St& a, const St& b) { return a.t < b.t; });
        std::vector<St> u;
        for (auto& q : pts) if (u.empty() || q.t > u.back().t + 1e-6) u.push_back(q);
        const double dt = eph.dt; const int nf = eph.numFrames;
        // Parked: the flight goes on in the Titan orbit for tp.parkedDays after the cutoff, in the same force
        // model and step as the check (eta 0.0015), kept every 60 s for the viewer; altitude and the orbit
        // plane's drift (angle of the orbit's normal, Titan-relative, from the one at the cutoff) are reported.
        const double tParkEnd = fmin(v1.cut.t + fmax(tp.parkedDays, 0.0) * 86400.0, (nf - 1) * dt);
        double parkLo = 1e300, parkHi = 0, parkTilt = 0, parkDays = (tParkEnd - v1.cut.t) / 86400.0;
        {
            auto normalAt = [&](const St& a) { St T = C.body(kTitan, a.t); return unit(cross(a.r - T.r, a.v - T.v)); };
            const double3 n0 = normalAt(v1.cut);
            for (auto& a : u) if (a.t >= v1.cut.t) {
                double alt = norm(a.r - C.body(kTitan, a.t).r) - bodies.radius[kTitan];
                parkLo = fmin(parkLo, alt); parkHi = fmax(parkHi, alt);
                parkTilt = fmax(parkTilt, acos(fmin(1.0, dot(n0, normalAt(a)))));
            }
            St o = u.back(); double lastKeep = o.t;
            const double hm = C.hMax;
            while (o.t < tParkEnd) {
                double h = fmin(F.step(o.t, o.r, 0.0015, hm), tParkEnd - o.t);
                o = fly(F, o, o.t + h, 0.0015, hm);
                double alt = norm(o.r - C.body(kTitan, o.t).r) - bodies.radius[kTitan];
                parkLo = fmin(parkLo, alt); parkHi = fmax(parkHi, alt);
                if (o.t - lastKeep >= 60.0 || o.t >= tParkEnd) {
                    parkTilt = fmax(parkTilt, acos(fmin(1.0, dot(n0, normalAt(o)))));
                    u.push_back(o); lastKeep = o.t;
                }
            }
            printf("  parked %.1f days after the cutoff (same model and step): altitude %.2f to %.2f km, orbit plane turned by at most %.3f deg\n",
                   parkDays, parkLo * 1e3, parkHi * 1e3, parkTilt * 180 / 3.14159265358979323846);
        }
        std::vector<double3> frames(nf);
        double3 p, q; C.basis(x, p, q);
        const double vc = sqrt(C.muE / C.parkR), w = vc / C.parkR;
        int startFrame = (int)floor(C.tI / dt);
        for (int i = 0; i <= startFrame && i < nf; i++) {   // on the parking orbit
            double t = i * dt, a = -x[0] + w * (t - C.tI);
            frames[i] = C.body(kEarth, t).r + C.parkR * (cos(a) * p + sin(a) * q);
        }
        size_t k = 0;
        int i = startFrame + 1;
        for (; i < nf && i * dt <= u.back().t; i++) {        // cubic Hermite between the flight's own steps
            double t = i * dt;
            while (k + 1 < u.size() && u[k + 1].t < t) k++;
            const St& A = u[k]; const St& B = u[std::min(k + 1, u.size() - 1)];
            double h = B.t - A.t, s1 = h > 0 ? (t - A.t) / h : 0, s2 = s1 * s1, s3 = s2 * s1;
            frames[i] = (2 * s3 - 3 * s2 + 1) * A.r + (h * (s3 - 2 * s2 + s1)) * A.v + (-2 * s3 + 3 * s2) * B.r + (h * (s3 - s2)) * B.v;
        }
        St o = u.back();
        for (; i < nf; i++) { o = fly(F, o, i * dt, 0.006, C.hMax); frames[i] = o.r; }   // on around Titan (not verified)
        if (FILE* f = fopen((outDir + "route.bin").c_str(), "wb")) { fwrite(&nf, sizeof(int), 1, f); fwrite(frames.data(), sizeof(double3), nf, f); fclose(f); }

        // Route line: a point whenever the ship has moved 1% of its distance to Earth, Saturn or Titan
        // (at most a day apart; in the parked month every 60 s), to the end of the parked month; the burns
        // with every stored point.
        std::vector<int> kinds; std::vector<std::vector<St>> paths;
        const double tLine = fmax(tParkEnd, v1.cut.t + period);
        std::vector<St> line;
        double lastT = -1e300;
        for (size_t j = 0; j < u.size() && u[j].t <= tLine; j++) {
            const St& a = u[j];
            double near = 1e300; double vrel = 1e-9;
            for (int b : { kEarth, kSaturn, kTitan }) {
                St B = C.body(b, a.t); double d = norm(a.r - B.r);
                if (d < near) { near = d; vrel = fmax(norm(a.v - B.v), 1e-9); }
            }
            bool last = j + 1 == u.size() || u[j + 1].t > tLine;
            // Also a point every 2 h, and whenever the direction of flight has turned 0.0005 rad (burns, bends).
            double every = a.t > v1.cut.t ? 60.0 : fmin(2 * 3600.0, 0.01 * near / vrel);
            bool turned = !line.empty() && dot(unit(a.v), unit(line.back().v)) < cos(5e-4);
            if (line.empty() || last || turned || a.t - lastT >= every - 1e-6) { line.push_back(a); lastT = a.t; }
            if ((int)line.size() == SWARM_POINTS - 8) { kinds.push_back(2); paths.push_back(line); line = { line.back() }; }
        }
        if (line.size() > 1) { kinds.push_back(2); paths.push_back(line); }
        {   // How far the straight segments of the line pass from the flight (the stored steps between line points).
            double worst = 0, wT = 0, wPass = 0, wBrake = 0, wPark = 0, wMid = 0;
            std::vector<St> all; for (auto& pc : paths) for (auto& a : pc) if (all.empty() || a.t > all.back().t) all.push_back(a);
            size_t j = 0;
            for (auto& a : u) {
                if (a.t > tLine) break;
                while (j + 1 < all.size() && all[j + 1].t < a.t) j++;
                if (j + 1 >= all.size()) break;
                const St& A = all[j]; const St& B = all[j + 1];
                double3 e = B.r - A.r; double L2 = dot(e, e);
                double uu = L2 > 0 ? fmin(1.0, fmax(0.0, dot(a.r - A.r, e) / L2)) : 0;
                double d = norm(a.r - (A.r + uu * e));
                if (d > worst) { worst = d; wT = a.t; }
                if (fabs(a.t - v1.tPass) < 86400.0) wPass = fmax(wPass, d);
                if (fabs(a.t - C.td) < 86400.0) wMid = fmax(wMid, d);
                if (a.t > sp1.tBrake - 86400.0 && a.t <= v1.cut.t) wBrake = fmax(wBrake, d);
                if (a.t > v1.cut.t) wPark = fmax(wPark, d);
            }
            printf("  route line: %zu points; its straight segments pass at most %.3f km from the flight (at %s); within a day of the Earth"
                   " pass %.3f km, of the middle push %.3f km, the last day to the orbit (brake) %.3f km, parked %.3f km\n", all.size(), worst * 1e3,
                   dateOf(wT).c_str(), wPass * 1e3, wMid * 1e3, wBrake * 1e3, wPark * 1e3);
        }
        double bs[3][2] = { { C.tI, C.tI + x[1] }, { C.td - 0.5 * tauM, C.td + 0.5 * tauM }, { sp1.tBrake, sp1.tBrake + sp1.tau2 } };
        for (auto& b : bs) {
            std::vector<St> seg;
            for (auto& a : u) if (a.t >= b[0] - 1e-6 && a.t <= b[1] + 1e-6) seg.push_back(a);
            kinds.push_back(3); paths.push_back(seg);
        }
        // The swarm paths of --titan-swarm (titan_swarm_paths.bin beside the route), first (the viewer dims them).
        if (FILE* g = fopen((outDir + "titan_swarm_paths.bin").c_str(), "rb")) {
                int n = 0; std::vector<int> sk; std::vector<std::vector<St>> sp;
                if (fread(&n, sizeof(int), 1, g) == 1)
                    for (int j = 0; j < n; j++) {
                        int kd = 0, c = 0;
                        if (fread(&kd, sizeof(int), 1, g) != 1 || fread(&c, sizeof(int), 1, g) != 1) break;
                        std::vector<St> v(c);
                        for (auto& a : v) { a.v = make_double3(0, 0, 0); if (fread(&a.t, sizeof(double), 1, g) != 1 || fread(&a.r, sizeof(double3), 1, g) != 1) break; }
                        sk.push_back(kd); sp.push_back(v);
                    }
                fclose(g);
                kinds.insert(kinds.begin(), sk.begin(), sk.end()); paths.insert(paths.begin(), sp.begin(), sp.end());
            }
        if (FILE* f = fopen((outDir + "route_swarm.bin").c_str(), "wb")) {
            int n = (int)paths.size(); fwrite(&n, sizeof(int), 1, f);
            for (size_t j = 0; j < paths.size(); j++) {
                int kd = kinds[j], c = (int)paths[j].size();
                fwrite(&kd, sizeof(int), 1, f); fwrite(&c, sizeof(int), 1, f);
                for (auto& a : paths[j]) { fwrite(&a.t, sizeof(double), 1, f); fwrite(&a.r, sizeof(double3), 1, f); }
            }
            fclose(f);
        }
        if (FILE* f = fopen((outDir + "route_info.txt").c_str(), "w")) {
            fprintf(f, "startFrame %d\nflightHours %.6f\npushMs %.4f\nbrakeMs %.4f\nmiddleMs %.4f\nverified %d\ngradual 1\n", startFrame,
                    (v1.cut.t - C.tI) / 3600.0, push * 1e6, brake * 1e6, mid * 1e6, ok ? 1 : 0);
            fprintf(f, "burn1Start %.6f\nburn1End %.6f\nburn2Start %.6f\nburn2End %.6f\nburn3Start %.6f\nburn3End %.6f\npassTime %.6f\n", bs[0][0], bs[0][1],
                    bs[2][0], bs[2][1], bs[1][0], bs[1][1], v1.tPass);
            fprintf(f, "parkingAltKm %.3f\nlunarAltKm %.3f\ntarget 16\ndenseRoute 1\npassAltKm %.4f\nfromSwarm %d\n", (C.parkR - earthR) * 1e3,
                    (C.rT - bodies.radius[kTitan]) * 1e3, v1.passAlt * 1e3, fromSwarm ? 1 : 0);
            fprintf(f, "inOrbitT %.3f\ncheckPass %d\nplayEndT %.3f\nparkedDays %.4f\nparkedLoKm %.3f\nparkedHiKm %.3f\n", v1.cut.t, ok ? 1 : 0,
                    tParkEnd, parkDays, parkLo * 1e3, parkHi * 1e3);
            fclose(f);
        }
        printf("  viewer files: %sroute.bin (%d frames), route_swarm.bin (%d paths), route_info.txt\n", outDir.c_str(), nf, (int)paths.size());
    }
    return ok ? 0 : 3;
}

// =====================================================================================================
// --titan-swarm: unaimed swarms for the Earth-loop Titan route. The route designer gives only the sequence
// and the dates; the swarms sample every direction:
//   A  forward from the parking orbit: departure day t0 +-3 d, the departure v-inf direction over the whole
//      sphere, its size over the push range, the parking plane's turn about it; recorded at td
//   B  Earth-pass closest points: pass day t2 +-3 d, closest-point direction over the whole sphere, pass plane
//      through 360 deg, altitude 300 km to 20,000 km, speed over the whole hyperbolic range; flown backward to
//      td and forward to tm
//   C  closest points on the circular Titan orbit: arrival day tA +-3 d, direction over the whole sphere, plane
//      through 360 deg, speed from circular to circular + the brake limit; flown backward to tm
// Matching: A-B at td by position (the velocity jump is the middle push, at most its limit), B-C at tm by
// position and velocity (x 1e5 s). Zoom levels resample around the best triples with a third of the spacing.
// CPU threads, coarse step (eta 0.012); the chain closer then works at its own step.
// =====================================================================================================
namespace {

struct SwarmPath {
    double k[6];          // knobs (see the table above): A {t0, lon, lat, vinf, turn}, B {t2, lon, lat, chi, rp, vp}, C {tA, lon, lat, chi, vp}
    St at1, at2;          // A: at td. B: at td and at tm. C: at tm
    bool ok = false;
};

// Flight with guards: stops (returns false) below a body's surface or after maxSteps.
bool flyGuard(const TitanForce& F, St& s, double tEnd, double eta, double hMax, const double* radius, long long maxSteps) {
    int dir = tEnd >= s.t ? 1 : -1;
    long long n = 0;
    while (dir * (tEnd - s.t) > 1e-9) {
        double h = F.step(s.t, s.r, eta, hMax);
        if (h < 1.5) {   // only near a surface: check
            for (int j : { kEarth, kSaturn, kTitan, kMoon }) {
                double3 p, w; fullSample(F.full, j, s.t, p, w);
                if (norm(s.r - p) < radius[j]) return false;
            }
        }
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
        if (++n > maxSteps) return false;
    }
    s.t = tEnd;
    return true;
}

void fibSphere(int n, std::vector<std::pair<double, double>>& out) {   // (lon, lat), nearly even over the sphere
    out.clear();
    const double ga = 3.14159265358979323846 * (3 - sqrt(5.0));
    for (int i = 0; i < n; i++) {
        double y = 1 - (i + 0.5) * 2.0 / n;
        out.push_back({ fmod(i * ga, 2 * 3.14159265358979323846), asin(y) });
    }
}

template <class Fn> void parallelFor(int n, Fn fn) {
    std::vector<std::thread> pool;
    int nt = (int)std::thread::hardware_concurrency();
    std::atomic<int> next{ 0 };
    for (int w = 0; w < nt; w++) pool.emplace_back([&]() { for (int i; (i = next++) < n;) fn(i); });
    for (auto& th : pool) th.join();
}

struct SwarmCtx {
    const TitanForce* F; Chain C; double rad[32];
    double eta = 0.012, hMax = 10240;
    long long maxSteps = 400000;
    double vinfOf(double push) const { double vp = sqrt(C.muE / C.parkR) + push; return sqrt(fmax(0.0, vp * vp - 2 * C.muE / C.parkR)); }
    St startA(const SwarmPath& p) const {
        Chain c = C; c.t0 = p.k[0];
        double3 u = dirOf(p.k[1], p.k[2]);
        double x[13] = {}; x[0] = p.k[3] * u.x; x[1] = p.k[3] * u.y; x[2] = p.k[3] * u.z; x[3] = p.k[4];
        return c.departure(x, nullptr);
    }
    St startB(const SwarmPath& p) const { return C.periapsis(kEarth, p.k[0], p.k[1], p.k[2], p.k[3], p.k[4], p.k[5]); }
    St startC(const SwarmPath& p) const { return C.periapsis(kTitan, p.k[0], p.k[1], p.k[2], p.k[3], C.rTitanOrbit, p.k[4]); }
    bool leftSaturn(const St& s) const { St S = C.body(kSaturn, C.tm); return norm(s.r - S.r) > 3 * 54800.0; }   // 3 spheres of influence
    void flyA(SwarmPath& p) const {
        St s = startA(p);
        p.ok = flyGuard(*F, s, C.td, eta, hMax, rad, maxSteps); p.at1 = s;
    }
    void flyB(SwarmPath& p) const {
        St P = startB(p);
        St a = P, b = P;
        p.ok = flyGuard(*F, a, C.td, eta, hMax, rad, maxSteps) && flyGuard(*F, b, C.tm, eta, hMax, rad, maxSteps);
        p.at1 = a; p.at2 = b;
    }
    void flyC(SwarmPath& p) const {
        St T = startC(p);
        p.ok = flyGuard(*F, T, C.tm, eta, hMax, rad, maxSteps) && leftSaturn(T);
        p.at1 = T;
    }
};

struct Triple { int b, a, c; double gA, dvA, gC, score; };

}  // namespace

int runTitanSwarm(const std::string& seedPath, const std::string& ephPath, const BodySet& bodies, const std::string& outDir, const TitanParams& tp) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    auto clock0 = std::chrono::steady_clock::now();
    auto secs = [&]() { return std::chrono::duration<double>(std::chrono::steady_clock::now() - clock0).count(); };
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
    SwarmCtx X; X.F = &F;
    Chain& C = X.C; C.F = &F;
    C.t0 = tOf(sd.jdLeave); C.td = tOf(sd.jdMiddle); C.t2 = tOf(sd.jdPass); C.tA = tOf(sd.jdArrive);
    C.tm = 0.5 * (C.t2 + C.tA);
    C.parkR = bodies.radius[kEarth] + tp.parkAltKm * 1e-3;
    C.muE = G_CONST * bodies.mass[kEarth]; C.muT = G_CONST * bodies.mass[kTitan];
    C.rTitanOrbit = bodies.radius[kTitan] + tp.orbitAltKm * 1e-3;
    for (int j = 0; j < 32; j++) X.rad[j] = j < NUM_BODIES ? bodies.radius[j] : 0;
    const double day = 86400.0, PI = 3.14159265358979323846;
    const double rE = bodies.radius[kEarth], vcT = sqrt(C.muT / C.rTitanOrbit), vescT = sqrt(2 * C.muT / C.rTitanOrbit);
    const double midMax = tp.middleKms * 1e-3;
    printf("Titan swarm search (unaimed). Dates from the route designer (%s):\n  leave %s\n  middle push %s\n  Earth pass %s\n  meet %s\n  arrive %s\n",
           seedPath.c_str(), dateOf(C.t0).c_str(), dateOf(C.td).c_str(), dateOf(C.t2).c_str(), dateOf(C.tm).c_str(), dateOf(C.tA).c_str());

    // ---- Cost of one path of each kind (one core)
    {
        SwarmPath a, b, c;
        a.k[0] = C.t0; a.k[1] = 0; a.k[2] = 0; a.k[3] = X.vinfOf(5.0e-3); a.k[4] = 0;
        b.k[0] = C.t2; b.k[1] = 0; b.k[2] = 0; b.k[3] = 0; b.k[4] = rE + 1.0; b.k[5] = sqrt(1e-4 + 2 * C.muE / (rE + 1.0));
        c.k[0] = C.tA; c.k[1] = 0; c.k[2] = 0; c.k[3] = 0; c.k[4] = vcT + 4e-3;
        double t0 = secs(); X.flyA(a); double t1 = secs(); X.flyB(b); double t2 = secs(); X.flyC(c); double t3 = secs();
        printf("  one path (one core, eta %.3g): A %.3f s, B %.3f s, C %.3f s; %d threads\n", X.eta, t1 - t0, t2 - t1, t3 - t2,
               (int)std::thread::hardware_concurrency());
    }

    // ---- Coarse grids
    auto envInt = [](const char* n, int d) { const char* v = getenv(n); return v ? atoi(v) : d; };
    std::vector<std::pair<double, double>> sph;
    std::vector<SwarmPath> A, B, Cs;
    const double pushLo = 3.3e-3, pushHi = tp.pushKms * 1e-3;
    double spA[5], spB[6], spC[5];   // knob spacings of the current level
    {
        int nT = 7, nDir = envInt("TS_A_DIR", 600), nV = 6, nTurn = 2;
        fibSphere(nDir, sph);
        for (int it = 0; it < nT; it++) for (auto& d : sph) for (int iv = 0; iv < nV; iv++) for (int iu = 0; iu < nTurn; iu++) {
            SwarmPath p; p.k[0] = C.t0 + (it - nT / 2) * day; p.k[1] = d.first; p.k[2] = d.second;
            p.k[3] = X.vinfOf(pushLo + (pushHi - pushLo) * (iv + 0.5) / nV); p.k[4] = iu * PI;
            A.push_back(p);
        }
        spA[0] = day; spA[1] = spA[2] = sqrt(4 * PI / nDir); spA[3] = (X.vinfOf(pushHi) - X.vinfOf(pushLo)) / nV; spA[4] = PI;
    }
    {
        int nT = 5, nDir = envInt("TS_B_DIR", 150), nChi = 8;
        const double alts[] = { 0.3, 1.5, 6.0, 20.0 };   // Mm above the surface
        const int nV = 5;   // v-inf 2 .. 20 km/s
        fibSphere(nDir, sph);
        for (int it = 0; it < nT; it++) for (auto& d : sph) for (int ic = 0; ic < nChi; ic++) for (double al : alts) for (int iv = 0; iv < nV; iv++) {
            SwarmPath p; double rp = rE + al, vinf = (2.0 + 18.0 * (iv + 0.5) / nV) * 1e-3;
            p.k[0] = C.t2 + (it - nT / 2) * 1.5 * day; p.k[1] = d.first; p.k[2] = d.second; p.k[3] = ic * 2 * PI / nChi;
            p.k[4] = rp; p.k[5] = sqrt(vinf * vinf + 2 * C.muE / rp);
            B.push_back(p);
        }
        spB[0] = 1.5 * day; spB[1] = spB[2] = sqrt(4 * PI / nDir); spB[3] = 2 * PI / nChi; spB[4] = 3.0; spB[5] = 3.6e-3;
    }
    {
        int nT = 7, nDir = envInt("TS_C_DIR", 300), nChi = 12, nV = 6;
        fibSphere(nDir, sph);
        for (int it = 0; it < nT; it++) for (auto& d : sph) for (int ic = 0; ic < nChi; ic++) for (int iv = 0; iv < nV; iv++) {
            SwarmPath p; double vp = fmax(vescT * 1.0001, vcT + tp.brakeKms * 1e-3 * (iv + 0.5) / nV);
            p.k[0] = C.tA + (it - nT / 2) * day; p.k[1] = d.first; p.k[2] = d.second; p.k[3] = ic * 2 * PI / nChi; p.k[4] = vp;
            Cs.push_back(p);
        }
        spC[0] = day; spC[1] = spC[2] = sqrt(4 * PI / nDir); spC[3] = 2 * PI / nChi; spC[4] = tp.brakeKms * 1e-3 / nV;
    }
    printf("  level 1 (coarse, covering everything): A %zu, B %zu, C %zu paths\n", A.size(), B.size(), Cs.size());

    const bool useGpu = !getenv("TS_CPU") && tsGpuInit(F.full, bodies.radius, F.satPole);
    printf("  swarm flights on the %s\n", useGpu ? "GPU (gravity set: Sun 1.5PN, 8 planets, Moon, Titan; Saturn J2)" : "CPU (all 29 bodies, 1.5PN, Saturn J2)");
    auto gpuBatch = [&](std::vector<SwarmPath>& v, int kind, double tEnd, int slot) {
        int n = (int)v.size();
        std::vector<TSState> st(n); std::vector<double> te(n, tEnd); std::vector<int> ok;
        parallelFor(n, [&](int i) { St a = kind == 0 ? X.startA(v[i]) : kind == 1 ? X.startB(v[i]) : X.startC(v[i]); st[i] = TSState{ a.t, a.r, a.v }; });
        if (!tsGpuFly(st, te, ok, X.eta, X.hMax, X.maxSteps)) return false;
        for (int i = 0; i < n; i++) {
            St a{ st[i].t, st[i].r, st[i].v };
            if (slot == 1) { v[i].at1 = a; v[i].ok = ok[i] != 0; } else { v[i].at2 = a; v[i].ok = v[i].ok && ok[i] != 0; }
        }
        return true;
    };
    auto flyAll = [&](std::vector<SwarmPath>& v, int kind) {
        if (useGpu) {
            bool g = kind == 0 ? gpuBatch(v, 0, C.td, 1) : kind == 1 ? (gpuBatch(v, 1, C.td, 1) && gpuBatch(v, 1, C.tm, 2)) : gpuBatch(v, 2, C.tm, 1);
            if (!g) { printf("  GPU flight failed\n"); exit(1); }
            if (kind == 2) for (auto& p : v) p.ok = p.ok && X.leftSaturn(p.at1);
        } else
            parallelFor((int)v.size(), [&](int i) { if (kind == 0) X.flyA(v[i]); else if (kind == 1) X.flyB(v[i]); else X.flyC(v[i]); });
        int ok = 0; for (auto& p : v) ok += p.ok; return ok;
    };
    // Best partners of every B: A at td (position; a velocity jump above the limit counts as 1e7 s x the excess),
    // C at tm (position and 1e5 s x velocity).
    auto match = [&](std::vector<Triple>& T) {
        T.assign(B.size(), Triple{ -1, -1, -1, 1e300, 0, 1e300, 1e300 });
        parallelFor((int)B.size(), [&](int ib) {
            const SwarmPath& b = B[ib];
            Triple t{ ib, -1, -1, 1e300, 0, 1e300, 1e300 };
            if (!b.ok) { T[ib] = t; return; }
            for (int ia = 0; ia < (int)A.size(); ia++) {
                if (!A[ia].ok) continue;
                double g = norm(A[ia].at1.r - b.at1.r), dv = norm(b.at1.v - A[ia].at1.v);
                double s = g + 1e7 * fmax(0.0, dv - midMax);
                if (s < t.gA + 1e7 * fmax(0.0, t.dvA - midMax)) { t.a = ia; t.gA = g; t.dvA = dv; }
            }
            for (int ic = 0; ic < (int)Cs.size(); ic++) {
                if (!Cs[ic].ok) continue;
                double3 dr = Cs[ic].at1.r - b.at2.r, dw = 1e5 * (Cs[ic].at1.v - b.at2.v);
                double g = sqrt(dot(dr, dr) + dot(dw, dw));
                if (g < t.gC) { t.c = ic; t.gC = g; }
            }
            t.score = t.gA + 1e7 * fmax(0.0, t.dvA - midMax) + t.gC;
            T[ib] = t;
        });
        std::sort(T.begin(), T.end(), [](const Triple& x, const Triple& y) { return x.score < y.score; });
    };

    const int K = envInt("TS_K", 24), maxLevel = envInt("TS_LEVELS", 16), nCand = envInt("TS_CANDS", 4);
    // Converged triples (both gaps under 5000 km, middle push within its limit): distinct when their Earth
    // passes are 6 h or 100 km apart. Each is closed by the chain closer; the earliest arrival that fits is kept.
    struct Cand { SwarmPath a, b, c; Triple t; };
    std::vector<Cand> conv;
    std::vector<Triple> T;
    Triple best{ -1, -1, -1, 1e300, 0, 1e300, 1e300 };
    SwarmPath bestA, bestB, bestC;
    FILE* lf = fopen((outDir + "titan_swarm_levels.txt").c_str(), "w");
    if (lf) fprintf(lf, "# level, paths A B C (ok), A-B hits (gap < 100,000 km, jump <= limit), B-C hits (6D gap < 100,000 km), best gaps A-B km, jump km/s, B-C km\n");
    auto report = [&](int level, int okA, int okB, int okC, double tFly, int hitAB, int hitBC, const Triple& t, const SwarmPath* pa, const SwarmPath* pb,
                      const SwarmPath* pc) {
        double gpos = pc ? norm(pc->at1.r - pb->at2.r) : 0, gvel = pc ? norm(pc->at1.v - pb->at2.v) : 0;
        printf("  level %d: A %zu (%d ok), B %zu (%d ok), C %zu (%d ok), flown in %.1f s | hits A-B %d, B-C %d | best: A-B %.0f km (middle push %.3f km/s),"
               " B-C %.0f km (%.0f km, %.3f km/s)\n", level, A.size(), okA, B.size(), okB, Cs.size(), okC, tFly, hitAB, hitBC, t.gA * 1e3, t.dvA * 1e3,
               t.gC * 1e3, gpos * 1e3, gvel * 1e3);
        if (lf) fprintf(lf, "%d %zu %d %zu %d %zu %d %d %d %.3f %.6f %.3f\n", level, A.size(), okA, B.size(), okB, Cs.size(), okC, hitAB, hitBC,
                        t.gA * 1e3, t.dvA * 1e3, t.gC * 1e3);
        if (pa && pc && t.score < best.score) { best = t; bestA = *pa; bestB = *pb; bestC = *pc; }
    };
    // Paths kept for the viewer: a spread of ok paths of the coarse level and of the last zoom level.
    std::vector<SwarmPath> keepA0, keepB0, keepC0, keepA1, keepB1, keepC1;
    auto keep = [](const std::vector<SwarmPath>& v, std::vector<SwarmPath>& out, int n) {
        out.clear();
        std::vector<int> ok; for (int i = 0; i < (int)v.size(); i++) if (v[i].ok) ok.push_back(i);
        for (int j = 0; j < n && !ok.empty(); j++) out.push_back(v[ok[(size_t)((j + 0.5) * ok.size() / n) % ok.size()]]);
    };
    // ---- Level 1: every B against every A and every C
    {
        double t0 = secs();
        int okA = flyAll(A, 0), okB = flyAll(B, 1), okC = flyAll(Cs, 2);
        double tFly = secs() - t0;
        match(T);
        int hitAB = 0, hitBC = 0;
        for (auto& t : T) { if (t.a >= 0 && t.gA < 100.0 && t.dvA <= midMax) hitAB++; if (t.c >= 0 && t.gC < 100.0) hitBC++; }
        report(1, okA, okB, okC, tFly, hitAB, hitBC, T[0], T[0].a >= 0 ? &A[T[0].a] : nullptr, &B[T[0].b], T[0].c >= 0 ? &Cs[T[0].c] : nullptr);
        keep(A, keepA0, 50); keep(B, keepB0, 40); keep(Cs, keepC0, 50);
    }
    // ---- Zoom levels. Each of the best K triples (distinct B) becomes a track: 3 x 3 x ... samples around its
    // A, B and C. The samples give the local slopes of the meeting states (least squares, nothing aimed);
    // the next centres are where those slopes say the gaps close, at half the spacing when that point lay
    // inside the sampled box.
    struct Track { SwarmPath cA, cB, cC; double sA[5], sB[6], sC[5]; };
    std::vector<Track> tracks;
    for (auto& tr : T) {
        if ((int)tracks.size() >= K || tr.a < 0 || tr.c < 0) break;
        Track k; k.cA = A[tr.a]; k.cB = B[tr.b]; k.cC = Cs[tr.c];
        for (int i = 0; i < 5; i++) { k.sA[i] = spA[i] / 2; k.sC[i] = spC[i] / 2; }
        for (int i = 0; i < 6; i++) k.sB[i] = spB[i] / 2;
        tracks.push_back(k);
    }
    auto around = [](const SwarmPath& c, const double* sp, int nk, std::vector<SwarmPath>& out) {
        int tot = 1; for (int i = 0; i < nk; i++) tot *= 3;
        for (int m = 0; m < tot; m++) {
            SwarmPath p = c; p.ok = false; int mm = m;
            for (int i = 0; i < nk; i++) { int o = mm % 3 - 1; mm /= 3; p.k[i] += o * sp[i]; }
            out.push_back(p);
        }
    };
    auto clampA = [&](SwarmPath& p) { p.k[3] = fmax(X.vinfOf(pushLo), fmin(X.vinfOf(pushHi), p.k[3])); };
    auto clampB = [&](SwarmPath& p) { p.k[4] = fmax(rE + tp.passMinKm * 1e-3, p.k[4]); p.k[5] = fmax(p.k[5], sqrt(2 * C.muE / p.k[4]) * 1.00001); };
    auto clampC = [&](SwarmPath& p) { p.k[4] = fmax(vescT * 1.0001, fmin(vcT + tp.brakeKms * 1e-3, p.k[4])); };
    // Linear model of a group's meeting state (6 values) in its knob offsets (scaled by the spacing).
    auto fit = [&](const std::vector<SwarmPath>& v, int from, int n, const SwarmPath& c, const double* sp, int nk, int slot, double* y0, double J[6][6]) {
        int m = nk + 1;
        std::vector<double> AtA(m * m, 0.0), Aty(m * 6, 0.0);
        int used = 0;
        for (int i = from; i < from + n; i++) {
            if (!v[i].ok) continue;
            double row[7]; row[0] = 1; for (int j = 0; j < nk; j++) row[1 + j] = (v[i].k[j] - c.k[j]) / sp[j];
            const St& st = slot == 1 ? v[i].at1 : v[i].at2;
            double y[6] = { st.r.x, st.r.y, st.r.z, 1e5 * st.v.x, 1e5 * st.v.y, 1e5 * st.v.z };
            for (int a = 0; a < m; a++) { for (int b = 0; b < m; b++) AtA[a * m + b] += row[a] * row[b]; for (int q = 0; q < 6; q++) Aty[a * 6 + q] += row[a] * y[q]; }
            used++;
        }
        if (used < 2 * m) return false;
        for (int q = 0; q < 6; q++) {
            std::vector<double> rhs(m), x;
            for (int a = 0; a < m; a++) rhs[a] = Aty[a * 6 + q];
            if (!solveLinear(AtA, rhs, m, x)) return false;
            y0[q] = x[0]; for (int j = 0; j < nk; j++) J[q][j] = x[1 + j];
        }
        return true;
    };
    for (int level = 2; level <= maxLevel && !tracks.empty(); level++) {
        if ((int)conv.size() >= nCand) break;
        A.clear(); B.clear(); Cs.clear();
        for (auto& k : tracks) { around(k.cA, k.sA, 5, A); around(k.cB, k.sB, 6, B); around(k.cC, k.sC, 5, Cs); }
        for (auto& p : A) clampA(p); for (auto& p : B) clampB(p); for (auto& p : Cs) clampC(p);
        double t0 = secs();
        int okA = flyAll(A, 0), okB = flyAll(B, 1), okC = flyAll(Cs, 2);
        double tFly = secs() - t0;
        const int nA = 243, nB = 729, nC = 243;
        int hitAB = 0, hitBC = 0;
        Triple lb{ -1, -1, -1, 1e300, 0, 1e300, 1e300 };
        std::vector<Track> next;
        std::vector<Triple> tb(tracks.size());
        parallelFor((int)tracks.size(), [&](int ti) {
            // the flown samples of this track, matched among themselves
            Triple t{ -1, -1, -1, 1e300, 0, 1e300, 1e300 };
            for (int ib = ti * nB; ib < (ti + 1) * nB; ib++) {
                if (!B[ib].ok) continue;
                double bgA = 1e300, bdv = 0, bsA = 1e300; int ba = -1;
                for (int ia = ti * nA; ia < (ti + 1) * nA; ia++) {
                    if (!A[ia].ok) continue;
                    double g = norm(A[ia].at1.r - B[ib].at1.r), dv = norm(B[ib].at1.v - A[ia].at1.v), sc = g + 1e7 * fmax(0.0, dv - midMax);
                    if (sc < bsA) { bsA = sc; bgA = g; bdv = dv; ba = ia; }
                }
                double bgC = 1e300; int bc = -1;
                for (int ic = ti * nC; ic < (ti + 1) * nC; ic++) {
                    if (!Cs[ic].ok) continue;
                    double3 dr = Cs[ic].at1.r - B[ib].at2.r, dw = 1e5 * (Cs[ic].at1.v - B[ib].at2.v);
                    double g = sqrt(dot(dr, dr) + dot(dw, dw));
                    if (g < bgC) { bgC = g; bc = ic; }
                }
                if (ba >= 0 && bc >= 0 && bsA + bgC < t.score) t = Triple{ ib, ba, bc, bgA, bdv, bgC, bsA + bgC };
            }
            tb[ti] = t;
        });
        for (int ti = 0; ti < (int)tracks.size(); ti++) {
            const Triple& t = tb[ti];
            if (t.a >= 0 && t.gA < 100.0 && t.dvA <= midMax) hitAB++;
            if (t.c >= 0 && t.gC < 100.0) hitBC++;
            if (t.score < lb.score) lb = t;
            // slopes from the samples, then the joint step (16 scaled offsets, 9 gaps, least change)
            Track& k = tracks[ti];
            double yA[6], JA[6][6], yBd[6], JBd[6][6], yBm[6], JBm[6][6], yC[6], JC[6][6];
            if (!fit(A, ti * nA, nA, k.cA, k.sA, 5, 1, yA, JA) || !fit(B, ti * nB, nB, k.cB, k.sB, 6, 1, yBd, JBd) ||
                !fit(B, ti * nB, nB, k.cB, k.sB, 6, 2, yBm, JBm) || !fit(Cs, ti * nC, nC, k.cC, k.sC, 5, 1, yC, JC)) continue;
            // Rows: A-B position at td (3), B-C state at tm (6), and while the middle push (the velocity jump
            // at td) is above 97 % of its limit, one row bringing its size down to that.
            double M[10][16] = {}, e[10];
            for (int q = 0; q < 3; q++) { e[q] = yA[q] - yBd[q]; for (int j = 0; j < 5; j++) M[q][j] = JA[q][j]; for (int j = 0; j < 6; j++) M[q][5 + j] = -JBd[q][j]; }
            for (int q = 0; q < 6; q++) { e[3 + q] = yBm[q] - yC[q]; for (int j = 0; j < 6; j++) M[3 + q][5 + j] = JBm[q][j]; for (int j = 0; j < 5; j++) M[3 + q][11 + j] = -JC[q][j]; }
            int nr = 9;
            {
                double3 w = make_double3(yBd[3] - yA[3], yBd[4] - yA[4], yBd[5] - yA[5]);   // x 1e5
                double wn = norm(w), want = 0.97 * midMax * 1e5;
                if (wn > want) {
                    double3 wh = (1.0 / wn) * w;
                    e[9] = wn - want;
                    for (int j = 0; j < 5; j++) M[9][j] = -(wh.x * JA[3][j] + wh.y * JA[4][j] + wh.z * JA[5][j]);
                    for (int j = 0; j < 6; j++) M[9][5 + j] = wh.x * JBd[3][j] + wh.y * JBd[4][j] + wh.z * JBd[5][j];
                    nr = 10;
                }
            }
            std::vector<double> MMt(nr * nr, 0.0), rhs(nr), z;
            for (int i = 0; i < nr; i++) { for (int j = 0; j < nr; j++) for (int c = 0; c < 16; c++) MMt[i * nr + j] += M[i][c] * M[j][c]; MMt[i * nr + i] *= 1 + 1e-10; rhs[i] = -e[i]; }
            if (!solveLinear(MMt, rhs, nr, z)) continue;
            double u[16], umax = 0;
            for (int c = 0; c < 16; c++) { u[c] = 0; for (int i = 0; i < nr; i++) u[c] += M[i][c] * z[i]; umax = fmax(umax, fabs(u[c])); }
            double lim = 3.0, f = umax > lim ? lim / umax : 1.0;   // at most 3 spacings from the centre
            Track n = k;
            for (int j = 0; j < 5; j++) n.cA.k[j] += f * u[j] * k.sA[j];
            for (int j = 0; j < 6; j++) n.cB.k[j] += f * u[5 + j] * k.sB[j];
            for (int j = 0; j < 5; j++) n.cC.k[j] += f * u[11 + j] * k.sC[j];
            clampA(n.cA); clampB(n.cB); clampC(n.cC);
            double sc = umax <= 1.0 ? 0.25 : umax <= 3.0 ? 0.5 : 1.0;   // inside the box: the slopes hold there
            for (int j = 0; j < 5; j++) { n.sA[j] *= sc; n.sC[j] *= sc; }
            for (int j = 0; j < 6; j++) n.sB[j] *= sc;
            next.push_back(n);
        }
        report(level, okA, okB, okC, tFly, hitAB, hitBC, lb, lb.a >= 0 ? &A[lb.a] : nullptr, lb.b >= 0 ? &B[lb.b] : nullptr, lb.c >= 0 ? &Cs[lb.c] : nullptr);
        for (auto& t : tb) {
            if (t.a < 0 || t.c < 0 || !(t.gA < 5.0 && t.gC < 5.0 && t.dvA <= midMax)) continue;
            bool dup = false;
            for (auto& c : conv)
                if (fabs(c.b.k[0] - B[t.b].k[0]) < 6 * 3600.0 && fabs(c.b.k[4] - B[t.b].k[4]) < 0.1) {
                    dup = true; if (t.score < c.t.score) c = Cand{ A[t.a], B[t.b], Cs[t.c], t }; break; }
            if (!dup) conv.push_back(Cand{ A[t.a], B[t.b], Cs[t.c], t });
        }
        if (!conv.empty()) printf("    converged distinct triples so far: %zu\n", conv.size());
        keep(A, keepA1, 50); keep(B, keepB1, 40); keep(Cs, keepC1, 50);
        tracks.swap(next);
    }
    if (lf) fclose(lf);
    printf("  swarms done in %.1f min. Best triple before the closer: A-B %.1f km apart at the middle push day (jump %.4f km/s), B-C %.1f km (6D) at %s\n",
           secs() / 60, best.gA * 1e3, best.dvA * 1e3, best.gC * 1e3, dateOf(C.tm).c_str());
    if (best.a < 0) { printf("  no triple\n"); return 1; }
    printf("    A: leave %s, push %.4f km/s | B: pass %s at %.1f km, %.3f km/s | C: arrive %s, brake %.4f km/s\n", dateOf(bestA.k[0]).c_str(),
           (sqrt(bestA.k[3] * bestA.k[3] + 2 * C.muE / C.parkR) - sqrt(C.muE / C.parkR)) * 1e3, dateOf(bestB.k[0]).c_str(), (bestB.k[4] - rE) * 1e3,
           bestB.k[5] * 1e3, dateOf(bestC.k[0]).c_str(), (bestC.k[4] - vcT) * 1e3);
    if (conv.empty()) conv.push_back(Cand{ bestA, bestB, bestC, best });
    auto startOf = [&](const Cand& c) {
        TitanStart st;
        double3 u = dirOf(c.a.k[1], c.a.k[2]);
        st.x[0] = c.a.k[3] * u.x; st.x[1] = c.a.k[3] * u.y; st.x[2] = c.a.k[3] * u.z; st.x[3] = c.a.k[4];
        for (int i = 0; i < 5; i++) st.x[4 + i] = c.b.k[1 + i];
        for (int i = 0; i < 4; i++) st.x[9 + i] = c.c.k[1 + i];
        st.t0 = c.a.k[0]; st.td = C.td; st.t2 = c.b.k[0]; st.tm = C.tm; st.tA = c.c.k[0];
        return st;
    };
    if (FILE* f = fopen((outDir + "titan_swarm_start.txt").c_str(), "w")) {
        fprintf(f, "# swarm matcher's converged triples (before the chain closer)\nswarm_minutes %.2f\n", secs() / 60);
        for (size_t k = 0; k < conv.size(); k++) {
            TitanStart st = startOf(conv[k]);
            fprintf(f, "cand %zu t0 %.6f td %.6f t2 %.6f tm %.6f tA %.6f gapAB_km %.3f jumpAB_kms %.6f gapBC_km %.3f pass_alt_km %.1f\n", k, st.t0, st.td,
                    st.t2, st.tm, st.tA, conv[k].t.gA * 1e3, conv[k].t.dvA * 1e3, conv[k].t.gC * 1e3, (conv[k].b.k[4] - rE) * 1e3);
        }
        fclose(f);
    }
    for (size_t k = 0; k < conv.size(); k++)
        printf("  triple %zu: A-B %.1f km (middle push %.4f km/s), B-C %.1f km | leave %s | pass %s at %.1f km | arrive %s\n", k, conv[k].t.gA * 1e3,
               conv[k].t.dvA * 1e3, conv[k].t.gC * 1e3, dateOf(conv[k].a.k[0]).c_str(), dateOf(conv[k].b.k[0]).c_str(), (conv[k].b.k[4] - rE) * 1e3,
               dateOf(conv[k].c.k[0]).c_str());
    // Viewer paths (titan_swarm_paths.bin, merged into route_swarm.bin by --titan-timed): the kept paths flown
    // again on the CPU with all 29 bodies, points about every 1/1000 of the flight. Kinds: 0 A and B coarse,
    // 5 A and B zoom levels, 1 C coarse, 6 C zoom levels (the viewer dims them; C is drawn by default only
    // when it arrives within a day of the route's arrival, H shows all).
    {
        struct Job { St s; double tEnd; int kind; };
        std::vector<Job> jobs;
        auto addA = [&](const std::vector<SwarmPath>& v, int kind) { for (auto& p : v) jobs.push_back({ X.startA(p), C.td, kind }); };
        auto addB = [&](const std::vector<SwarmPath>& v, int kind) { for (auto& p : v) { jobs.push_back({ X.startB(p), C.td, kind }); jobs.push_back({ X.startB(p), C.tm, kind }); } };
        auto addC = [&](const std::vector<SwarmPath>& v, int kind) { for (auto& p : v) jobs.push_back({ X.startC(p), C.tm, kind }); };
        addA(keepA0, 0); addB(keepB0, 0); addC(keepC0, 1); addA(keepA1, 5); addB(keepB1, 5); addC(keepC1, 6);
        std::vector<std::vector<St>> tr(jobs.size());
        parallelFor((int)jobs.size(), [&](int i) {
            St s = jobs[i].s; double span = fabs(jobs[i].tEnd - s.t);
            fly(F, s, jobs[i].tEnd, X.eta, X.hMax, nullptr, &tr[i], span / 1000.0);
            if (tr[i].size() > SWARM_POINTS - 8) { std::vector<St> d; double st = (double)tr[i].size() / (SWARM_POINTS - 8);
                for (double k = 0; k < tr[i].size(); k += st) d.push_back(tr[i][(size_t)k]); d.push_back(tr[i].back()); tr[i].swap(d); }
        });
        if (FILE* f = fopen((outDir + "titan_swarm_paths.bin").c_str(), "wb")) {
            int n = (int)jobs.size(); fwrite(&n, sizeof(int), 1, f);
            for (size_t j = 0; j < jobs.size(); j++) {
                int kd = jobs[j].kind, c = (int)tr[j].size();
                fwrite(&kd, sizeof(int), 1, f); fwrite(&c, sizeof(int), 1, f);
                for (auto& a : tr[j]) { fwrite(&a.t, sizeof(double), 1, f); fwrite(&a.r, sizeof(double3), 1, f); }
            }
            fclose(f);
        }
        printf("  viewer: %zu swarm paths saved (titan_swarm_paths.bin)\n", jobs.size());
    }
    if (getenv("TS_STOP")) return 0;
    // Chain closer for each converged triple; keep the earliest arrival that fits the limits.
    int pick = -1; double pickT = 1e300; std::string pickDir;
    for (size_t k = 0; k < conv.size(); k++) {
        std::string d = outDir + "swarm_triple" + std::to_string(k) + "/";
        std::filesystem::create_directories(d);
        printf("\nChain closer from swarm triple %zu (log %srun.log):\n", k, d.c_str());
        TitanStart st = startOf(conv[k]);
        FILE* saved = nullptr; (void)saved;
        runTitanSeed(seedPath, ephPath, bodies, d, tp, &st);
        std::ifstream in(d + "titan_seed.txt"); std::string key; double v; double tA = 1e300; int fits = 0;
        std::string line;
        while (std::getline(in, line)) { std::istringstream ss(line); if (ss >> key >> v) { if (key == "tA") tA = v; if (key == "fits") fits = (int)v; } }
        printf("  triple %zu: %s, arrival %s\n", k, fits ? "fits the limits" : "does not fit the limits", dateOf(tA).c_str());
        if (fits && tA < pickT) { pickT = tA; pick = (int)k; pickDir = d; }
    }
    if (pick < 0) { printf("\nNo swarm triple closes within the limits.\n"); return 1; }
    std::filesystem::copy_file(pickDir + "titan_seed.txt", outDir + "titan_seed.txt", std::filesystem::copy_options::overwrite_existing);
    printf("\nSwarm search: triple %d gives the earliest arrival, %s (titan_seed.txt)\n", pick, dateOf(pickT).c_str());
    return 0;
}

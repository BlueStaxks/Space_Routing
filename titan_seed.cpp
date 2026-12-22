// --titan-seed: flies the route designer's Earth-loop route to Titan in the full force model and closes it.
// CPU, all 29 bodies exact (1.5PN) plus Saturn's flattening (J2) on the ship. Instant pushes.
// The unknowns and the joints are described in titan_chain.h. Damped Gauss-Newton with the least change;
// then the flight is made as short as the limits allow (shortest.h).
#include "titan_chain.h"
#include "shortest.h"
#include "parallel.h"
#include "solve.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <map>
#include <sstream>

namespace titan {

bool readDesignerSeed(const std::string& path, DesignerSeed& s) {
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

// ---------------------------------------------------------------------------------------------
// The chain
// ---------------------------------------------------------------------------------------------
void Chain::setOrbits(const World& w, const BodySet& bodies, const TitanParams& tp) {
    F = w.force.get();
    parkR = bodies.radius[kEarth] + tp.parkAltKm * 1e-3;
    muE = G_CONST * bodies.mass[kEarth]; muT = G_CONST * bodies.mass[kTitan]; muS = G_CONST * bodies.mass[kSaturn];
    rTitanOrbit = bodies.radius[kTitan] + tp.orbitAltKm * 1e-3;
}

St Chain::departure(const double* x, double* push) const {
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

St Chain::periapsis(int j, double t, double lon, double lat, double chi, double rp, double vp) const {
    St B = body(j, t);
    double3 p = dirOf(lon, lat), f1, f2; perp(p, f1, f2);
    double3 q = cos(chi) * f1 + sin(chi) * f2;
    St s; s.t = t; s.r = B.r + rp * p; s.v = B.v + vp * q; return s;
}

double Chain::titanPeriod(double t) const {
    const St T = body(kTitan, t), S = body(kSaturn, t);
    const double3 v = T.v - S.v;
    const double mu = muT + muS, a = 1 / (2 / norm(T.r - S.r) - dot(v, v) / mu);
    return 2 * kPi * sqrt(a * a * a / mu);
}

void Chain::residual(const double* x, double* r, Arcs& out, const Arcs* known, bool keepSteps) const {
    const St P = pass(x);
    struct Flown { St from; double tEnd; Arc Arcs::* arc; };
    const Flown flown[4] = { { departure(x, nullptr), td, &Arcs::a }, { P, td, &Arcs::bBack }, { P, tm, &Arcs::bOn }, { arrival(x), tm, &Arcs::c } };
    parallelFor(4, [&](int i) {
        const Flown& f = flown[i];
        out.*f.arc = flyArc(*F, f.from, f.tEnd, eta, hMax, known ? &(known->*f.arc) : nullptr, keepSteps);
    });
    const double3 d1 = out.a.to.r - out.bBack.to.r, d2 = out.bOn.to.r - out.c.to.r, d3 = 1e5 * (out.bOn.to.v - out.c.to.v);
    r[0] = d1.x; r[1] = d1.y; r[2] = d1.z; r[3] = d2.x; r[4] = d2.y; r[5] = d2.z; r[6] = d3.x; r[7] = d3.y; r[8] = d3.z;
}

namespace {

// Differences for the derivatives and typical sizes, of x[0-12] and then t0, td, t2, tA.
constexpr int kNX = 13, kNY = 17, kNJ = 9;
const double kDiff[kNY] = { 1e-7, 1e-7, 1e-7, 1e-4, 1e-6, 1e-6, 1e-6, 1e-4, 1e-7, 1e-6, 1e-6, 1e-6, 1e-7, 10, 10, 10, 10 };
const double kSize[kNY] = { 1e-3, 1e-3, 1e-3, 1, 0.01, 0.01, 0.01, 0.1, 1e-3, 0.01, 0.01, 0.01, 1e-3, 86400, 86400, 86400, 86400 };
double weighBySize(double a, int j) { return a * kSize[j] * kSize[j]; }
double halved(int times) { return ldexp(1.0, -times); }

// ---------------------------------------------------------------------------------------------
// The chain with free event times, for shortenFlight (tm held)
// ---------------------------------------------------------------------------------------------
struct FreeChain {
    static constexpr int NY = kNY, NJ = kNJ, NH = RouteLimits::N, iStart = 13, iEnd = 16;
    struct State {
        double y[NY];                             // x[0-12], t0, td, t2, tA
        double push, middle, brake, passAlt;      // Mm/s, Mm above the ground
        double r[NJ], h[NH];                      // joint misses (km); limits
        Chain::Arcs arcs;
    };
    const Chain& C; const RouteLimits& L; double earthR;

    static double size(int j) { return kSize[j]; }
    static const double* joints(const State& p) { return p.r; }
    static const double* limits(const State& p) { return p.h; }
    static double miss(const State& p) { return rms(p.r, NJ); }

    // known: any state near y (its arcs are used again).
    State at(const double* y, const State* known, bool keepSteps = true) const {
        Chain c = C; c.t0 = y[13]; c.td = y[14]; c.t2 = y[15]; c.tA = y[16];
        State p; std::copy(y, y + NY, p.y);
        c.residual(y, p.r, p.arcs, known ? &known->arcs : nullptr, keepSteps);
        for (double& a : p.r) a *= 1e3;
        c.departure(y, &p.push);
        p.middle = norm(p.arcs.bBack.to.v - p.arcs.a.to.v);
        p.brake = y[12] - sqrt(C.muT / C.rTitanOrbit);
        p.passAlt = y[7] - earthR;
        L.over(p.push, p.middle, p.brake, p.passAlt, y[13], y[16], p.h);
        return p;
    }
    State moved(const State& p, const double* y) const { return at(y, &p); }
    // Forward differences.
    void derivatives(const State& p, double* J) const {
        parallelFor(NY, [&](int j) {
            double y[NY]; std::copy(p.y, p.y + NY, y);
            y[j] += kDiff[j];
            const State q = at(y, &p, false);
            for (int i = 0; i < NJ; i++) J[i * NY + j] = (q.r[i] - p.r[i]) / kDiff[j];
            for (int i = 0; i < NH; i++) J[(NJ + i) * NY + j] = (q.h[i] - p.h[i]) / kDiff[j];
        });
    }
    // Newton on the joint misses only (least scaled change over the 17 values), until under 10 m: below this
    // the step-size changes of the finite differences dominate.
    // near: derivatives at a state near p, used as long as they bring the misses down fast (they save 17 flights).
    bool close(State& p, const double* near = nullptr) const {
        p = at(State(p).y, &p);
        for (int it = 0; it < 8; it++) {
            const double m0 = miss(p);
            if (m0 < 1e-2) return true;
            double J[(NJ + NH) * NY], g[NY];
            if (!near) derivatives(p, J);
            if (!leastChange(near ? near : J, NJ, NY, p.r, weighBySize, [](std::vector<double>& A) { for (int i = 0; i < NJ; i++) A[i * NJ + i] *= 1 + 1e-10; }, g)) return false;
            if (near) {
                double y[NY]; for (int j = 0; j < NY; j++) y[j] = p.y[j] + weighBySize(g[j], j);
                State q = at(y, &p);
                if (miss(q) < 0.2 * m0) p = std::move(q); else near = nullptr;
                it--;
                continue;
            }
            std::vector<State> tries(10);         // step lengths 1, 1/2 ... 1/512
            const int k = firstThatPasses((int)tries.size(), 2, [&](int k) {
                double y[NY]; for (int j = 0; j < NY; j++) y[j] = p.y[j] + weighBySize(halved(k) * g[j], j);
                tries[k] = at(y, &p);
                return miss(tries[k]) < m0;
            });
            if (k < 0) return false;
            p = std::move(tries[k]);
        }
        return miss(p) < 1e-2;
    }
};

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

// ---------------------------------------------------------------------------------------------
// The start and the first closing
// ---------------------------------------------------------------------------------------------
// x and C.tA, C.tm from the designer's v-inf values. The Titan end is found by a scan of Titan's phase
// (arrival time within half a Titan orbit) and of the arrival plane, so that the backward flight leaves
// Saturn along the designer's incoming v-inf, then by a fit of those 4 values and the time.
void startFromDesigner(const World& w, const BodySet& bodies, const DesignerSeed& sd, Chain& C, double* x, Log& log) {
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
    const double3 want = k2m * sd.saturnIn;
    const double tS = 30 * 86400.0;
    // v-inf at Saturn, 30 days before the arrival at tA with c = (lon, lat, chi, speed).
    auto vinfAt = [&](double tA, const double* c) {
        St s = fly(*C.F, C.periapsis(kTitan, tA, c[0], c[1], c[2], C.rTitanOrbit, c[3]), tA - tS, C.eta, C.hMax);
        St S = C.body(kSaturn, tA - tS);
        return incomingVinf(s.r - S.r, s.v - S.v, C.muS);
    };
    const int nT = 64, nChi = 8;
    auto scanTime = [&](int it) { return C.tA + (it - nT / 2) * (16.0 * 86400.0 / nT); };
    std::vector<double> miss(nT * nChi, 1e300);
    std::vector<std::array<double, 4>> cand(nT * nChi);
    parallelFor(nT * nChi, [&](int k) {
        const double tA = scanTime(k / nChi);
        St T = C.body(kTitan, tA), S = C.body(kSaturn, tA);
        double3 q = unit(T.v - S.v);                        // along Titan's motion
        double3 p0 = unit(T.r - S.r);                       // away from Saturn
        double rot = (k % nChi - nChi / 2) * 0.15;          // turn of the closest point about q
        double3 p = cos(rot) * p0 + sin(rot) * cross(q, p0);
        double lon, lat; anglesOf(p, lon, lat);
        double3 f1, f2; perp(p, f1, f2);
        double chi = atan2(dot(q, f2), dot(q, f1));
        double vrel = 6.45e-3;                              // a first guess of the speed relative to Titan (Mm/s)
        cand[k] = { lon, lat, chi, sqrt(vrel * vrel + 2 * C.muT / C.rTitanOrbit) };
        miss[k] = norm(vinfAt(tA, cand[k].data()) - want);
    });
    const int kb = (int)(std::min_element(miss.begin(), miss.end()) - miss.begin());
    double y[5] = { cand[kb][0], cand[kb][1], cand[kb][2], cand[kb][3], scanTime(kb / nChi) };
    log("  Titan phase scan: arrival %s, v-inf miss %.3f km/s\n", w.dateOf(y[4]).c_str(), miss[kb] * 1e3);
    // Refine (lon, lat, chi, vp, tA) by damped Gauss-Newton on the 3 v-inf components.
    const double hy[5] = { 1e-5, 1e-5, 1e-5, 1e-8, 60.0 };
    auto weigh = [&](double a, int j) { return a * hy[j] * hy[j] / (hy[0] * hy[0]); };
    struct Try { double y[5], r[3]; };
    auto residual = [&](Try& t) { double3 d = 1e3 * (vinfAt(t.y[4], t.y) - want); t.r[0] = d.x; t.r[1] = d.y; t.r[2] = d.z; };
    auto size = [](const double* r) { return sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]); };
    Try now; std::copy(y, y + 5, now.y); residual(now);
    for (int it = 0; it < 30; it++) {
        const double m0 = size(now.r);
        if (m0 < 1e-4) break;
        double J[3 * 5], g[5];
        parallelFor(5, [&](int j) {
            Try t = now; t.y[j] += hy[j]; residual(t);
            for (int i = 0; i < 3; i++) J[i * 5 + j] = (t.r[i] - now.r[i]) / hy[j];
        });
        if (!leastChange(J, 3, 5, now.r, weigh, [](std::vector<double>&) {}, g)) break;
        Try tries[8];
        const int k = firstThatPasses(8, 8, [&](int k) {
            for (int j = 0; j < 5; j++) tries[k].y[j] = now.y[j] + weigh(halved(k) * g[j], j);
            residual(tries[k]);
            return size(tries[k].r) < m0;
        });
        if (k >= 0) now = tries[k];
        log("    arrival fit %d: v-inf miss %.4f km/s, arrival %s\n", it, m0, w.dateOf(now.y[4]).c_str());
        if (k < 0) break;   // nothing lowers it any more
    }
    for (int i = 0; i < 4; i++) x[9 + i] = now.y[i];
    C.tA = now.y[4];
    C.tm = 0.5 * (C.t2 + C.tA);
}

// Damped Gauss-Newton, least scaled change (13 unknowns, 9 conditions, event times held), to 1 m.
void closeChain(const Chain& C, double* x, double earthR, Log& log) {
    struct Try { double x[kNX], r[kNJ]; Chain::Arcs arcs; };
    Try now; std::copy(x, x + kNX, now.x);
    C.residual(now.x, now.r, now.arcs);
    for (int it = 0; it < 40; it++) {
        const double m0 = rms(now.r, kNJ);
        double push; C.departure(now.x, &push);
        log("  close %2d: miss rms %.6g km | push %.3f km/s, pass alt %.1f km, Titan speed %.3f km/s\n", it, m0 * 1e3, push * 1e3,
            (now.x[7] - earthR) * 1e3, now.x[12] * 1e3);
        if (m0 < 1e-6) break;
        double J[kNJ * kNX], g[kNX];
        parallelFor(kNX, [&](int j) {
            Try t; std::copy(now.x, now.x + kNX, t.x);
            t.x[j] += kDiff[j]; C.residual(t.x, t.r, t.arcs, &now.arcs, false);
            for (int i = 0; i < kNJ; i++) J[i * kNX + j] = (t.r[i] - now.r[i]) / kDiff[j];
        });
        if (!leastChange(J, kNJ, kNX, now.r, weighBySize, [](std::vector<double>& A) { for (int i = 0; i < kNJ; i++) A[i * kNJ + i] *= 1 + 1e-9; }, g)) {
            log("  singular\n"); break;
        }
        std::vector<Try> tries(10);
        const int k = firstThatPasses((int)tries.size(), 4, [&](int k) {
            Try& t = tries[k];
            for (int j = 0; j < kNX; j++) t.x[j] = now.x[j] + weighBySize(halved(k) * g[j], j);
            C.residual(t.x, t.r, t.arcs, &now.arcs);
            return rms(t.r, kNJ) < m0;
        });
        if (k < 0) { log("  no step reduces the miss\n"); break; }
        now = std::move(tries[k]);
    }
    std::copy(now.x, now.x + kNX, x);
}

// The shortest flight within the limits, into x and C. False if nothing fits.
// Small steps do not reach every flight, so others are tried from changed starts:
// - The brake limit ties the arrival to a few hours of each Titan orbit (15.9 days). If the first try does not
//   fit, up to 3 orbits later; once one fits, one orbit earlier, and so on while that fits (thorough).
// - The flight time has a valley for many dates of the middle push, so dates every 50 days over the whole loop
//   from the departure to the Earth pass are tried, at each earlier arrival and at the final one (thorough).
// All of it with coasting steps of up to 11 hours, 4 times faster. They put the joints a few hundred km off, so
// the result is closed and shortened once more with the chain's own steps.
bool shortestSeed(const World& w, Chain& C, double* x, const RouteLimits& L, double earthR, bool thorough, Log& log) {
    using State = FreeChain::State;
    using Unknowns = std::array<double, kNY>;              // x[0-12], t0, td, t2, tA
    const double day = 86400;
    auto flight = [](const State& p) { return p.y[16] - p.y[13]; };
    auto unknowns = [](const State& p) { Unknowns y; std::copy(p.y, p.y + kNY, y.begin()); return y; };
    auto chainAt = [&](const Unknowns& y) { Chain c = C; c.t0 = y[13]; c.td = y[14]; c.t2 = y[15]; c.tA = y[16]; return c; };
    // The shortest flight from the unknowns y, into p. False if it does not fit the limits.
    auto attempt = [&](Unknowns y, State& p, Log& lg) {
        const Chain c = chainAt(y);
        closeChain(c, y.data(), earthR, lg);
        const FreeChain F{ c, L, earthR };
        p = F.at(y.data(), nullptr);
        if (!F.close(p)) { lg("  the joints do not close\n"); return false; }
        shortenFlight(F, p, 0.5, 60, &lg);
        const bool fits = excess(p.h) < 0.5;     // m/s, km, h: the timed burns are fitted to the limits themselves
        lg("  %s: flight %.3f days, leave %s, middle %s, arrive %s | push %.4f middle %.4f brake %.4f km/s, pass %.1f km\n",
           fits ? "fits" : "does not fit", flight(p) / day, w.dateOf(p.y[13]).c_str(), w.dateOf(p.y[14]).c_str(), w.dateOf(p.y[16]).c_str(),
           p.push * 1e3, p.middle * 1e3, p.brake * 1e3, p.passAlt * 1e3);
        return fits;
    };
    State best;
    const double orbit = C.titanPeriod(C.tA), ownSteps = C.hMax;
    C.hMax = 40960;
    Unknowns y; std::copy(x, x + kNX, y.begin());
    y[13] = C.t0; y[14] = C.td; y[15] = C.t2; y[16] = C.tA;
    bool any = attempt(y, best, log);
    for (int k = 1; !any && k <= 3; k++) {
        log("  arrival %d Titan orbit%s later:\n", k, k > 1 ? "s" : "");
        Unknowns later = y; later[16] += k * orbit;
        any = attempt(later, best, log);
    }
    if (!any) { C.hMax = ownSteps; return false; }
    // Middle-push dates over the whole loop, with the arrival moved by dArrive. True if a shorter flight was found.
    auto scan = [&](double dArrive) {
        std::vector<Unknowns> starts(1, unknowns(best));
        starts[0][16] += dArrive;
        { Log quiet(true); closeChain(chainAt(starts[0]), starts[0].data(), earthR, quiet); }
        for (int side : { -1, 1 }) {                       // each start from its neighbour, closed
            Unknowns s = starts[0];
            for (;;) {
                s[14] += side * 50 * day;
                if (s[14] < s[13] + 40 * day || s[14] > s[15] - 60 * day) break;
                Log quiet(true);
                closeChain(chainAt(s), s.data(), earthR, quiet);
                starts.push_back(s);
            }
        }
        const int n = (int)starts.size();
        const auto range = std::minmax_element(starts.begin(), starts.end(), [](const Unknowns& a, const Unknowns& b) { return a[14] < b[14]; });
        log("  %d dates of the middle push from %s to %s...\n", n, w.dateOf((*range.first)[14]).c_str(), w.dateOf((*range.second)[14]).c_str());
        std::vector<State> ends(n);
        std::vector<Log> logs(n, Log(true));
        std::vector<char> fits(n, 0);
        parallelFor(n, [&](int i) { fits[i] = attempt(starts[i], ends[i], logs[i]); });
        int pick = -1;
        for (int i = 0; i < n; i++) {
            log("  middle push from %s:\n%s", w.dateOf(starts[i][14]).c_str(), logs[i].text.c_str());
            if (fits[i] && flight(ends[i]) < flight(pick < 0 ? best : ends[pick])) pick = i;
        }
        if (pick < 0) return false;
        best = std::move(ends[pick]);
        log("  shortest so far: %.3f days\n", flight(best) / day);
        return true;
    };
    if (thorough) {
        bool scanned = false;                              // this arrival
        for (;; scanned = true) {
            log("\n  Arrival one Titan orbit earlier:\n");
            if (!scan(-orbit)) break;
        }
        if (!scanned) { log("\n  This arrival:\n"); scan(0); }
    }
    C.hMax = ownSteps;
    State own;
    log("\n  The shortest, with the chain's own steps:\n");
    if (attempt(unknowns(best), own, log)) best = std::move(own);
    std::copy(best.y, best.y + kNX, x);
    C.t0 = best.y[13]; C.td = best.y[14]; C.t2 = best.y[15]; C.tA = best.y[16];
    return true;
}

}  // namespace

SeedResult closeSeed(const World& w, const BodySet& bodies, const DesignerSeed& sd, const std::string& outDir, const TitanParams& tp,
                     const TitanStart* start, bool orbitsEarlier, Log& log) {
    const double earthR = bodies.radius[kEarth];
    Chain C; C.setOrbits(w, bodies, tp);
    if (start) { C.t0 = start->t0; C.td = start->td; C.t2 = start->t2; C.tm = start->tm; C.tA = start->tA; }
    else {
        C.t0 = w.timeOf(sd.jdLeave); C.td = w.timeOf(sd.jdMiddle); C.t2 = w.timeOf(sd.jdPass); C.tA = w.timeOf(sd.jdArrive);
        C.tm = 0.5 * (C.t2 + C.tA);
    }
    log("  leave %s\n  deep-space push %s\n  Earth pass %s\n  arrive %s\n", w.dateOf(C.t0).c_str(), w.dateOf(C.td).c_str(),
        w.dateOf(C.t2).c_str(), w.dateOf(C.tA).c_str());

    double x[kNX];
    if (start) {
        std::copy(start->x, start->x + kNX, x);
        log("  start: from the swarm matcher (not the designer's v-inf values)\n");
    } else startFromDesigner(w, bodies, sd, C, x, log);

    // The middle push loses nothing as a timed burn.
    RouteLimits lim(w, tp);
    double pushKms, brakeKms;
    instantLimits(bodies, tp, pushKms, brakeKms);
    lim.push = pushKms * 1e-3; lim.brake = brakeKms * 1e-3; lim.passAlt += 0.5e-3;
    log("\n  Limits for the instant pushes: push %.3f, middle %.3f, brake %.3f km/s, pass >= %.1f km\n", lim.push * 1e3, lim.middle * 1e3,
        lim.brake * 1e3, lim.passAlt * 1e3);
    SeedResult res;
    res.fits = shortestSeed(w, C, x, lim, earthR, orbitsEarlier, log);
    res.end = { {}, C.t0, C.td, C.t2, C.tm, C.tA };
    std::copy(x, x + kNX, res.end.x);
    if (!res.fits) {
        log("\nThe seed does not fit the limits.\n");
        remove((outDir + "titan_seed.txt").c_str());   // of an earlier run
        return res;
    }

    // ---- Report
    double r0[kNJ]; Chain::Arcs arcs;
    C.residual(x, r0, arcs);
    const St a = arcs.a.to;
    double push; C.departure(x, &push);
    const double3 dsm = arcs.bBack.to.v - a.v;
    const St P = C.pass(x), T = C.arrival(x);
    const double brake = x[12] - sqrt(C.muT / C.rTitanOrbit);
    log("\nSeed result (instant pushes, 29 bodies + Saturn J2):\n");
    log("  miss at the joints: rms %.3f m\n", rms(r0, kNJ) * 1e6);
    log("  leave     %s  push %.4f km/s (limit %g)\n", w.dateOf(C.t0).c_str(), push * 1e3, tp.pushKms);
    log("  middle    %s  push %.4f km/s (limit %g), %.3f AU from the Sun\n", w.dateOf(C.td).c_str(), norm(dsm) * 1e3, tp.middleKms,
        norm(a.r - C.body(kSun, C.td).r) / 149597.8707);
    log("  Earth     %s  closest %.1f km up (floor %g), %.3f km/s there, %.3f km/s far out\n", w.dateOf(C.t2).c_str(),
        (x[7] - earthR) * 1e3, tp.passMinKm, x[8] * 1e3, sqrt(x[8] * x[8] - 2 * C.muE / x[7]) * 1e3);
    log("  Titan     %s  brake %.4f km/s (limit %g) into a %.0f km circular orbit, %.2f days after the push\n", w.dateOf(C.tA).c_str(), brake * 1e3, tp.brakeKms,
        (C.rTitanOrbit - bodies.radius[kTitan]) * 1e3, res.flight() / 86400);
    // One straight flight from the push to Titan with the two pushes, no joints: how far the instant route
    // lands from the closest point the chain asked for (the sensitivity the later fine-tune must handle).
    {
        St s1 = a;
        s1.v = s1.v + dsm;
        St s2 = fly(*C.F, s1, C.t2, C.eta, C.hMax);
        St s3 = fly(*C.F, s2, C.tA, C.eta, C.hMax);
        log("  straight flight: at the Earth pass %.3f km from the chain's closest point; at Titan %.1f km from it, %.0f km from Titan's centre\n",
            norm(s2.r - P.r) * 1e3, norm(s3.r - T.r) * 1e3, norm(s3.r - C.body(kTitan, C.tA).r) * 1e3);
    }
    if (FILE* f = fopen((outDir + "titan_seed.txt").c_str(), "w")) {
        fprintf(f, "# --titan-seed result: unknowns x[13] and event times (s since frame 0)\n");
        fprintf(f, "t0 %.6f\ntd %.6f\nt2 %.6f\ntm %.6f\ntA %.6f\n", C.t0, C.td, C.t2, C.tm, C.tA);
        for (int i = 0; i < kNX; i++) fprintf(f, "x%d %.17g\n", i, x[i]);
        fprintf(f, "from_swarm %d\nfits %d\n", start ? 1 : 0, res.fits ? 1 : 0);
        fprintf(f, "push_kms %.6f\nmiddle_kms %.6f\nbrake_kms %.6f\npass_alt_km %.3f\nmiss_m %.3f\n", push * 1e3, norm(dsm) * 1e3, brake * 1e3,
                (x[7] - earthR) * 1e3, rms(r0, kNJ) * 1e6);
        fclose(f);
    }
    return res;
}

}  // namespace titan

void instantLimits(const BodySet& bodies, const TitanParams& tp, double& pushKms, double& brakeKms) {
    using namespace titan;
    const double acc = tp.engineAccelMs2 * 1e-6;           // Mm/s^2
    pushKms = 1e3 * instantPush(G_CONST * bodies.mass[kEarth], bodies.radius[kEarth] + tp.parkAltKm * 1e-3, tp.pushKms * 1e-3, acc);
    brakeKms = 1e3 * instantPush(G_CONST * bodies.mass[kTitan], bodies.radius[kTitan] + tp.orbitAltKm * 1e-3, tp.brakeKms * 1e-3, acc);
}

int runTitanSeed(const std::string& seedPath, const std::string& ephPath, const BodySet& bodies, const std::string& outDir, const TitanParams& tp) {
    using namespace titan;
    setvbuf(stdout, nullptr, _IONBF, 0);
    DesignerSeed sd;
    if (!readDesignerSeed(seedPath, sd)) return 1;
    auto w = loadWorld(ephPath, bodies);
    if (!w) return 1;
    printf("Seed %s on %s\n", seedPath.c_str(), ephPath.c_str());
    Log log;
    return closeSeed(*w, bodies, sd, outDir, tp, nullptr, true, log).fits ? 0 : 2;
}

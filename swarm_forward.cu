// Forward swarm: thread -> (theta, dv1) -> departure -> propagate -> crossing record.
#include "search.h"
#include <device_launch_parameters.h>
#include <chrono>
#include <cstdio>
#include <cmath>
#include <thread>
#include <unordered_set>
#include <algorithm>

static const double kPi = 3.14159265358979323846;

const char* pathStatusName(int s) {
    switch (s) {
    case PS_SPHERE: return "reached sphere";
    case PS_EARTH_CRASH: return "Earth crash";
    case PS_TARGET_CRASH: return "target crash";
    case PS_ESCAPE: return "escape";
    case PS_END_OF_DATA: return "end of data";
    case PS_FELL_BACK: return "fell back";
    case PS_TIME_LIMIT: return "time limit";
    default: return "other";
    }
}

Basis searchBasis(const Ephemeris& eph, const MissionConfig& cfg, int f0) {
    Basis B;
    eph.planeBasis(f0, cfg, B.U, B.V, B.n);
    B.planeTilt = (cfg.planeRule == 1 && !targetOrbitsOrigin(eph, cfg, f0)) ? 1 : 0;
    return B;
}

Basis arrivalBasis(const Ephemeris& eph, const MissionConfig& cfg, int f0) {
    if (targetOrbitsOrigin(eph, cfg, f0)) return searchBasis(eph, cfg, f0);
    FullEphem E = eph.hostFull();
    double3 pS, vS, pT, vT;
    fullFrameState(E, cfg.sunId, f0, pS, vS);
    fullFrameState(E, cfg.targetId, f0, pT, vT);
    Basis B;
    B.n = unit(cross(pT - pS, vT - vS));
    B.U = unit(pT - pS);
    B.V = cross(B.n, B.U);
    return B;
}

__global__ void forwardSwarmKernel(NavTable nav, MissionConfig cfg, Basis B, double3 earthP, double3 earthV,
                                   double vCirc, double t0, double tLimit,
                                   const double* theta, const double* dv1, const double* beta, int n,
                                   CrossingRecord* out, TraceSink trace) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    ShipForceNear f{ nav };
    ShipState s = departureState(B, earthP, earthV, cfg.parkingRadius, vCirc, t0, theta[i], dv1[i], beta[i]);
    CrossingRecord rec;
    TraceSink tr = trace;
    if (tr.pos) tr.slot = i;
    flyForward(f, cfg, s, tLimit, rec, tr);
    rec.k0 = theta[i]; rec.k1 = dv1[i]; rec.k2 = 0.0; rec.k3 = beta[i]; rec.dir = 0; rec.level = 0;
    out[i] = rec;
}

// One cell of the forward grid: its centre (the knobs flown) and its size in each dimension
// (0: not a dimension). Zoom levels split a cell into zoomFactor^d smaller ones.
struct FCell { double th, dv, be, dth, ddv, dbe; int level; };

// Does the target orbit the origin (Moon around Earth), or the Sun beside it (Mars)? The target is
// a satellite of the origin when it lies inside the origin's Hill sphere.
bool targetOrbitsOrigin(const Ephemeris& eph, const MissionConfig& cfg, int f0) {
    double3 e = eph.bodyPos(cfg.earthId, f0), t = eph.bodyPos(cfg.targetId, f0), sun = eph.bodyPos(cfg.sunId, f0);
    double hill = norm(e - sun) * cbrt(eph.mass[cfg.earthId] / (3 * eph.mass[cfg.sunId]));
    return norm(t - e) < hill;
}

// Level 1 when the target orbits the origin: 2-body conic around the origin vs the target's
// direction when the conic reaches the target's distance (the Moon swarm as it always was).
static void levelOneSatellite(const Ephemeris& eph, const MissionConfig& cfg, int f0, const Basis& B,
                              std::vector<FCell>& cells, long long& total) {
    double mu = G_CONST * eph.mass[cfg.earthId];
    double rp = cfg.parkingRadius;
    double vCirc = sqrt(mu / rp);
    double3 E0 = eph.bodyPos(cfg.earthId, f0), M0 = eph.bodyPos(cfg.targetId, f0);
    double rTarget = norm(M0 - E0) - cfg.targetSphereRadius;
    // Vis-viva minimum: apogee at rTarget.
    double vpMin = sqrt(2 * mu * rTarget / (rp * (rp + rTarget)));
    double dvLo = vpMin - vCirc - cfg.fwdDvBelowMin;
    total = 0;
    double dth = 2 * kPi / cfg.fwdThetaCount;
    for (double d = dvLo; d <= cfg.maxPushDv + 1e-12;) {
        double step = cfg.fwdDvStep0 * (1.0 + fmax(0.0, d - (vpMin - vCirc)) / cfg.fwdDvStepGrowth);
        double vp = vCirc + d;
        double eps = 0.5 * vp * vp - mu / rp;
        total += cfg.fwdThetaCount;
        double nu, tof;
        bool keep = true;
        if (eps < 0) {
            double a = -mu / (2 * eps), e = 1 - rp / a, ra = a * (1 + e);
            if (ra < rTarget - cfg.fwdPruneApogeeMargin) keep = false;
            double r = fmin(rTarget, ra);
            double p = a * (1 - e * e);
            double c = fmax(-1.0, fmin(1.0, (p / r - 1) / e));
            nu = acos(c);
            double Ea = 2 * atan(sqrt((1 - e) / (1 + e)) * tan(nu / 2));
            tof = (Ea - e * sin(Ea)) * sqrt(a * a * a / mu);
        } else {
            nu = kPi * 0.75; tof = 1.5 * 86400;   // never with dv <= 3.2 km/s; keep a wide window
        }
        if (keep) {
            int fa = f0 + (int)(tof / eph.dt);
            if (fa >= eph.numFrames) fa = eph.numFrames - 1;
            double3 m = eph.bodyPos(cfg.targetId, fa) - eph.bodyPos(cfg.earthId, fa);
            double phiMoon = atan2(dot(m, B.V), dot(m, B.U));
            for (int k = 0; k < cfg.fwdThetaCount; k++) {
                double t = 2 * kPi * k / cfg.fwdThetaCount;
                double gap = remainder(t + nu - phiMoon, 2 * kPi);
                if (fabs(gap) < cfg.fwdPruneAngle) cells.push_back({ t, d, 0.0, dth, step, 0.0, 1 });
            }
        }
        d += step;
    }
}

// Kepler: state after dt on a conic around a body of gravitational parameter mu (universal variables).
static void keplerStep(double3 r0, double3 v0, double dt, double mu, double3& r, double3& v) {
    double r0n = norm(r0), vr0 = dot(r0, v0) / r0n, alpha = 2 / r0n - dot(v0, v0) / mu;
    double sq = sqrt(mu), x = sq * fabs(alpha) * dt;
    if (fabs(alpha) < 1e-12) x = sq * dt / r0n;
    auto stumpff = [](double z, double& C, double& S) {
        if (z > 1e-6) { double q = sqrt(z); C = (1 - cos(q)) / z; S = (q - sin(q)) / (q * q * q); }
        else if (z < -1e-6) { double q = sqrt(-z); C = (cosh(q) - 1) / -z; S = (sinh(q) - q) / (q * q * q); }
        else { C = 0.5 - z / 24; S = 1.0 / 6 - z / 120; }
    };
    double C = 0.5, S = 1.0 / 6;
    for (int it = 0; it < 40; it++) {
        double z = alpha * x * x; stumpff(z, C, S);
        double F = r0n * vr0 / sq * x * x * C + (1 - alpha * r0n) * x * x * x * S + r0n * x - sq * dt;
        double dF = r0n * vr0 / sq * x * (1 - z * S) + (1 - alpha * r0n) * x * x * C + r0n;
        double dx = F / dF; x -= dx;
        if (fabs(dx) < 1e-10 * fmax(1.0, fabs(x))) break;
    }
    double z = alpha * x * x; stumpff(z, C, S);
    double f = 1 - x * x / r0n * C, g = dt - x * x * x / sq * S;
    r = f * r0 + g * v0;
    double rn = norm(r);
    double fd = sq / (rn * r0n) * (alpha * x * x * x * S - x), gd = 1 - x * x / rn * C;
    v = fd * r0 + gd * v0;
}

// Heliocentric targets: closest approach of the patched conic (hyperbola out of the origin, then a
// conic around the Sun from the origin's position with the hyperbolic excess) to the target's own
// 2-body orbit, sampled every 2 days. Returns a huge value for paths that do not escape the origin.
struct ConicPrune {
    double muE, muS, tMax;
    double3 E0, VE0;                     // origin, heliocentric
    std::vector<double3> targetAt;       // target position every 2 days from T0
    // Outgoing asymptote (unit) of the Earth hyperbola and the excess speed; false if bound.
    static bool asymptote(double muE, double3 r, double3 v, double3& a, double& vinf) {
        double rn = norm(r), eps = 0.5 * dot(v, v) - muE / rn;
        if (eps <= 0) return false;
        double3 h = cross(r, v);
        double3 ev = (1.0 / muE) * (cross(v, h) - (muE / rn) * r);
        double e = norm(ev);
        if (e <= 1) return false;
        double3 eh = (1.0 / e) * ev, q = unit(cross(h, eh));
        double c = -1.0 / e, sn = sqrt(1 - c * c);
        a = c * eh + sn * q; vinf = sqrt(2 * eps);
        return true;
    }
    // Ship's heliocentric conic position k*2 days after T0 (k >= 1); false if it does not escape Earth.
    bool track(const ShipState& s, std::vector<double3>& R) const {
        double3 a; double vinf;
        if (!asymptote(muE, s.r - E0, s.v - VE0, a, vinf)) return false;
        R.assign(targetAt.size(), E0);
        for (size_t k = 1; k < targetAt.size(); k++) { double3 V; keplerStep(E0, VE0 + vinf * a, k * 2 * 86400.0, muS, R[k], V); }
        return true;
    }
    double miss(const ShipState& s) const {
        double3 r = s.r - (E0), v = s.v - VE0;   // here E0 is still heliocentric; s is heliocentric too
        double rn = norm(r), eps = 0.5 * dot(v, v) - muE / rn;
        if (eps <= 0) return 1e300;
        double3 h = cross(r, v);
        double3 ev = (1.0 / muE) * (cross(v, h) - (muE / rn) * r);
        double e = norm(ev);
        if (e <= 1) return 1e300;
        double3 eh = (1.0 / e) * ev, q = unit(cross(h, eh));
        double c = -1.0 / e, sn = sqrt(1 - c * c);
        double3 a = c * eh + sn * q;     // outgoing asymptote
        double3 R0 = E0, V0 = VE0 + sqrt(2 * eps) * a;
        double best = 1e300;
        for (size_t k = 1; k < targetAt.size(); k++) {
            double3 R, V;
            keplerStep(R0, V0, k * 2 * 86400.0, muS, R, V);
            best = fmin(best, norm(R - targetAt[k]));
        }
        return best;
    }
};

static ConicPrune makeConicPrune(const Ephemeris& eph, const MissionConfig& cfg, int f0) {
    ConicPrune P;
    FullEphem E = eph.hostFull();
    double3 pS, vS, pE, vE, pT, vT;
    fullFrameState(E, cfg.sunId, f0, pS, vS);
    fullFrameState(E, cfg.earthId, f0, pE, vE);
    fullFrameState(E, cfg.targetId, f0, pT, vT);
    P.muE = G_CONST * eph.mass[cfg.earthId]; P.muS = G_CONST * eph.mass[cfg.sunId];
    P.tMax = cfg.maxFlightDays * 86400.0;
    // Everything relative to the Sun at T0 (the Sun's own drift over the flight is a few Gm at most;
    // the prune margin is 20 Gm).
    P.E0 = pE - pS; P.VE0 = vE - vS;
    int n = (int)(P.tMax / (2 * 86400.0)) + 1;
    P.targetAt.resize(n + 1);
    for (int k = 0; k <= n; k++) {
        double3 R, V;
        if (k == 0) R = pT - pS; else keplerStep(pT - pS, vT - vS, k * 2 * 86400.0, P.muS, R, V);
        P.targetAt[k] = R;
    }
    return P;
}

// Level 1 for a target beside the origin (Mars): every parking angle x push x tilt, pruned by the
// patched conic. Runs on all CPU threads but one.
static void levelOneHelio(const Ephemeris& eph, const MissionConfig& cfg, int f0, const Basis& B,
                          std::vector<FCell>& cells, long long& total) {
    double muE = G_CONST * eph.mass[cfg.earthId], muS = G_CONST * eph.mass[cfg.sunId];
    double rp = cfg.parkingRadius, vCirc = sqrt(muE / rp);
    // Lowest push: tangential Hohmann from the origin's distance to the target's nearest distance
    // from the Sun over the window, as hyperbolic excess, less fwdDvBelowMin.
    ConicPrune P = makeConicPrune(eph, cfg, f0);
    double rE = norm(P.E0), rT = 1e300;
    for (auto& t : P.targetAt) rT = fmin(rT, norm(t));
    double vinf = fabs(sqrt(muS / rE) * (sqrt(2 * rT / (rE + rT)) - 1));
    double dvLo = fmax(0.0, sqrt(vinf * vinf + 2 * muE / rp) - vCirc - cfg.fwdDvBelowMin);
    double dth = 2 * kPi / cfg.fwdThetaCount;
    std::vector<FCell> all;
    for (double d = dvLo; d <= cfg.maxPushDv + 1e-12; d += cfg.fwdDvStep0)
        for (double be = -cfg.fwdTiltHalf; be <= cfg.fwdTiltHalf + 1e-12; be += cfg.fwdTiltStep)
            for (int k = 0; k < cfg.fwdThetaCount; k++)
                all.push_back({ dth * k, d, be, dth, cfg.fwdDvStep0, cfg.fwdTiltStep, 1 });
    total = (long long)all.size();
    const NavFrame& F = eph.nav[f0];
    std::vector<char> keep(all.size(), 0);
    int nt = std::max(1, (int)std::thread::hardware_concurrency() - 1);
    std::vector<std::thread> pool;
    for (int w = 0; w < nt; w++)
        pool.emplace_back([&, w]() {
            for (size_t i = w; i < all.size(); i += nt) {
                ShipState s = departureState(B, F.p[NB_EARTH] - F.p[NB_SUN], F.v[NB_EARTH] - F.v[NB_SUN], rp, vCirc, 0.0,
                                             all[i].th, all[i].dv, all[i].be);
                keep[i] = P.miss(s) < cfg.fwdPruneMiss;
            }
        });
    for (auto& t : pool) t.join();
    for (size_t i = 0; i < all.size(); i++) if (keep[i]) cells.push_back(all[i]);
}

// Plane-tilt departure (targets beside the origin): (1) a push along the velocity from the tilted parking
// orbit leaves on an asymptote lying in that orbit's plane, and the plane's tilt to the base plane is the
// knob (2-body, exact); (2) how far the arrival moves per degree of plane tilt (patched conic), around
// the push angle that comes nearest the target at a 5.4 km/s push.
int checkPlaneTilt(const Ephemeris& eph, const MissionConfig& cfg, int f0, std::string& report) {
    const double deg = 180.0 / kPi;
    Basis B = searchBasis(eph, cfg, f0);
    char buf[1024];
    if (!B.planeTilt) { report = "plane tilt: the target orbits the origin, so the parking plane is not tilted (nothing to check)\n"; return 0; }
    double muE = G_CONST * eph.mass[cfg.earthId], rp = cfg.parkingRadius, vc = sqrt(muE / rp);
    double3 zero = make_double3(0, 0, 0);
    double worstOut = 0, worstTilt = 0;
    const double psis[8] = { -80, -30, -15, 0, 7, 15, 45, 89 };
    for (double pd : psis) for (int k = 0; k < 6; k++) for (double dv : { 3.6e-3, 5.4e-3 }) {
        double psi = pd / deg, th = k * kPi / 3 + 0.2;
        ShipState s = departureState(B, zero, zero, rp, vc, 0.0, th, dv, psi);
        Basis D; double tt; departureFrame(B, psi, D, tt);
        double3 a; double vinf;
        if (!ConicPrune::asymptote(muE, s.r, s.v, a, vinf)) continue;
        worstOut = fmax(worstOut, fabs(asin(fmax(-1.0, fmin(1.0, dot(a, D.n))))) * deg);
        worstTilt = fmax(worstTilt, fabs(acos(fmax(-1.0, fmin(1.0, dot(D.n, B.n)))) * deg - fabs(pd)));
    }
    bool pass = worstOut < 1e-9 && worstTilt < 1e-9;
    // Arrival shift per degree of tilt.
    MissionConfig cl = cfg;
    cl.maxFlightDays = fmax(cfg.maxFlightDays, 200.0);   // conics only: the ephemeris length does not matter
    ConicPrune P = makeConicPrune(eph, cl, f0);
    const NavFrame& F = eph.nav[f0];
    double3 eP = F.p[NB_EARTH] - F.p[NB_SUN], eV = F.v[NB_EARTH] - F.v[NB_SUN];
    double dv = 5.4e-3, bestTh = 0, bestMiss = 1e300, bestPsi = 0;
    for (int pi = -15; pi <= 15; pi++)
        for (int k = 0; k < 1440; k++) {
            double th = k * kPi / 720, m = P.miss(departureState(B, eP, eV, rp, vc, 0.0, th, dv, pi / deg));
            if (m < bestMiss) { bestMiss = m; bestTh = th; bestPsi = pi / deg; }
        }
    std::vector<double3> R0, Rp, Rm;
    P.track(departureState(B, eP, eV, rp, vc, 0.0, bestTh, dv, bestPsi), R0);
    P.track(departureState(B, eP, eV, rp, vc, 0.0, bestTh, dv, bestPsi + 1 / deg), Rp);
    P.track(departureState(B, eP, eV, rp, vc, 0.0, bestTh, dv, bestPsi - 1 / deg), Rm);
    size_t kBest = 1; double dBest = 1e300;
    for (size_t k = 1; k < R0.size(); k++) { double d = norm(R0[k] - P.targetAt[k]); if (d < dBest) { dBest = d; kBest = k; } }
    double shift = 0.5 * (norm(Rp[kBest] - R0[kBest]) + norm(Rm[kBest] - R0[kBest]));
    double3 a0, a1; double v0, v1;
    ShipState s0 = departureState(B, zero, zero, rp, vc, 0.0, bestTh, dv, bestPsi), s1 = departureState(B, zero, zero, rp, vc, 0.0, bestTh, dv, bestPsi + 1 / deg);
    ConicPrune::asymptote(muE, s0.r, s0.v, a0, v0); ConicPrune::asymptote(muE, s1.r, s1.v, a1, v1);
    double3 nE = B.n;
    snprintf(buf, sizeof(buf),
             "plane tilt (2-body): push along the velocity from the tilted parking orbit, 96 cases (tilt -80 to +89 deg):\n"
             "  asymptote out of the tilted plane %.2e deg, plane tilt vs knob %.2e deg  %s (limit 1e-9 deg)\n"
             "  arrival shift (patched conic, push 5.4 km/s, nearest at angle %.2f deg, tilt %+.0f deg, miss %.0f Mm at day %d):\n"
             "    per degree of plane tilt: %.0f Mm at %s; asymptote turns %.3f deg; asymptote %.3f deg out of Earth's orbit plane\n",
             worstOut, worstTilt, pass ? "PASS" : "FAIL", bestTh * deg, bestPsi * deg, bestMiss, (int)(2 * kBest),
             shift, targetName(cfg), acos(fmin(1.0, dot(a0, a1))) * deg, asin(fabs(dot(a0, nE))) * deg);
    report = buf;
    return pass ? 0 : 1;
}

static const int kBatch = 32768;   // keep each launch well under the Windows GPU watchdog

static void launchForward(Ephemeris& eph, const MissionConfig& cfg, int f0, const std::vector<double>& th,
                          const std::vector<double>& dv, const std::vector<double>& be, std::vector<CrossingRecord>& recs,
                          TraceSink trace) {
    NavTable nav = eph.deviceNav();
    Basis B = searchBasis(eph, cfg, f0);
    const NavFrame& F = eph.nav[f0];
    double vCirc = sqrt(G_CONST * eph.mass[cfg.earthId] / cfg.parkingRadius);
    double t0 = f0 * eph.dt, tLimit = t0 + cfg.maxFlightDays * 86400.0;
    int n = (int)th.size();
    recs.resize(n);
    if (n == 0) return;
    double *d_th, *d_dv, *d_be; CrossingRecord* d_out;
    cudaMalloc(&d_th, n * sizeof(double)); cudaMalloc(&d_dv, n * sizeof(double)); cudaMalloc(&d_be, n * sizeof(double));
    cudaMalloc(&d_out, n * sizeof(CrossingRecord));
    cudaMemcpy(d_th, th.data(), n * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(d_dv, dv.data(), n * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(d_be, be.data(), n * sizeof(double), cudaMemcpyHostToDevice);
    for (int off = 0; off < n; off += kBatch) {
        int m = std::min(kBatch, n - off);
        TraceSink tr = trace;
        if (tr.pos) { tr.pos += (size_t)off * tr.maxPts; tr.t += (size_t)off * tr.maxPts; tr.count += off; }
        forwardSwarmKernel<<<(m + 127) / 128, 128>>>(nav, cfg, B, F.p[NB_EARTH], F.v[NB_EARTH], vCirc, t0, tLimit,
                                                     d_th + off, d_dv + off, d_be + off, m, d_out + off, tr);
        cudaError_t err = cudaDeviceSynchronize();
        if (err != cudaSuccess) { printf("forward swarm: CUDA error %s\n", cudaGetErrorString(err)); break; }
    }
    cudaMemcpy(recs.data(), d_out, n * sizeof(CrossingRecord), cudaMemcpyDeviceToHost);
    cudaFree(d_th); cudaFree(d_dv); cudaFree(d_be); cudaFree(d_out);
}

static void flyCells(Ephemeris& eph, const MissionConfig& cfg, int f0, const std::vector<FCell>& cells,
                     std::vector<CrossingRecord>& recs) {
    std::vector<double> th, dv, be;
    for (auto& c : cells) { th.push_back(c.th); dv.push_back(c.dv); be.push_back(c.be); }
    launchForward(eph, cfg, f0, th, dv, be, recs, TraceSink{});
    for (size_t i = 0; i < recs.size(); i++) recs[i].level = cells[i].level;
}

// Quantised knobs, to fly no cell twice.
static long long cellKey(const FCell& c) {
    long long a = llround(remainder(c.th, 2 * kPi) * 1e7), b = llround(c.dv * 1e9), d = llround(c.be * 1e7);
    return (a * 1000003LL + b) * 1000033LL + d;
}

// The universal forward swarm. Level 1 covers everything (every parking angle, every push up to the
// limit, every tilt); each further level splits the cells whose paths came nearest the target
// (all cells under a miss distance that shrinks with the level, so the whole ridge of arrival dates
// is followed, not one point), and first flies the same-level neighbours of those cells that were
// never flown (this extends the grid wherever the near cells touch its edge). It stops when
// fwdNeedHits paths have entered the target sphere. The Moon needs level 1 only.
void runForwardSwarm(Ephemeris& eph, const MissionConfig& cfg, int f0, SwarmResult& out) {
    auto t0 = std::chrono::steady_clock::now();
    Basis B = searchBasis(eph, cfg, f0);
    out = SwarmResult();
    std::vector<FCell> cells;
    long long total = 0;
    if (targetOrbitsOrigin(eph, cfg, f0)) levelOneSatellite(eph, cfg, f0, B, cells, total);
    else levelOneHelio(eph, cfg, f0, B, cells, total);
    out.pruned = total - (long long)cells.size();
    std::unordered_set<long long> flown;
    std::vector<FCell> allCells;
    std::vector<CrossingRecord> all;
    auto fly = [&](std::vector<FCell>& batch) {
        std::vector<FCell> todo;
        for (auto& c : batch) if (flown.insert(cellKey(c)).second) todo.push_back(c);
        std::vector<CrossingRecord> recs;
        flyCells(eph, cfg, f0, todo, recs);
        for (size_t i = 0; i < recs.size(); i++) {
            all.push_back(recs[i]); allCells.push_back(todo[i]);
            out.statusCount[recs[i].status]++;
            out.steps += recs[i].steps;
            if (recs[i].status == PS_SPHERE) out.hits.push_back(recs[i]);
        }
        out.launched += (long long)todo.size();
        return todo.size();
    };
    fly(cells);
    double thr = cfg.fwdZoomMiss1;
    const int z = std::max(2, cfg.zoomFactor);
    for (int level = 1; level < cfg.fwdMaxLevels && (int)out.hits.size() < cfg.fwdNeedHits; level++) {
        // Cells of this level that came near (closest first, at most zoomMaxCells).
        auto nearCells = [&]() {
            std::vector<int> idx;
            for (int i = 0; i < (int)all.size(); i++)
                if (allCells[i].level == level && all[i].dMin < thr && allCells[i].dv <= cfg.maxPushDv + 1e-12) idx.push_back(i);
            std::sort(idx.begin(), idx.end(), [&](int a, int b) { return all[a].dMin < all[b].dMin; });
            if ((int)idx.size() > cfg.zoomMaxCells) idx.resize(cfg.zoomMaxCells);
            return idx;
        };
        // Same-level neighbours not yet flown (grid edges, pruned gaps), until no new near cell appears.
        for (int pass = 0; pass < 6; pass++) {
            std::vector<FCell> nb;
            for (int i : nearCells()) {
                const FCell& c = allCells[i];
                for (int a = -1; a <= 1; a++) for (int b = -1; b <= 1; b++) for (int d = -1; d <= 1; d++) {
                    if ((a == 0 && b == 0 && d == 0) || (c.ddv == 0 && b) || (c.dbe == 0 && d)) continue;
                    FCell n = c;
                    n.th = c.th + a * c.dth; n.dv = c.dv + b * c.ddv; n.be = c.be + d * c.dbe;
                    if (n.dv < 0 || n.dv > cfg.maxPushDv + 1e-12 || fabs(n.be) > 0.5 * kPi) continue;
                    nb.push_back(n);
                }
            }
            size_t before = all.size();
            if (fly(nb) == 0) break;
            bool newNear = false;
            for (size_t i = before; i < all.size(); i++) if (all[i].dMin < thr) newNear = true;
            if (!newNear) break;
        }
        // Split the near cells.
        std::vector<FCell> kids;
        for (int i : nearCells()) {
            const FCell& c = allCells[i];
            int hb = c.ddv > 0 ? 1 : 0, hd = c.dbe > 0 ? 1 : 0;
            for (int a = -1; a <= 1; a++) for (int b = -hb; b <= hb; b++) for (int d = -hd; d <= hd; d++) {
                FCell k = c;
                k.dth = c.dth / z; k.ddv = c.ddv / z; k.dbe = c.dbe / z; k.level = level + 1;
                k.th = c.th + a * k.dth; k.dv = c.dv + b * k.ddv; k.be = c.be + d * k.dbe;
                if (k.dv < 0 || k.dv > cfg.maxPushDv + 1e-12) continue;
                kids.push_back(k);
            }
        }
        if (kids.empty()) break;
        fly(kids);
        thr /= z;
        out.levels = level + 1;
    }
    out.allRecords = all;
    out.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

std::vector<TracedPath> traceForward(Ephemeris& eph, const MissionConfig& cfg, int f0, const std::vector<CrossingRecord>& recs) {
    std::vector<double> th, dv, be;
    for (auto& r : recs) { th.push_back(r.k0); dv.push_back(r.k1); be.push_back(r.k3); }
    int n = (int)th.size(), P = cfg.tracePoints;
    std::vector<TracedPath> paths(n);
    if (n == 0) return paths;
    TraceSink tr; tr.maxPts = P;
    cudaMalloc(&tr.pos, (size_t)n * P * sizeof(double3)); cudaMalloc(&tr.t, (size_t)n * P * sizeof(double));
    cudaMalloc(&tr.count, n * sizeof(int)); cudaMemset(tr.count, 0, n * sizeof(int));
    std::vector<CrossingRecord> dummy;
    launchForward(eph, cfg, f0, th, dv, be, dummy, tr);
    std::vector<double3> pos((size_t)n * P); std::vector<double> t((size_t)n * P); std::vector<int> cnt(n);
    cudaMemcpy(pos.data(), tr.pos, pos.size() * sizeof(double3), cudaMemcpyDeviceToHost);
    cudaMemcpy(t.data(), tr.t, t.size() * sizeof(double), cudaMemcpyDeviceToHost);
    cudaMemcpy(cnt.data(), tr.count, n * sizeof(int), cudaMemcpyDeviceToHost);
    cudaFree(tr.pos); cudaFree(tr.t); cudaFree(tr.count);
    for (int i = 0; i < n; i++) {
        paths[i].pos.assign(pos.begin() + (size_t)i * P, pos.begin() + (size_t)i * P + cnt[i]);
        paths[i].t.assign(t.begin() + (size_t)i * P, t.begin() + (size_t)i * P + cnt[i]);
    }
    return paths;
}

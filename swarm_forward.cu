// Forward swarm: thread -> (theta, dv1) -> departure -> propagate -> crossing record.
#include "search.h"
#include <device_launch_parameters.h>
#include <chrono>
#include <cstdio>
#include <cmath>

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
    return B;
}

__global__ void forwardSwarmKernel(NavTable nav, MissionConfig cfg, Basis B, double3 earthP, double3 earthV,
                                   double vCirc, double t0, double tLimit,
                                   const double* theta, const double* dv1, int n,
                                   CrossingRecord* out, TraceSink trace) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    ShipForceNear f{ nav };
    ShipState s = departureState(B, earthP, earthV, cfg.parkingRadius, vCirc, t0, theta[i], dv1[i], 0.0);
    CrossingRecord rec;
    TraceSink tr = trace;
    if (tr.pos) tr.slot = i;
    flyForward(f, cfg, s, tLimit, rec, tr);
    rec.k0 = theta[i]; rec.k1 = dv1[i]; rec.k2 = 0.0; rec.dir = 0;
    out[i] = rec;
}

// Analytic pre-launch pruning: 2-body conic around Earth vs the Moon's direction when the
// conic reaches the Moon's distance. Returns the kept (theta, dv1) pairs in grid order.
static void buildForwardKnobs(const Ephemeris& eph, const MissionConfig& cfg, int f0, const Basis& B,
                              std::vector<double>& th, std::vector<double>& dv, long long& total) {
    double mu = G_CONST * eph.mass[cfg.earthId];
    double rp = cfg.parkingRadius;
    double vCirc = sqrt(mu / rp);
    double3 E0 = eph.bodyPos(cfg.earthId, f0), M0 = eph.bodyPos(cfg.targetId, f0);
    double rTarget = norm(M0 - E0) - cfg.targetSphereRadius;
    // Vis-viva minimum: apogee at rTarget.
    double vpMin = sqrt(2 * mu * rTarget / (rp * (rp + rTarget)));
    double dvLo = vpMin - vCirc - cfg.fwdDvBelowMin;
    total = 0;
    for (double d = dvLo; d <= cfg.maxPushDv + 1e-12;
         d += cfg.fwdDvStep0 * (1.0 + fmax(0.0, d - (vpMin - vCirc)) / cfg.fwdDvStepGrowth)) {
        double vp = vCirc + d;
        double eps = 0.5 * vp * vp - mu / rp;
        total += cfg.fwdThetaCount;
        double nu, tof;
        if (eps < 0) {
            double a = -mu / (2 * eps), e = 1 - rp / a, ra = a * (1 + e);
            if (ra < rTarget - cfg.fwdPruneApogeeMargin) continue;
            double r = fmin(rTarget, ra);
            double p = a * (1 - e * e);
            double c = fmax(-1.0, fmin(1.0, (p / r - 1) / e));
            nu = acos(c);
            double Ea = 2 * atan(sqrt((1 - e) / (1 + e)) * tan(nu / 2));
            tof = (Ea - e * sin(Ea)) * sqrt(a * a * a / mu);
        } else {
            nu = kPi * 0.75; tof = 1.5 * 86400;   // never with dv <= 3.2 km/s; keep a wide window
        }
        int fa = f0 + (int)(tof / eph.dt);
        if (fa >= eph.numFrames) fa = eph.numFrames - 1;
        double3 m = eph.bodyPos(cfg.targetId, fa) - eph.bodyPos(cfg.earthId, fa);
        double phiMoon = atan2(dot(m, B.V), dot(m, B.U));
        for (int k = 0; k < cfg.fwdThetaCount; k++) {
            double t = 2 * kPi * k / cfg.fwdThetaCount;
            double gap = remainder(t + nu - phiMoon, 2 * kPi);
            if (fabs(gap) < cfg.fwdPruneAngle) { th.push_back(t); dv.push_back(d); }
        }
    }
}

static const int kBatch = 32768;   // keep each launch well under the Windows GPU watchdog

static void launchForward(Ephemeris& eph, const MissionConfig& cfg, int f0, const std::vector<double>& th,
                          const std::vector<double>& dv, std::vector<CrossingRecord>& recs,
                          TraceSink trace) {
    NavTable nav = eph.deviceNav();
    Basis B = searchBasis(eph, cfg, f0);
    const NavFrame& F = eph.nav[f0];
    double vCirc = sqrt(G_CONST * eph.mass[cfg.earthId] / cfg.parkingRadius);
    double t0 = f0 * eph.dt, tLimit = t0 + cfg.maxFlightDays * 86400.0;
    int n = (int)th.size();
    recs.resize(n);
    double *d_th, *d_dv; CrossingRecord* d_out;
    cudaMalloc(&d_th, n * sizeof(double)); cudaMalloc(&d_dv, n * sizeof(double));
    cudaMalloc(&d_out, n * sizeof(CrossingRecord));
    cudaMemcpy(d_th, th.data(), n * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(d_dv, dv.data(), n * sizeof(double), cudaMemcpyHostToDevice);
    for (int off = 0; off < n; off += kBatch) {
        int m = std::min(kBatch, n - off);
        TraceSink tr = trace;
        if (tr.pos) { tr.pos += (size_t)off * tr.maxPts; tr.t += (size_t)off * tr.maxPts; tr.count += off; }
        forwardSwarmKernel<<<(m + 127) / 128, 128>>>(nav, cfg, B, F.p[NB_EARTH], F.v[NB_EARTH], vCirc, t0, tLimit,
                                                     d_th + off, d_dv + off, m, d_out + off, tr);
        cudaError_t err = cudaDeviceSynchronize();
        if (err != cudaSuccess) { printf("forward swarm: CUDA error %s\n", cudaGetErrorString(err)); break; }
    }
    cudaMemcpy(recs.data(), d_out, n * sizeof(CrossingRecord), cudaMemcpyDeviceToHost);
    cudaFree(d_th); cudaFree(d_dv); cudaFree(d_out);
}

void runForwardSwarm(Ephemeris& eph, const MissionConfig& cfg, int f0, SwarmResult& out) {
    auto t0 = std::chrono::steady_clock::now();
    Basis B = searchBasis(eph, cfg, f0);
    std::vector<double> th, dv;
    long long total = 0;
    buildForwardKnobs(eph, cfg, f0, B, th, dv, total);
    std::vector<CrossingRecord> recs;
    launchForward(eph, cfg, f0, th, dv, recs, TraceSink{});
    out = SwarmResult();
    out.launched = (long long)th.size();
    out.pruned = total - out.launched;
    for (auto& r : recs) {
        out.statusCount[r.status]++;
        out.steps += r.steps;
        if (r.status == PS_SPHERE) out.hits.push_back(r);
    }
    out.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

std::vector<TracedPath> traceForward(Ephemeris& eph, const MissionConfig& cfg, int f0, const std::vector<CrossingRecord>& recs) {
    std::vector<double> th, dv;
    for (auto& r : recs) { th.push_back(r.k0); dv.push_back(r.k1); }
    int n = (int)th.size(), P = cfg.tracePoints;
    std::vector<TracedPath> paths(n);
    if (n == 0) return paths;
    TraceSink tr; tr.maxPts = P;
    cudaMalloc(&tr.pos, (size_t)n * P * sizeof(double3)); cudaMalloc(&tr.t, (size_t)n * P * sizeof(double));
    cudaMalloc(&tr.count, n * sizeof(int)); cudaMemset(tr.count, 0, n * sizeof(int));
    std::vector<CrossingRecord> dummy;
    launchForward(eph, cfg, f0, th, dv, dummy, tr);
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

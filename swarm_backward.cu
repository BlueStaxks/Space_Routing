#include <algorithm>
// Backward swarm: thread -> (t2, theta2, dv2, dir) -> lunar orbit state -> propagate back -> crossing record.
#include "search.h"
#include <device_launch_parameters.h>
#include <chrono>
#include <cstdio>
#include <cmath>

static const double kPi = 3.14159265358979323846;
static const int kBatch = 65536;   // keep each launch well under the Windows GPU watchdog

struct BackwardGrid {
    int nT2, nTheta, nDv;
    int f2First, f2Step;      // arrival frames
    double dvMin, dvStep;
    HD long long size() const { return (long long)nT2 * nTheta * nDv * 2; }
    HD void knobs(long long i, int& f2, double& th, double& dv, int& dir) const {
        dir = (i & 1) ? -1 : 1; i >>= 1;
        int k = (int)(i % nDv); i /= nDv;
        int j = (int)(i % nTheta); i /= nTheta;
        f2 = f2First + (int)i * f2Step;
        th = 2 * 3.14159265358979323846 * j / nTheta;
        dv = dvMin + k * dvStep;
    }
};

static BackwardGrid makeGrid(const Ephemeris& eph, const MissionConfig& cfg, int f0) {
    BackwardGrid g;
    g.f2Step = (int)lround(cfg.bwdT2StepHours * 3600 / eph.dt);
    g.f2First = f0 + (int)lround(cfg.bwdT2FirstHours * 3600 / eph.dt);
    int f2Last = eph.numFrames - 1 - (int)lround(cfg.reserveAfterArrivalHours * 3600 / eph.dt);
    g.nT2 = f2Last >= g.f2First ? (f2Last - g.f2First) / g.f2Step + 1 : 0;
    g.nTheta = (int)cfg.bwdThetaCount;
    g.dvMin = cfg.bwdDvMin; g.dvStep = cfg.bwdDvStep;
    g.nDv = (int)floor((cfg.maxBrakeDv - cfg.bwdDvMin) / cfg.bwdDvStep + 1e-9) + 1;
    return g;
}

__global__ void backwardSwarmKernel(NavTable nav, MissionConfig cfg, Basis B, BackwardGrid g, double vCircMoon,
                                    double tFloor, long long offset, int n,
                                    CrossingRecord* hits, int* hitCount, int hitCap,
                                    unsigned long long* statusCount, unsigned long long* stepCount) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int f2, dir; double th, dv;
    g.knobs(offset + i, f2, th, dv, dir);
    const NavFrame& F = nav.frames[f2];
    ShipForceNear f{ nav };
    ShipState s = arrivalState(B, F.p[nav.target], F.v[nav.target], cfg.targetOrbitRadius, vCircMoon, f2 * nav.dt, th, dv, dir);
    CrossingRecord rec;
    flyBackward(f, cfg, s, tFloor, rec, TraceSink{}, nullptr);
    rec.k0 = f2 * nav.dt; rec.k1 = th; rec.k2 = dv; rec.dir = dir;
    atomicAdd(&statusCount[rec.status], 1ULL);
    atomicAdd(stepCount, (unsigned long long)rec.steps);
    if (rec.status == PS_SPHERE) {
        int k = atomicAdd(hitCount, 1);
        if (k < hitCap) hits[k] = rec;
    }
}

void runBackwardSwarm(Ephemeris& eph, const MissionConfig& cfg, int f0, SwarmResult& out) {
    auto t0 = std::chrono::steady_clock::now();
    out = SwarmResult();
    NavTable nav = eph.deviceNav();
    Basis B = searchBasis(eph, cfg, f0);
    BackwardGrid g = makeGrid(eph, cfg, f0);
    long long total = g.size();
    out.launched = total;
    if (total == 0) return;
    double vCircMoon = sqrt(G_CONST * eph.mass[cfg.targetId] / cfg.targetOrbitRadius);
    int hitCap = (int)std::min<long long>(total, 20000000LL);
    CrossingRecord* d_hits; int* d_hitCount; unsigned long long *d_status, *d_steps;
    cudaMalloc(&d_hits, (size_t)hitCap * sizeof(CrossingRecord));
    cudaMalloc(&d_hitCount, sizeof(int)); cudaMemset(d_hitCount, 0, sizeof(int));
    cudaMalloc(&d_status, 16 * sizeof(unsigned long long)); cudaMemset(d_status, 0, 16 * sizeof(unsigned long long));
    cudaMalloc(&d_steps, sizeof(unsigned long long)); cudaMemset(d_steps, 0, sizeof(unsigned long long));
    for (long long off = 0; off < total; off += kBatch) {
        int m = (int)std::min<long long>(kBatch, total - off);
        backwardSwarmKernel<<<(m + 127) / 128, 128>>>(nav, cfg, B, g, vCircMoon, f0 * eph.dt, off, m,
                                                      d_hits, d_hitCount, hitCap, d_status, d_steps);
        cudaError_t err = cudaDeviceSynchronize();
        if (err != cudaSuccess) { printf("backward swarm: CUDA error %s\n", cudaGetErrorString(err)); break; }
    }
    int nHits = 0;
    cudaMemcpy(&nHits, d_hitCount, sizeof(int), cudaMemcpyDeviceToHost);
    nHits = std::min(nHits, hitCap);
    out.hits.resize(nHits);
    cudaMemcpy(out.hits.data(), d_hits, (size_t)nHits * sizeof(CrossingRecord), cudaMemcpyDeviceToHost);
    if (cfg.lunarDir != 0)   // only the chosen lunar orbit direction
        out.hits.erase(std::remove_if(out.hits.begin(), out.hits.end(),
                                      [&](const CrossingRecord& h) { return h.dir != cfg.lunarDir; }), out.hits.end());
    unsigned long long st[16], steps;
    cudaMemcpy(st, d_status, sizeof(st), cudaMemcpyDeviceToHost);
    cudaMemcpy(&steps, d_steps, sizeof(steps), cudaMemcpyDeviceToHost);
    for (int k = 0; k < 16; k++) out.statusCount[k] = (long long)st[k];
    out.steps = (long long)steps;
    cudaFree(d_hits); cudaFree(d_hitCount); cudaFree(d_status); cudaFree(d_steps);
    out.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

__global__ void traceBackwardKernel(NavTable nav, MissionConfig cfg, Basis B, double vCircMoon, double tFloor,
                                    const CrossingRecord* in, int n, TraceSink trace) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    CrossingRecord r = in[i];
    int f2 = (int)lround(r.k0 / nav.dt);
    const NavFrame& F = nav.frames[f2];
    ShipForceNear f{ nav };
    ShipState s = arrivalState(B, F.p[nav.target], F.v[nav.target], cfg.targetOrbitRadius, vCircMoon, r.k0, r.k1, r.k2, r.dir);
    TraceSink tr = trace; tr.slot = i;
    CrossingRecord rec;
    flyBackward(f, cfg, s, tFloor, rec, tr, nullptr);
}

std::vector<TracedPath> traceBackward(Ephemeris& eph, const MissionConfig& cfg, int f0, const std::vector<CrossingRecord>& recs) {
    int n = (int)recs.size(), P = cfg.tracePoints;
    std::vector<TracedPath> paths(n);
    if (n == 0) return paths;
    NavTable nav = eph.deviceNav();
    Basis B = searchBasis(eph, cfg, f0);
    double vCircMoon = sqrt(G_CONST * eph.mass[cfg.targetId] / cfg.targetOrbitRadius);
    TraceSink tr; tr.maxPts = P;
    CrossingRecord* d_in;
    cudaMalloc(&d_in, n * sizeof(CrossingRecord));
    cudaMemcpy(d_in, recs.data(), n * sizeof(CrossingRecord), cudaMemcpyHostToDevice);
    cudaMalloc(&tr.pos, (size_t)n * P * sizeof(double3)); cudaMalloc(&tr.t, (size_t)n * P * sizeof(double));
    cudaMalloc(&tr.count, n * sizeof(int)); cudaMemset(tr.count, 0, n * sizeof(int));
    traceBackwardKernel<<<(n + 127) / 128, 128>>>(nav, cfg, B, vCircMoon, f0 * eph.dt, d_in, n, tr);
    cudaDeviceSynchronize();
    std::vector<double3> pos((size_t)n * P); std::vector<double> t((size_t)n * P); std::vector<int> cnt(n);
    cudaMemcpy(pos.data(), tr.pos, pos.size() * sizeof(double3), cudaMemcpyDeviceToHost);
    cudaMemcpy(t.data(), tr.t, t.size() * sizeof(double), cudaMemcpyDeviceToHost);
    cudaMemcpy(cnt.data(), tr.count, n * sizeof(int), cudaMemcpyDeviceToHost);
    cudaFree(tr.pos); cudaFree(tr.t); cudaFree(tr.count); cudaFree(d_in);
    for (int i = 0; i < n; i++) {
        paths[i].pos.assign(pos.begin() + (size_t)i * P, pos.begin() + (size_t)i * P + cnt[i]);
        paths[i].t.assign(t.begin() + (size_t)i * P, t.begin() + (size_t)i * P + cnt[i]);
    }
    return paths;
}

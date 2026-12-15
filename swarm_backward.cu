// Backward swarm: thread -> (t2, theta2, dv2, tilt, dir) -> target orbit state -> propagate back
// (time reversed) -> crossing record on the target sphere. Level 1 is a regular grid enumerated on
// the GPU; zoom levels fly explicit cell lists around the cells whose crossings came nearest the
// forward swarm's crossings (position, velocity and time on the sphere).
#include "search.h"
#include <device_launch_parameters.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cmath>
#include <unordered_map>
#include <unordered_set>

static const double kPi = 3.14159265358979323846;
static const int kBatch = 65536;   // keep each launch well under the Windows GPU watchdog

struct BackwardGrid {
    int nT2, nTheta, nDv, nGamma;
    int f2First, f2Step;      // arrival frames
    double dvMin, dvStep, gammaMin, gammaStep;
    HD long long size() const { return (long long)nT2 * nTheta * nDv * nGamma * 2; }
    HD void knobs(long long i, int& f2, double& th, double& dv, double& ga, int& dir) const {
        dir = (i & 1) ? -1 : 1; i >>= 1;
        int k = (int)(i % nDv); i /= nDv;
        int j = (int)(i % nTheta); i /= nTheta;
        int q = (int)(i % nGamma); i /= nGamma;
        f2 = f2First + (int)i * f2Step;
        th = 2 * 3.14159265358979323846 * j / nTheta;
        dv = dvMin + k * dvStep;
        ga = gammaMin + q * gammaStep;
    }
};

static BackwardGrid makeGrid(const Ephemeris& eph, const MissionConfig& cfg, int f0) {
    BackwardGrid g;
    g.f2Step = std::max(1, (int)lround(cfg.bwdT2StepHours * 3600 / eph.dt));
    g.f2First = f0 + (int)lround(cfg.bwdT2FirstHours * 3600 / eph.dt);
    int f2Last = eph.numFrames - 1 - (int)lround(cfg.reserveAfterArrivalHours * 3600 / eph.dt);
    f2Last = std::min(f2Last, f0 + (int)lround(cfg.maxFlightDays * 86400 / eph.dt));
    g.nT2 = f2Last >= g.f2First ? (f2Last - g.f2First) / g.f2Step + 1 : 0;
    g.nTheta = (int)cfg.bwdThetaCount;
    g.dvMin = cfg.bwdDvMin; g.dvStep = cfg.bwdDvStep;
    g.nDv = (int)floor((cfg.maxBrakeDv - cfg.bwdDvMin) / cfg.bwdDvStep + 1e-9) + 1;
    if (cfg.bwdTiltStep > 0) {
        g.nGamma = 2 * (int)floor(cfg.bwdTiltHalf / cfg.bwdTiltStep + 1e-9) + 1;
        g.gammaStep = cfg.bwdTiltStep; g.gammaMin = -(g.nGamma / 2) * cfg.bwdTiltStep;
    } else { g.nGamma = 1; g.gammaStep = 0; g.gammaMin = 0; }
    return g;
}

HD inline ShipState backwardStart(const NavTable& nav, const MissionConfig& cfg, const Basis& B, double vCirc,
                                  double t2, double th, double dv, double ga, int dir) {
    NearState n = navSample(nav, t2);   // frame-aligned t2 gives the stored frame exactly
    return arrivalState(B, n.p[nav.target], n.v[nav.target], cfg.targetOrbitRadius, vCirc, t2, th, dv, dir, ga);
}

__global__ void backwardSwarmKernel(NavTable nav, MissionConfig cfg, Basis B, BackwardGrid g, double vCirc,
                                    double tFloor, long long offset, int n,
                                    CrossingRecord* hits, int* hitCount, int hitCap,
                                    unsigned long long* statusCount, unsigned long long* stepCount) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int f2, dir; double th, dv, ga;
    g.knobs(offset + i, f2, th, dv, ga, dir);
    ShipForceNear f{ nav };
    ShipState s = backwardStart(nav, cfg, B, vCirc, f2 * nav.dt, th, dv, ga, dir);
    CrossingRecord rec;
    flyBackward(f, cfg, s, tFloor, rec, TraceSink{}, nullptr);
    rec.k0 = f2 * nav.dt; rec.k1 = th; rec.k2 = dv; rec.k3 = ga; rec.dir = dir; rec.level = 1;
    atomicAdd(&statusCount[rec.status], 1ULL);
    atomicAdd(stepCount, (unsigned long long)rec.steps);
    if (rec.status == PS_SPHERE) {
        int k = atomicAdd(hitCount, 1);
        if (k < hitCap) hits[k] = rec;
    }
}

// One zoom cell: knobs and sizes (0: not a dimension).
struct BCell { double t2, th, dv, ga, dt2, dth, ddv, dga; int dir, level; };

__global__ void backwardCellKernel(NavTable nav, MissionConfig cfg, Basis B, double vCirc, double tFloor,
                                   const BCell* cells, int n, CrossingRecord* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    BCell c = cells[i];
    ShipForceNear f{ nav };
    ShipState s = backwardStart(nav, cfg, B, vCirc, c.t2, c.th, c.dv, c.ga, c.dir);
    CrossingRecord rec;
    flyBackward(f, cfg, s, tFloor, rec, TraceSink{}, nullptr);
    rec.k0 = c.t2; rec.k1 = c.th; rec.k2 = c.dv; rec.k3 = c.ga; rec.dir = c.dir; rec.level = c.level;
    out[i] = rec;
}

static double vCircTarget(const Ephemeris& eph, const MissionConfig& cfg) {
    return sqrt(G_CONST * eph.mass[cfg.targetId] / cfg.targetOrbitRadius);
}

// Nearest forward crossing to a backward one, in units of the scales (max over position, velocity, time).
struct ForwardIndex {
    double cell;
    std::unordered_map<long long, std::vector<int>> grid;
    const std::vector<CrossingRecord>* hits;
    static long long key(int a, int b, int c) { return ((long long)(a + 100000) * 200003LL + (b + 100000)) * 200003LL + (c + 100000); }
    void build(const std::vector<CrossingRecord>& h, double c) {
        hits = &h; cell = c; grid.clear();
        for (int i = 0; i < (int)h.size(); i++)
            grid[key((int)floor(h[i].rho.x / cell), (int)floor(h[i].rho.y / cell), (int)floor(h[i].rho.z / cell))].push_back(i);
    }
    double score(const CrossingRecord& b, double sPos, double sVel, double sTime) const {
        int a0 = (int)floor(b.rho.x / cell), b0 = (int)floor(b.rho.y / cell), c0 = (int)floor(b.rho.z / cell);
        double best = 1e300;
        for (int a = -1; a <= 1; a++) for (int bb = -1; bb <= 1; bb++) for (int c = -1; c <= 1; c++) {
            auto it = grid.find(key(a0 + a, b0 + bb, c0 + c));
            if (it == grid.end()) continue;
            for (int i : it->second) {
                const CrossingRecord& f = (*hits)[i];
                double s = fmax(norm(f.rho - b.rho) / sPos, fmax(norm(f.rhoDot - b.rhoDot) / sVel, fabs(f.t - b.t) / sTime));
                best = fmin(best, s);
            }
        }
        return best;
    }
};

static long long bKey(const BCell& c) {
    long long a = llround(c.t2), b = llround(remainder(c.th, 2 * kPi) * 1e7), d = llround(c.dv * 1e9), e = llround(c.ga * 1e7);
    return (((a * 1000003LL + b) * 1000033LL + d) * 1000037LL + e) * 3 + (c.dir + 1);
}

void runBackwardSwarm(Ephemeris& eph, const MissionConfig& cfg, int f0, SwarmResult& out, const SwarmResult* fwd) {
    auto t0 = std::chrono::steady_clock::now();
    out = SwarmResult();
    NavTable nav = eph.deviceNav();
    Basis B = arrivalBasis(eph, cfg, f0);
    BackwardGrid g = makeGrid(eph, cfg, f0);
    long long total = g.size();
    out.launched = total;
    if (total == 0) return;
    double vCirc = vCircTarget(eph, cfg);
    double tFloor = f0 * eph.dt;
    int hitCap = (int)std::min<long long>(total, 20000000LL);
    CrossingRecord* d_hits; int* d_hitCount; unsigned long long *d_status, *d_steps;
    cudaMalloc(&d_hits, (size_t)hitCap * sizeof(CrossingRecord));
    cudaMalloc(&d_hitCount, sizeof(int)); cudaMemset(d_hitCount, 0, sizeof(int));
    cudaMalloc(&d_status, 16 * sizeof(unsigned long long)); cudaMemset(d_status, 0, 16 * sizeof(unsigned long long));
    cudaMalloc(&d_steps, sizeof(unsigned long long)); cudaMemset(d_steps, 0, sizeof(unsigned long long));
    for (long long off = 0; off < total; off += kBatch) {
        int m = (int)std::min<long long>(kBatch, total - off);
        backwardSwarmKernel<<<(m + 127) / 128, 128>>>(nav, cfg, B, g, vCirc, tFloor, off, m,
                                                      d_hits, d_hitCount, hitCap, d_status, d_steps);
        cudaError_t err = cudaDeviceSynchronize();
        if (err != cudaSuccess) { printf("backward swarm: CUDA error %s\n", cudaGetErrorString(err)); break; }
    }
    int nHits = 0;
    cudaMemcpy(&nHits, d_hitCount, sizeof(int), cudaMemcpyDeviceToHost);
    nHits = std::min(nHits, hitCap);
    out.hits.resize(nHits);
    cudaMemcpy(out.hits.data(), d_hits, (size_t)nHits * sizeof(CrossingRecord), cudaMemcpyDeviceToHost);
    unsigned long long st[16], steps;
    cudaMemcpy(st, d_status, sizeof(st), cudaMemcpyDeviceToHost);
    cudaMemcpy(&steps, d_steps, sizeof(steps), cudaMemcpyDeviceToHost);
    for (int k = 0; k < 16; k++) out.statusCount[k] = (long long)st[k];
    out.steps = (long long)steps;
    cudaFree(d_hits); cudaFree(d_hitCount); cudaFree(d_status); cudaFree(d_steps);

    // Zoom, aimed at the forward crossings, until the matcher has its seeds within tolerance.
    auto enough = [&]() {
        if (!fwd || fwd->hits.empty()) return true;
        MatchResult m = matchSwarms(eph, cfg, f0, *fwd, out, cfg.matchKeepSeeds, 0);
        return (int)m.seeds.size() >= std::min(cfg.matchKeepSeeds, 8);
    };
    const int z = std::max(2, cfg.zoomFactor);
    double sPos = cfg.bwdZoomPos, sVel = cfg.bwdZoomVel, sTime = cfg.bwdZoomTime;
    std::unordered_set<long long> flown;
    std::vector<BCell> hitCells;   // cell of each hit (level 1 cells rebuilt from their knobs)
    for (auto& h : out.hits)
        hitCells.push_back({ h.k0, h.k1, h.k2, h.k3, g.f2Step * eph.dt, 2 * kPi / g.nTheta, g.dvStep, g.gammaStep, h.dir, 1 });
    auto inGrid1 = [&](const BCell& c) {
        double f = (c.t2 / eph.dt - g.f2First) / g.f2Step;
        double q = g.gammaStep > 0 ? (c.ga - g.gammaMin) / g.gammaStep : 0;
        double k = (c.dv - g.dvMin) / g.dvStep;
        return c.level == 1 && f > -1e-6 && f < g.nT2 - 1 + 1e-6 && q > -1e-6 && q < g.nGamma - 1 + 1e-6 && k > -1e-6 && k < g.nDv - 1 + 1e-6;
    };
    BCell* d_cells = nullptr; CrossingRecord* d_out = nullptr; int cap = 0;
    auto fly = [&](std::vector<BCell>& batch) {
        std::vector<BCell> todo;
        for (auto& c : batch) {
            if (c.dv < 0 || c.dv > cfg.maxBrakeDv + 1e-12 || c.t2 <= tFloor || c.t2 > eph.numFrames * eph.dt - cfg.reserveAfterArrivalHours * 3600) continue;
            if (inGrid1(c)) continue;
            if (flown.insert(bKey(c)).second) todo.push_back(c);
        }
        int n = (int)todo.size();
        if (n == 0) return 0;
        if (n > cap) {
            cudaFree(d_cells); cudaFree(d_out); cap = n;
            cudaMalloc(&d_cells, cap * sizeof(BCell)); cudaMalloc(&d_out, cap * sizeof(CrossingRecord));
        }
        cudaMemcpy(d_cells, todo.data(), n * sizeof(BCell), cudaMemcpyHostToDevice);
        for (int off = 0; off < n; off += kBatch) {
            int m = std::min(kBatch, n - off);
            backwardCellKernel<<<(m + 127) / 128, 128>>>(nav, cfg, B, vCirc, tFloor, d_cells + off, m, d_out + off);
            cudaError_t err = cudaDeviceSynchronize();
            if (err != cudaSuccess) { printf("backward zoom: CUDA error %s\n", cudaGetErrorString(err)); break; }
        }
        std::vector<CrossingRecord> recs(n);
        cudaMemcpy(recs.data(), d_out, n * sizeof(CrossingRecord), cudaMemcpyDeviceToHost);
        for (int i = 0; i < n; i++) {
            out.statusCount[recs[i].status]++;
            out.steps += recs[i].steps;
            if (recs[i].status == PS_SPHERE) { out.hits.push_back(recs[i]); hitCells.push_back(todo[i]); }
        }
        out.launched += n;
        return n;
    };
    ForwardIndex fi;
    if (fwd && !fwd->hits.empty()) fi.build(fwd->hits, sPos);
    for (int level = 1; level < cfg.bwdMaxLevels && !enough(); level++) {
        auto nearCells = [&]() {
            std::vector<std::pair<double, int>> sc;
            for (int i = 0; i < (int)out.hits.size(); i++)
                if (hitCells[i].level == level) {
                    double s = fi.score(out.hits[i], sPos, sVel, sTime);
                    if (s < 1.0) sc.push_back({ s, i });
                }
            std::sort(sc.begin(), sc.end());
            if ((int)sc.size() > cfg.zoomMaxCells) sc.resize(cfg.zoomMaxCells);
            std::vector<int> idx; for (auto& p : sc) idx.push_back(p.second);
            return idx;
        };
        // Same-level neighbours never flown (grid edges in arrival time and tilt).
        for (int pass = 0; pass < 4; pass++) {
            std::vector<BCell> nb;
            for (int i : nearCells()) {
                const BCell& c = hitCells[i];
                for (int a = -1; a <= 1; a++) for (int b = -1; b <= 1; b++) for (int d = -1; d <= 1; d++) for (int e = -1; e <= 1; e++) {
                    if ((!a && !b && !d && !e) || (c.dga == 0 && e)) continue;
                    BCell k = c;
                    k.t2 += a * c.dt2; k.th += b * c.dth; k.dv += d * c.ddv; k.ga += e * c.dga;
                    nb.push_back(k);
                }
            }
            if (fly(nb) == 0) break;
        }
        std::vector<BCell> kids;
        for (int i : nearCells()) {
            const BCell& c = hitCells[i];
            int he = c.dga > 0 ? 1 : 0;
            for (int a = -1; a <= 1; a++) for (int b = -1; b <= 1; b++) for (int d = -1; d <= 1; d++) for (int e = -he; e <= he; e++) {
                BCell k = c;
                k.dt2 /= z; k.dth /= z; k.ddv /= z; k.dga /= z; k.level = level + 1;
                k.t2 += a * k.dt2; k.th += b * k.dth; k.dv += d * k.ddv; k.ga += e * k.dga;
                kids.push_back(k);
            }
        }
        if (kids.empty()) break;
        fly(kids);
        sPos /= z; sVel /= z; sTime /= z;
        out.levels = level + 1;
    }
    cudaFree(d_cells); cudaFree(d_out);
    if (cfg.lunarDir != 0)   // only the chosen orbit direction
        out.hits.erase(std::remove_if(out.hits.begin(), out.hits.end(),
                                      [&](const CrossingRecord& h) { return h.dir != cfg.lunarDir; }), out.hits.end());
    out.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

__global__ void traceBackwardKernel(NavTable nav, MissionConfig cfg, Basis B, double vCirc, double tFloor,
                                    const CrossingRecord* in, int n, TraceSink trace) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    CrossingRecord r = in[i];
    ShipForceNear f{ nav };
    ShipState s = backwardStart(nav, cfg, B, vCirc, r.k0, r.k1, r.k2, r.k3, r.dir);
    TraceSink tr = trace; tr.slot = i;
    CrossingRecord rec;
    flyBackward(f, cfg, s, tFloor, rec, tr, nullptr);
}

std::vector<TracedPath> traceBackward(Ephemeris& eph, const MissionConfig& cfg, int f0, const std::vector<CrossingRecord>& recs) {
    int n = (int)recs.size(), P = cfg.tracePoints;
    std::vector<TracedPath> paths(n);
    if (n == 0) return paths;
    NavTable nav = eph.deviceNav();
    Basis B = arrivalBasis(eph, cfg, f0);
    double vCirc = vCircTarget(eph, cfg);
    TraceSink tr; tr.maxPts = P;
    CrossingRecord* d_in;
    cudaMalloc(&d_in, n * sizeof(CrossingRecord));
    cudaMemcpy(d_in, recs.data(), n * sizeof(CrossingRecord), cudaMemcpyHostToDevice);
    cudaMalloc(&tr.pos, (size_t)n * P * sizeof(double3)); cudaMalloc(&tr.t, (size_t)n * P * sizeof(double));
    cudaMalloc(&tr.count, n * sizeof(int)); cudaMemset(tr.count, 0, n * sizeof(int));
    traceBackwardKernel<<<(n + 127) / 128, 128>>>(nav, cfg, B, vCirc, f0 * eph.dt, d_in, n, tr);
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

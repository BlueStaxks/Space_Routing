// Backward swarm: thread -> (t2, theta2, dv2, tilt, dir) -> target orbit state -> propagate back
// (time reversed) -> crossing record on the target sphere. Level 1 is a regular grid enumerated on
// the GPU; zoom levels fly explicit cell lists around the cells whose crossings came nearest the
// forward swarm's crossings (position, velocity and time on the sphere).
#include "search.h"
#include "gpu_batches.cuh"
#include "parallel.h"
#include <device_launch_parameters.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cmath>
#include <unordered_set>

static const int kWarpsPerSm = 8;   // per launch

struct BackwardGrid {
    int nT2, nTheta, nDv, nGamma;
    int f2First, f2Step;      // arrival frames
    double dvMin, dvStep, gammaMin, gammaStep;
    HD long long size() const { return (long long)nT2 * nTheta * nDv * nGamma * 2; }
    // Path i. The brake speed decides how long a path flies, so it changes slowest: neighbours finish
    // together. Fastest brake (shortest flight) first.
    HD void knobs(long long i, int& f2, double& th, double& dv, double& ga, int& dir) const {
        int j = (int)(i % nTheta); i /= nTheta;
        int q = (int)(i % nGamma); i /= nGamma;
        f2 = f2First + (int)(i % nT2) * f2Step; i /= nT2;
        dir = (i & 1) ? -1 : 1; i >>= 1;
        int k = nDv - 1 - (int)i;
        th = 2 * kPi * j / nTheta;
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
                                    double tFloor, long long first, int n, CrossingRecord* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int f2, dir; double th, dv, ga;
    g.knobs(first + i, f2, th, dv, ga, dir);
    ShipForceNear f{ nav };
    ShipState s = backwardStart(nav, cfg, B, vCirc, f2 * nav.dt, th, dv, ga, dir);
    CrossingRecord rec;
    flyBackward(f, cfg, s, tFloor, rec, TraceSink{}, nullptr);
    rec.k0 = f2 * nav.dt; rec.k1 = th; rec.k2 = dv; rec.k3 = ga; rec.dir = dir; rec.level = 1;
    out[i] = rec;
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
    double cell = 1;
    int lo[3] = {}, n[3] = {};                       // cells in use, plus an empty border
    std::vector<std::vector<CrossingRecord>> grid;
    int cellOf(double x) const { return (int)floor(x / cell); }
    void build(const std::vector<CrossingRecord>& h, double c) {
        cell = c; grid.clear();
        if (h.empty()) return;
        int hi[3];
        for (size_t i = 0; i < h.size(); i++) {
            const int k[3] = { cellOf(h[i].rho.x), cellOf(h[i].rho.y), cellOf(h[i].rho.z) };
            for (int a = 0; a < 3; a++) { lo[a] = i ? std::min(lo[a], k[a]) : k[a]; hi[a] = i ? std::max(hi[a], k[a]) : k[a]; }
        }
        for (int a = 0; a < 3; a++) { lo[a]--; n[a] = hi[a] + 2 - lo[a]; }
        grid.resize((size_t)n[0] * n[1] * n[2]);
        for (const CrossingRecord& r : h) grid[at(cellOf(r.rho.x) - lo[0], cellOf(r.rho.y) - lo[1], cellOf(r.rho.z) - lo[2])].push_back(r);
    }
    size_t at(int a, int b, int c) const { return ((size_t)a * n[1] + b) * n[2] + c; }
    // The score of b's nearest partner, or 1 if none is nearer than 1.
    double score(const CrossingRecord& b, double sPos, double sVel, double sTime) const {
        const int k[3] = { cellOf(b.rho.x) - lo[0], cellOf(b.rho.y) - lo[1], cellOf(b.rho.z) - lo[2] };
        double best = 1.0;
        for (int x = std::max(0, k[0] - 1); x <= std::min(n[0] - 1, k[0] + 1); x++)
            for (int y = std::max(0, k[1] - 1); y <= std::min(n[1] - 1, k[1] + 1); y++)
                for (int z = std::max(0, k[2] - 1); z <= std::min(n[2] - 1, k[2] + 1); z++)
                    for (const CrossingRecord& f : grid[at(x, y, z)]) {
                        const double time = fabs(f.t - b.t) / sTime;
                        if (time >= best) continue;
                        const double pos = norm(f.rho - b.rho) / sPos;
                        if (pos >= best) continue;
                        best = fmin(best, fmax(pos, fmax(norm(f.rhoDot - b.rhoDot) / sVel, time)));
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
    // Counts a batch and keeps the paths that reached the sphere.
    auto take = [&](const CrossingRecord* r, int n) {
        for (int i = 0; i < n; i++) {
            out.statusCount[r[i].status]++;
            out.steps += r[i].steps;
            if (r[i].status == PS_SPHERE) out.hits.push_back(r[i]);
        }
    };
    out.hits.reserve((size_t)total);
    flyBatches("backward swarm", total, kWarpsPerSm, [&](long long first, int n, CrossingRecord* d_out) {
        backwardSwarmKernel<<<warps(n), kWarp>>>(nav, cfg, B, g, vCirc, tFloor, first, n, d_out);
    }, [&](long long, int n, const CrossingRecord* r) { take(r, n); });

    // Zoom, aimed at the forward crossings, until the matcher has its seeds within tolerance.
    std::shared_ptr<MatchResult> match;
    auto enough = [&]() {
        if (!fwd || fwd->hits.empty()) return true;
        match = std::make_shared<MatchResult>(matchSwarms(eph, cfg, f0, *fwd, out, cfg.matchKeepSeeds, 0));
        return (int)match->seeds.size() >= std::min(cfg.matchKeepSeeds, 8);
    };
    const int z = std::max(2, cfg.zoomFactor);
    double sPos = cfg.bwdZoomPos, sVel = cfg.bwdZoomVel, sTime = cfg.bwdZoomTime;
    std::unordered_set<long long> flown;
    // The cell of each hit: level 1 from its knobs, then the zoom levels'.
    const size_t gridHits = out.hits.size();
    std::vector<BCell> zoomed;
    auto cellOf = [&](size_t i) {
        if (i >= gridHits) return zoomed[i - gridHits];
        const CrossingRecord& h = out.hits[i];
        return BCell{ h.k0, h.k1, h.k2, h.k3, g.f2Step * eph.dt, 2 * kPi / g.nTheta, g.dvStep, g.gammaStep, h.dir, 1 };
    };
    auto inGrid1 = [&](const BCell& c) {
        double f = (c.t2 / eph.dt - g.f2First) / g.f2Step;
        double q = g.gammaStep > 0 ? (c.ga - g.gammaMin) / g.gammaStep : 0;
        double k = (c.dv - g.dvMin) / g.dvStep;
        return c.level == 1 && f > -1e-6 && f < g.nT2 - 1 + 1e-6 && q > -1e-6 && q < g.nGamma - 1 + 1e-6 && k > -1e-6 && k < g.nDv - 1 + 1e-6;
    };
    auto fly = [&](std::vector<BCell>& batch) {
        std::vector<BCell> todo;
        for (auto& c : batch) {
            if (c.dv < 0 || c.dv > cfg.maxBrakeDv + 1e-12 || c.t2 <= tFloor || c.t2 > eph.numFrames * eph.dt - cfg.reserveAfterArrivalHours * 3600) continue;
            if (inGrid1(c)) continue;
            if (flown.insert(bKey(c)).second) todo.push_back(c);
        }
        const int n = (int)todo.size();
        if (n == 0) return 0;
        DeviceCopy<BCell> cells(todo.data(), n);
        flyBatches("backward zoom", n, kWarpsPerSm, [&](long long first, int m, CrossingRecord* d_out) {
            backwardCellKernel<<<warps(m), kWarp>>>(nav, cfg, B, vCirc, tFloor, cells.p + first, m, d_out);
        }, [&](long long first, int m, const CrossingRecord* r) {
            take(r, m);
            for (int i = 0; i < m; i++) if (r[i].status == PS_SPHERE) zoomed.push_back(todo[first + i]);
        });
        out.launched += n;
        match.reset();
        return n;
    };
    ForwardIndex fi;
    if (fwd) fi.build(fwd->hits, sPos);
    std::vector<double> score;       // of every hit, on this level's scales (1: not near, or another level's)
    for (int level = 1; level < cfg.bwdMaxLevels && !enough(); level++) {
        score.clear();
        auto nearCells = [&]() {
            const size_t known = score.size();
            score.resize(out.hits.size(), 1.0);
            parallelBlocks(out.hits.size() - known, 4096, [&](size_t from, size_t to) {
                for (size_t i = known + from; i < known + to; i++)
                    if (out.hits[i].level == level) score[i] = fi.score(out.hits[i], sPos, sVel, sTime);
            });
            std::vector<std::pair<double, int>> sc;
            for (size_t i = 0; i < score.size(); i++) if (score[i] < 1.0) sc.push_back({ score[i], (int)i });
            std::sort(sc.begin(), sc.end());
            if ((int)sc.size() > cfg.zoomMaxCells) sc.resize(cfg.zoomMaxCells);
            std::vector<BCell> cells;
            for (auto& p : sc) cells.push_back(cellOf(p.second));
            return cells;
        };
        // Same-level neighbours never flown (grid edges in arrival time and tilt).
        for (int pass = 0; pass < 4; pass++) {
            std::vector<BCell> nb;
            for (const BCell& c : nearCells()) {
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
        for (const BCell& c : nearCells()) {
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
    if (cfg.lunarDir != 0) {   // only the chosen orbit direction
        match.reset();
        out.hits.erase(std::remove_if(out.hits.begin(), out.hits.end(),
                                      [&](const CrossingRecord& h) { return h.dir != cfg.lunarDir; }), out.hits.end());
    }
    if (match && !match->seeds.empty()) out.match = match;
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
    const int n = (int)recs.size();
    if (n == 0) return {};
    TraceBuffers trace(n, cfg.tracePoints);
    DeviceCopy<CrossingRecord> in(recs.data(), n);
    traceBackwardKernel<<<warps(n), kWarp>>>(eph.deviceNav(), cfg, arrivalBasis(eph, cfg, f0), vCircTarget(eph, cfg), f0 * eph.dt, in.p, n, trace.sink);
    cudaDeviceSynchronize();
    return trace.paths();
}

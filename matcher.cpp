// Hash-grid matching of forward and backward sphere crossings (CPU).
#include "search.h"
#include "parallel.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>


struct Feature { double phi, vr, vt, t, z, vz; };

static Feature features(const CrossingRecord& r, const Basis& B) {
    Feature f;
    double x = dot(r.rho, B.U), y = dot(r.rho, B.V);
    f.phi = atan2(y, x);
    double3 radial = unit(x * B.U + y * B.V);
    double3 along = cross(B.n, radial);
    f.vr = dot(r.rhoDot, radial);
    f.vt = dot(r.rhoDot, along);
    f.t = r.t;
    f.z = dot(r.rho, B.n);
    f.vz = dot(r.rhoDot, B.n);
    return f;
}

static std::vector<Feature> featuresOf(const std::vector<CrossingRecord>& hits, const Basis& B) {
    std::vector<Feature> f(hits.size());
    parallelBlocks(hits.size(), 65536, [&](size_t from, size_t to) { for (size_t i = from; i < to; i++) f[i] = features(hits[i], B); });
    return f;
}

struct Cells {
    double cPhi, cV, cT;
    int nPhi;
    void key(const Feature& f, int k[4]) const {
        k[0] = (int)floor((f.phi + kPi) / cPhi);
        if (k[0] >= nPhi) k[0] = nPhi - 1;
        k[1] = (int)floor(f.vr / cV);
        k[2] = (int)floor(f.vt / cV);
        k[3] = (int)floor(f.t / cT);
    }
    static uint64_t pack(int a, int b, int c, int d) {
        return ((uint64_t)(uint16_t)a << 48) | ((uint64_t)(uint16_t)b << 32) | ((uint64_t)(uint16_t)c << 16) | (uint64_t)(uint16_t)d;
    }
};

using Keyed = std::pair<uint64_t, int>;   // cell key, record
static const size_t kPart = 65536;

// Which (angle, time) cells lie within one cell of a forward record.
struct NearForward {
    int nPhi, t0 = 0, nT = 0;
    std::vector<char> hit;
    NearForward(const Cells& C, const std::vector<Feature>& f) : nPhi(C.nPhi) {
        std::vector<std::pair<int, int>> cells;
        for (const Feature& x : f) { int k[4]; C.key(x, k); cells.push_back({ k[0], k[3] }); }
        if (cells.empty()) return;
        int lo = cells[0].second, hi = lo;
        for (auto& c : cells) { lo = std::min(lo, c.second); hi = std::max(hi, c.second); }
        t0 = lo - 1; nT = hi - lo + 3;
        hit.assign((size_t)nPhi * nT, 0);
        for (auto& c : cells)
            for (int a = -1; a <= 1; a++) for (int d = -1; d <= 1; d++) hit[(size_t)((c.first + a + nPhi) % nPhi) * nT + (c.second + d - t0)] = 1;
    }
    bool has(int phi, int t) const { return phi >= 0 && t >= t0 && t < t0 + nT && hit[(size_t)phi * nT + (t - t0)]; }
};

static bool tryMatch(const MatchTolerance& tol, double tolZ, double R, const Feature& a, const Feature& b,
                     double& dPos, double& dVel, double& dTime) {
    // Out of plane (3D crossings, Mars): position and velocity along the plane normal too.
    if (fabs(a.z - b.z) > tolZ || fabs(a.vz - b.vz) > tol.vel * tolZ / tol.pos) return false;
    double dphi = remainder(a.phi - b.phi, 2 * kPi);
    dPos = fabs(dphi) * R;
    dTime = fabs(a.t - b.t);
    double dvr = fabs(a.vr - b.vr), dvt = fabs(a.vt - b.vt);
    dVel = std::max(dvr, dvt);
    return dPos <= tol.pos && dvr <= tol.vel && dvt <= tol.vel && dTime <= tol.time;
}

MatchResult matchSwarms(const Ephemeris& eph, const MissionConfig& cfg, int f0,
                        const SwarmResult& fwd, const SwarmResult& bwd, int keep, int maxLoosen) {
    auto t0 = std::chrono::steady_clock::now();
    MatchResult out;
    Basis B = searchBasis(eph, cfg, f0);
    double T0 = f0 * eph.dt, R = cfg.targetSphereRadius;
    const std::vector<Feature> ff = featuresOf(fwd.hits, B), fb = featuresOf(bwd.hits, B);

    MatchTolerance tol;
    tol.pos = cfg.matchTolPos; tol.vel = cfg.matchTolVel; tol.time = cfg.matchTolTime;
    double tolZ = cfg.matchTolZ;
    for (int attempt = 0; attempt <= maxLoosen; attempt++) {
        Cells C;
        C.nPhi = std::max(1, (int)floor(2 * kPi / (tol.pos / R)));
        C.cPhi = 2 * kPi / C.nPhi; C.cV = tol.vel; C.cT = tol.time;
        // Backward records sorted by cell key: only those whose angle and time cell is next to a forward
        // record's, the others cannot match.
        const NearForward near(C, ff);
        std::vector<std::vector<Keyed>> part((fb.size() + kPart - 1) / kPart);
        parallelBlocks(fb.size(), kPart, [&](size_t from, size_t to) {
            for (size_t i = from; i < to; i++) {
                int k[4]; C.key(fb[i], k);
                if (near.has(k[0], k[3])) part[from / kPart].push_back({ Cells::pack(k[0], k[1], k[2], k[3]), (int)i });
            }
        });
        std::vector<Keyed> keyed;
        for (auto& p : part) keyed.insert(keyed.end(), p.begin(), p.end());
        // Of several partners with the same arrival time the first one below wins, so records with the same key
        // are put in a fixed order: the grid's knobs, whatever order the paths were launched in, then the zoom levels.
        std::sort(keyed.begin(), keyed.end(), [&](const Keyed& x, const Keyed& y) {
            if (x.first != y.first) return x.first < y.first;
            const CrossingRecord &p = bwd.hits[x.second], &q = bwd.hits[y.second];
            if (p.level == 1 && q.level == 1) {
                if (p.k0 != q.k0) return p.k0 < q.k0;
                if (p.k3 != q.k3) return p.k3 < q.k3;
                if (p.k1 != q.k1) return p.k1 < q.k1;
                if (p.k2 != q.k2) return p.k2 < q.k2;
                if (p.dir != q.dir) return p.dir > q.dir;
            }
            return x.second < y.second;
        });
        // Best (shortest flight) backward partner per forward record.
        std::vector<Seed> best;
        for (size_t i = 0; i < ff.size(); i++) {
            int k[4]; C.key(ff[i], k);
            Seed s; bool found = false;
            for (int a = -1; a <= 1; a++) for (int b = -1; b <= 1; b++) for (int c = -1; c <= 1; c++) for (int d = -1; d <= 1; d++) {
                int kp = (k[0] + a + C.nPhi) % C.nPhi;
                uint64_t key = Cells::pack(kp, k[1] + b, k[2] + c, k[3] + d);
                auto lo = std::lower_bound(keyed.begin(), keyed.end(), std::make_pair(key, -1));
                for (auto it = lo; it != keyed.end() && it->first == key; ++it) {
                    out.pairsTested++;
                    double dp, dv, dt;
                    const Feature& g = fb[it->second];
                    if (!tryMatch(tol, tolZ, R, ff[i], g, dp, dv, dt)) continue;
                    out.pairsWithin++;
                    double flight = bwd.hits[it->second].k0 - T0;
                    if (!found || flight < s.flightTime) {
                        found = true;
                        s.fwd = fwd.hits[i]; s.bwd = bwd.hits[it->second];
                        s.flightTime = flight; s.dPos = dp; s.dVel = dv; s.dTime = dt;
                        s.dZ = ff[i].z - g.z; s.dVz = ff[i].vz - g.vz;
                    }
                }
            }
            if (found) best.push_back(s);
        }
        if (!best.empty()) {
            std::sort(best.begin(), best.end(), [](const Seed& a, const Seed& b) {
                return a.flightTime < b.flightTime || (a.flightTime == b.flightTime && a.dPos + 66 * 1e3 * a.dVel < b.dPos + 66 * 1e3 * b.dVel);
            });
            if ((int)best.size() > keep) best.resize(keep);
            out.seeds = best;
            break;
        }
        // No seeds: loosen and try again (Newton does the precise work).
        if (attempt == maxLoosen) break;
        tol.pos *= 2; tol.vel *= 2; tol.time *= 2; tolZ *= 2;
        out.loosenings++;
    }
    out.tolUsed = tol;
    out.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return out;
}

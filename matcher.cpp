// Hash-grid matching of forward and backward sphere crossings (CPU).
#include "search.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>

static const double kPi = 3.14159265358979323846;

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
    std::vector<Feature> ff(fwd.hits.size()), fb(bwd.hits.size());
    for (size_t i = 0; i < ff.size(); i++) ff[i] = features(fwd.hits[i], B);
    for (size_t i = 0; i < fb.size(); i++) fb[i] = features(bwd.hits[i], B);

    MatchTolerance tol;
    tol.pos = cfg.matchTolPos; tol.vel = cfg.matchTolVel; tol.time = cfg.matchTolTime;
    double tolZ = cfg.matchTolZ;
    for (int attempt = 0; attempt <= maxLoosen; attempt++) {
        Cells C;
        C.nPhi = std::max(1, (int)floor(2 * kPi / (tol.pos / R)));
        C.cPhi = 2 * kPi / C.nPhi; C.cV = tol.vel; C.cT = tol.time;
        // Backward records sorted by cell key.
        std::vector<std::pair<uint64_t, int>> keyed(fb.size());
        for (size_t i = 0; i < fb.size(); i++) {
            int k[4]; C.key(fb[i], k);
            keyed[i] = { Cells::pack(k[0], k[1], k[2], k[3]), (int)i };
        }
        std::sort(keyed.begin(), keyed.end());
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

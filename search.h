#pragma once
// Route search pieces: the two GPU swarms, the matcher, refine and verify.
#include "ephemeris.h"
#include "swarm.cuh"
#include <vector>
#include <string>

struct SwarmResult {
    std::vector<CrossingRecord> hits;   // paths that reached the sphere (status PS_SPHERE)
    long long launched = 0;
    long long pruned = 0;               // forward: removed analytically before launch
    long long statusCount[16] = {};
    long long steps = 0;
    double seconds = 0;
};

// A traced path for the viewer: positions (heliocentric) and times at every step end.
struct TracedPath {
    std::vector<double3> pos;
    std::vector<double> t;
};

Basis searchBasis(const Ephemeris& eph, const MissionConfig& cfg, int f0);

// Forward swarm from the parking orbit at frame f0.
void runForwardSwarm(Ephemeris& eph, const MissionConfig& cfg, int f0, SwarmResult& out);
// Backward swarm from the lunar orbit, arrival times after frame f0.
void runBackwardSwarm(Ephemeris& eph, const MissionConfig& cfg, int f0, SwarmResult& out);

// Re-fly chosen records with tracing on (forward from T0, or backward from t2).
std::vector<TracedPath> traceForward(Ephemeris& eph, const MissionConfig& cfg, int f0, const std::vector<CrossingRecord>& recs);
std::vector<TracedPath> traceBackward(Ephemeris& eph, const MissionConfig& cfg, int f0, const std::vector<CrossingRecord>& recs);

const char* pathStatusName(int s);

// ---------------------------------------------------------------------------
// Matcher (CPU): pairs a forward and a backward crossing with the same position on the
// sphere, the same velocity and the same time. Ranked by flight time, shortest first.
// ---------------------------------------------------------------------------
struct MatchTolerance {
    double pos = 2.0;        // Mm, along the sphere (in-plane angle x radius)
    double vel = 0.05e-3;    // Mm/s (50 m/s), radial and tangential in-plane components
    double time = 3600.0;    // s
};

struct Seed {
    CrossingRecord fwd, bwd;
    double flightTime;       // t2 - T0
    double dPos, dVel, dTime;   // in-plane mismatch
    double dZ, dVz;          // out-of-plane gap (removed by refine)
};

struct MatchResult {
    std::vector<Seed> seeds;     // best first
    MatchTolerance tolUsed;
    long long pairsTested = 0, pairsWithin = 0;
    int loosenings = 0;
    double seconds = 0;
};

MatchResult matchSwarms(const Ephemeris& eph, const MissionConfig& cfg, int f0,
                        const SwarmResult& fwd, const SwarmResult& bwd, int keep);

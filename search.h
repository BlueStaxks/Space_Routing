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

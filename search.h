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

// ---------------------------------------------------------------------------
// Refine (forward single shooting, CPU) and verify (full 29-body sum).
// ---------------------------------------------------------------------------
struct Shot {
    bool ok = false;
    int status = PS_RUNNING;
    double tEntry = 0;                 // sphere entry time
    double3 rhoEntry, vEntry;          // Moon-relative at entry
    double tPeri = 0;                  // first perilune after entry
    ShipState peri;                    // heliocentric state at perilune
    double3 rho, rhoDot;               // Moon-relative at perilune
    double rp = 0, z = 0;              // perilune radius and out-of-plane offset (T0 basis)
    double hn = 0;                     // (rho x rhoDot) . n at perilune: + prograde, - retrograde
};

struct RouteResult {
    bool found = false;
    int f0 = 0;
    double T0 = 0;
    double theta = 0, dv1 = 0, beta = 0;
    int dir = 1;                        // lunar orbit direction (+1 prograde)
    double flightTime = 0;              // perilune time - T0
    double brakeDv = 0;
    double rp = 0, z = 0;               // refined perilune radius, out-of-plane offset
    // verify (full 29-body sum)
    bool verified = false;
    double verifyFlightTime = 0, verifyBrakeDv = 0, verifyRp = 0;
    double altMinKm = 0, altMaxKm = 0;
    // Whole stay in lunar orbit: from the brake to the end of the ephemeris (full sum, no burns).
    double stayHours = 0, stayOrbits = 0;
    double stayAltMinKm = 0, stayAltMaxKm = 0;
    double firstDayAltMinKm = 0, firstDayAltMaxKm = 0, lastDayAltMinKm = 0, lastDayAltMaxKm = 0;
    double eccStart = 0, eccEnd = 0, eccMax = 0;   // osculating 2-body eccentricity about the Moon
    int seedsTried = 0, seedsConverged = 0;
    std::string log;
};

// Forward single shot from T0 to the first perilune inside the sphere.
Shot shootNear(const Ephemeris& eph, const MissionConfig& cfg, int f0, double theta, double dv1, double beta);

// Seeds -> converged, continued route (best flight time).
RouteResult refineSeeds(const Ephemeris& eph, const MissionConfig& cfg, int f0, const std::vector<Seed>& seeds);

// Full-sum flight of the route; fills the verify fields and the ship positions at every frame
// from 0 to the end of the data (parking orbit before T0, lunar orbit after the brake).
void verifyRoute(const Ephemeris& eph, const MissionConfig& cfg, RouteResult& r, std::vector<double3>* framePositions);

// Whole pipeline for one start frame. progress(stage text) is called as it goes.
// Writes out/route.bin (ship position per frame), out/route_swarm.bin and out/route_summary.txt.
#include <functional>
RouteResult runRouteSearch(Ephemeris& eph, const MissionConfig& cfg, int f0, const std::string& outDir,
                           const std::function<void(const std::string&)>& progress);

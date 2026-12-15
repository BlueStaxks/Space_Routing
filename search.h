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
    int levels = 1;                     // zoom levels flown (1: the coarse grid only)
    std::vector<CrossingRecord> allRecords;   // every path flown, all levels (forward), for the viewer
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
// Base plane of the target orbit: the parking plane for a satellite target (Moon); for a target beside
// the origin (Mars), the target's own orbital plane around the Sun (the tilt dimension covers the rest).
Basis arrivalBasis(const Ephemeris& eph, const MissionConfig& cfg, int f0);
// True when the target orbits the origin (inside its Hill sphere), as the Moon does.
bool targetOrbitsOrigin(const Ephemeris& eph, const MissionConfig& cfg, int f0);
int checkPlaneTilt(const Ephemeris& eph, const MissionConfig& cfg, int f0, std::string& report);

// Forward swarm from the parking orbit at frame f0.
void runForwardSwarm(Ephemeris& eph, const MissionConfig& cfg, int f0, SwarmResult& out);
// Backward swarm from the lunar orbit, arrival times after frame f0.
// With the forward result (fwd), zoom levels aim at its sphere crossings until the matcher has seeds.
void runBackwardSwarm(Ephemeris& eph, const MissionConfig& cfg, int f0, SwarmResult& out, const SwarmResult* fwd = nullptr);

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
                        const SwarmResult& fwd, const SwarmResult& bwd, int keep, int maxLoosen = 3);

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

// Best instant (impulsive) solution of one lunar-orbit direction, the seed of the timed-burn solve.
struct InstantSolution {
    bool found = false;
    int dir = 1;
    double theta = 0, dv1 = 0, beta = 0, flightTime = 0, brakeDv = 0;
    double3 arrN = { 0, 0, 1 };   // target-orbit normal, signed so + is direction dir (Moon: the parking plane normal)
};

// Final route with timed burns (constant acceleration, thrust along the velocity relative to
// Earth for the push and against the velocity relative to the Moon for the brake).
struct GradualRoute {
    bool found = false;
    int dir = 1;
    double acc = 0;                 // engine acceleration (Mm/s^2)
    double theta = 0, beta = 0;     // ship angle on the parking orbit at ignition (T0), push tilt
    double dv1 = 0, tau1 = 0;       // push delta-v and burn time (ignition at T0)
    double tBrake = 0, tau2 = 0;    // brake ignition (s since frame 0) and burn time
    double tc = 0;                  // frame-aligned start of the fixed small steps before the brake
    double brakeDv = 0;             // acc * tau2
    double flightTime = 0;          // ignition at T0 to brake cutoff
    double coastTime = 0;           // push cutoff to brake ignition
    double pushArcDeg = 0;          // angle travelled around Earth during the push
    double res[4] = {};             // cutoff: radius - R (Mm), radial speed, speed - circular (Mm/s), out of plane (Mm)
    double vzOut = 0;               // out-of-plane velocity left at cutoff (Mm/s)
    double pushEquivDv = 0;         // instant push that gives the same Earth-relative energy as the timed push
    double brakeAtPeri = 0;         // instant brake at the perilune of the same (timed-push) flight
    int itersA = 0, itersB = 0;
    InstantSolution inst;           // the instant solution it came from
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
    InstantSolution inst[2];            // best instant solution per direction: [0] prograde, [1] retrograde
    bool gradual = false;               // the route above is flown with timed burns (grad)
    GradualRoute grad;
    double verifyCut[4] = {};           // timed burns, full sum: cutoff errors as GradualRoute::res
    std::string log;
};

// Forward single shot from T0 to the first perilune inside the sphere.
// acc > 0: the push is a timed burn of dv1/acc seconds from T0 (thrust along the Earth-relative velocity).
Shot shootNear(const Ephemeris& eph, const MissionConfig& cfg, int f0, double theta, double dv1, double beta, double acc = 0);

// Timed-burn solve for the best instant solution of each direction (r.inst), engine acceleration acc.
// Converged routes within the limits are returned; the steps go to log.
std::vector<GradualRoute> solveGradualRoutes(const Ephemeris& eph, const MissionConfig& cfg, const RouteResult& r,
                                             double acc, std::string& log);

// --check finiteburn: with the engine 1000x stronger the timed-burn solve must reproduce the instant
// route; at the real engine the gravity loss is reported.
int checkFiniteBurn(Ephemeris& eph, const MissionConfig& cfg, int f0, std::string& report);

// Seeds -> converged, continued route (best flight time).
RouteResult refineSeeds(const Ephemeris& eph, const MissionConfig& cfg, int f0, const std::vector<Seed>& seeds);

// Fine-tune stage, for display: every trial flight the refine accepted on its way to the route.
struct FineShot {
    double th, dv1, beta, acc;   // departure angle, push, tilt, engine acceleration (0: instant push)
    int dir;                     // lunar orbit direction
    int stage;                   // 0 seed, 1 Newton step (instant), 2 continuation toward the push limit, 3 timed-burn solve
    int seed;                    // which refined seed
};
// While set (non-null), refineSeeds and solveGradualRoutes on this thread append their accepted steps.
void setFineTuneRecorder(std::vector<FineShot>* rec);
// Flies each shot from the push to its first perilune (at most maxPoints points per path).
std::vector<TracedPath> traceFineTune(const Ephemeris& eph, const MissionConfig& cfg, int f0,
                                      const std::vector<FineShot>& shots, int maxPoints);

// Full-sum flight of the route (with timed burns when r.gradual); fills the verify fields and the ship positions at every frame
// from 0 to the end of the data (parking orbit before T0, lunar orbit after the brake).
void verifyRoute(const Ephemeris& eph, const MissionConfig& cfg, RouteResult& r, std::vector<double3>* framePositions);

// Whole pipeline for one start frame. progress(stage text) is called as it goes.
// Writes out/route.bin (ship position per frame), out/route_swarm.bin and out/route_summary.txt.
#include <functional>
RouteResult runRouteSearch(Ephemeris& eph, const MissionConfig& cfg, int f0, const std::string& outDir,
                           const std::function<void(const std::string&)>& progress);

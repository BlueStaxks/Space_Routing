#pragma once
#include "ephemeris.h"
#include <string>

// Each check prints its numbers and returns 0 on pass, 1 on fail.
int checkKepler(const Ephemeris& eph, const MissionConfig& cfg, std::string& report);
int checkRoundTrip(const Ephemeris& eph, const MissionConfig& cfg, std::string& report);
int checkForceSplit(const Ephemeris& eph, const MissionConfig& cfg, std::string& report);
int checkMercury(const MissionConfig& cfg, std::string& report);

// Departure state on the parking orbit at frame f0 (used by checks and the search).
struct ShipState;
void parkingDeparture(const Ephemeris& eph, const MissionConfig& cfg, int f0, double theta, double dv1, double beta,
                      ShipState& out);

// Step 3/4 checks need the swarms.
struct SwarmResult;
std::string swarmSummary(const char* name, const SwarmResult& r);
// GPU forward records re-flown on the CPU (same code) must agree.
int checkForwardCpuGpu(const Ephemeris& eph, const MissionConfig& cfg, int f0, const SwarmResult& fwd, std::string& report);
// Backward paths flown forward again must return to their lunar orbit.
int checkBackFlight(const Ephemeris& eph, const MissionConfig& cfg, int f0, const SwarmResult& bwd, std::string& report);

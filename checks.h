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

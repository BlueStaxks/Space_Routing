#pragma once
// The 29-body physics (1.5PN, on the GPU) and the ephemeris files it records.
#include "ephemeris.h"
#include "solar_system_data.h"

// Advances the 29-body state (pos/vel in and out) by `steps` steps of dt.
bool runNBody(const BodySet& b, double3* pos, double3* vel, long long steps, double dt);

// The key stored in an EPH1 v2 header (startJD is set by the caller: the epoch of frame 0).
EphKey ephemerisKey(const BodySet& b, double dt, int physicsFlags);

// Runs the physics from the body set's epoch for startDay days, then records `days` days (every storeEvery-th
// step of dt is a frame; frame 0 = the state at epoch + startDay) in outPath, and writes <outPath>.bodies.txt
// (masses, spins, the epoch of frame 0) beside it.
// physicsFlags: 1 = Saturn's flattening (J2); 0 = the model of the Moon and Mars trips.
bool generateEphemeris(const BodySet& b, double startDay, double days, double dt, const char* outPath, int storeEvery = 1, int physicsFlags = 0);

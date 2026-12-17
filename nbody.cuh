#pragma once
#include <cuda_runtime.h>

void physicsWorker(double3* d_pos, double3* d_vel, double* d_mass, double3* d_spin, double3* d_history, int numBodies, double dt, int stepsPerFrame);

#include "solar_system_data.h"

// Advances the 29-body state (pos/vel in and out) by `steps` steps of dt with physicsKernel.
bool runNBody(const BodySet& b, double3* pos, double3* vel, long long steps, double dt);

// Runs the live N-body physics from the body set's epoch for startDay days, then records `days`
// days (one frame per 10 s step; frame 0 = the state at epoch + startDay) in ephemeris.bin's
// format, and writes <outPath>.bodies.txt (masses, spins, the epoch of frame 0) beside it.
#include "ephemeris.h"
// The key stored in an EPH1 v2 header (startJD is set by the caller: the epoch of frame 0).
EphKey ephemerisKey(const BodySet& b, double dt, int physicsFlags);
// physicsFlags: 1 = Saturn's flattening (J2); 0 = the model as before (Moon and Mars trips).
bool generateEphemeris(const BodySet& b, double startDay, double days, double dt, const char* outPath, int storeEvery = 1, int physicsFlags = 0);

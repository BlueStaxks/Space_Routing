#pragma once
// The 29 bodies simulated on the CPU, for bodies files over many years (the general search, route_run.cpp).
#include "solar_system_data.h"
#include <string>

constexpr int kSaturnJ2Flag = 1;   // physicsFlags of the bodies files: Saturn's flattening is on

// Simulates the bodies from the body set's epoch for startDay days and then records `days` days as an ephemeris
// file, one frame every frameStep seconds (frame 0: epoch + startDay). Same force model as nbody.cu; 8 years take
// well under a minute, because the 8th-order steps can be 30 times longer than the GPU kernel's.
// stepsPerFrame: integration steps per frame. quiet: no progress lines.
bool simulateBodies(const BodySet& b, double startDay, double days, const std::string& outPath, double frameStep = 600, int physicsFlags = kSaturnJ2Flag,
                    int stepsPerFrame = 2, bool quiet = false);

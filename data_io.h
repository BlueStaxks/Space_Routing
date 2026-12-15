#pragma once
#include "types.h"
#include <string>

bool fileExists(const std::string& name);
void exportEphemeris(double3* d_history, int numBodies, int totalFrames, const char* filename);
void loadShipTrajectory(const std::string& filename, GPUResources& res, NavState& s);
void exportShipTrajectory(double3* d_shipHistory, int totalFrames, const std::string& filename);
bool loadAndUnpackEphemeris(const std::string& filename, GPUResources& res, NavState& s);
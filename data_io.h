#pragma once
#include "types.h"
#include <string>

bool fileExists(const std::string& name);
void exportEphemeris(double3* d_history, int numBodies, int totalFrames, const char* filename);
void exportSurvivors(GPUResources& res, const std::string& filename);
void loadSurvivors(const std::string& filename, GPUResources& res, NavState& s);
void loadShipTrajectory(const std::string& filename, GPUResources& res, NavState& s);
void exportShipTrajectory(double3* d_shipHistory, int totalFrames, const std::string& filename);
void loadAndUnpackEphemeris(const std::string& filename, GPUResources& res, NavState& s);
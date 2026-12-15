#pragma once
#include "types.h"

void updateVisualBuffers(GPUResources& res, NavState& s, int renderFrame, double dt, double3 camPosCUDA);
void launchSwarmVboUpdate(GPUResources& res, NavState& s);

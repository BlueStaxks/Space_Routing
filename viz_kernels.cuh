#pragma once
#include "types.h"

// Bodies and ship are drawn at frame renderFrame + frac (0 <= frac < 1) toward renderFrame + step (step 0 or 1).
void updateVisualBuffers(GPUResources& res, NavState& s, int renderFrame, int step, double frac, double dt, double3 camPosCUDA);

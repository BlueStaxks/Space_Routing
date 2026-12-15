#pragma once
#include "types.h"

// Bodies and ship are drawn at frame renderFrame + frac (0 <= frac < 1) toward renderFrame + step (step 0 or 1).
// origin: drawn positions are relative to it (the camera target), so floats keep metre-level precision.
void updateVisualBuffers(GPUResources& res, NavState& s, int renderFrame, int step, double frac, double dt, double3 camPosCUDA,
                         double3 origin);

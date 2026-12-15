#pragma once
#include "types.h"

void searchWorkerPhase1(NavState* state, GPUResources* res, double dt);
void initNavBuffers(GPUResources& res, int totalSims, int swarmSize, int frames);
void launchSurvivorPreview(GPUResources& res, NavState& s);

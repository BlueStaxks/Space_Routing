#pragma once
#include "types.h"

// Hardware Interface functions that main.cpp can call
void physicsWorker(double3* d_pos, double3* d_vel, double* d_mass, double3* d_spin, double3* d_history, int numBodies, double dt, int stepsPerFrame);
void searchWorkerPhase1(NavState* state, GPUResources* res, double dt);
void searchWorkerPhase2(NavState* state, GPUResources* res, double dt);
void updateVisualBuffers(GPUResources& res, NavState& s, int renderFrame, double dt, double3 camPosCUDA);
void initNavBuffers(GPUResources& res, int totalSims, int swarmSize, int frames);
void findWinnerOnCPU(NavState& s, GPUResources& res);

void launchSurvivorPreview(GPUResources& res, NavState& s);
void launchSwarmVboUpdate(GPUResources& res, NavState& s);
void launchShipHistoryGeneration(GPUResources& res, NavState& s);
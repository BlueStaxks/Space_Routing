#pragma once
#include <cuda_runtime.h>

void physicsWorker(double3* d_pos, double3* d_vel, double* d_mass, double3* d_spin, double3* d_history, int numBodies, double dt, int stepsPerFrame);

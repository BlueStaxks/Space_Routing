#pragma once
#include <cuda_runtime.h>

void physicsWorker(double3* d_pos, double3* d_vel, double* d_mass, double3* d_spin, double3* d_history, int numBodies, double dt, int stepsPerFrame);

// Fast-forwards the live N-body physics from the initial state (h_pos/h_vel, J2000)
// by startDay days, then records `days` days, one frame per 10 s step, and writes
// them in ephemeris.bin's format (int numBodies, int frames, body-major double3).
// Frame 0 is the state one step after day startDay, as in ephemeris.bin.
// Returns false (and writes nothing) on a CUDA or file error.
bool generateEphemeris(const double* h_mass, const double3* h_spin, const double3* h_pos, const double3* h_vel,
    double startDay, double days, double dt, const char* outPath);

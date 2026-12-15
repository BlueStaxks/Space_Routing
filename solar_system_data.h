#pragma once
#include <cuda_runtime.h>

// Fills NUM_BODIES entries of each array (units: 1e24 kg, Mm, Mm/s).
void initSolarSystem(double* h_mass, double* h_radius, double3* h_spin, double3* h_pos, double3* h_vel);

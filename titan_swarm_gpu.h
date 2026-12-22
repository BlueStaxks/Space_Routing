#pragma once
// GPU flights for the Titan swarms (titan_swarm.cu). Each path is flown from its start state to its own end
// time with the coarse step rule, in the swarm gravity set: the Sun (1.5PN), Mercury, Venus, Earth, Moon,
// Mars, Jupiter, Saturn (with J2), Titan, Uranus and Neptune (Newtonian point masses). The other 18 bodies
// (small moons) are left out of the swarms only; the chain closer and every later step use all 29 at 1.5PN.
#include "propagator.cuh"
#include <vector>

// Uploads the swarm gravity set from the full ephemeris (kept until tsGpuFree). radius: body radii (Mm) by id.
bool tsGpuInit(const FullEphem& full, const double* radius, double3 saturnPole);
void tsGpuFree();
// Flies every state to tEnd[i]. ok[i] = 0 if the path went below a body's surface or took more than
// maxSteps steps (its state is then where it stopped). Returns false on a CUDA error.
bool tsGpuFly(std::vector<ShipState>& s, const std::vector<double>& tEnd, std::vector<int>& ok, double eta, double hMax, long long maxSteps);

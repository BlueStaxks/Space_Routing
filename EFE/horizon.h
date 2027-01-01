#pragma once
// Finds a black hole's horizon: the outermost closed surface from which light sent outward no longer gets farther out
// (its area stands still). The surface is a distance from a centre for every direction, as a sum of spherical harmonics.
#include "grid.h"
#include <vector>

struct Horizon {
    bool found = false;
    double centre[3] = { 0, 0, 0 };
    std::vector<double> shape;               // coefficients of r(direction), kept for the next search
    double area = 0, meanRadius = 0;         // the radius is in grid coordinates
    double irreducibleMass = 0;              // sqrt(area / 16 pi)
    double spin[3] = { 0, 0, 0 };            // angular momentum
    double mass = 0;                         // with the energy of the rotation
    double lapse = 0;                        // average on the surface
    double error = 0;                        // largest leftover expansion, times the radius
    int steps = 0;
    double radiusAt(const double direction[3]) const;
};

// Starts from `guess` (a sphere of radius startRadius if its shape is empty). The grid's copies must be filled.
Horizon findHorizon(const Grid& grid, const double centre[3], double startRadius, const Horizon* guess = nullptr);

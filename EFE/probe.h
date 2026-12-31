#pragma once
// Reads the fields between the points of the grid, anywhere in the world.
#include "grid.h"
#include <vector>

// For every place: out[place][4 * v] is variable v there, and the next three numbers are its slopes along x, y and z.
// Places outside the world give zeros. The copies around the cubes must be filled.
std::vector<std::vector<double>> probe(const Grid& grid, const std::vector<std::vector<double>>& places);

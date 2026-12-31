#pragma once
// Moves the gas on the grid. What flows through a face leaves one point and arrives at the next, so on cubes of one size
// no matter is lost or made. Between cubes of two sizes that holds where the gas jumps; elsewhere it is as exact as the grid.
#include "gas.h"
#include "grid.h"

// Finds the cubes that have gas in them or right beside them: only there is anything to do. The copies must be filled.
void findGas(Grid& grid);
// The change of the conserved numbers: keep * the last one + dt * (what flows in and what gravity does).
void gasChange(Grid& grid, const GasRules& rules, double keep, double dt);
// Adds weight * change, then works out density, velocity, pressure and entropy again.
void gasApply(Grid& grid, const GasRules& rules, double weight);
// The conserved numbers and the entropy from the density, velocity and pressure in U, for these cubes (new ones).
void gasStart(Grid& grid, const GasRules& rules, const std::vector<int>& slots);

double gasMass(const Grid& grid);           // all matter: density * Lorentz factor, summed over the curved space
// The middle of the matter within `reach` of a place. False: there is none.
bool gasMiddle(const Grid& grid, double at[3], double reach);

struct CubeState { float densest, slowest; };       // the largest density and the smallest lapse in a cube and its copies
std::vector<CubeState> cubeStates(const Grid& grid); // by slot

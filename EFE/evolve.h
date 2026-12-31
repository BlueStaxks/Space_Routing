#pragma once
// Moves the whole world forward in time with Einstein's equations.
#include "ccz4.h"
#include "gas.h"
#include "grid.h"

// How well the numbers obey Einstein's constraints outside the holes (root mean square; 0 is perfect).
struct ConstraintError { double energy, momentum; bool finite; };

// Runge-Kutta, 5 stages, 4th order (Carpenter and Kennedy 1994). In each: change = kKeep * change + dt * rate, value += kAdd * change.
constexpr double kKeep[5] = { 0, -567301805773.0 / 1357537059087.0, -2404267990393.0 / 2016746695238.0,
                              -3550918686646.0 / 2091501179385.0, -1275806237668.0 / 842570457699.0 };
constexpr double kAdd[5] = { 1432997174477.0 / 9575080441755.0, 5161836677717.0 / 13612068292357.0, 1720146321549.0 / 2090206949498.0,
                             3134564353537.0 / 4481467310338.0, 2277821191437.0 / 14882151754819.0 };

// One step of length dt for every cube.
void stepForward(Grid& grid, const Physics& physics, double dt, const GasRules& rules = {});

// Makes det h = 1 and trace A = 0 exact again and keeps W and the lapse above zero.
void tidy(Grid& grid);

// Only points with W above minW count, at most `within` from the origin: near a hole's centre the error is large but
// cannot get out.
ConstraintError constraintError(const Grid& grid, const Physics& physics, double minW = 0.3, double within = 1e30);

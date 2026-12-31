#pragma once
// A star in balance: its own gravity pulls in, its pressure pushes out (the equations of Tolman, Oppenheimer and Volkoff).
// Gas with pressure = K * density^G, in the round coordinates of the grid, where space is flat times psi^4.
#include <vector>

struct StarPoint {               // at the distance s = n * step from the middle
    double psi, dPsi;            // conformal factor and its slope along s
    double H, dH;                // log of the enthalpy per matter: 0 at the surface; and its slope
    double along, out;           // the gas's momentum density / (psi^6 (energy density + pressure)) is momentum * along + (its part that
                                 // points outward here) * out
    double Q, C, N;              // how the momentum and the spin inside this distance bend space (see start.cu)
};

struct StarModel {
    double mass, radius;         // the real mass; the radius by the area of the surface
    double size;                 // the radius in grid coordinates
    double K, G, densest;        // pressure law; density in the middle
    double matter;               // the mass its matter would have if taken apart
    double lapse;                // at the surface
    double turn;                 // the momentum density of the spin is (spin x place) * turn * psi^10 (energy density + pressure) exp(H)
    bool stable;                 // whether it can last: a denser one collapses or swells up at the slightest push
    double step;
    std::vector<StarPoint> points;
};

// Stops with a message if there is no such star: none is smaller than about 5.7 times its mass (G = 2: 4.0 times, 4/3: 23 times).
StarModel makeStar(double mass, double radius, double G);

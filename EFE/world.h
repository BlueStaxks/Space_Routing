#pragma once
// What is in the world at the start. Units: G = c = 1 and lengths, times and masses all in units of M, a mass of
// your choice. For M = 1 Sun: 1 M is 1.477 km and 4.93 microseconds. For M = 4 million Suns (the hole in the middle
// of our galaxy): 5.9 million km and 19.7 seconds. The physics is the same for every M.
#include "ccz4.h"
#include "gas.h"
#include "grid.h"
#include "star.h"
#include <vector>

struct Vec { double x = 0, y = 0, z = 0; };

struct Hole {                 // a black hole
    double mass = 1;          // its bare mass; with momentum, spin or another hole nearby the real mass is more
    Vec at, momentum, spin;   // spin is the angular momentum. With 0.9 mass^2 the real mass is 1.22 times the bare one and the hole spins
                              // at 0.61 of the most possible; with 1.76 mass^2 it is 1.51 times, at 0.77. More than 0.93 cannot be reached
};

struct Wormhole {             // a tunnel to another universe, held open by a field of negative energy
    double throat = 1;        // radius of the narrowest place
    double push = 0;          // 0: exactly balanced. Else the field is this much too strong (+) or too weak (-)
    Vec at;
};

struct Star {                 // a ball of gas that its own gravity holds together and its pressure keeps from collapsing
    double mass = 1;          // its real mass, if it were alone
    double radius = 10;       // measured by the area of its surface. At least 5.8 times the mass (gasG = 2: 4.1 times)
    Vec at, velocity, spin;   // velocity as for a lamp; spin is the angular momentum
    double kelvin = 1e6;      // temperature of its surface
    double pressure = 1;      // below 1: the gas is colder than the star needs, with this much of the pressure, and it falls in. If it does not
                              // become a black hole it rebounds and throws off a hot shell
};

struct Disk {                 // a thick ring of gas that circles a black hole and is held up by its own pressure
    int hole = 0;             // which one: its place in the list of holes. It should be at rest and not spin fast
    double inner = 6;         // the ring's inner edge, and where it is densest; as radius by area, in units of the hole's mass
    double densest = 9;       // (at 11 it already reaches 38 out, and its mesh nearly fills 16 GB of graphics memory)
    double mass = 1e-10;      // small against the hole's: at most about 0.01. With a star in the same world about 1e-3, or the thin gas that a
                              // moving star leaves on the grid hides it
    Vec axis{ 0, 0, 1 };      // it turns counterclockwise around this
};

struct Lamp {                 // a glowing ball that falls freely; too light to bend space itself
    Vec at, velocity;         // velocity as measured on the spot by an observer at rest; 1 is the speed of light
    double radius = 0.3;
    double kelvin = 3000;     // surface temperature: sets both the colour and the brightness
};

struct World {
    std::vector<Hole> holes;
    std::vector<Wormhole> wormholes;
    std::vector<Star> stars;
    std::vector<Disk> disks;
    std::vector<Lamp> lamps;
    Physics physics;
    GridShape grid;
    double detail = 1.5;      // the finest cubes reach this far from a hole's centre, in units of its horizon radius
    double starPoints = 32;   // points from the middle of a star to its surface, at least: a finer mesh is always twice as fine
    double diskPoints = 12;   // points from the middle of a disk to its inner edge
    double dust = 1e-5;       // films leave out gas thinner than this part of the densest at the start. The calculation leaves some dust
                              // around everything, and even dust would hide what is behind it
    int maxBlocks = 0;        // most cubes the mesh may have. 0: 4000, or as many as fit in the free GPU memory if the world may need them
    double courant = 0.35;    // time step / finest spacing
    double suns = 4.3e6;      // what M is, in Suns. Gravity is the same for every M; how gas glows and what it lets through is not

    bool needsScalar() const { return !wormholes.empty(); }
    bool needsGas() const { return !stars.empty() || !disks.empty(); }
};

// A lamp on a round orbit about the origin, around a mass there. axis: the orbit's axis; degrees: where on it the lamp starts.
// Good for one hole that does not spin, or from far away around two. Around one that spins a round orbit needs another speed:
// see spinningBlackHole in scenes.h.
Lamp orbitingLamp(double distance, double mass, const Vec& axis, double degrees, double radius, double kelvin);

// A place that needs detail: level `level` within `radius` of it, one level less within twice the radius, and so on.
struct Centre { double at[3]; double radius; int level; };

// A star in its place. The gravity of everything else shrinks all rulers there: near is psi of everything else at the
// star's middle, and in grid coordinates the star is near^2 times smaller than alone.
struct PlacedStar {
    StarModel model;
    double near = 1, size = 0;               // size: its radius in grid coordinates
    int level = 0;                           // of the cubes it needs
};
std::vector<PlacedStar> placeStars(const World& world);

// A disk with the same angular momentum per energy everywhere (Fishbone and Moncrief 1976; Abramowicz et al. 1978).
struct PlacedDisk {
    double at[3], axis[3], mass;             // of the hole
    double turn;                             // angular momentum per energy
    double edge;                             // log of the energy that gas needs to get over the inner edge
    double inner;                            // the inner edge in grid coordinates
    double K, G;                             // pressure law
    double densest, reach, tall;             // the largest density; how far the gas goes from the hole and from the ring's plane, in grid coordinates
    int level;                               // of the cubes it needs
};
std::vector<PlacedDisk> placeDisks(const World& world);

Centre holeCentre(const World& world, const double at[3], double mass);
std::vector<Centre> detailCentres(const World& world, const std::vector<PlacedStar>& stars = {});       // holes, wormholes, stars
DetailRule detailRule(const std::vector<Centre>& centres);

struct StartReport { int steps; double residual, adm; };
// Solves Einstein's constraint for the start and fills the grid with it.
StartReport makeStart(Grid& grid, const World& world, const std::vector<PlacedStar>& stars = {}, const std::vector<PlacedDisk>& disks = {});
// The gas of a disk at a place: nothing outside.
HD Gas<double> gasOfDisk(const PlacedDisk& d, double x, double y, double z) {
    const double e[3] = { x - d.at[0], y - d.at[1], z - d.at[2] }, r = sqrt(dot3(e, e)), up = dot3(e, d.axis), out2 = r * r - up * up;
    Gas<double> g{ 0, { 0, 0, 0 }, 0 };
    if (!(out2 > d.inner * d.inner)) return g;
    const double q = 0.5 * d.mass / r, lapse = (1 - q) / (1 + q), across = sq(sq(1 + q)) * out2;       // the hole's own space; across: (distance around / 2 pi)^2
    const double k = 1 / (lapse * lapse) - d.turn * d.turn / across;
    if (!(k > 0)) return g;
    const double heat = expm1(d.edge + 0.5 * log(k));                       // enthalpy per matter - 1
    if (!(heat > 0)) return g;
    g.rho = pow(heat * (d.G - 1) / (d.G * d.K), 1 / (d.G - 1));
    g.p = d.K * pow(g.rho, d.G);
    const double v = d.turn * lapse / sqrt(across), L = v / sqrt((1 - v * v) * out2);
    g.u[0] = L * (d.axis[1] * e[2] - d.axis[2] * e[1]); g.u[1] = L * (d.axis[2] * e[0] - d.axis[0] * e[2]); g.u[2] = L * (d.axis[0] * e[1] - d.axis[1] * e[0]);
    return g;
}

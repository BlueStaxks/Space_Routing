#pragma once
// A running world: the grid, the clock, the places of the holes and stars and the paths of the lamps.
#include "evolve.h"
#include "film.h"
#include "flow.h"
#include "world.h"
#include <memory>

struct Track {                                    // the middle of a hole (its puncture), a wormhole or a star
    double at[3], velocity[3];
    enum Kind { kHole, kStar, kFalling } kind = kHole;        // kFalling: a star on its way to become a black hole
};

struct LampTrack {
    double at[3], u[3];                           // place, four-velocity (index down)
    double velocity[3], pull[3];                  // how fast the two change
    bool gone;                                    // so deep in a hole that nothing of it can be seen any more
};

class Simulation {
public:
    explicit Simulation(const World& world);
    void step() { step(dt()); }                   // one time step; moves the fine cubes along with the holes and the gas
    void advance(double to);                      // as many steps as it takes to get to that time. Throws std::runtime_error if the
                                                  // fine cubes no longer fit into the memory
    double time() const { return t; }
    double dt() const { return world.courant * grid->finestSpacing(); }      // the longest step that the finest cubes allow
    FilmHeader header(double interval) const;
    Frame frame();                                // this moment, for the film

    World world;
    std::unique_ptr<Grid> grid;
    std::vector<Track> tracks;                    // one per hole, in the order of world.holes, then the wormholes, then the stars
    std::vector<LampTrack> lamps;
    std::vector<PlacedStar> stars;
    std::vector<PlacedDisk> disks;
    GasRules rules{};
    StartReport start;
    long long steps = 0;

private:
    std::vector<Centre> centres;                  // one per track, then one more for every star that fell together
    std::vector<int> hole;                        // whose those last ones are
    double t = 0, thin = 1e-4;                    // gas thicker than this much of a star's middle gets that star's detail; so for disks
    struct Need { double densest, K, size; int level; };         // K: pressure / rho^G of its gas when it is in balance
    std::vector<Need> needs;                      // per star, then per disk
    std::vector<float> thickest;                  // the densest that each star has been
    bool shaken = false;                          // a star has been hit, pulled apart or squeezed: from now on films show its hot gas as well (see frame)
    void step(double h);
    void arrange();
    void followStars();
    double apart(size_t n, size_t m) const;       // two tracks
    std::vector<std::vector<double>> look(const std::vector<Track>& holes, const std::vector<LampTrack>& lamps);
};

// How many cubes fit in the GPU memory that is free now, with what solving the start needs, if `spare` bytes are left for other things.
int cubesThatFit(int variables, bool gas, size_t spare);

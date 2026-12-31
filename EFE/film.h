#pragma once
// The film of a run: the shape of space and time at many moments, saved to disk. Replays and pictures are made from
// it, without solving anything again. Light needs the film too: what a camera sees now left its source earlier.
#include "grid.h"
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

constexpr int FP = 11, FP3 = FP * FP * FP;   // every second point of a cube, one more on the low side, two on the high side
constexpr int kFilmFields = 12;              // alpha - 1, beta (3), W - 1, h - delta (6), one spare

struct FilmCube {                            // value = lo + step * (a 16-bit number)
    float x0[3], spacing;                    // the cube's first point; the distance of the film's points
    float lo[kFilmFields], step[kFilmFields];
};

// Gas: only the cubes that have any carry these, at every point of the grid from face to face. It is seen in two ways, and a camera sees what lies
// in front:
//   0: as a body, a star of cold gas or a disk. Its thickness, rho^(G - 1) less that of the thinnest gas that counts, falls to 0 at its surface in
//      a straight line. Kept are the cube root of it, (pressure / rho^G)^(1/4) and the velocity u (3).
//   1: as a cloud, as shocks make them, which gets thinner and thinner without an edge. Kept are the logarithm of rho / the thinnest that counts,
//      that of pressure / rho, and u. Only once something has touched, torn or squeezed a star; from then on all gas is kept in both ways.
// The first number goes on below 0 outside, so that the surface between two points is found exactly. The others are good where it is above 0.
constexpr int kGasWays = 2, kGasFields = 5, kGasPoints = BN + 1, kGasCount = kGasPoints * kGasPoints * kGasPoints;
struct FilmGas { float lo[kGasFields], step[kGasFields]; };
struct GasLimits { float thinnest, hot, cold; };   // what counts as gas; from which pressure / rho^G on it is no part of a body; that of a star's own
                                                   // gas, 0 for a disk
constexpr float kHot = 30;                   // so many times the pressure / rho^G of a star's own gas is hot

// Gas belongs to the star or disk that is nearest for its size: far2 is (distance / size)^2. A disk's size is that of a ball around all of it, and
// it is no ball: around a star that stands in this ball the gas is the star's.
HD float farForSize(float far2, bool star) { return star || far2 > 2.25f ? far2 : 2.25f - 1e-3f * (2.25f - far2); }

struct Body {                                // something that moves through the world: a hole, a star or a lamp
    float at[3], velocity[3];                // place and dx/dt in grid coordinates
    float u[3];                              // a lamp: its four-velocity, index down. A star at the start: pressure / rho^G that its gas needs, its
                                             // radius, and the heat (pressure / rho) that the grid alone gives the thin gas at its edge. A hole with a
                                             // disk: 0, the size of the disk, 0
    float size;                              // a lamp: its radius, 0 when it is gone. A wormhole: the radius of its throat.
                                             // A black hole: minus the radius of its horizon at the start. A star made of gas: 0
    float kelvin;                            // temperature of a lamp or of a star's surface
    float thinnest;                          // the thinnest gas that counts near this star or in this hole's disk. 0: it has none
};

struct FilmHeader {
    char mark[8] = { 'E', 'F', 'E', 'F', 'I', 'L', 'M', '6' };
    double origin = 0, cubeSize = 0;         // the world's first corner and the edge of a coarsest cube
    int rootBlocks = 0, bodies = 0;
    int holes = 0;                           // the first bodies: holes, wormholes, stars made of gas. The rest are lamps
    int stars = 0;                           // the last of those
    double interval = 0;                     // time between frames
    double suns = 0;                         // what M is, in Suns
    double gasG = 0;
    int startLapse = 0;                      // 1: the first frame is the start of a run with black holes, whose lapse is not that of holes at rest
};

struct Frame {
    double time = 0;
    std::vector<FilmCube> cubes;
    std::vector<int> tree;                   // rootBlocks^3 entries, then 8 per split cube: >= 0 a cube, else -1 - n: entry n of the splits
    std::vector<uint16_t> samples;           // [cube][FP3][kFilmFields]
    std::vector<Body> bodies;
    std::vector<int> gasOf;                  // [cube][kGasWays]: its entry in gas, or -1. Empty if there is no gas at all
    std::vector<FilmGas> gas;
    std::vector<uint16_t> gasSamples;        // [entry][kGasPoints^3][kGasFields]
};

FilmHeader filmHeader(const Grid& grid, double interval);
// Takes a picture of the grid. The copies around the cubes must be filled. If there is gas: clouds says whether to look for them too, limits has
// one entry per active cube.
Frame capture(const Grid& grid, double time, double gasG = 0, bool clouds = false, const std::vector<GasLimits>& limits = {});

class FilmWriter {
public:
    FilmWriter(const std::string& path, const FilmHeader& header);
    ~FilmWriter();
    void add(const Frame& frame);
    double gigabytes = 0;
private:
    FILE* f = nullptr;
};

class FilmReader {
public:
    explicit FilmReader(const std::string& path);
    ~FilmReader();
    Frame read(int n) const;
    int count() const { return (int)place.size(); }
    double timeOf(int n) const { return times[n]; }
    FilmHeader header;
private:
    mutable FILE* f = nullptr;
    std::vector<long long> place;
    std::vector<double> times;
};

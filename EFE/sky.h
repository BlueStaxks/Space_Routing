#pragma once
// The far stars: real light sources with a place, a size and a temperature, too far away for the grid.
#include "world.h"
#include <string>
#include <vector>

struct FarStar { float dir[3]; float kelvin; float solidAngle; };     // solidAngle: how big its disc looks from here, unlensed

// The normal values are about right for the middle of our galaxy, where a hole of 4.3 million Suns (that is M) sits in a
// crowd of 10 million stars per cubic parsec.
struct StarField {
    int count = 300000;           // stars all around
    unsigned seed = 1;
    double disc = 0.6;            // the share of them that lies in a flat disc
    Vec discAxis{ 0.3, 0.2, 1 };
    double nearest = 2e4;         // distance of the nearest ones, in M
    double farthest = 1e6;
    double sun = 0.11;            // the radius of a star like the Sun, in M
};

// Stars at random places, with the mix of sizes and temperatures of real ones (most are small and red, few are big and blue).
std::vector<FarStar> makeStars(const StarField& field);

// A photo or map of the whole sky, as light really is (HDR: no limit to the brightness), twice as wide as high: z at the top, and what lies
// `turn` degrees from x towards y in the middle. It is endlessly far away: it lights nothing and pulls at nothing in the world, but its light is bent and
// shifted on the way to the camera like all light. How bright it is beside the things in the world is not known, so it has an exposure of its own.
struct SkyPicture {
    int width = 0, height = 0;
    std::vector<float> light;             // red, green, blue
    double turn = 0, brightness = 1;
};
SkyPicture loadSky(const std::string& path);                          // .hdr, also .jpg and .png. Empty if there is no such picture

// The colour and brightness of a glowing surface: for temperatures 500 K * 2^(n / 64), linear sRGB, 1 = a white
// surface as bright as the Sun's (5772 K).
constexpr int kGlowSteps = 1024;
std::vector<float> makeGlowTable();                                   // 3 numbers per step

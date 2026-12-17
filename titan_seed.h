#pragma once
#include <string>
struct BodySet;
// The route's limits (main.cpp SETTINGS, s.titan block; the command line uses these defaults).
struct TitanParams {
    double parkAltKm = 185, orbitAltKm = 1000;
    double pushKms = 5.5, middleKms = 1.5, brakeKms = 5.25, passMinKm = 300;
    double engineAccelMs2 = 10.5;
};
// --titan-seed FILE: flies the route designer's Earth-loop seed to Titan in the full force model and
// closes it (see titan_seed.cpp). Writes <outDir>titan_seed.txt.
int runTitanSeed(const std::string& seedPath, const std::string& ephPath, const BodySet& bodies, const std::string& outDir,
                 const TitanParams& tp = TitanParams());
// --titan-timed FILE (a titan_seed.txt): the route with timed burns, closed, fine-tuned as one straight
// flight and verified with 10 Titan orbits. Writes <outDir>titan_route.txt and titan_track.txt.
int runTitanTimed(const std::string& seedResult, const std::string& ephPath, const BodySet& bodies, const std::string& outDir,
                  const TitanParams& tp = TitanParams());

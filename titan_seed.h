#pragma once
#include <string>
struct BodySet;
// The route's limits (main.cpp SETTINGS, s.titan block; the command line uses these defaults).
struct TitanParams {
    double parkAltKm = 185, orbitAltKm = 1000;
    double pushKms = 5.5, middleKms = 1.5, brakeKms = 5.25, passMinKm = 300;
    double engineAccelMs2 = 10.5;
    double parkedDays = 30;   // viewer files: days flown on in the Titan orbit after the cutoff
};
// --titan-seed FILE: flies the route designer's Earth-loop seed to Titan in the full force model and
// closes it (see titan_seed.cpp). Writes <outDir>titan_seed.txt.
// The swarm matcher's start for the chain closer: unknowns x[13] (see titan_seed.cpp) and the event times.
struct TitanStart { double x[13]; double t0, td, t2, tm, tA; };
int runTitanSeed(const std::string& seedPath, const std::string& ephPath, const BodySet& bodies, const std::string& outDir,
                 const TitanParams& tp = TitanParams(), const TitanStart* start = nullptr);
// --titan-swarm FILE (a route designer .seed.txt: dates and sequence only): unaimed swarms A (parking orbit ->
// middle-push day), B (Earth-pass closest points, both ways) and C (Titan orbit, backward), matched with zoom
// levels; the best triple seeds the chain closer. Writes <outDir>titan_seed.txt (as --titan-seed) and swarm files.
int runTitanSwarm(const std::string& seedPath, const std::string& ephPath, const BodySet& bodies, const std::string& outDir,
                  const TitanParams& tp = TitanParams());
// --titan-timed FILE (a titan_seed.txt): the route with timed burns, closed, fine-tuned as one straight
// flight and verified with 10 Titan orbits. Writes <outDir>titan_route.txt and titan_track.txt.
int runTitanTimed(const std::string& seedResult, const std::string& ephPath, const BodySet& bodies, const std::string& outDir,
                  const TitanParams& tp = TitanParams());

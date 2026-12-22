#pragma once
#include <string>
struct BodySet;
// The route's limits (main.cpp SETTINGS, s.titan block; the command line uses these defaults).
struct TitanParams {
    double parkAltKm = 185, orbitAltKm = 1000;
    double pushKms = 5.5, middleKms = 1.5, brakeKms = 5.25, passMinKm = 300;
    double engineAccelMs2 = 10.5;
    double parkedDays = 30;   // viewer files: days flown on in the Titan orbit after the cutoff
    double windowFromJd = 0, windowToJd = 1e9;   // departure window, UTC Julian dates (default: any time)
};
// A start for the chain closer from the swarm matcher: unknowns x[13] (see titan_chain.h) and the event times.
struct TitanStart { double x[13]; double t0, td, t2, tm, tA; };

// The instant push and brake (km/s) that timed burns at the limits amount to (titan_seed.cpp).
void instantLimits(const BodySet& bodies, const TitanParams& tp, double& pushKms, double& brakeKms);

// --titan-seed FILE (titan_seed.cpp): flies the route designer's Earth-loop seed to Titan in the full force
// model, closes it and finds the shortest flight. Writes <outDir>titan_seed.txt, or returns 2 without one if no
// flight fits the limits.
int runTitanSeed(const std::string& seedPath, const std::string& ephPath, const BodySet& bodies, const std::string& outDir,
                 const TitanParams& tp = TitanParams());
// --titan-swarm FILE (titan_search.cpp; a route designer .seed.txt: dates and sequence only): unaimed swarms A
// (parking orbit -> middle-push day), B (Earth-pass closest points, both ways) and C (Titan orbit, backward),
// matched with zoom levels; the converged triples start the chain closer. Writes <outDir>titan_seed.txt (as
// --titan-seed) and the swarm files.
int runTitanSwarm(const std::string& seedPath, const std::string& ephPath, const BodySet& bodies, const std::string& outDir,
                  const TitanParams& tp = TitanParams());
// --titan-timed FILE (titan_timed.cpp; a titan_seed.txt): the route with timed burns, closed, fine-tuned as one
// straight flight and verified with 10 Titan orbits. Writes <outDir>titan_route.txt and the viewer's files.
int runTitanTimed(const std::string& seedResult, const std::string& ephPath, const BodySet& bodies, const std::string& outDir,
                  const TitanParams& tp = TitanParams());

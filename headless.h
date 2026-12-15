#pragma once
#include "types.h"
#include <string>

// Command-line options. Without --headless the windowed viewer runs as before.
struct CliOptions {
    bool headless = false;
    bool search = false;      // --search
    std::string bench;        // --bench <name>
    std::string check;        // --check <name>
    std::string outDir = "out/";
    std::string ephemeris = "ephemeris.bin";
    int startFrame = 0;       // --start-frame: departure frame T0 (headless) / first frame shown (viewer)
    double autoExit = 0;      // --auto-exit S: viewer closes itself after S seconds (and leaves the mouse alone)
    std::string screenshot;   // --screenshot FILE.png: saved just before --auto-exit closes the viewer
    int playbackFrame = -1;   // --playback-frame N: viewer starts showing frame N
    int focus = -1;           // --focus earth|moon: camera target at start (body id)
    double camDistance = 0;   // --cam-distance MM: camera distance at start (Mm)
    double speed = 0;         // --speed N: viewer playback speed, multiple of real time
    bool generate = false;    // --generate-ephemeris: write a new ephemeris (see nbody.cuh)
    double startDay = 0;      // --start-day D
    double days = 7;          // --days N
    std::string genOut;       // --out FILE (must not exist outside out/)
    std::string bodies = "data/bodies_2026-01-01.txt";      // --bodies FILE|legacy: start data for --generate-ephemeris
    std::string horizons = "data/horizons_2026-01-08.txt";  // --horizons FILE: reference states for --check horizons
};

bool parseCli(int argc, char** argv, CliOptions& o);

struct BodySet;
int runHeadless(const CliOptions& o, const BodySet& bodies);

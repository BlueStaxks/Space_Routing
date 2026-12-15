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
    bool generate = false;    // --generate-ephemeris: write a new ephemeris (see nbody.cuh)
    double startDay = 0;      // --start-day D
    double days = 7;          // --days N
    std::string genOut;       // --out FILE (must not exist outside out/)
};

bool parseCli(int argc, char** argv, CliOptions& o);

int runHeadless(const CliOptions& o, const double* h_mass, const double* h_radius, const double3* h_spin);

#pragma once
#include "config.h"
#include <string>

// Command-line options. Without --headless the windowed viewer runs as before.
struct CliOptions {
    MissionConfig cfg;        // from the SETTINGS block in main.cpp; --parking-alt-km etc. override it
    bool runSettings = false; // --run-settings: run the main.cpp SETTINGS block (SIM/VIEW) with these overrides
    std::string mode;         // --mode sim|view (with --run-settings)
    std::string pushKst;      // --push-kst "YYYY-MM-DD HH:MM:SS" (with --run-settings)
    int swarmMode = 0;        // viewer: 0 dim, 1 hidden, 2 full
    bool lightDelay = false;  // viewer: light-delay view at start
    int lightDelayOpt = -1;   // --light-delay on|off (-1: settings)
    bool showFine = true;     // viewer: fine-tune paths shown at start
    double mouseSensitivity = 0; // viewer: radians per pixel (0: default)
    bool showMarkers = true;  // viewer: rings marking bodies drawn smaller than 3 pixels (B key)
    std::string windowMode = "maximized";   // viewer window: maximized | fullscreen | window (F11 toggles full screen)
    int windowW = 1600, windowH = 1200;     // size for "window"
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
    int frameMode = -1;       // --frame sun|earth|mars: drawing frame of an interplanetary trip (-1: settings)
    double camYawDeg = -1000;  // --cam-yaw DEG: camera direction around the target at start (viewer checks)
    double camPitchDeg = -1000;   // --cam-pitch DEG (90: looking straight down on the ecliptic)
    int focus = -1;           // --focus earth|moon: camera target at start (body id)
    double camDistance = 0;   // --cam-distance MM: camera distance at start (Mm)
    double speed = 0;         // --speed N: viewer playback speed, multiple of real time
    double parkingAltKm = -1; // --parking-alt-km: parking orbit altitude (default 185 km)
    double lunarAltKm = -1;   // --lunar-alt-km: lunar orbit altitude (default 100 km)
    bool generate = false;    // --generate-ephemeris: write a new ephemeris (see nbody.cuh)
    double startDay = 0;      // --start-day D
    double days = 7;          // --days N
    int saturnJ2 = 0;         // --saturn-j2: Saturn's flattening in --generate-ephemeris
    std::string titanSeed;    // --titan-seed FILE: fly and close the route designer's Titan seed (titan_seed.cpp)
    std::string titanSwarm;   // --titan-swarm FILE: unaimed swarms A/B/C from a route designer .seed.txt, then the chain closer (titan_search.cpp)
    std::string titanTimed;   // --titan-timed FILE: timed burns, fine-tune and verify from a titan_seed.txt (titan_timed.cpp)
    double frameStep = 10;    // --frame-step S: stored seconds per ephemeris frame (a multiple of the 10 s integration step)
    std::string genOut;       // --out FILE (must not exist outside out/)
    std::string bodies = "data/bodies_2026-01-01.txt";      // --bodies FILE|legacy: start data for --generate-ephemeris
    std::string horizons = "data/horizons_2026-01-08.txt";  // --horizons FILE: reference states for --check horizons
};

bool parseCli(int argc, char** argv, CliOptions& o);

struct BodySet;
int runHeadless(const CliOptions& o, const BodySet& bodies);

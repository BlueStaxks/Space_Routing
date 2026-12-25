#pragma once
#include <string>
#include <vector>

// Command-line options. Without --headless the windowed viewer runs.
struct CliOptions {
    bool runSettings = false; // --run-settings: run the main.cpp SETTINGS block (SIM/VIEW) with the next two overriding it
    std::string mode;         // --mode sim|view
    std::vector<std::string> trip;   // --trip NAME=VALUE: a line of s.trip, for example from=Mars
    std::vector<std::string> ship;   // --ship NAME=VALUE: a line of s.ship, for example fuelPercent=85

    // Viewer
    std::string outDir = "out/";              // --out-dir DIR: the route to show; where the checks write
    std::string ephemeris = "ephemeris.bin";  // --ephemeris FILE
    int otherRoutes = 0;      // 0 dim, 1 hidden, 2 full
    bool lightDelay = false;  // light-delay view at start
    int lightDelayOpt = -1;   // --light-delay on|off (-1: settings)
    double mouseSensitivity = 0; // radians per pixel (0: default)
    bool showMarkers = true;  // rings marking bodies drawn smaller than 3 pixels (B key)
    std::string windowMode = "maximized";   // maximized | fullscreen | window (F11 toggles full screen)
    int windowW = 1600, windowH = 1200;     // size for "window"
    double autoExit = 0;      // --auto-exit S: viewer closes itself after S seconds (and leaves the mouse alone)
    std::string screenshot;   // --screenshot FILE.png: saved just before --auto-exit closes the viewer
    int playbackFrame = -1;   // --playback-frame N: viewer starts showing frame N
    int frame = -1;           // --frame BODY|target: the body everything is drawn around (-1: settings)
    double camYawDeg = -1000;  // --cam-yaw DEG: camera direction around the target at start (viewer checks)
    double camPitchDeg = -1000;   // --cam-pitch DEG (90: looking straight down on the ecliptic)
    int focus = -1;           // --focus BODY|ship: camera target at start (body id; ship: 99)
    double camDistance = 0;   // --cam-distance MM: camera distance at start (Mm)
    double speed = 0;         // --speed N: viewer playback speed, multiple of real time

    bool headless = false;    // --headless: no window
    std::string check;        // --check <name>
    bool generate = false;    // --generate-ephemeris: write a new ephemeris (see nbody.cuh)
    double startDay = 0;      // --start-day D
    double days = 7;          // --days N
    int flat = 0;             // physicsFlags of --generate-ephemeris; --flattening: every planet's
    double frameStep = 10;    // --frame-step S: stored seconds per ephemeris frame (a multiple of the 10 s integration step)
    std::string genOut;       // --out FILE (must not exist outside out/)
    std::string bodies = "data/bodies_2026-01-01.txt";      // --bodies FILE|legacy: start data for --generate-ephemeris
    std::string horizons = "data/horizons_2026-01-08.txt";  // --horizons FILE: reference states for --check horizons
};

constexpr int kTargetFrame = 100;   // CliOptions::frame: the trip's target, whatever it is
bool parseCli(int argc, char** argv, CliOptions& o);
int runCheck(const CliOptions& o);

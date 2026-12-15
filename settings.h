#pragma once
// The settings Henry edits at the top of main.cpp, passed down as one struct.
#include "config.h"
#include <string>
#include <vector>

struct CliOptions;

enum class RunMode { SIM, VIEW };
enum class LunarDirection { BOTH, PROGRADE, RETROGRADE };
enum class Target { MOON, MARS };

// The values that belong to one destination. main.cpp fills one block per target; the chosen
// target's block is copied into the flat fields of RunSettings by resolveTarget.
struct TargetSettings {
    double orbitAltKm;       // circular orbit altitude above the target, km
    double maxPushKms;       // largest push delta-v, km/s
    double maxBrakeKms;      // largest brake delta-v, km/s
    double maxFlightDays;    // longest flight the search considers, days
    double ephemerisDays;    // simulated solar system length, days; 0 = automatic (flight + 10 orbits + margin)
    double frameStepSec;     // stored ephemeris frame step, s (a multiple of the 10 s integration step)
};

struct RunSettings {
    RunMode mode = RunMode::SIM;
    std::string pushStartKst = "2026-12-25 18:00:00";
    Target target = Target::MOON;
    bool runMars = false;               // MARS runs only with this set too
    TargetSettings moon{ 100, 3.2, 5.25, 6, 7, 10 };
    TargetSettings mars{ 300, 5.5, 5.25, 200, 0, 60 };
    // Flat values used by the run (from the chosen target's block; the command line may override them).
    double ephemerisDays = 7;
    double frameStepSec = 10;
    double maxFlightDays = 6;
    double parkingAltKm = 185;
    double lunarAltKm = 100;            // the target orbit altitude (the name is kept from the Moon-only code)
    double maxPushKms = 3.2;
    double maxBrakeKms = 5.25;
    double engineAccelMs2 = 10.5;
    LunarDirection lunarDirection = LunarDirection::BOTH;

    // Viewer at start
    double viewSpeed = 5000;
    std::string viewSwarms = "dim";       // dim | hidden | full
    bool viewLightDelay = true;           // the picture as its light reaches the camera (L key)
    std::string viewCamera = "earth";     // earth | moon | ship
    double viewCameraDistanceMm = 900;
    std::string viewFrame = "persistent"; // interplanetary trip: persistent | sun | earth | mars (V key)
    bool viewFineTune = true;             // fine-tune paths (F key)
    double viewMouseSensitivity = 0.0017; // radians of camera turn per pixel of mouse movement
    bool viewMarkers = true;              // rings marking bodies too small to see (B key)
    std::string viewWindow = "maximized"; // maximized | fullscreen | window (F11 toggles full screen)
    int viewWindowWidth = 1600, viewWindowHeight = 1200;   // for "window"

    MissionConfig cfg;                    // ADVANCED block (search tuning)
};

// Copies the chosen target's block into the flat fields (automatic ephemeris length included).
RunSettings resolveTarget(const RunSettings& s);
// Problems with the settings, one line each (empty if none).
std::vector<std::string> validateSettings(const RunSettings& s);
// The settings applied to a MissionConfig (orbits, limits, engine, direction).
MissionConfig missionConfig(const RunSettings& s);
// SIM or VIEW with no command-line arguments. Returns the process exit code.
// extra: --run-settings test runs pass --auto-exit / --screenshot through (nullptr otherwise).
int runFromSettings(const RunSettings& s, const CliOptions* extra);

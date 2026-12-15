#pragma once
// The settings Henry edits at the top of main.cpp, passed down as one struct.
#include "config.h"
#include <string>
#include <vector>

struct CliOptions;

enum class RunMode { SIM, VIEW };
enum class LunarDirection { BOTH, PROGRADE, RETROGRADE };

struct RunSettings {
    RunMode mode = RunMode::SIM;
    std::string pushStartKst = "2026-12-25 18:00:00";
    double ephemerisDays = 7;
    double parkingAltKm = 185;
    double lunarAltKm = 100;
    double maxPushKms = 3.2;
    double maxBrakeKms = 5.25;
    double engineAccelMs2 = 10.5;
    LunarDirection lunarDirection = LunarDirection::BOTH;

    // Viewer at start
    double viewSpeed = 5000;
    std::string viewSwarms = "dim";       // dim | hidden | full
    bool viewLightDelay = false;
    std::string viewCamera = "earth";     // earth | moon | ship
    double viewCameraDistanceMm = 900;
    bool viewFineTune = true;             // fine-tune paths (F key)
    double viewMouseSensitivity = 0.0017; // radians of camera turn per pixel of mouse movement

    MissionConfig cfg;                    // ADVANCED block (search tuning)
};

// Problems with the settings, one line each (empty if none).
std::vector<std::string> validateSettings(const RunSettings& s);
// The settings applied to a MissionConfig (orbits, limits, engine, direction).
MissionConfig missionConfig(const RunSettings& s);
// SIM or VIEW with no command-line arguments. Returns the process exit code.
// extra: --run-settings test runs pass --auto-exit / --screenshot through (nullptr otherwise).
int runFromSettings(const RunSettings& s, const CliOptions* extra);

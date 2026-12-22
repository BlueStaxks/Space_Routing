#pragma once
// The settings Henry edits at the top of main.cpp, passed down as one struct.
#include "config.h"
#include <string>
#include <vector>

struct CliOptions;

enum class RunMode { SIM, VIEW };
enum class LunarDirection { BOTH, PROGRADE, RETROGRADE };
enum class Target { MOON, MARS, TITAN, TRIP };   // TRIP: any trip, by the general search (TripSettings)

// Any trip: from an orbit around one body to an orbit around another. The search finds the dates, the pushes and the
// slingshots itself (route_run.cpp). Bodies by name: the planets, the Moon, Io, Europa, Titan, Triton ... (kBodyNames).
struct TripSettings {
    std::string from = "Moon", to = "Jupiter";
    double fromOrbitKm = 100, fromOrbitHighKm = 0;   // the start orbit's lowest and highest altitude. Highest 0: a round
    double toOrbitKm = 5000, toOrbitHighKm = 0;      // orbit, or if the limits do not allow that one, stretched as needed
    double maxPushKms = 5.5;            // push out of the start orbit
    double maxMiddleKms = 1.5;          // all pushes on the way together (deep space and slingshots)
    double maxBrakeKms = 5.25;          // brake into the target orbit
    std::string departureWindow = "2027-01-01,2027-12-31";   // UTC dates
    std::string slingshots = "auto";    // "auto", "none", or the planets that may be used: "Venus,Earth"
    int minSlingshots = 0, maxSlingshots = 3;
    double lowestPassKm = 300;          // lowest slingshot (Jupiter to Neptune: 3% of the radius if that is more)
    double maxFlightYears = 0;          // 0: worked out from the distance
    double effort = 1;                  // of the route finder: 3 tries three times as many routes
    int solve = 6;                      // so many of its best plans are solved in full physics
};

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

// Titan: Earth loop (push, one deep-space push, Earth slingshot) to a circular Titan orbit. Its own block:
// the departure is searched in a window (not pushStartKst), and the bodies come from one reusable file.
struct TitanSettings {
    double orbitAltKm = 1000;           // circular Titan orbit altitude, km (100 to 10000; the model has no atmosphere)
    double maxPushKms = 5.5;            // push from the parking orbit
    double maxMiddleKms = 1.5;          // the one deep-space push
    double maxBrakeKms = 5.25;          // brake into the Titan orbit
    double earthPassMinKm = 300;        // lowest Earth slingshot altitude
    std::string departureWindow = "2027-01-01,2027-12-31";   // UTC dates, the route designer's search window
    std::string seeds = "both";         // "both": the swarm search and the designer's seed, the shortest verified flight kept;
                                        // "swarm": the swarm search only; "designer": the designer's seed only
};

struct RunSettings {
    RunMode mode = RunMode::SIM;
    std::string pushStartKst = "2026-12-25 18:00:00";
    Target target = Target::MOON;
    bool runMars = false;               // MARS runs only with this set too
    TargetSettings moon{ 100, 3.2, 5.25, 6, 7, 10 };
    TargetSettings mars{ 300, 5.5, 5.25, 200, 0, 60 };
    TitanSettings titan;
    TripSettings trip;
    bool rebuildBodies = false;         // Titan and any trip: simulate the bodies again even if a saved file covers the span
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
    double viewParkedDays = 30;           // Titan and any trip: days the saved route goes on in the target orbit (0 to 60; SIM)
    std::string viewSwarms = "dim";       // dim | hidden | full
    bool viewLightDelay = true;           // the picture as its light reaches the camera (L key)
    std::string viewCamera = "auto";      // auto (a trip: the whole route from above; the others: Earth) | a body's name | ship
    double viewCameraDistanceMm = 900;
    std::string viewFrame = "sun";        // interplanetary trip: sun | earth | mars (V key)
    bool viewFineTune = true;             // fine-tune paths (F key)
    double viewMouseSensitivity = 0.0017; // radians of camera turn per pixel of mouse movement
    bool viewMarkers = true;              // rings marking bodies too small to see (B key)
    std::string viewWindow = "maximized"; // maximized | fullscreen | window (F11 toggles full screen)
    int viewWindowWidth = 1600, viewWindowHeight = 1200;   // for "window"

    MissionConfig cfg;                    // ADVANCED block (search tuning)
};

// Sets one line of the trip's settings from "name=value" (the command line). False if there is no such line.
bool setTripLine(TripSettings& t, const std::string& line);
// Copies the chosen target's block into the flat fields (automatic ephemeris length included).
RunSettings resolveTarget(const RunSettings& s);
// Problems with the settings, one line each (empty if none).
std::vector<std::string> validateSettings(const RunSettings& s);
// The settings applied to a MissionConfig (orbits, limits, engine, direction).
MissionConfig missionConfig(const RunSettings& s);
// SIM or VIEW with no command-line arguments. Returns the process exit code.
// extra: --run-settings test runs pass --auto-exit / --screenshot through (nullptr otherwise).
int runFromSettings(const RunSettings& s, const CliOptions* extra);

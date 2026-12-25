#pragma once
// The settings Henry edits at the top of main.cpp, passed down as one struct.
#include <string>

struct CliOptions;

enum class RunMode { SIM, VIEW };

// The trip: from an orbit around one body to an orbit around another. The search finds the dates, the pushes and the
// slingshots itself (route_run.cpp). Bodies by name: the planets, the Moon, Io, Europa, Titan, Triton ... (kBodyNames).
struct TripSettings {
    std::string from = "Moon", to = "Jupiter";
    double fromOrbitKm = 100, fromOrbitHighKm = 0;   // the start orbit's lowest and highest altitude. Highest 0: a round
    double toOrbitKm = 5000, toOrbitHighKm = 0;      // orbit, or if the fuel is not enough for that one, stretched as needed
    std::string departureWindow = "2027-01-01,2027-12-31";   // UTC dates
    std::string slingshots = "auto";    // "auto", "none", or the planets that may be used: "Venus,Earth"
    int minSlingshots = 0, maxSlingshots = 3;
    double lowestPassKm = 300;          // lowest slingshot (Jupiter to Neptune: 3% of the equator's radius if that is more)
    double maxFlightYears = 0;          // 0: worked out from the distance
    double effort = 1;                  // of the route finder: 3 tries three times as many routes
    int solve = 6;                      // so many of its best plans are solved in full physics
};

// The ship. It gets lighter as it burns its fuel, so the same thrust speeds it up more and more. Its fuel is the one limit on
// everything the engine does: the push out of the start orbit, all pushes on the way and the brake.
struct ShipSettings {
    double startTons = 5000;            // with full tanks
    double fuelPercent = 80;            // of that; the rest is the empty ship and its cargo
    double ispSeconds = 900;            // how far the engine gets with its fuel: nuclear thermal 900, the best chemical ones 450
    double thrustMN = 52.5;             // on 5000 t: 10.5 m/s^2
    double maxG = 4;                    // the engine is throttled where the crew would feel more than this; 0: never
};

struct RunSettings {
    RunMode mode = RunMode::SIM;
    TripSettings trip;
    ShipSettings ship;
    bool rebuildBodies = false;           // simulate the bodies again even if a saved file covers the span

    // Viewer at start
    double viewSpeed = 0;                 // multiple of real time; 0: the whole flight in about a minute
    double viewParkedDays = 30;           // days the saved route goes on in the target orbit (0 to 60; SIM)
    std::string viewOtherRoutes = "dim";  // dim | hidden | full (H key)
    bool viewLightDelay = true;           // the picture as its light reaches the camera (L key)
    std::string viewCamera = "auto";      // auto (the whole route from above) | a body's name | ship
    double viewCameraDistanceMm = 900;
    std::string viewFrame = "sun";        // a body's name (V key)
    double viewMouseSensitivity = 0.0017; // radians of camera turn per pixel of mouse movement
    bool viewMarkers = true;              // rings marking bodies too small to see (B key)
    std::string viewWindow = "maximized"; // maximized | fullscreen | window (F11 toggles full screen)
    int viewWindowWidth = 1600, viewWindowHeight = 1200;   // for "window"
};

// Sets one line of the trip's or the ship's settings from "name=value" (the command line). False if there is no such line.
bool setTripLine(TripSettings& t, const std::string& line);
bool setShipLine(ShipSettings& ship, const std::string& line);
// SIM or VIEW. Returns the process exit code. extra: --run-settings passes the viewer options of the command line
// through (nullptr: started without any).
int runFromSettings(const RunSettings& s, const CliOptions* extra);

// Entry point.
//   No arguments (Ctrl+F5 in Visual Studio): runs the SETTINGS block below, SIM or VIEW.
//   With arguments: see --help (headless.cpp).
#include "settings.h"
#include "app.h"
#include "headless.h"
#include "solar_system_data.h"
#include "nbody.cuh"
#include <filesystem>
#include <cstdio>
#include <cmath>

static RunSettings settings() {
    RunSettings s;
    // =====================================================================================
    //  SETTINGS: change these, then Ctrl+F5.
    // =====================================================================================
    s.mode = RunMode::SIM;                                  // SIM: simulate the bodies (if no saved file fits), search, check, save, then show.
                                                            // VIEW: show the saved result for these settings (no search).

    // The trip: from an orbit around one body to an orbit around another. The search finds the dates, the pushes and the
    // slingshots by itself and keeps the route that is there first: the earliest arrival date it can check. That is not always
    // the shortest flight: 200 days from now on arrive before 100 days that can only begin in 110 days.
    //
    // Every body you can write in from and to (capital letters do not matter), with the highest orbit in km that holds there:
    //   "Mercury"  85800
    //   "Venus"    398000
    //   "Earth"    591000       its moon:  "Moon" 22800
    //   "Mars"     430000       (Phobos and Deimos are too small to orbit)
    //   "Jupiter"  21100000     its moons: "Io" 2400, "Europa" 3900, "Ganymede" 10000, "Callisto" 17600
    //   "Saturn"   26000000     its moons: "Mimas" 10, "Enceladus" 120, "Tethys" 310, "Dione" 740, "Rhea" 1560, "Titan" 18300, "Iapetus" 13700
    //   "Uranus"   28100000     its moons: "Miranda" 90, "Ariel" 710, "Umbriel" 1220, "Titania" 3320, "Oberon" 4550
    //   "Neptune"  46400000     its moon:  "Triton" 4480
    // From planet to planet the ship flies around the Sun. Between moons of one planet (Callisto to Io), or from a planet to its
    // own moon and back, it flies around that planet.
    s.trip.from = "Callisto";
    s.trip.to = "Io";
    s.trip.fromOrbitKm = 100;                               // start orbit, lowest altitude, km
    s.trip.toOrbitKm = 500;                                 // target orbit, lowest altitude, km
    s.trip.fromOrbitHighKm = 0;                             // highest altitude, km. 0 = a round orbit, or if the fuel is not enough for that,
    s.trip.toOrbitHighKm = 0;                               //   stretched as far as needed: the target orbit first, then the start orbit
    s.trip.departureWindow = "2027-01-01,2027-12-31";       // departure dates searched (UTC), from 2026-01-01 on; its first minute counts as now
    s.trip.slingshots = "auto";                             // "auto", "none", or the planets that may be used: "Venus,Earth" (at one planet: its moons)
    s.trip.minSlingshots = 0;                               // 1: only routes with a slingshot, even if a direct flight arrives earlier
    s.trip.maxSlingshots = 3;                               // 0 to 5; more take a little longer to search and may find an earlier route
    s.trip.lowestPassKm = 300;                              // lowest slingshot altitude, km (Jupiter to Neptune: 3% of the equator's radius if that is more)
    s.trip.maxFlightYears = 0;                              // longest flight; 0 = worked out from the distance (at most 20)
    s.trip.effort = 1;                                      // 3 = the route finder tries three times as many routes
    s.trip.solve = 6;                                       // so many of its best plans are solved in full physics

    // The ship. Its fuel is the limit for everything the engine does: push out of the start orbit + all pushes on the way + brake
    // into the target orbit. The search decides how to share it for the earliest arrival. The ship gets lighter as it burns it.
    // 80% fuel at an Isp of 900 s gives 14.2 km/s in all (70%: 10.6, 85%: 16.7, 90%: 20.3).
    s.ship.startTons = 5000;                                // the whole ship at the start, with full tanks, tons
    s.ship.fuelPercent = 80;                                // so much of that is fuel (at most 99); the rest is the empty ship and its cargo
    s.ship.ispSeconds = 900;                                // nuclear thermal engine: 900. The best chemical ones: 450
    s.ship.thrustMN = 52.5;                                 // thrust, constant. On 5000 tons: 10.5 m/s^2, 1.07 G; more as the ship gets lighter
    s.ship.maxG = 4;                                        // the engine is throttled so that the crew never feels more than this; 0 = no limit
    s.rebuildBodies = false;                                // true: simulate the bodies again even if a saved file covers the span

    // Viewer at start (keys change them while it runs: [ ] R Space H L V B F11; camera E M A(Mars) J(Jupiter) G(Saturn) N(Titan) U(Sun)
    // S(ship), C: the next body of the route).
    s.viewSpeed = 0;                                        // playback speed, multiple of real time (1 = real time; 0 = the whole flight in about a minute)
    s.viewParkedDays = 30;                                  // days the viewer plays on in the target orbit after arrival (0 to 60; saved by SIM)
    s.viewOtherRoutes = "dim";                              // the other routes that were worked out: "dim", "hidden" or "full" (H key)
    s.viewLightDelay = true;                                // the picture as its light reaches the camera: the scene at the true time minus camera distance / c (L key)
    s.viewCamera = "auto";                                  // camera at the start: "auto" (the whole route from above), "ship" or any body: "earth", "jupiter" ...
    s.viewCameraDistanceMm = 900;                           // camera distance from it, Mm (1 Mm = 1000 km; not used by "auto")
    s.viewFrame = "sun";                                    // trips between planets: every line drawn around "sun" (a trip at one planet: around that planet), "earth" or another body (V key)
    s.viewMarkers = true;                                   // a ring marks the Sun, a planet or the Moon when it is smaller than 3 pixels on screen (B key)
    s.viewWindow = "maximized";                             // viewer window: "maximized" (fills the screen, with title bar), "fullscreen" or "window" (F11 toggles full screen)
    s.viewWindowWidth = 1600; s.viewWindowHeight = 1200;    // size for "window", pixels
    s.viewMouseSensitivity = 0.0017;                        // camera turn per pixel of mouse movement, radians (was 0.005)
    return s;
}

// Refuses to replace a file outside out/ (ephemeris.bin and the other recorded data are never overwritten).
static bool safeToWrite(const std::string& path) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (!fs::exists(path, ec)) return true;
    fs::path rel = fs::relative(fs::absolute(path), fs::absolute("out"), ec);
    if (!ec && !rel.empty() && rel.native()[0] != L'.') return true;
    printf("%s already exists outside out/: refusing to overwrite it\n", path.c_str());
    return false;
}

int main(int argc, char** argv) {
    RunSettings s = settings();
    if (argc == 1) return runFromSettings(s, nullptr);

    CliOptions cli;
    cli.mouseSensitivity = s.viewMouseSensitivity;
    cli.showMarkers = s.viewMarkers;
    cli.windowMode = s.viewWindow; cli.windowW = s.viewWindowWidth; cli.windowH = s.viewWindowHeight;
    if (!parseCli(argc, argv, cli)) return 2;
    if (cli.runSettings) {
        if (cli.mode == "sim") s.mode = RunMode::SIM;
        else if (cli.mode == "view") s.mode = RunMode::VIEW;
        for (const std::string& line : cli.trip) if (!setTripLine(s.trip, line)) { printf("--trip %s: s.trip has no such line\n", line.c_str()); return 2; }
        for (const std::string& line : cli.ship) if (!setShipLine(s.ship, line)) { printf("--ship %s: s.ship has no such line\n", line.c_str()); return 2; }
        return runFromSettings(s, &cli);
    }
    if (cli.generate) {
        BodySet bodies;
        if (cli.bodies == "legacy") legacyBodySet(bodies);
        else if (!loadBodyFile(cli.bodies, bodies)) return 1;
        if (!safeToWrite(cli.genOut) || !safeToWrite(bodySidecar(cli.genOut))) return 1;
        std::filesystem::path parent = std::filesystem::path(cli.genOut).parent_path();
        if (!parent.empty()) std::filesystem::create_directories(parent);
        int every = (int)lround(cli.frameStep / 10.0);
        if (every < 1 || fabs(every * 10.0 - cli.frameStep) > 1e-9) { printf("--frame-step must be a multiple of 10 s\n"); return 2; }
        return generateEphemeris(bodies, cli.startDay, cli.days, 10.0, cli.genOut.c_str(), every, cli.flat) ? 0 : 1;
    }
    return cli.headless ? runCheck(cli) : runWindowed(cli);
}

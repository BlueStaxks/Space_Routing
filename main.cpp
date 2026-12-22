// Entry point.
//   No arguments (Ctrl+F5 in Visual Studio): runs the SETTINGS block below, SIM or VIEW.
//   With arguments: the command-line tools (checks, benchmarks, --search, --viewer, tools\route_at.ps1).
//   Their values start from the blocks below; --parking-alt-km and the other options override them.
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
    s.target = Target::TRIP;                                // Target::TRIP: any trip, set right below, by the general search.
                                                            // Target::MOON, Target::MARS, Target::TITAN: the older searches for one trip each.

    // Any trip: from an orbit around one body to an orbit around another. The search finds the dates, the pushes and the
    // slingshots by itself and keeps the shortest flight it can check.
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
    s.trip.fromOrbitHighKm = 0;                             // highest altitude, km. 0 = a round orbit, or where the push limit is too small
    s.trip.toOrbitHighKm = 0;                               //   to leave (the brake limit to reach) a round one, stretched as far as needed
    s.trip.maxPushKms = 5.5;                                // push out of the start orbit, km/s
    s.trip.maxMiddleKms = 1.5;                              // all pushes on the way together, km/s (deep space and slingshots; at least 0.001 is used)
    s.trip.maxBrakeKms = 7;                                 // brake into the target orbit, km/s
    s.trip.departureWindow = "2027-01-01,2027-12-31";       // departure dates searched (UTC), from 2026-01-01 on
    s.trip.slingshots = "auto";                             // "auto", "none", or the planets that may be used: "Venus,Earth" (at one planet: its moons)
    s.trip.minSlingshots = 0;                               // 1: only routes with a slingshot, even if a direct flight is shorter
    s.trip.maxSlingshots = 3;                               // 0 to 5; every one more takes about 3 times as long to search
    s.trip.lowestPassKm = 300;                              // lowest slingshot altitude, km (Jupiter to Neptune: 3% of the radius if that is more)
    s.trip.maxFlightYears = 0;                              // longest flight; 0 = worked out from the distance (at most 20)
    s.trip.effort = 1;                                      // 3 = the route finder tries three times as many routes
    s.trip.solve = 6;                                       // so many of its best plans are solved in full physics

    // The older searches (MOON, MARS, TITAN)
    s.pushStartKst = "2026-12-25 18:00:00";                 // push ignition, Korea time (UTC+9), "YYYY-MM-DD HH:MM:SS".
                                                            // The ship is on the parking orbit; the search picks where.
    s.runMars = true;                                       // a MARS SIM runs only with this true as well (long ephemeris, long search)
    s.parkingAltKm = 185;                                   // parking orbit altitude above Earth, km (150 to 2000)
    s.engineAccelMs2 = 10.5;                                // every search: engine acceleration, m/s^2, constant, no mass loss (1 to 100)
    s.lunarDirection = LunarDirection::BOTH;                // target orbit direction: BOTH, PROGRADE or RETROGRADE

    // Per target. Only the chosen target's line is used.
    //            orbit alt km | max push km/s | max brake km/s | longest flight days | ephemeris days (0 = auto) | stored frame s
    s.moon = {        100,           3.2,            5.25,              6,                    7,                     10 };
    s.mars = {       3000,           5.5,            5.25,            200,                    0,                     60 };
    //  Moon orbit 20 to 500 km, Mars orbit 100 to 5000 km. Push 3.2 km/s = 305 s and brake 5.25 km/s = 500 s at 10.5 m/s^2.
    //  Auto ephemeris = longest flight + 10 target orbits + half a day. Stored frame: 10 to 600 s (integration stays at 10 s).
    // Titan (Earth loop: push, one deep-space push, Earth slingshot, brake into a circular Titan orbit). pushStartKst is not
    // used: the departure is searched in the window. The bodies (2027-2035) are simulated once and reused (s.rebuildBodies).
    s.titan.orbitAltKm = 1000;                              // circular Titan orbit altitude, km (100 to 10000; no atmosphere in the model)
    s.titan.maxPushKms = 5.5;                               // push from the parking orbit, km/s
    s.titan.maxMiddleKms = 1.5;                             // the one deep-space push, km/s
    s.titan.maxBrakeKms = 5.25;                             // brake into the Titan orbit, km/s
    s.titan.earthPassMinKm = 300;                           // lowest Earth slingshot altitude, km
    s.titan.departureWindow = "2027-01-01,2027-12-31";      // departure dates searched (UTC)
    s.titan.seeds = "both";                                 // "both" (swarm search and the designer's seed, the shortest verified flight kept), "swarm" or "designer"
    s.rebuildBodies = false;                                // TITAN and TRIP, true: simulate the bodies again even if a saved file covers the span

    // Viewer at start (keys change them while it runs: [ ] R Space H L F V B F11; camera E M A(Mars) J(Jupiter) G(Saturn) N(Titan) U(Sun)
    // S(ship), C: the next body of the route).
    s.viewSpeed = 0;                                        // playback speed, multiple of real time (1 = real time; 0 = the whole flight in about a minute)
    s.viewParkedDays = 30;                                  // TITAN and TRIP: days the viewer plays on in the target orbit after arrival (0 to 60; saved by SIM)
    s.viewSwarms = "dim";                                   // coarse swarm paths not chosen: "dim", "hidden" or "full" (H key)
    s.viewLightDelay = true;                                // the picture as its light reaches the camera: the scene at the true time minus camera distance / c (L key)
    s.viewCamera = "auto";                                  // camera at the start: "auto" (TRIP: the whole route from above; the others: Earth), "ship" or any body: "earth", "jupiter" ...
    s.viewCameraDistanceMm = 900;                           // camera distance from it, Mm (1 Mm = 1000 km; not used by a TRIP's "auto")
    s.viewFrame = "sun";                                    // trips between planets: every line drawn around "sun" (a trip at one planet: around that planet), "earth" or another body (V key)
    s.viewFineTune = true;                                  // show the fine-tune paths (green: the refine's trial flights; F key)
    s.viewMarkers = true;                                   // a ring marks the Sun, a planet or the Moon when it is smaller than 3 pixels on screen (B key)
    s.viewWindow = "maximized";                             // viewer window: "maximized" (fills the screen, with title bar), "fullscreen" or "window" (F11 toggles full screen)
    s.viewWindowWidth = 1600; s.viewWindowHeight = 1200;    // size for "window", pixels
    s.viewMouseSensitivity = 0.0017;                        // camera turn per pixel of mouse movement, radians (was 0.005)

    // =====================================================================================
    //  ADVANCED: search tuning. The defaults found the routes so far; change with care.
    // =====================================================================================
    MissionConfig& c = s.cfg;
    c.fwdThetaCount = 4096;                                 // forward swarm: departure angles around the parking orbit
    c.fwdDvBelowMin = 0.015e-3;                             // forward swarm: push grid starts this far below the 2-body minimum (Mm/s)
    c.fwdDvStep0 = 0.001e-3;                                // forward swarm: push grid step at the minimum (Mm/s, 1 m/s) ...
    c.fwdDvStepGrowth = 0.040e-3;                           //   ... growing 1 m/s for every this much above it (Mm/s)
    c.fwdPruneAngle = 1.2;                                  // forward swarm: keep paths whose conic passes within this angle of the Moon (rad)
    c.fwdPruneApogeeMargin = 30.0;                          // forward swarm: conic apogee may fall this far short of the match sphere (Mm)
    c.bwdT2FirstHours = 12.0;                               // backward swarm: first arrival time after the push (h)
    c.bwdT2StepHours = 2.0;                                 // backward swarm: arrival time step (h)
    c.bwdThetaCount = 180;                                  // backward swarm: angles around the lunar orbit
    c.bwdDvStep = 0.025e-3;                                 // backward swarm: brake grid step (Mm/s, 25 m/s)
    c.targetSphereRadius = 66.0;                            // match sphere around the Moon (Mm)
    c.matchTolPos = 2.0;                                    // matcher: position tolerance on the sphere (Mm), doubled up to 3 times
    c.matchTolVel = 0.05e-3;                                // matcher: velocity tolerance (Mm/s, 50 m/s)
    c.matchTolTime = 3600.0;                                // matcher: time tolerance (s)
    c.matchKeepSeeds = 64;                                  // matcher: best pairs kept
    c.refineMaxSeeds = 12;                                  // refine: distinct seeds refined, shortest flight first
    c.refineMaxIter = 40;                                   // refine: Newton iterations per seed
    c.stepEta = 0.012;                                      // integrator: step <= stepEta x local dynamical time
    c.verifyLunarOrbits = 10;                               // verify: lunar orbits flown after the brake
    c.verifyAltTolKm = 20.0;                                // verify: altitude must stay within this of the lunar orbit altitude (km)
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
    RunSettings s = resolveTarget(settings());
    if (argc == 1) return runFromSettings(s, nullptr);

    CliOptions cli;
    cli.cfg = missionConfig(s);
    cli.showFine = s.viewFineTune;
    cli.mouseSensitivity = s.viewMouseSensitivity;
    cli.showMarkers = s.viewMarkers;
    cli.windowMode = s.viewWindow; cli.windowW = s.viewWindowWidth; cli.windowH = s.viewWindowHeight;
    if (!parseCli(argc, argv, cli)) return 2;
    if (cli.runSettings) {
        if (cli.mode == "sim") s.mode = RunMode::SIM;
        else if (cli.mode == "view") s.mode = RunMode::VIEW;
        if (!cli.pushKst.empty()) s.pushStartKst = cli.pushKst;
        if (cli.parkingAltKm >= 0) s.parkingAltKm = cli.parkingAltKm;
        if (cli.lunarAltKm >= 0) s.lunarAltKm = cli.lunarAltKm;
        if (!cli.target.empty()) {   // --target given: take that target's own SETTINGS lines
            s.target = cli.target == "trip" ? Target::TRIP : cli.target == "titan" ? Target::TITAN : cli.target == "mars" ? Target::MARS : Target::MOON;
            s = resolveTarget(s);
            if (cli.lunarAltKm >= 0) s.lunarAltKm = cli.lunarAltKm;
        }
        for (const std::string& line : cli.trip) if (!setTripLine(s.trip, line)) { printf("--trip %s: s.trip has no such line\n", line.c_str()); return 2; }
        if (s.target == Target::TITAN && cli.lunarAltKm >= 0) s.titan.orbitAltKm = cli.lunarAltKm;
        return runFromSettings(s, &cli);
    }
    if (cli.headless) {
        BodySet bodies;
        if (cli.generate) {
            if (cli.bodies == "legacy") legacyBodySet(bodies);
            else if (!loadBodyFile(cli.bodies, bodies)) return 1;
            if (!safeToWrite(cli.genOut) || !safeToWrite(bodySidecar(cli.genOut))) return 1;
            std::filesystem::path parent = std::filesystem::path(cli.genOut).parent_path();
            if (!parent.empty()) std::filesystem::create_directories(parent);
            int every = (int)lround(cli.frameStep / 10.0);
            if (every < 1 || fabs(every * 10.0 - cli.frameStep) > 1e-9) { printf("--frame-step must be a multiple of 10 s\n"); return 2; }
            return generateEphemeris(bodies, cli.startDay, cli.days, 10.0, cli.genOut.c_str(), every, cli.saturnJ2) ? 0 : 1;
        }
        if (!bodySetForEphemeris(cli.ephemeris, bodies)) return 1;
        return runHeadless(cli, bodies);
    }
    return runWindowed(cli);
}

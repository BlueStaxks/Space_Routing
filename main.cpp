// Entry point.
//   No arguments (Ctrl+F5 in Visual Studio): runs the SETTINGS block below, SIM or VIEW.
//   With arguments: the command-line tools (checks, benchmarks, --search, --viewer, tools\route_at.ps1).
//   Their values start from the blocks below; --parking-alt-km and the other options override them.
#include "settings.h"
#include "app.h"
#include "headless.h"
#include "solar_system_data.h"
#include "globals.h"
#include "nbody.cuh"
#include <filesystem>
#include <cstdio>
#include <cmath>

static RunSettings settings() {
    RunSettings s;
    // =====================================================================================
    //  SETTINGS: change these, then Ctrl+F5.
    // =====================================================================================
    s.mode = RunMode::VIEW;                   // SIM: download, build, search, verify, save, then show.
                                              // Titan: SIM recomputes the route in about 10 minutes with the saved bodies file.
                                              // VIEW: show the saved result for these settings (no search).
    s.pushStartKst = "2026-12-25 18:00:00";   // push ignition, Korea time (UTC+9), "YYYY-MM-DD HH:MM:SS".
                                              // The ship is on the parking orbit; the search picks where.
    s.target = Target::TITAN;                 // destination: Target::MOON, Target::MARS or Target::TITAN
    s.runMars = true;                         // a MARS SIM runs only with this true as well (long ephemeris, long search)
    s.parkingAltKm = 185;                     // parking orbit altitude above Earth, km (150 to 2000)
    s.engineAccelMs2 = 10.5;                  // engine acceleration, m/s^2, constant, no mass loss (1 to 100)
    s.lunarDirection = LunarDirection::BOTH;  // target orbit direction: BOTH, PROGRADE or RETROGRADE

    // Per target. Only the chosen target's line is used.
    //            orbit alt km | max push km/s | max brake km/s | longest flight days | ephemeris days (0 = auto) | stored frame s
    s.moon = {        100,           3.2,            5.25,              6,                    7,                     10 };
    s.mars = {        300,           5.5,            5.25,            200,                    0,                     60 };
    //  Moon orbit 20 to 500 km, Mars orbit 100 to 5000 km. Push 3.2 km/s = 305 s and brake 5.25 km/s = 500 s at 10.5 m/s^2.
    //  Auto ephemeris = longest flight + 10 target orbits + half a day. Stored frame: 10 to 600 s (integration stays at 10 s).
    // Titan (Earth loop: push, one deep-space push, Earth slingshot, brake into a circular Titan orbit). pushStartKst is not
    // used: the departure is searched in the window. The bodies (2027-2035) are simulated once and reused (s.rebuildBodies).
    s.titan.orbitAltKm = 1000;                // circular Titan orbit altitude, km (100 to 10000; no atmosphere in the model)
    s.titan.maxPushKms = 5.5;                 // push from the parking orbit, km/s
    s.titan.maxMiddleKms = 1.5;               // the one deep-space push, km/s
    s.titan.maxBrakeKms = 5.25;               // brake into the Titan orbit, km/s
    s.titan.earthPassMinKm = 300;             // lowest Earth slingshot altitude, km
    s.titan.departureWindow = "2027-01-01,2027-12-31";   // departure dates searched (UTC)
    s.titan.seeds = "both";                   // "both" (swarm search and the designer's seed, the earliest verified route kept), "swarm" or "designer"
    s.rebuildBodies = false;                  // true: simulate the bodies again even if a saved file covers the span

    // Viewer at start (keys change them while it runs: [ ] R Space H L F V B F11; camera E M A(Mars) G(Saturn) N(Titan) U(Sun) S).
    s.viewSpeed = 0;                          // playback speed, multiple of real time (1 = real time; 0 = the whole flight in about a minute)
    s.viewParkedDays = 30;                    // Titan: days the viewer plays on in the Titan orbit after arrival (0 to 60; saved by SIM)
    s.viewSwarms = "dim";                     // coarse swarm paths not chosen: "dim", "hidden" or "full" (H key)
    s.viewLightDelay = true;                  // the picture as its light reaches the camera: the scene at the true time minus camera distance / c (L key)
    s.viewCamera = "earth";                   // camera follows "earth", "moon", "mars", "saturn", "titan", "sun" or "ship"
    s.viewCameraDistanceMm = 900;             // camera distance from it, Mm (1 Mm = 1000 km)
    s.viewFrame = "sun";                      // Mars / Titan trip: every line drawn around "sun", "earth" or the target ("mars" / "titan") (V key)
    s.viewFineTune = true;                    // show the fine-tune paths (green: the refine's trial flights; F key)
    s.viewMarkers = true;                     // a ring marks the Sun, a planet or the Moon when it is smaller than 3 pixels on screen (B key)
    s.viewWindow = "maximized";               // viewer window: "maximized" (fills the screen, with title bar), "fullscreen" or "window" (F11 toggles full screen)
    s.viewWindowWidth = 1600; s.viewWindowHeight = 1200;   // size for "window", pixels
    s.viewMouseSensitivity = 0.0017;          // camera turn per pixel of mouse movement, radians (was 0.005)

    // =====================================================================================
    //  ADVANCED: search tuning. The defaults found the routes so far; change with care.
    // =====================================================================================
    MissionConfig& c = s.cfg;
    c.fwdThetaCount = 4096;                   // forward swarm: departure angles around the parking orbit
    c.fwdDvBelowMin = 0.015e-3;               // forward swarm: push grid starts this far below the 2-body minimum (Mm/s)
    c.fwdDvStep0 = 0.001e-3;                  // forward swarm: push grid step at the minimum (Mm/s, 1 m/s) ...
    c.fwdDvStepGrowth = 0.040e-3;             //   ... growing 1 m/s for every this much above it (Mm/s)
    c.fwdPruneAngle = 1.2;                    // forward swarm: keep paths whose conic passes within this angle of the Moon (rad)
    c.fwdPruneApogeeMargin = 30.0;            // forward swarm: conic apogee may fall this far short of the match sphere (Mm)
    c.bwdT2FirstHours = 12.0;                 // backward swarm: first arrival time after the push (h)
    c.bwdT2StepHours = 2.0;                   // backward swarm: arrival time step (h)
    c.bwdThetaCount = 180;                    // backward swarm: angles around the lunar orbit
    c.bwdDvStep = 0.025e-3;                   // backward swarm: brake grid step (Mm/s, 25 m/s)
    c.targetSphereRadius = 66.0;                // match sphere around the Moon (Mm)
    c.matchTolPos = 2.0;                      // matcher: position tolerance on the sphere (Mm), doubled up to 3 times
    c.matchTolVel = 0.05e-3;                  // matcher: velocity tolerance (Mm/s, 50 m/s)
    c.matchTolTime = 3600.0;                  // matcher: time tolerance (s)
    c.matchKeepSeeds = 64;                    // matcher: best pairs kept
    c.refineMaxSeeds = 12;                    // refine: distinct seeds refined, shortest flight first
    c.refineMaxIter = 40;                     // refine: Newton iterations per seed
    c.stepEta = 0.012;                        // integrator: step <= stepEta x local dynamical time
    c.verifyLunarOrbits = 10;                 // verify: lunar orbits flown after the brake
    c.verifyAltTolKm = 20.0;                  // verify: altitude must stay within this of the lunar orbit altitude (km)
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
        Target want = cli.cfg.targetId == 16 ? Target::TITAN : cli.cfg.targetId == 4 ? Target::MARS : Target::MOON;
        if (want != s.target) {   // --target given: take that target's own SETTINGS lines
            s.target = want;
            s = resolveTarget(s);
            if (cli.lunarAltKm >= 0) s.lunarAltKm = cli.lunarAltKm;
        }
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

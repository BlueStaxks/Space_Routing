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

static RunSettings settings() {
    RunSettings s;
    // =====================================================================================
    //  SETTINGS: change these, then Ctrl+F5.
    // =====================================================================================
    s.mode = RunMode::SIM;                    // SIM: download, build, search, verify, save, then show.
                                              // VIEW: show the saved result for these settings (no search).
    s.pushStartKst = "2026-12-25 18:00:00";   // push ignition, Korea time (UTC+9), "YYYY-MM-DD HH:MM:SS".
                                              // The ship is on the parking orbit; the search picks where.
    s.parkingAltKm = 185;                     // parking orbit altitude above Earth, km (150 to 2000)
    s.lunarAltKm = 100;                       // lunar orbit altitude above the Moon, km (20 to 500)
    s.maxPushKms = 3.2;                       // largest push delta-v, km/s (3.2 = 305 s at 10.5 m/s^2)
    s.maxBrakeKms = 5.25;                     // largest brake delta-v, km/s (5.25 = 500 s at 10.5 m/s^2)
    s.engineAccelMs2 = 10.5;                  // engine acceleration, m/s^2, constant, no mass loss (1 to 100)
    s.lunarDirection = LunarDirection::BOTH;  // lunar orbit direction: BOTH, PROGRADE or RETROGRADE
    s.ephemerisDays = 7;                      // length of the simulated solar system, days (3 to 30)

    // Viewer at start (keys change them while it runs: [ ] R Space H L E M S).
    s.viewSpeed = 5000;                       // playback speed, multiple of real time (1 = real time)
    s.viewSwarms = "dim";                     // coarse swarm paths not chosen: "dim", "hidden" or "full" (H key)
    s.viewLightDelay = false;                 // true: bodies where their light shows them (L key)
    s.viewCamera = "earth";                   // camera follows "earth", "moon" or "ship"
    s.viewCameraDistanceMm = 900;             // camera distance from it, Mm (1 Mm = 1000 km)
    s.viewFineTune = true;                    // show the fine-tune paths (green: the refine's trial flights; F key)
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
    c.maxFlightDays = 6.0;                    // forward paths stop after this long (days)
    c.bwdT2FirstHours = 12.0;                 // backward swarm: first arrival time after the push (h)
    c.bwdT2StepHours = 2.0;                   // backward swarm: arrival time step (h)
    c.bwdThetaCount = 180;                    // backward swarm: angles around the lunar orbit
    c.bwdDvStep = 0.025e-3;                   // backward swarm: brake grid step (Mm/s, 25 m/s)
    c.moonSphereRadius = 66.0;                // match sphere around the Moon (Mm)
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
    RunSettings s = settings();
    if (argc == 1) return runFromSettings(s, nullptr);

    CliOptions cli;
    cli.cfg = missionConfig(s);
    cli.showFine = s.viewFineTune;
    cli.mouseSensitivity = s.viewMouseSensitivity;
    if (!parseCli(argc, argv, cli)) return 2;
    if (cli.runSettings) {
        if (cli.mode == "sim") s.mode = RunMode::SIM;
        else if (cli.mode == "view") s.mode = RunMode::VIEW;
        if (!cli.pushKst.empty()) s.pushStartKst = cli.pushKst;
        if (cli.parkingAltKm >= 0) s.parkingAltKm = cli.parkingAltKm;
        if (cli.lunarAltKm >= 0) s.lunarAltKm = cli.lunarAltKm;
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
            return generateEphemeris(bodies, cli.startDay, cli.days, 10.0, cli.genOut.c_str()) ? 0 : 1;
        }
        if (!bodySetForEphemeris(cli.ephemeris, bodies)) return 1;
        return runHeadless(cli, bodies);
    }
    return runWindowed(cli);
}

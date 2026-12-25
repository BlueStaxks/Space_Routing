// The command line, and the checks: no window, no OpenGL. Run with the project folder as the working directory.
#include "headless.h"
#include "solar_system_data.h"
#include "force_model.cuh"
#include "ephemeris.h"
#include "checks.h"
#include "route_trip.h"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <filesystem>

#ifdef _DEBUG
static const char* kBuildConfig = "Debug";
#else
static const char* kBuildConfig = "Release";
#endif

static void printUsage() {
    printf("Usage: CudaRuntime1.exe [options]\n"
           "  (no arguments)          run the SETTINGS block at the top of main.cpp (SIM or VIEW)\n"
           "  --viewer                windowed viewer on --out-dir (default out/) and --ephemeris\n"
           "  --headless --check mercury|bodysum|horizons|horizons-at|all\n"
           "                          mercury: the 1.5PN pull on Mercury; bodysum: the SIMD pull against the plain one;\n"
           "                          horizons: 29 bodies for 7 days vs JPL Horizons (--bodies, --horizons FILE);\n"
           "                          horizons-at: --ephemeris vs a file of tools/fetch_horizons_at.py\n"
           "  viewer: --auto-exit S, --screenshot FILE.png, --playback-frame N, --focus BODY|ship, --frame BODY|target, --cam-distance MM, --cam-yaw DEG, --cam-pitch DEG, --light-delay on|off, --speed N\n"
           "  --generate-ephemeris --start-day D --days N --out FILE\n"
           "                          run the N-body physics from the --bodies epoch (default data/bodies_2026-01-01.txt,\n"
           "                          2026-01-01 00:00 TDB; 'legacy' = old J2000 tables) to day D and record N days\n"
           "  --ephemeris FILE        ephemeris file (default ephemeris.bin)\n"
           "  --out-dir DIR           where outputs go (default out/)\n"
           "  --run-settings          run the SETTINGS block in main.cpp (what a run with no arguments does);\n"
           "                          with --mode sim|view and --trip NAME=VALUE (a line of s.trip, for example\n"
           "                          --trip from=Mars) or --ship NAME=VALUE (of s.ship) overriding it\n"
           "  --frame-step S          stored ephemeris frame step for --generate-ephemeris (default 10 s)\n"
           "  --flattening            --generate-ephemeris with the planets' flattening (J2)\n");
}

bool parseCli(int argc, char** argv, CliOptions& o) {
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&](std::string& dst) {
            if (i + 1 >= argc) { printf("Missing value after %s\n", a.c_str()); return false; }
            dst = argv[++i]; return true;
        };
        std::string v;
        auto number = [&](double& dst) { if (!next(v)) return false; dst = atof(v.c_str()); return true; };
        auto integer = [&](int& dst) { if (!next(v)) return false; dst = atoi(v.c_str()); return true; };
        if (a == "--headless") o.headless = true;
        else if (a == "--check") { if (!next(o.check)) return false; }
        else if (a == "--auto-exit") { if (!number(o.autoExit)) return false; }
        else if (a == "--screenshot") { if (!next(o.screenshot)) return false; }
        else if (a == "--light-delay") { if (!next(v)) return false; o.lightDelay = v != "off"; o.lightDelayOpt = o.lightDelay; }
        else if (a == "--cam-yaw") { if (!number(o.camYawDeg)) return false; }
        else if (a == "--cam-pitch") { if (!number(o.camPitchDeg)) return false; }
        else if (a == "--frame") {
            if (!next(v)) return false;
            o.frame = v == "target" ? kTargetFrame : bodyByName(v);
            if (o.frame < 0) { fprintf(stderr, "--frame must be a body's name or target\n"); return false; }
        }
        else if (a == "--focus") {
            if (!next(v)) return false;
            o.focus = v == "ship" ? 99 : bodyByName(v);
            if (o.focus < 0) { fprintf(stderr, "--focus must be a body's name or ship\n"); return false; }
        }
        else if (a == "--trip") { if (!next(v)) return false; o.trip.push_back(v); }
        else if (a == "--ship") { if (!next(v)) return false; o.ship.push_back(v); }
        else if (a == "--run-settings") o.runSettings = true;
        else if (a == "--viewer") {}
        else if (a == "--mode") { if (!next(o.mode)) return false; }
        else if (a == "--speed") { if (!number(o.speed)) return false; }
        else if (a == "--cam-distance") { if (!number(o.camDistance)) return false; }
        else if (a == "--playback-frame") { if (!integer(o.playbackFrame)) return false; }
        else if (a == "--generate-ephemeris") { o.generate = true; o.headless = true; }
        else if (a == "--start-day") { if (!number(o.startDay)) return false; }
        else if (a == "--flattening") o.flat = kAllFlat;
        else if (a == "--frame-step") { if (!number(o.frameStep)) return false; }
        else if (a == "--days") { if (!number(o.days)) return false; }
        else if (a == "--out") { if (!next(o.genOut)) return false; }
        else if (a == "--bodies") { if (!next(o.bodies)) return false; }
        else if (a == "--horizons") { if (!next(o.horizons)) return false; }
        else if (a == "--ephemeris") { if (!next(o.ephemeris)) return false; }
        else if (a == "--out-dir") { if (!next(o.outDir)) return false; if (!o.outDir.empty() && o.outDir.back() != '/' && o.outDir.back() != '\\') o.outDir += "/"; }
        else if (a == "--help" || a == "-h") { printUsage(); return false; }
        else { printf("Unknown argument: %s\n", a.c_str()); printUsage(); return false; }
    }
    if (o.generate && o.genOut.empty()) {
        printf("--generate-ephemeris needs --out FILE\n");
        return false;
    }
    if (!o.check.empty()) o.headless = true;
    if (o.headless && o.check.empty() && !o.generate) { printf("Nothing to do without a window: give --check or --generate-ephemeris.\n"); return false; }
    return true;
}

static void saveReport(const CliOptions& o, const std::string& name, const std::string& text) {
    printf("%s", text.c_str());
    std::string path = o.outDir + name + "_" + kBuildConfig + ".txt";
    if (FILE* f = fopen(path.c_str(), "w")) { fputs(text.c_str(), f); fclose(f); }
}

int runCheck(const CliOptions& o) {
    std::filesystem::create_directories(o.outDir.empty() ? "." : o.outDir);
    const bool all = o.check == "all";
    std::string text, r;
    int rc = 0;
    bool any = false;
    auto run = [&](int code) { text += r; rc |= code; any = true; };
    if (all || o.check == "mercury") run(checkMercury(r));
    if (all || o.check == "horizons") run(checkHorizons(o.bodies, o.horizons, r));
    if (all || o.check == "bodysum" || o.check == "horizons-at") {
        BodySet bodies;
        Ephemeris eph;
        if (!bodySetForEphemeris(o.ephemeris, bodies) || !eph.load(o.ephemeris, bodies.mass, bodies.spin)) return 1;
        printf("Bodies: %s, frame 0 = %s\n", bodies.source.c_str(), calendarAll(bodies.epochJD + bodies.frame0OffsetSec / 86400.0).c_str());
        if (o.check == "horizons-at") run(checkHorizonsAt(eph, o.bodies, o.horizons, r));
        else run(checkBodySum(eph, r));
    }
    if (!any) { printf("Unknown check: %s\n", o.check.c_str()); return 2; }
    saveReport(o, "check_" + o.check, text);
    return rc;
}

// SIM and VIEW for the SETTINGS block in main.cpp.
//   SIM : the bodies over the trip's span (a saved file that covers it, or simulated once from the NASA data) ->
//         the search (route_run.cpp) -> saved -> viewer.
//   VIEW: the viewer on the route saved for exactly these settings.
// Bodies: out/bodies/<first day>_<days>d_600s_j2/ephemeris.bin
// Routes: out/bodies/<...>/trip_<from>_<to>_<main values>_<hash of all values>/
#include "settings.h"
#include "app.h"
#include "headless.h"
#include "solar_system_data.h"
#include "bodies_cpu.h"
#include "route_run.h"
#include "ephemeris.h"
#include "text.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>

namespace fs = std::filesystem;

static std::vector<std::string> viewProblems(const RunSettings& s) {
    std::vector<std::string> e;
    if (s.viewOtherRoutes != "dim" && s.viewOtherRoutes != "hidden" && s.viewOtherRoutes != "full")
        e.push_back("viewOtherRoutes \"" + s.viewOtherRoutes + "\" must be dim, hidden or full");
    if (s.viewCamera != "auto" && s.viewCamera != "ship" && bodyByName(s.viewCamera) < 0) e.push_back("viewCamera \"" + s.viewCamera + "\" must be \"auto\", \"ship\" or a body's name (earth, moon, jupiter ...)");
    if (bodyByName(s.viewFrame) < 0) e.push_back("viewFrame \"" + s.viewFrame + "\" must be a body's name (sun, earth, mars ...)");
    if (!(s.viewSpeed >= 0 && s.viewSpeed <= 1e8)) e.push_back("viewSpeed must be 0 (automatic) to 100000000");
    if (!(s.viewCameraDistanceMm > 0)) e.push_back("viewCameraDistanceMm must be above 0");
    if (s.viewWindow != "maximized" && s.viewWindow != "fullscreen" && s.viewWindow != "window")
        e.push_back("viewWindow \"" + s.viewWindow + "\" must be maximized, fullscreen or window");
    if (s.viewWindowWidth < 320 || s.viewWindowHeight < 240) e.push_back("viewWindowWidth / viewWindowHeight must be at least 320 x 240");
    if (!(s.viewMouseSensitivity > 0 && s.viewMouseSensitivity <= 0.05)) e.push_back("viewMouseSensitivity must be above 0 and at most 0.05");
    return e;
}

// Keeps the console window open for the reader (not when started with command-line options), then ends
// with this exit code.
static int stop(const CliOptions* extra, int code) {
    if (!extra) {
        printf("\nPress Enter to close.\n");
        getchar();
    }
    return code;
}

static int stopForProblems(const CliOptions* extra, const std::vector<std::string>& problems) {
    printf("The SETTINGS block in main.cpp has %d problem%s:\n", (int)problems.size(), problems.size() > 1 ? "s" : "");
    for (auto& p : problems) printf("  - %s\n", p.c_str());
    return stop(extra, 2);
}

// The viewer on a saved route, with the view settings of the block unless the command line gave them.
static int openViewer(const RunSettings& s, const CliOptions* extra, const std::string& eph, const std::string& route) {
    CliOptions cli;
    if (extra) cli = *extra;
    cli.ephemeris = eph;
    cli.outDir = route;
    if (!(cli.speed > 0)) cli.speed = s.viewSpeed;
    cli.otherRoutes = s.viewOtherRoutes == "hidden" ? 1 : s.viewOtherRoutes == "full" ? 2 : 0;
    cli.lightDelay = cli.lightDelayOpt >= 0 ? cli.lightDelayOpt == 1 : s.viewLightDelay;
    if (cli.focus < 0 && s.viewCamera != "auto") cli.focus = s.viewCamera == "ship" ? 99 : bodyByName(s.viewCamera);
    if (!(cli.camDistance > 0) && cli.focus >= 0) cli.camDistance = s.viewCameraDistanceMm;   // ("auto": the viewer finds the place)
    if (cli.frame < 0) cli.frame = std::max(0, bodyByName(s.viewFrame));
    cli.mouseSensitivity = s.viewMouseSensitivity;
    cli.showMarkers = s.viewMarkers;
    cli.windowMode = s.viewWindow; cli.windowW = s.viewWindowWidth; cli.windowH = s.viewWindowHeight;
    return runWindowed(cli);
}

static double since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
}

// ---------------------------------------------------------------------------------------------
// The bodies
// ---------------------------------------------------------------------------------------------
// The shortest saved bodies file that covers a span (Julian dates, TDB; 600 s frames or finer, Saturn's J2), or "" if there
// is none.
static std::string findBodies(double from, double to) {
    std::error_code ec;
    if (!fs::exists("out/bodies", ec)) return "";
    std::string best, about;
    double bestDays = 1e300;
    for (auto& d : fs::directory_iterator("out/bodies", ec)) {
        fs::path p = d.path() / "ephemeris.bin";
        if (!fs::exists(p, ec) || !fs::exists(bodySidecar(p.string()), ec)) continue;
        std::ifstream in(p, std::ios::binary);
        EphHeader h;
        if (!readEphemerisHeader(in, p.string(), h) || h.version < 2) continue;
        const double days = (h.numFrames - 1) * h.dt / 86400.0, end = h.key.startJD + days;
        if (!(h.key.physicsFlags & kSaturnJ2Flag) || h.dt > 600 || h.key.startJD > from + 1e-6 || end < to || days >= bestDays) continue;
        bestDays = days; best = p.generic_string();
        about = fmt("built %s, %s to %s, frame step %g s", h.key.built, calendarAll(h.key.startJD).substr(0, 10).c_str(), calendarAll(end).substr(0, 10).c_str(), h.dt);
    }
    if (!best.empty()) printf("[1/4] Loaded bodies from %s (%s)\n", best.c_str(), about.c_str());
    return best;
}

// A new folder for a bodies file. A recorded file is never overwritten: then the folder gets the time in its name.
static std::string newBodiesFolder(int year, double days) {
    std::string dir = fmt("out/bodies/%04d0101_0000UTC_%gd_600s_j2", year, days);
    std::error_code ec;
    if (fs::exists(dir + "/ephemeris.bin", ec)) {
        char sfx[32]; std::time_t now = std::time(nullptr); std::tm lt; localtime_s(&lt, &now);
        strftime(sfx, sizeof sfx, "_%Y%m%d_%H%M%S", &lt);
        dir += sfx;
    }
    dir += "/";
    fs::create_directories(dir, ec);
    return dir;
}

// The bodies are simulated from the NASA data in the repository (no download), 8 years in well under a minute.
static const char* const kStartData = "data/bodies_2026-01-01.txt";

// Simulates the bodies from January 1 of the first year to January 1 after the last date. Returns the new file, or "".
static std::string simulateBodiesFor(const BodySet& start, const TripRequest& q) {
    const int first = atoi(calendarTDB(q.bodiesFrom).c_str()), last = atoi(calendarTDB(q.bodiesTo).c_str()) + 1;
    const double days = julianDate(last, 1, 1) - q.bodiesFrom;
    const std::string dir = newBodiesFolder(first, days), eph = dir + "ephemeris.bin", part = dir + "unfinished.bin";
    printf("[1/4] Simulating the bodies: %d-01-01 to %d-01-01, 29 bodies at 1.5PN with Saturn's J2, from %s, a frame every 600 s\n"
           "  -> %s (%.0f MB; done once, later runs load it)\n", first, last, start.source.c_str(), eph.c_str(), days * 144 * 29 * 24 / 1e6);
    const double lead = q.bodiesFrom + tdbMinusUtc(q.bodiesFrom) / 86400.0 - start.epochJD;
    std::error_code ec;
    if (!simulateBodies(start, lead, days, part, 600, kSaturnJ2Flag, 1)) return "";
    fs::rename(bodySidecar(part), bodySidecar(eph), ec);
    if (!ec) fs::rename(part, eph, ec);
    if (ec) { printf("Cannot rename %s\n", part.c_str()); return ""; }
    return eph;
}

// ---------------------------------------------------------------------------------------------
int runFromSettings(const RunSettings& s, const CliOptions* extra) {
    const auto t0 = std::chrono::steady_clock::now();
    BodySet start;
    if (!loadBodyFile(kStartData, start)) return stop(extra, 1);
    const TripRequest q = readTrip(s, start);
    std::vector<std::string> problems = q.problems;
    for (const std::string& p : viewProblems(s)) problems.push_back(p);
    if (!problems.empty()) return stopForProblems(extra, problems);
    const TripSettings& T = s.trip;
    printf("%s %s | leave %s UTC | ship %g t, %g t of it fuel: %.2f km/s for push, pushes on the way and brake together | %s\n", s.mode == RunMode::SIM ? "SIM" : "VIEW", q.name.c_str(),
           T.departureWindow.c_str(), q.trip.startTons, q.trip.fuelTons, q.trip.maxTotal * 1e3,
           q.trip.maxPasses == 0 ? "no slingshots" : fmt("%d to %d slingshots (%s)", q.trip.minPasses, q.trip.maxPasses, T.slingshots.c_str()).c_str());
    for (const std::string& n : q.notes) printf("  %s\n", n.c_str());

    std::string ephPath, route;
    std::error_code ec;
    if (s.mode == RunMode::VIEW) {
        fs::file_time_type newest{};                       // the same trip may lie next to more than one bodies file
        if (fs::exists("out/bodies", ec)) for (auto& d : fs::directory_iterator("out/bodies", ec)) {
            const std::string dir = d.path().generic_string() + "/", info = dir + q.folder + "/route_info.txt";
            if (!fs::exists(info, ec) || !fs::exists(dir + "ephemeris.bin", ec)) continue;
            const auto saved = fs::last_write_time(info, ec);
            if (!route.empty() && saved < newest) continue;
            newest = saved; ephPath = dir + "ephemeris.bin"; route = dir + q.folder + "/";
        }
        if (route.empty()) {
            printf("VIEW: there is no saved route for these settings. Set s.mode = RunMode::SIM in main.cpp to search it (it is then saved, and VIEW opens it).\n");
            return stop(extra, 1);
        }
        printf("  results folder: %s\n", route.c_str());
    } else {
        const double utc = tdbMinusUtc(q.bodiesFrom) / 86400.0;
        if (!s.rebuildBodies) ephPath = findBodies(q.windowFrom + utc, q.bodiesTo + utc);
        if (ephPath.empty()) ephPath = simulateBodiesFor(start, q);
        if (ephPath.empty()) return stop(extra, 1);
        route = fs::path(ephPath).parent_path().generic_string() + "/" + q.folder + "/";
        fs::create_directories(route, ec);
        printf("  results folder: %s\n", route.c_str());
        if (FILE* f = fopen((route + "settings.txt").c_str(), "w")) { fputs(q.settings.c_str(), f); fclose(f); }
        BodySet bodies;
        if (!bodySetForEphemeris(ephPath, bodies) || !searchTrip(s, q, ephPath, bodies, route)) return stop(extra, 1);
        printf("SIM done in %.1f min. [4/4] Opening the viewer.\n", since(t0) / 60.0);
    }
    return openViewer(s, extra, ephPath, route);
}

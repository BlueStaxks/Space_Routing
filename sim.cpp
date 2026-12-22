// SIM and VIEW modes for the SETTINGS block in main.cpp (no command-line arguments).
//   SIM : JPL start state (downloaded once per start time) -> ephemeris (built once per start time and
//         length) -> route search, timed-burn solve, 29-body verify -> saved -> viewer.
//   VIEW: viewer on the saved result for exactly these settings.
// Titan and any other trip (Target::TRIP) have their own sections below.
// Data:   out/sim/<start>KST_<days>d/            bodies.txt, horizons_plus7d.txt, ephemeris.bin
// Routes: out/sim/<start>KST_<days>d/<route>/    route*.bin, route_info.txt, route_summary.txt, settings.txt
#include "settings.h"
#include "app.h"
#include "headless.h"
#include "checks.h"
#include "search.h"
#include "nbody.cuh"
#include "solar_system_data.h"
#include "bodies_cpu.h"
#include "route_run.h"
#include "titan_flight.h"
#include "titan_seed.h"
#include "ephemeris.h"
#include "text.h"
#include <algorithm>
#include <chrono>
#include <fstream>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <filesystem>

namespace fs = std::filesystem;

// "YYYY-MM-DD HH:MM[:SS]" (KST) -> seconds since 1970 UTC. False if it is not a valid time.
static bool parseKst(const std::string& s, long long& utcSec, int v[6]) {
    v[5] = 0;
    int n = sscanf(s.c_str(), "%d-%d-%d %d:%d:%d", &v[0], &v[1], &v[2], &v[3], &v[4], &v[5]);
    if (n < 5 || v[0] < 1900 || v[0] > 2199 || v[1] < 1 || v[1] > 12 || v[2] < 1 || v[2] > 31 ||
        v[3] < 0 || v[3] > 23 || v[4] < 0 || v[4] > 59 || v[5] < 0 || v[5] > 59) return false;
    std::tm t = {};
    t.tm_year = v[0] - 1900; t.tm_mon = v[1] - 1; t.tm_mday = v[2];
    t.tm_hour = v[3]; t.tm_min = v[4]; t.tm_sec = v[5];
    long long asUtc = (long long)_mkgmtime(&t);
    if (asUtc == -1 || t.tm_mday != v[2]) return false;   // _mkgmtime normalises 2026-02-30 to March
    utcSec = asUtc - 9 * 3600;
    return true;
}

static bool isMars(const RunSettings& s) { return s.target == Target::MARS; }

RunSettings resolveTarget(const RunSettings& in) {
    RunSettings s = in;
    const TargetSettings& t = isMars(s) ? s.mars : s.moon;
    s.lunarAltKm = t.orbitAltKm;
    s.maxPushKms = t.maxPushKms;
    s.maxBrakeKms = t.maxBrakeKms;
    s.maxFlightDays = t.maxFlightDays;
    s.frameStepSec = t.frameStepSec;
    s.ephemerisDays = t.ephemerisDays;
    if (!(s.ephemerisDays > 0)) {
        // Automatic: the longest flight, then the brake and 10 target orbits (reserveAfterArrivalHours),
        // and half a day of margin, rounded up to whole days.
        MissionConfig c = s.cfg;
        setTarget(c, isMars(s) ? TARGET_MARS : TARGET_MOON);
        if (applyOrbitAltitudes(c, -1, s.lunarAltKm).empty())
            s.ephemerisDays = std::ceil(s.maxFlightDays + c.reserveAfterArrivalHours / 24.0 + 0.5);
    }
    return s;
}

MissionConfig missionConfig(const RunSettings& s) {
    MissionConfig c = s.cfg;
    setTarget(c, isMars(s) ? TARGET_MARS : TARGET_MOON);
    c.maxFlightDays = s.maxFlightDays;
    c.maxPushDv = s.maxPushKms * 1e-3;
    c.maxBrakeDv = s.maxBrakeKms * 1e-3;
    c.engineAccel = s.engineAccelMs2 * 1e-6;
    c.lunarDir = s.lunarDirection == LunarDirection::PROGRADE ? 1 : s.lunarDirection == LunarDirection::RETROGRADE ? -1 : 0;
    applyOrbitAltitudes(c, s.parkingAltKm, s.lunarAltKm);
    return c;
}

static std::vector<std::string> viewProblems(const RunSettings& s) {
    std::vector<std::string> e;
    if (s.viewSwarms != "dim" && s.viewSwarms != "hidden" && s.viewSwarms != "full")
        e.push_back("viewSwarms \"" + s.viewSwarms + "\" must be dim, hidden or full");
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

std::vector<std::string> validateSettings(const RunSettings& s) {
    std::vector<std::string> e;
    long long u; int v[6];
    if (!parseKst(s.pushStartKst, u, v))
        e.push_back("pushStartKst \"" + s.pushStartKst + "\" is not a valid time: write it as \"2026-12-25 18:00:00\"");
    const bool mars = isMars(s);
    const char* blk = mars ? "s.mars" : "s.moon";
    if (!(s.maxFlightDays >= 1 && s.maxFlightDays <= (mars ? 400 : 30)))
        e.push_back(std::string(blk) + " maxFlightDays " + fmt("%g", s.maxFlightDays) + (mars ? " is outside 1 to 400 days" : " is outside 1 to 30 days"));
    if (!(s.ephemerisDays >= 3 && s.ephemerisDays <= 400))
        e.push_back(std::string(blk) + " ephemerisDays " + fmt("%g", s.ephemerisDays) + " is outside 3 to 400 days");
    else if (s.ephemerisDays < s.maxFlightDays + 0.5)
        e.push_back(std::string(blk) + " ephemerisDays " + fmt("%g", s.ephemerisDays) + " is shorter than the longest flight plus the orbits (use 0 for automatic)");
    {
        int every = (int)std::lround(s.frameStepSec / 10.0);
        if (every < 1 || every > 60 || std::fabs(every * 10.0 - s.frameStepSec) > 1e-9)
            e.push_back(std::string(blk) + " frameStepSec " + fmt("%g", s.frameStepSec) + " must be 10, 20, 30 ... 600 s");
    }
    if (!(s.parkingAltKm >= kParkAltMinKm && s.parkingAltKm <= kParkAltMaxKm))
        e.push_back("parkingAltKm " + fmt("%g", s.parkingAltKm) + " is outside the allowed 150 to 2000 km");
    {
        double lo = mars ? kMarsAltMinKm : kLunarAltMinKm, hi = mars ? kMarsAltMaxKm : kLunarAltMaxKm;
        if (!(s.lunarAltKm >= lo && s.lunarAltKm <= hi))
            e.push_back(std::string(blk) + " orbitAltKm " + fmt("%g", s.lunarAltKm) + " is outside the allowed " + fmt("%g", lo) + " to " +
                        fmt("%g", hi) + " km");
    }
    if (!(s.engineAccelMs2 >= 1 && s.engineAccelMs2 <= 100))
        e.push_back("engineAccelMs2 " + fmt("%g", s.engineAccelMs2) + " is outside 1 to 100 m/s^2");
    if (e.empty()) {
        // Two-body minimum push from the parking orbit and the smallest brake that captures at all.
        // Moon: Hohmann to the Moon's distance; capture at (sqrt 2 - 1) v_circ.
        // Mars: Hohmann from 1 AU to 1.524 AU leaves Earth at 2.94 km/s and arrives at 2.65 km/s
        // (hyperbolic excess); push = sqrt(vinf^2 + v_esc^2) - v_circ, brake likewise at Mars.
        const double muE = 3.986004e-4, rMoon = 384.4;
        double r1 = 6.371 + s.parkingAltKm * 1e-3;
        double needPush, needBrake;
        MissionConfig tc; setTarget(tc, mars ? TARGET_MARS : TARGET_MOON);
        double rT = tc.targetRadius + s.lunarAltKm * 1e-3, muT = tc.targetGM;
        if (mars) {
            double vi1 = 2.94e-3, vi2 = 2.65e-3;
            needPush = (std::sqrt(vi1 * vi1 + 2 * muE / r1) - std::sqrt(muE / r1)) * 1e3;
            needBrake = (std::sqrt(vi2 * vi2 + 2 * muT / rT) - std::sqrt(muT / rT)) * 1e3 - 0.05;
        } else {
            needPush = (std::sqrt(muE * (2 / r1 - 2 / (r1 + rMoon))) - std::sqrt(muE / r1)) * 1e3;
            needBrake = (std::sqrt(2.0) - 1) * std::sqrt(muT / rT) * 1e3;
        }
        if (s.maxPushKms < needPush - 0.15)
            e.push_back(std::string(blk) + " maxPushKms " + fmt("%.3g", s.maxPushKms) + " cannot reach " + targetName(tc) + " from a " +
                        fmt("%g", s.parkingAltKm) + " km parking orbit (about " + fmt("%.2f", needPush - 0.1) + " km/s or more is needed)");
        if (s.maxBrakeKms < needBrake + 0.05)
            e.push_back(std::string(blk) + " maxBrakeKms " + fmt("%.3g", s.maxBrakeKms) + " is too small to capture into a " +
                        fmt("%g", s.lunarAltKm) + " km " + targetAdj(tc) + " orbit (at least " + fmt("%.2f", needBrake + 0.05) + " km/s)");
        if (s.maxPushKms > 12) e.push_back("maxPushKms " + fmt("%g", s.maxPushKms) + " is above 12 km/s (Earth escape is about 3.2 km/s from a low orbit)");
        if (s.maxBrakeKms > 12) e.push_back("maxBrakeKms " + fmt("%g", s.maxBrakeKms) + " is above 12 km/s");
    }
    for (const std::string& p : viewProblems(s)) e.push_back(p);
    const MissionConfig& c = s.cfg;
    if (c.fwdThetaCount < 8 || c.fwdThetaCount > 65536) e.push_back("ADVANCED fwdThetaCount must be 8 to 65536");
    if (c.bwdThetaCount < 8 || c.bwdThetaCount > 65536) e.push_back("ADVANCED bwdThetaCount must be 8 to 65536");
    if (!(c.fwdDvStep0 > 0 && c.bwdDvStep > 0)) e.push_back("ADVANCED push and brake grid steps must be above 0");
    if (!mars && !(c.targetSphereRadius >= 10 && c.targetSphereRadius <= 150)) e.push_back("ADVANCED targetSphereRadius must be 10 to 150 Mm");
    if (!(c.stepEta > 0 && c.stepEta <= 0.1)) e.push_back("ADVANCED stepEta must be above 0 and at most 0.1");
    if (c.refineMaxSeeds < 1 || c.matchKeepSeeds < 1) e.push_back("ADVANCED refineMaxSeeds and matchKeepSeeds must be at least 1");
    if (!(c.matchTolPos > 0 && c.matchTolVel > 0 && c.matchTolTime > 0)) e.push_back("ADVANCED match tolerances must be above 0");
    return e;
}

// Every value that shapes the route, one per line (saved as settings.txt; its hash names the folder).
static std::string describe(const RunSettings& s, const MissionConfig& c) {
    std::string t;
    auto add = [&](const char* k, double v) { t += fmt("%s %.10g\n", k, v); };
    t += "pushStartKst " + s.pushStartKst + "\n";
    add("ephemerisDays", s.ephemerisDays);
    if (isMars(s) || s.frameStepSec != 10) {   // absent for the Moon at 10 s, so its folder names stay the same
        t += std::string("target ") + targetName(c) + "\n";
        add("frameStepSec", s.frameStepSec);
    }
    add("parkingAltKm", s.parkingAltKm); add("lunarAltKm", s.lunarAltKm);
    add("maxPushKms", s.maxPushKms); add("maxBrakeKms", s.maxBrakeKms); add("engineAccelMs2", s.engineAccelMs2);
    add("lunarDir", c.lunarDir);
    add("burnStepMax", c.burnStepMax); add("brakeLeadIn", c.brakeLeadIn);
    add("stepEta", c.stepEta); add("stepMaxK", c.stepMaxK);
    add("targetSphereRadius", c.targetSphereRadius); add("escapeRadius", c.escapeRadius); add("fallBackRadius", c.fallBackRadius);
    add("fwdThetaCount", c.fwdThetaCount); add("fwdDvBelowMin", c.fwdDvBelowMin); add("fwdDvStep0", c.fwdDvStep0);
    add("fwdDvStepGrowth", c.fwdDvStepGrowth); add("fwdPruneAngle", c.fwdPruneAngle); add("fwdPruneApogeeMargin", c.fwdPruneApogeeMargin);
    add("maxFlightDays", c.maxFlightDays);
    add("matchTolPos", c.matchTolPos); add("matchTolVel", c.matchTolVel); add("matchTolTime", c.matchTolTime);
    add("matchKeepSeeds", c.matchKeepSeeds);
    add("bwdT2FirstHours", c.bwdT2FirstHours); add("bwdT2StepHours", c.bwdT2StepHours); add("bwdThetaCount", c.bwdThetaCount);
    add("bwdDvMin", c.bwdDvMin); add("bwdDvStep", c.bwdDvStep); add("reserveAfterArrivalHours", c.reserveAfterArrivalHours);
    add("refineMaxSeeds", c.refineMaxSeeds); add("refineTolRadius", c.refineTolRadius); add("refineMaxIter", c.refineMaxIter);
    add("refineContinuationStep", c.refineContinuationStep);
    add("verifyLunarOrbits", c.verifyLunarOrbits); add("verifyAltTolKm", c.verifyAltTolKm);
    add("planeLeadFrames", c.planeLeadSec / 10.0);   // (named in 10 s frames, as before)
    add("planeRule", c.planeRule);
    return t;
}

struct SimPaths { std::string data, route, eph, bodies, horizons; };

static SimPaths simPaths(const RunSettings& s, const MissionConfig& c) {
    long long u; int v[6];
    parseKst(s.pushStartKst, u, v);
    std::string d = fmt("out/sim/%04d%02d%02d_%02d%02d%02dKST_%gd", v[0], v[1], v[2], v[3], v[4], v[5], s.ephemerisDays);
    if (s.frameStepSec != 10) d += fmt("_%gs", s.frameStepSec);
    // Route folder: the main values in the name, the rest by an FNV-1a hash of settings.txt.
    unsigned h = 2166136261u;
    for (unsigned char ch : describe(s, c)) { h ^= ch; h *= 16777619u; }
    const char* dir = c.lunarDir > 0 ? "prograde" : c.lunarDir < 0 ? "retrograde" : "both";
    SimPaths p;
    p.data = d + "/";
    p.route = p.data + fmt("park%g_%s%g_push%g_brake%g_acc%g_%s_%08x/", s.parkingAltKm, isMars(s) ? "mars" : "lunar", s.lunarAltKm,
                           s.maxPushKms, s.maxBrakeKms, s.engineAccelMs2, dir, h);
    p.eph = p.data + "ephemeris.bin"; p.bodies = p.data + "bodies.txt"; p.horizons = p.data + "horizons_plus7d.txt";
    return p;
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

static bool havePython() { return system("python --version >NUL 2>&1") == 0; }

// The viewer on a saved route, with the view settings of the block unless the command line gave them.
static int openViewer(const RunSettings& s, const CliOptions* extra, const MissionConfig& cfg, const std::string& eph, const std::string& route) {
    const bool titan = s.target == Target::TITAN;
    CliOptions cli;
    if (extra) cli = *extra;
    cli.headless = false;
    cli.cfg = cfg;
    cli.ephemeris = eph;
    cli.outDir = route;
    if (!(cli.speed > 0)) cli.speed = s.viewSpeed;
    cli.swarmMode = titan ? 0 : s.viewSwarms == "hidden" ? 1 : s.viewSwarms == "full" ? 2 : 0;
    cli.lightDelay = cli.lightDelayOpt >= 0 ? cli.lightDelayOpt == 1 : s.viewLightDelay;
    const bool wholeRoute = s.target == Target::TRIP && s.viewCamera == "auto";   // the viewer finds the place for it
    if (cli.focus < 0 && !wholeRoute) cli.focus = s.viewCamera == "ship" ? 99 : bodyByName(s.viewCamera) >= 0 ? bodyByName(s.viewCamera) : 3;
    if (!(cli.camDistance > 0) && cli.focus >= 0) cli.camDistance = s.viewCameraDistanceMm;
    if (cli.frame < 0) cli.frame = std::max(0, bodyByName(s.viewFrame));
    cli.showFine = s.viewFineTune;
    cli.mouseSensitivity = s.viewMouseSensitivity;
    cli.showMarkers = s.viewMarkers;
    cli.windowMode = s.viewWindow; cli.windowW = s.viewWindowWidth; cli.windowH = s.viewWindowHeight;
    return runWindowed(cli);
}

static double since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
}

// ---------------------------------------------------------------------------------------------
// Titan (s.target = Target::TITAN). The bodies are simulated once into one reusable file under
// out/bodies/ (8.2 years from January 1 of the departure window's year, 600 s frames, Saturn's J2);
// a SIM uses any saved file that covers the span (its header says what it holds) unless
// s.rebuildBodies is set. Then: route designer -> seeds from the swarm search (--titan-swarm) and from the
// designer's own dates (--titan-seed) -> for each the timed burns, one-flight fine-tune and the 29-body check
// with 10 Titan orbits (--titan-timed) -> the shortest is kept -> viewer.
// Route folder: out/bodies/<file>/titan_park.._orbit.._push.._mid.._brake.._pass.._acc.._<window>/ (just the
// year if the window is a whole year)
// ---------------------------------------------------------------------------------------------
static const double kTitanSpanDays = 2981;   // 2027-01-01 .. 2035-03-01: the latest arrivals plus orbits

static std::vector<std::string> titanProblems(const RunSettings& s, int& firstYear) {
    const TitanSettings& T = s.titan;
    std::vector<std::string> e;
    int m0, d0, y1, m1, d1;
    if (sscanf(T.departureWindow.c_str(), "%d-%d-%d,%d-%d-%d", &firstYear, &m0, &d0, &y1, &m1, &d1) != 6 || firstYear < 2000 || y1 < firstYear)
        e.push_back("titan.departureWindow \"" + T.departureWindow + "\" must look like \"2027-01-01,2027-12-31\"");
    if (!(T.orbitAltKm >= kTitanAltMinKm && T.orbitAltKm <= kTitanAltMaxKm)) e.push_back("titan.orbitAltKm must be 100 to 10000 km");
    if (!(s.parkingAltKm >= kParkAltMinKm && s.parkingAltKm <= kParkAltMaxKm)) e.push_back("parkingAltKm must be 150 to 2000 km");
    if (!(T.maxPushKms > 3.5 && T.maxPushKms <= 12)) e.push_back("titan.maxPushKms must be above 3.5 and at most 12 km/s");
    if (!(T.maxMiddleKms >= 0 && T.maxMiddleKms <= 5)) e.push_back("titan.maxMiddleKms must be 0 to 5 km/s");
    if (!(T.maxBrakeKms > 1 && T.maxBrakeKms <= 12)) e.push_back("titan.maxBrakeKms must be above 1 and at most 12 km/s");
    if (!(T.earthPassMinKm >= 100)) e.push_back("titan.earthPassMinKm must be at least 100 km");
    if (!(s.engineAccelMs2 >= 1 && s.engineAccelMs2 <= 100)) e.push_back("engineAccelMs2 must be 1 to 100 m/s^2");
    if (!(s.viewParkedDays >= 0 && s.viewParkedDays <= 60)) e.push_back("viewParkedDays must be 0 to 60");
    if (T.seeds != "both" && T.seeds != "swarm" && T.seeds != "designer") e.push_back("titan.seeds must be \"both\", \"swarm\" or \"designer\"");
    return e;
}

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

// Downloads the start state and simulates the bodies over the span. Returns the new file, or "" (with a message).
static std::string buildTitanBodies(int year) {
    const std::string dir = newBodiesFolder(year, kTitanSpanDays), eph = dir + "ephemeris.bin";
    printf("[1/4] Building bodies (expected about 60 minutes): JPL start state %04d-01-01 00:00 UTC, %g days, 29 bodies at 1.5PN with"
           " Saturn's J2, integrated at 10 s, stored every 600 s -> %s\n", year, kTitanSpanDays, eph.c_str());
    if (!havePython()) { printf("Python is not installed or not on PATH.\n"); return ""; }
    const std::string cmd = fmt("python tools\\fetch_nasa_bodies.py --utc \"%04d-01-01 00:00:00\" --out \"%sbodies.txt\""
                                " --check-out \"%shorizons_plus7d.txt\" --cache \"%scache\"", year, dir.c_str(), dir.c_str(), dir.c_str());
    if (system(cmd.c_str()) != 0 || !fs::exists(dir + "bodies.txt")) {
        printf("The download from JPL Horizons failed (no internet, or Horizons is down).\n"); return "";
    }
    BodySet b;
    if (!loadBodyFile(dir + "bodies.txt", b) || !generateEphemeris(b, 0, kTitanSpanDays, 10.0, eph.c_str(), 60, 1)) return "";
    return eph;
}

// Searches the route and saves it in `route`. Returns 0, or 1 (with a message) if there is none.
static int searchTitanRoute(const RunSettings& s, const std::string& ephPath, const BodySet& bodies, const std::string& route) {
    const TitanSettings& T = s.titan;
    TitanParams tp;
    tp.parkAltKm = s.parkingAltKm; tp.orbitAltKm = T.orbitAltKm; tp.pushKms = T.maxPushKms; tp.middleKms = T.maxMiddleKms;
    tp.brakeKms = T.maxBrakeKms; tp.passMinKm = T.earthPassMinKm; tp.engineAccelMs2 = s.engineAccelMs2;
    tp.parkedDays = s.viewParkedDays;
    int d[6] = {};
    sscanf(T.departureWindow.c_str(), "%d-%d-%d,%d-%d-%d", &d[0], &d[1], &d[2], &d[3], &d[4], &d[5]);
    tp.windowFromJd = julianDate(d[0], d[1], d[2]); tp.windowToJd = julianDate(d[3], d[4], d[5]) + 1;
    fs::create_directories(route);

    // 2. Dates and sequence (two-body legs).
    if (!havePython()) { printf("Python is not installed or not on PATH.\n"); return 1; }
    double pushKms, brakeKms;   // for the designer's instant pushes; the brake 0.04 km/s lower, as its arrival is two-body
    instantLimits(bodies, tp, pushKms, brakeKms);
    printf("[2/4] Route designer: departure, middle push, Earth pass and arrival dates (about 1 minute on 16 cores)...\n");
    const std::string design = route + "design.json.seed.txt";
    const std::string cmd = fmt("python tools\\route_designer.py --bodies \"%s\" --case loop --push-max %.4f --mid-max %.4f --brake-max %.4f"
                                " --park-alt %g --target-alt %g --earth-min-alt %g --window %s --out \"%sdesign.json\" > \"%sdesign.log\" 2>&1",
                                bodySidecar(ephPath).c_str(), pushKms, T.maxMiddleKms, brakeKms - 0.04, s.parkingAltKm,
                                T.orbitAltKm, T.earthPassMinKm, T.departureWindow.c_str(), route.c_str(), route.c_str());
    std::error_code ec;
    fs::remove(design, ec);   // never go on with the dates of an earlier run
    fs::remove(route + "design.json", ec);
    if (system(cmd.c_str()) != 0 || !fs::exists(design)) {
        printf("The route designer %s (see %sdesign.log).\n", fs::exists(route + "design.json") ? "found no route within these limits" : "failed", route.c_str());
        return 1;
    }

    // 3. Full physics. Two ways to a seed: the swarm search (unaimed swarms A, B, C on the GPU, matched; the
    //    converged triples closed) and the designer's own seed (closed the same way). Then for each the timed
    //    burns, the one-flight fine-tune and the 29-body check. The shortest verified flight is kept.
    const auto world = titan::loadWorld(ephPath, bodies);   // held here, so every solver below shares it
    if (!world) return 1;
    struct Way { const char* name; std::string dir; bool wanted; bool ran = false, pass = false; double inOrbit = 0, days = 0, minutes = 0; };
    Way ways[2] = { { "swarm search", route + "swarm/", T.seeds != "designer" }, { "designer seed", route + "designer/", T.seeds != "swarm" } };
    for (Way& W : ways) {
        if (!W.wanted) continue;
        const bool swarm = &W == &ways[0];
        fs::create_directories(W.dir);
        fs::remove(W.dir + "route_info.txt", ec);   // of an earlier run
        auto tw = std::chrono::steady_clock::now();
        if (swarm) {
            printf("[3/4] Swarm search: swarms A, B, C on the GPU (about 2 minutes), then the chain closer for each converged triple and once more for the best one (about 1 minute)...\n");
            if (runTitanSwarm(design, ephPath, bodies, W.dir, tp) != 0 || !fs::exists(W.dir + "titan_seed.txt")) { printf("  the swarm search found no route\n"); continue; }
        } else {
            printf("[3/4] The designer's seed through the chain closer (about half a minute)...\n");
            if (runTitanSeed(design, ephPath, bodies, W.dir, tp) != 0 || !fs::exists(W.dir + "titan_seed.txt")) { printf("  the designer's seed gives no route\n"); continue; }
            if (fs::exists(ways[0].dir + "titan_swarm_paths.bin"))   // the viewer draws the swarms (dim) with either route
                fs::copy_file(ways[0].dir + "titan_swarm_paths.bin", W.dir + "titan_swarm_paths.bin", fs::copy_options::overwrite_existing, ec);
        }
        printf("[3/4] Timed burns, fine-tune and the 29-body check for the %s route (a few seconds)...\n", W.name);
        W.ran = true;
        W.pass = runTitanTimed(W.dir + "titan_seed.txt", ephPath, bodies, W.dir, tp) == 0;
        W.minutes = since(tw) / 60.0;
        std::ifstream in(W.dir + "route_info.txt"); std::string k; double v;
        while (in >> k >> v) { if (k == "inOrbitT") W.inOrbit = v; if (k == "flightHours") W.days = v / 24; }
    }
    int pick = -1;
    for (int w = 0; w < 2; w++) if (ways[w].pass && (pick < 0 || ways[w].days < ways[pick].days)) pick = w;
    const double jd0 = bodies.epochJD + bodies.frame0OffsetSec / 86400.0;
    printf("\nTitan routes (timed burns, 29-body check):\n");
    for (int w = 0; w < 2; w++) {
        if (!ways[w].wanted) { printf("  %-14s not run (s.titan.seeds = \"%s\")\n", ways[w].name, T.seeds.c_str()); continue; }
        if (!ways[w].ran) { printf("  %-14s no route within the limits\n", ways[w].name); continue; }
        if (!(ways[w].inOrbit > 0)) { printf("  %-14s FAIL, its timed burns do not fit the limits\n", ways[w].name); continue; }
        printf("  %-14s %s, flight %.3f days, in orbit %s, %.1f min%s\n", ways[w].name, ways[w].pass ? "PASS" : "FAIL", ways[w].days,
               calendarAll(jd0 + ways[w].inOrbit / 86400.0).c_str(), ways[w].minutes, w == pick ? "  <- kept" : "");
    }
    if (pick >= 0 && ways[0].pass && ways[1].pass) {
        const double dh = (ways[1 - pick].days - ways[pick].days) * 24;
        printf("  the %s route flies %.2f h longer%s\n", ways[1 - pick].name, dh, dh < 0.1 ? " (the same route)" : "");
    }
    if (pick < 0) { printf("No Titan route passed its check (see above); nothing to show.\n"); return 1; }
    for (const char* f : { "route.bin", "route_swarm.bin", "route_info.txt", "titan_route.txt", "titan_seed.txt" })
        fs::copy_file(ways[pick].dir + f, route + f, fs::copy_options::overwrite_existing);
    if (FILE* f = fopen((route + "route_info.txt").c_str(), "a")) {
        for (int w = 0; w < 2; w++)
            if (ways[w].ran) fprintf(f, "%s %.3f\n%s %d\n", w == 0 ? "swarmInOrbitT" : "designerInOrbitT", ways[w].pass ? ways[w].inOrbit : -1.0,
                                     w == 0 ? "swarmPass" : "designerPass", ways[w].pass ? 1 : 0);
        fprintf(f, "keptSeed %d\n", pick == 0 ? 1 : 2);
        fclose(f);
    }
    return 0;
}

static int runTitan(const RunSettings& s, const CliOptions* extra) {
    auto t0 = std::chrono::steady_clock::now();
    const TitanSettings& T = s.titan;
    int year = 0;
    const std::vector<std::string> problems = titanProblems(s, year);
    if (!problems.empty()) return stopForProblems(extra, problems);
    printf("%s Titan | departure window %s UTC | parking orbit %g km, Titan orbit %g km | push <= %g, middle push <= %g, brake <= %g km/s,"
           " Earth pass >= %g km, engine %g m/s^2\n", s.mode == RunMode::SIM ? "SIM" : "VIEW", T.departureWindow.c_str(), s.parkingAltKm,
           T.orbitAltKm, T.maxPushKms, T.maxMiddleKms, T.maxBrakeKms, T.earthPassMinKm, s.engineAccelMs2);

    // 1. The bodies: a saved file that covers the span, or a new one.
    const double firstFrame = julianDate(year, 1, 1) + 69.184 / 86400.0;
    std::string ephPath = s.rebuildBodies ? "" : findBodies(firstFrame, firstFrame + kTitanSpanDays - 0.5);
    if (ephPath.empty()) {
        if (s.mode == RunMode::VIEW) {
            printf("VIEW: there is no saved bodies file for this window. Set MODE to RunMode::SIM in main.cpp first.\n");
            return stop(extra, 1);
        }
        ephPath = buildTitanBodies(year);
        if (ephPath.empty()) return stop(extra, 1);
    }
    std::string window = T.departureWindow, wholeYear = fmt("%04d-01-01,%04d-12-31", year, year);
    if (window == wholeYear) window = window.substr(0, 4); else std::replace(window.begin(), window.end(), ',', '_');
    const std::string route = fs::path(ephPath).parent_path().generic_string() + "/" +
        fmt("titan_park%g_orbit%g_push%g_mid%g_brake%g_pass%g_acc%g_%s/", s.parkingAltKm, T.orbitAltKm, T.maxPushKms,
            T.maxMiddleKms, T.maxBrakeKms, T.earthPassMinKm, s.engineAccelMs2, window.c_str());
    printf("  results folder: %s\n", route.c_str());
    BodySet bodies;
    if (!bodySetForEphemeris(ephPath, bodies)) return stop(extra, 1);

    if (s.mode == RunMode::SIM) {
        if (searchTitanRoute(s, ephPath, bodies, route) != 0) return stop(extra, 1);
        printf("SIM done in %.1f min. [4/4] Opening the viewer.\n", since(t0) / 60.0);
    } else if (!fs::exists(route + "route_info.txt")) {
        printf("VIEW: there is no saved Titan route for these settings. Set MODE to RunMode::SIM in main.cpp to compute it.\n");
        return stop(extra, 1);
    }

    MissionConfig c = s.cfg;
    setTarget(c, TARGET_TITAN);
    c.engineAccel = s.engineAccelMs2 * 1e-6;
    applyOrbitAltitudes(c, s.parkingAltKm, T.orbitAltKm);
    return openViewer(s, extra, c, ephPath, route);
}

// ---------------------------------------------------------------------------------------------
// Any trip (s.target = Target::TRIP), by the general search (route_run.cpp). The bodies are simulated on the CPU from the
// start data in data/, about a minute for 8 years, into one file under out/bodies/ that every trip in its span uses.
// Route folder: out/bodies/<file>/trip_<from>.._<to>.._push.._mid.._brake.._<window>_<hash of all its settings>/
// ---------------------------------------------------------------------------------------------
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

static int runTrip(const RunSettings& s, const CliOptions* extra) {
    const auto t0 = std::chrono::steady_clock::now();
    BodySet start;
    if (!loadBodyFile(kStartData, start)) return stop(extra, 1);
    const TripRequest q = readTrip(s, start);
    std::vector<std::string> problems = q.problems;
    for (const std::string& p : viewProblems(s)) problems.push_back(p);
    if (!problems.empty()) return stopForProblems(extra, problems);
    const TripSettings& T = s.trip;
    printf("%s %s | leave %s UTC | push <= %g, on the way <= %g, brake <= %g km/s, engine %g m/s^2 | %s\n", s.mode == RunMode::SIM ? "SIM" : "VIEW", q.name.c_str(),
           T.departureWindow.c_str(), T.maxPushKms, T.maxMiddleKms, T.maxBrakeKms, s.engineAccelMs2,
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
            printf("VIEW: there is no saved route for these settings. Set MODE to RunMode::SIM in main.cpp to search it (it is then saved, and VIEW opens it).\n");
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

    MissionConfig c = s.cfg;
    c.targetId = q.trip.to;
    c.targetRadius = q.trip.radius(q.trip.to); c.targetGM = q.trip.gm(q.trip.to); c.targetOrbitRadius = q.trip.toLow;
    c.engineAccel = s.engineAccelMs2 * 1e-6;
    return openViewer(s, extra, c, ephPath, route);
}

int runFromSettings(const RunSettings& s, const CliOptions* extra) {
    auto t0 = std::chrono::steady_clock::now();
    if (s.target == Target::TITAN) return runTitan(s, extra);
    if (s.target == Target::TRIP) return runTrip(s, extra);
    std::vector<std::string> problems = validateSettings(s);
    if (!problems.empty()) return stopForProblems(extra, problems);
    if (isMars(s) && s.mode == RunMode::SIM && !s.runMars) {
        printf("The target is MARS, but s.runMars is false. A Mars SIM builds a %g-day ephemeris and runs a long search;\n"
               "set s.runMars = true in main.cpp to run it (or set s.target = Target::MOON).\n", s.ephemerisDays);
        return stop(extra, 2);
    }
    MissionConfig cfg = missionConfig(s);
    SimPaths P = simPaths(s, cfg);
    long long utc; int v[6];
    parseKst(s.pushStartKst, utc, v);
    std::time_t tt = (std::time_t)utc;
    std::tm g; gmtime_s(&g, &tt);
    char utcText[32];
    strftime(utcText, sizeof utcText, "%Y-%m-%d %H:%M:%S", &g);
    printf("%s %s | push %s KST (%s UTC) | parking orbit %g km, %s orbit %g km | push <= %g km/s, brake <= %g km/s, engine %g m/s^2\n",
           s.mode == RunMode::SIM ? "SIM" : "VIEW", targetName(cfg), s.pushStartKst.c_str(), utcText, s.parkingAltKm, targetAdj(cfg),
           s.lunarAltKm, s.maxPushKms, s.maxBrakeKms, s.engineAccelMs2);
    printf("  results folder: %s\n", P.route.c_str());

    if (s.mode == RunMode::SIM) {
        fs::create_directories(P.route);
        // 1. JPL start state for this time (once per start time).
        if (!fs::exists(P.bodies)) {
            if (!fs::exists("tools/fetch_nasa_bodies.py")) {
                printf("Cannot download the start state: tools\\fetch_nasa_bodies.py is missing (run from the CudaRuntime1 folder).\n");
                return stop(extra, 1);
            }
            if (!havePython()) {
                printf("Cannot download the start state: Python is not installed or not on PATH.\n"
                       "Install Python 3 (python.org) and run again.\n");
                return stop(extra, 1);
            }
            printf("[1/4] Downloading the start state from JPL Horizons (%s UTC)...\n", utcText);
            std::string cmd = std::string("python tools\\fetch_nasa_bodies.py --utc \"") + utcText + "\" --out \"" + P.bodies +
                              "\" --check-out \"" + P.horizons + "\" --cache out\\nasa_cache";
            if (system(cmd.c_str()) != 0 || !fs::exists(P.bodies)) {
                printf("The download from JPL Horizons failed (no internet, or Horizons is down). Nothing was searched.\n");
                return stop(extra, 1);
            }
        } else printf("[1/4] Start state: cached (%s)\n", P.bodies.c_str());
        // 2. Ephemeris (once per start time and length).
        if (!fs::exists(P.eph)) {
            printf("[2/4] Building the %g-day ephemeris (29 bodies, 1.5PN, integrated at 10 s, stored every %g s)...\n",
                   s.ephemerisDays, s.frameStepSec);
            BodySet b;
            if (!loadBodyFile(P.bodies, b)) return stop(extra, 1);
            if (!generateEphemeris(b, 0, s.ephemerisDays, 10.0, P.eph.c_str(), (int)std::lround(s.frameStepSec / 10.0))) {
                return stop(extra, 1);
            }
            if (s.ephemerisDays >= 7 && fs::exists(P.horizons)) {
                std::string rep;
                int rc = checkHorizons(P.bodies, P.horizons, rep);
                printf("%s", rep.c_str());
                if (rc != 0) printf("  (the ephemeris differs from JPL more than the check allows; continuing)\n");
            }
        } else printf("[2/4] Ephemeris: cached (%s)\n", P.eph.c_str());
        // 3. Route search, timed-burn solve, 29-body verify, save.
        printf("[3/4] Searching the route...\n");
        {
            BodySet b;
            if (!bodySetForEphemeris(P.eph, b)) return stop(extra, 1);
            Ephemeris eph;
            if (!eph.load(P.eph, b.mass, b.spin, cfg)) return stop(extra, 1);
            if (FILE* f = fopen((P.route + "settings.txt").c_str(), "w")) { fputs(describe(s, cfg).c_str(), f); fclose(f); }
            RouteResult r = runRouteSearch(eph, cfg, 0, P.route, [](const std::string& st) { printf("  ... %s\n", st.c_str()); });
            if (!r.found) {
                printf("No route found for these settings (see %sroute_summary.txt).\n", P.route.c_str());
                return stop(extra, 1);
            }
        }
        printf("SIM done in %.1f s. [4/4] Opening the viewer.\n", since(t0));
    } else {
        if (!fs::exists(P.route + "route_info.txt") || !fs::exists(P.eph)) {
            printf("VIEW: there is no saved result for these settings.\n"
                   "  Set MODE to RunMode::SIM in main.cpp to compute it (it is then saved, and VIEW opens it).\n");
            return stop(extra, 1);
        }
    }

    return openViewer(s, extra, cfg, P.eph, P.route);
}

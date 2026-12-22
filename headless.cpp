// Headless commands: no window, no OpenGL. Run with the project folder as the working directory.
#include "headless.h"
#include "solar_system_data.h"
#include "ephemeris.h"
#include "checks.h"
#include "bench_engine.h"
#include "search.h"
#include "route_trip.h"
#include "titan_seed.h"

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
           "  --headless              run without a window, then one of:\n"
           "    --check kepler|roundtrip|forcesplit|bodysum|mercury|planes|lambert|matcher|planetilt|arrival|finiteburn|horizons|horizons-at|all\n"
           "    --bench engine        GPU throughput of the RK4 propagator\n"
           "    --bench swarm         run both swarms at --start-frame, with their checks\n"
           "    --bench match         swarms + matcher, prints the best seeds\n"
           "    --search              full route search at --start-frame; writes out/route*.bin\n"
           "  --start-frame N         departure frame T0 (default 0)\n"
           "  viewer: --auto-exit S, --screenshot FILE.png, --playback-frame N, --focus BODY|ship, --frame BODY|target, --cam-distance MM, --cam-yaw DEG, --cam-pitch DEG, --light-delay on|off, --speed N\n"
           "  --generate-ephemeris --start-day D --days N --out FILE\n"
           "                          run the N-body physics from the --bodies epoch (default data/bodies_2026-01-01.txt,\n"
           "                          2026-01-01 00:00 TDB; 'legacy' = old J2000 tables) to day D and record N days\n"
           "  --check finiteburn      timed burns: 1000x engine must reproduce the instant route; gravity loss\n"
           "  --check horizons        29 bodies for 7 days vs JPL Horizons (--bodies, --horizons FILE)\n"
           "  --ephemeris FILE        ephemeris file (default ephemeris.bin)\n"
           "  --out-dir DIR           where outputs go (default out/)\n"
           "  --run-settings          run the SETTINGS block in main.cpp (what a run with no arguments does);\n"
           "                          with --mode sim|view, --push-kst, --parking-alt-km, --lunar-alt-km, --target and\n"
           "                          --trip NAME=VALUE (a line of s.trip, for example --trip from=Mars) overriding it\n"
           "  --parking-alt-km KM     parking orbit altitude above Earth (default 185, allowed 150-2000)\n"
           "  --lunar-alt-km KM       target orbit altitude (also --target-alt-km; Moon default 100, 20-500; Mars 300, 100-5000)\n"
           "  --target moon|mars|titan|trip   destination for checks and tests (default: the SETTINGS block's)\n"
           "  --frame-step S          stored ephemeris frame step for --generate-ephemeris (default 10 s)\n"
           "  --saturn-j2             --generate-ephemeris with Saturn's flattening (J2)\n"
           "  --titan-seed FILE       fly a tools/route_designer.py Titan seed (FILE.seed.txt) in the full force model and close it\n"
           "  --titan-swarm FILE      swarm search for a Titan seed (GPU), on the dates of a designer FILE.seed.txt\n"
           "  --titan-timed FILE      from a --titan-seed or --titan-swarm result: timed burns, one-flight fine-tune, 10-orbit check\n");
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
        else if (a == "--search") o.search = true;
        else if (a == "--bench") { if (!next(o.bench)) return false; }
        else if (a == "--check") { if (!next(o.check)) return false; }
        else if (a == "--start-frame") { if (!integer(o.startFrame)) return false; }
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
        else if (a == "--run-settings") o.runSettings = true;
        else if (a == "--viewer") {}
        else if (a == "--mode") { if (!next(o.mode)) return false; }
        else if (a == "--push-kst") { if (!next(o.pushKst)) return false; }
        else if (a == "--parking-alt-km") { if (!number(o.parkingAltKm)) return false; }
        else if (a == "--target") {
            if (!next(v)) return false;
            o.target = v;
            if (v == "moon") setTarget(o.cfg, TARGET_MOON);
            else if (v == "mars") setTarget(o.cfg, TARGET_MARS);
            else if (v == "titan") setTarget(o.cfg, TARGET_TITAN);
            else if (v != "trip") { printf("--target must be moon, mars, titan or trip\n"); return false; }
        }
        else if (a == "--lunar-alt-km" || a == "--target-alt-km") { if (!number(o.lunarAltKm)) return false; }
        else if (a == "--speed") { if (!number(o.speed)) return false; }
        else if (a == "--cam-distance") { if (!number(o.camDistance)) return false; }
        else if (a == "--playback-frame") { if (!integer(o.playbackFrame)) return false; }
        else if (a == "--generate-ephemeris") { o.generate = true; o.headless = true; }
        else if (a == "--start-day") { if (!number(o.startDay)) return false; }
        else if (a == "--saturn-j2") o.saturnJ2 = 1;
        else if (a == "--titan-seed") { if (!next(o.titanSeed)) return false; o.headless = true; }
        else if (a == "--titan-timed") { if (!next(o.titanTimed)) return false; o.headless = true; }
        else if (a == "--titan-swarm") { if (!next(o.titanSwarm)) return false; o.headless = true; }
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
    {
        MissionConfig test = o.cfg;
        std::string err = applyOrbitAltitudes(test, o.parkingAltKm, o.lunarAltKm);
        if (!err.empty()) { printf("%s\n", err.c_str()); return false; }
    }
    if (o.generate && o.genOut.empty()) {
        printf("--generate-ephemeris needs --out FILE\n");
        return false;
    }
    if ((!o.bench.empty() || !o.check.empty() || o.search) && !o.headless) {
        printf("--bench, --check and --search need --headless\n");
        return false;
    }
    return true;
}

static void saveReport(const CliOptions& o, const std::string& name, const std::string& text) {
    printf("%s", text.c_str());
    std::string path = o.outDir + name + "_" + kBuildConfig + ".txt";
    if (FILE* f = fopen(path.c_str(), "w")) { fputs(text.c_str(), f); fclose(f); }
}

int runHeadless(const CliOptions& o, const BodySet& bodies) {
    std::filesystem::create_directories(o.outDir.empty() ? "." : o.outDir);
    MissionConfig cfg = o.cfg;
    applyOrbitAltitudes(cfg, o.parkingAltKm, o.lunarAltKm);   // values checked in parseCli
    if (o.check == "horizons") {   // needs no ephemeris
        std::string r;
        int rc = checkHorizons(o.bodies, o.horizons, r);
        saveReport(o, "check_horizons", r);
        return rc;
    }
    if (!o.titanSeed.empty()) return runTitanSeed(o.titanSeed, o.ephemeris, bodies, o.outDir);
    if (!o.titanTimed.empty()) return runTitanTimed(o.titanTimed, o.ephemeris, bodies, o.outDir);
    if (!o.titanSwarm.empty()) return runTitanSwarm(o.titanSwarm, o.ephemeris, bodies, o.outDir);
    Ephemeris eph;
    if (!eph.load(o.ephemeris, bodies.mass, bodies.spin, cfg)) return 1;
    printf("Bodies: %s, frame 0 = %s\n", bodies.source.c_str(), calendarAll(bodies.epochJD + bodies.frame0OffsetSec / 86400.0).c_str());

    int rc = 0;
    if (o.search && (o.startFrame < 0 || o.startFrame >= eph.numFrames)) {
        printf("--start-frame must be 0 to %d\n", eph.numFrames - 1);
        return 1;
    }
    if (o.search) {
        RouteResult r = runRouteSearch(eph, cfg, o.startFrame, o.outDir, [](const std::string& st) { printf("[search] %s\n", st.c_str()); });
        if (r.found) {
            double jd0 = bodies.epochJD + (bodies.frame0OffsetSec + o.startFrame * eph.dt) / 86400.0;
            char line[1024];
            if (r.gradual) {
                const GradualRoute& g = r.grad;
                double T0 = o.startFrame * eph.dt;
                snprintf(line, sizeof(line),
                         "push ignition     %s\npush cutoff       %s\nbrake ignition    %s\nbrake cutoff      %s (arrival)\n",
                         calendarAll(jd0).c_str(), calendarAll(jd0 + g.tau1 / 86400.0).c_str(),
                         calendarAll(jd0 + (g.tBrake - T0) / 86400.0).c_str(),
                         calendarAll(jd0 + r.verifyFlightTime / 86400.0).c_str());
            } else snprintf(line, sizeof(line), "departure (push)  %s\narrival (brake)   %s\n",
                     calendarAll(jd0).c_str(), calendarAll(jd0 + r.verifyFlightTime / 86400.0).c_str());
            printf("%s", line);
            if (FILE* f = fopen((o.outDir + "route_summary.txt").c_str(), "a")) { fputs(line, f); fclose(f); }
        }
        rc = (r.found && r.verified) ? 0 : 1;
    }
    else if (!o.check.empty()) {
        std::string all, r;
        bool any = false;
        auto run = [&](int code) { all += r; rc |= code; any = true; };
        if (o.check == "kepler" || o.check == "all") run(checkKepler(eph, cfg, r));
        if (o.check == "roundtrip" || o.check == "all") run(checkRoundTrip(eph, cfg, r));
        if (o.check == "forcesplit" || o.check == "all") run(checkForceSplit(eph, cfg, r));
        if (o.check == "bodysum" || o.check == "all") run(checkBodySum(eph, r));
        if (o.check == "mercury" || o.check == "all") run(checkMercury(r));
        if (o.check == "planes" || o.check == "all") run(checkPlanes(eph, cfg, r));
        if (o.check == "lambert" || o.check == "all") run(checkLambert(r));
        if (o.check == "horizons-at") run(checkHorizonsAt(eph, o.bodies, o.horizons, r));
        if (o.check == "matcher" || o.check == "all") run(checkMatcher(eph, cfg, o.startFrame, r));
        if (o.check == "planetilt" || (o.check == "all" && !targetOrbitsOrigin(eph, cfg, o.startFrame)))
            run(checkPlaneTilt(eph, cfg, o.startFrame, r));
        if (o.check == "arrival" || (o.check == "all" && !targetOrbitsOrigin(eph, cfg, o.startFrame)))
            run(checkTargetArrival(eph, cfg, o.startFrame, r));
        if (o.check == "all" && std::filesystem::exists(o.horizons)) run(checkHorizons(o.bodies, o.horizons, r));
        if (o.check == "finiteburn" || o.check == "all") run(checkFiniteBurn(eph, cfg, o.startFrame, r));
        if (!any) { printf("Unknown check: %s\n", o.check.c_str()); return 2; }
        saveReport(o, "check_" + o.check, all);
    }
    else if (o.bench == "engine") {
        saveReport(o, "bench_engine", benchEngine(eph, cfg, 10000, 7.0));
    }
    else if (o.bench == "swarm") {
        SwarmResult fwd, bwd;
        runForwardSwarm(eph, cfg, o.startFrame, fwd);
        runBackwardSwarm(eph, cfg, o.startFrame, bwd, &fwd);
        std::string text = swarmSummary("forward", fwd) + swarmSummary("backward", bwd), r;
        rc |= checkForwardCpuGpu(eph, cfg, o.startFrame, fwd, r); text += r;
        {   // Pruning must not lose routes: same swarm with the angle and apogee pruning off.
            MissionConfig open = cfg; open.fwdPruneAngle = 10.0; open.fwdPruneApogeeMargin = 1e9;
            SwarmResult all;
            runForwardSwarm(eph, open, o.startFrame, all);
            long long lost = all.statusCount[PS_SPHERE] - fwd.statusCount[PS_SPHERE];
            char b[256];
            snprintf(b, sizeof(b), "forward pruning: without it %lld paths reach the sphere (%.2f s); pruning lost %lld  %s\n",
                     all.statusCount[PS_SPHERE], all.seconds, lost, lost == 0 ? "PASS" : "FAIL");
            text += b; rc |= (lost != 0);
        }
        rc |= checkBackFlight(eph, cfg, o.startFrame, bwd, r); text += r;
        saveReport(o, "bench_swarm", text);
    }
    else if (o.bench == "match") {
        SwarmResult fwd, bwd;
        runForwardSwarm(eph, cfg, o.startFrame, fwd);
        runBackwardSwarm(eph, cfg, o.startFrame, bwd, &fwd);
        MatchResult m = matchSwarms(eph, cfg, o.startFrame, fwd, bwd, 64);
        char b[512];
        std::string text = swarmSummary("forward", fwd) + swarmSummary("backward", bwd);
        snprintf(b, sizeof(b), "matcher: %.2f s, %lld pairs tested, %lld within tolerance (%.1f Mm, %.0f m/s, %.1f h; loosened %d times), %zu seeds\n",
                 m.seconds, m.pairsTested, m.pairsWithin, m.tolUsed.pos, m.tolUsed.vel * 1e6, m.tolUsed.time / 3600, m.loosenings, m.seeds.size());
        text += b;
        for (size_t i = 0; i < m.seeds.size() && i < 10; i++) {
            const Seed& s = m.seeds[i];
            snprintf(b, sizeof(b), "  #%zu flight %.2f h | push %.1f m/s at %.1f deg | brake %.0f m/s, dir %+d | gap %.2f Mm, %.0f m/s, %.2f h, z %.2f Mm\n",
                     i + 1, s.flightTime / 3600, s.fwd.k1 * 1e6, s.fwd.k0 * 57.29578, s.bwd.k2 * 1e6, s.bwd.dir,
                     s.dPos, s.dVel * 1e6, s.dTime / 3600, s.dZ);
            text += b;
        }
        rc |= m.seeds.empty();
        saveReport(o, "bench_match", text);
    }
    else if (!o.bench.empty()) { printf("Unknown bench: %s\n", o.bench.c_str()); rc = 2; }
    else { printf("Nothing to do. Give --bench or --check.\n"); rc = 2; }

    cudaDeviceReset();
    return rc;
}

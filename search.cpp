// The whole route search for one start frame: swarms -> matcher -> refine -> verify -> files.
#include "search.h"
#include "checks.h"
#include <cstdio>
#include <cstdarg>
#include <chrono>
#include <filesystem>
#include <algorithm>

static std::string fmt(const char* f, ...) {
    char buf[2048];
    va_list ap; va_start(ap, f); vsnprintf(buf, sizeof(buf), f, ap); va_end(ap);
    return buf;
}

static void writeSwarmFile(const std::string& path, const std::vector<TracedPath>& fwd, const std::vector<TracedPath>& bwd) {
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) return;
    int n = (int)(fwd.size() + bwd.size());
    fwrite(&n, sizeof(int), 1, f);
    for (int kind = 0; kind < 2; kind++)
        for (const TracedPath& p : kind == 0 ? fwd : bwd) {
            int c = (int)p.pos.size();
            fwrite(&kind, sizeof(int), 1, f);
            fwrite(&c, sizeof(int), 1, f);
            for (int i = 0; i < c; i++) { fwrite(&p.t[i], sizeof(double), 1, f); fwrite(&p.pos[i], sizeof(double3), 1, f); }
        }
    fclose(f);
}

RouteResult runRouteSearch(Ephemeris& eph, const MissionConfig& cfg, int f0, const std::string& outDir,
                           const std::function<void(const std::string&)>& progress) {
    auto clock0 = std::chrono::steady_clock::now();
    auto elapsed = [&]() { return std::chrono::duration<double>(std::chrono::steady_clock::now() - clock0).count(); };
    std::filesystem::create_directories(outDir.empty() ? "." : outDir);
    std::string text = fmt("Route search from frame %d (T0 = %.3f days into the ephemeris)\n", f0, f0 * eph.dt / 86400);

    progress("forward swarm");
    SwarmResult fwd; runForwardSwarm(eph, cfg, f0, fwd);
    text += swarmSummary("forward", fwd);
    progress("backward swarm");
    SwarmResult bwd; runBackwardSwarm(eph, cfg, f0, bwd);
    text += swarmSummary("backward", bwd);
    progress("matching");
    MatchResult m = matchSwarms(eph, cfg, f0, fwd, bwd, 64);
    text += fmt("matcher: %.2f s, %lld pairs within tolerance (%.1f Mm, %.0f m/s, %.1f h; loosened %d times), %zu seeds\n",
                m.seconds, m.pairsWithin, m.tolUsed.pos, m.tolUsed.vel * 1e6, m.tolUsed.time / 3600, m.loosenings, m.seeds.size());
    RouteResult r;
    r.f0 = f0; r.T0 = f0 * eph.dt;
    if (!m.seeds.empty()) {
        progress("refining");
        auto tr0 = elapsed();
        r = refineSeeds(eph, cfg, f0, m.seeds);
        text += fmt("refine: %.2f s, %d seeds tried, %d converged\n", elapsed() - tr0, r.seedsTried, r.seedsConverged) + r.log;
    }
    std::vector<double3> frames;
    if (r.found) {
        progress("verifying");
        r.log.clear();
        verifyRoute(eph, cfg, r, &frames);
        text += r.log;
        text += fmt("\nROUTE (start frame %d)\n"
                    "  flight time     %.3f h (%.3f days), perilune radius %.6f Mm, out of plane %.3f m\n"
                    "  push            %.2f m/s at %.4f deg on the parking orbit, tilt %.5f deg\n"
                    "  brake           %.2f m/s into a %s lunar orbit\n"
                    "verify (full 29-body 1.5PN sum): flight %.3f h, brake %.2f m/s, perilune %.6f Mm\n"
                    "  %d lunar orbits: altitude %.2f to %.2f km (limit 100 +/- %.0f km)  %s\n",
                    f0, r.flightTime / 3600, r.flightTime / 86400, r.rp, r.z * 1e6,
                    r.dv1 * 1e6, r.theta * 57.29577951308232, r.beta * 57.29577951308232,
                    r.brakeDv * 1e6, r.dir > 0 ? "prograde" : "retrograde",
                    r.verifyFlightTime / 3600, r.verifyBrakeDv * 1e6, r.verifyRp,
                    cfg.verifyLunarOrbits, r.altMinKm, r.altMaxKm, cfg.verifyAltTolKm, r.verified ? "PASS" : "FAIL");
        text += fmt("whole stay to the end of the ephemeris (no burns): %.1f h, %.1f lunar orbits\n"
                    "  altitude        %.2f to %.2f km (first day %.2f-%.2f, last day %.2f-%.2f)\n"
                    "  eccentricity    %.2e after the brake, %.2e at the end, max %.2e\n",
                    r.stayHours, r.stayOrbits, r.stayAltMinKm, r.stayAltMaxKm,
                    r.firstDayAltMinKm, r.firstDayAltMaxKm, r.lastDayAltMinKm, r.lastDayAltMaxKm,
                    r.eccStart, r.eccEnd, r.eccMax);
    } else {
        text += "\nNO ROUTE FOUND\n";
    }

    // Files for the viewer.
    if (r.found) {
        progress("saving");
        std::string p = outDir + "route.bin";
        if (FILE* f = fopen(p.c_str(), "wb")) {
            int n = (int)frames.size();
            fwrite(&n, sizeof(int), 1, f);
            fwrite(frames.data(), sizeof(double3), frames.size(), f);
            fclose(f);
        }
        // 128 forward and 128 backward paths for display: forward evenly over all sphere hits,
        // backward from the winning arrival time's family.
        std::vector<CrossingRecord> fs, bs, sameT2;
        for (size_t i = 0; i < 128 && !fwd.hits.empty(); i++) fs.push_back(fwd.hits[i * fwd.hits.size() / 128]);
        double t2 = m.seeds.empty() ? 0 : m.seeds.front().bwd.k0;
        for (auto& h : bwd.hits) if (h.k0 == t2 && h.dir == r.dir) sameT2.push_back(h);
        const auto& pool = sameT2.empty() ? bwd.hits : sameT2;
        for (size_t i = 0; i < 128 && !pool.empty(); i++) bs.push_back(pool[i * pool.size() / 128]);
        writeSwarmFile(outDir + "route_swarm.bin", traceForward(eph, cfg, f0, fs), traceBackward(eph, cfg, f0, bs));
        if (FILE* f = fopen((outDir + "route_info.txt").c_str(), "w")) {
            fprintf(f, "startFrame %d\nflightHours %.6f\npushMs %.4f\nbrakeMs %.4f\nverified %d\n",
                    f0, r.verifyFlightTime / 3600, r.dv1 * 1e6, r.verifyBrakeDv * 1e6, r.verified ? 1 : 0);
            fclose(f);
        }
    }
    text += fmt("total search time %.2f s\n", elapsed());
    if (FILE* f = fopen((outDir + "route_summary.txt").c_str(), "w")) { fputs(text.c_str(), f); fclose(f); }
    printf("%s", text.c_str());
    progress(r.found ? "done" : "no route");
    return r;
}

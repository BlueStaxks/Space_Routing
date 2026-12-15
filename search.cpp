// The whole route search for one start frame: swarms -> matcher -> refine -> verify -> files.
#include "search.h"
#include "lambert.h"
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

// Kinds: 0 forward swarm, 1 backward swarm, 4 fine-tune paths (2 and 3 are the route and burns, viewer side).
// Kinds: 0 forward (level 1), 5 forward zoom levels, 1 backward (level 1), 6 backward zoom levels, 4 fine tune.
static void writeSwarmFile(const std::string& path, const std::vector<TracedPath>& fwd, const std::vector<CrossingRecord>& fwdRec,
                           const std::vector<TracedPath>& bwd, const std::vector<CrossingRecord>& bwdRec,
                           const std::vector<TracedPath>& fine) {
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) return;
    int n = (int)(fwd.size() + bwd.size() + fine.size());
    fwrite(&n, sizeof(int), 1, f);
    for (int group : { 0, 1, 4 }) {
        const std::vector<TracedPath>& paths = group == 0 ? fwd : group == 1 ? bwd : fine;
        for (size_t i = 0; i < paths.size(); i++) {
            const TracedPath& p = paths[i];
            int kind = group;
            if (group == 0 && fwdRec[i].level > 1) kind = 5;
            if (group == 1 && bwdRec[i].level > 1) kind = 6;
            int c = (int)p.pos.size();
            fwrite(&kind, sizeof(int), 1, f);
            fwrite(&c, sizeof(int), 1, f);
            for (int i = 0; i < c; i++) { fwrite(&p.t[i], sizeof(double), 1, f); fwrite(&p.pos[i], sizeof(double3), 1, f); }
        }
    }
    fclose(f);
}

RouteResult runRouteSearch(Ephemeris& eph, const MissionConfig& cfg, int f0, const std::string& outDir,
                           const std::function<void(const std::string&)>& progress) {
    auto clock0 = std::chrono::steady_clock::now();
    auto elapsed = [&]() { return std::chrono::duration<double>(std::chrono::steady_clock::now() - clock0).count(); };
    std::filesystem::create_directories(outDir.empty() ? "." : outDir);
    std::string text = fmt("Route search from frame %d (T0 = %.3f days into the ephemeris)\n"
                           "  parking orbit %.1f km above Earth (radius %.4f Mm), lunar orbit %.1f km above the Moon (radius %.4f Mm)\n",
                           f0, f0 * eph.dt / 86400, parkingAltKm(cfg), cfg.parkingRadius, targetAltKm(cfg), cfg.targetOrbitRadius);

    progress("forward swarm");
    SwarmResult fwd; runForwardSwarm(eph, cfg, f0, fwd);
    text += swarmSummary("forward", fwd);
    progress("backward swarm");
    SwarmResult bwd; runBackwardSwarm(eph, cfg, f0, bwd, &fwd);
    text += swarmSummary("backward", bwd);
    progress("matching");
    MatchResult m = matchSwarms(eph, cfg, f0, fwd, bwd, cfg.matchKeepSeeds);
    text += fmt("matcher: %.2f s, %lld pairs within tolerance (%.1f Mm, %.0f m/s, %.1f h; loosened %d times), %zu seeds\n",
                m.seconds, m.pairsWithin, m.tolUsed.pos, m.tolUsed.vel * 1e6, m.tolUsed.time / 3600, m.loosenings, m.seeds.size());
    RouteResult r;
    r.f0 = f0; r.T0 = f0 * eph.dt;
    std::vector<FineShot> fine;          // accepted refine steps, drawn as the fine-tune swarm
    setFineTuneRecorder(&fine);
    if (!m.seeds.empty()) {
        progress("refining");
        auto tr0 = elapsed();
        r = refineSeeds(eph, cfg, f0, m.seeds);
        text += fmt("refine: %.2f s, %d seeds tried, %d converged\n", elapsed() - tr0, r.seedsTried, r.seedsConverged) + r.log;
    }
    if (r.found && !targetOrbitsOrigin(eph, cfg, f0)) {
        // Independent cross-check only (the search never aims with it): Lambert's 2-body Sun-centred
        // conic between Earth at T0 and the target at the refined arrival, and the burns it implies.
        FullEphem E = eph.hostFull();
        int fa = std::min(eph.numFrames - 1, f0 + (int)lround(r.flightTime / eph.dt));
        double3 s0, sv0, e0, ev0, s1, sv1, t1, tv1;
        fullFrameState(E, cfg.sunId, f0, s0, sv0); fullFrameState(E, cfg.earthId, f0, e0, ev0);
        fullFrameState(E, cfg.sunId, fa, s1, sv1); fullFrameState(E, cfg.targetId, fa, t1, tv1);
        double3 v1, v2;
        double muS = G_CONST * eph.mass[cfg.sunId], muE = G_CONST * eph.mass[cfg.earthId], muT = G_CONST * eph.mass[cfg.targetId];
        if (lambert(e0 - s0, t1 - s1, (fa - f0) * eph.dt, muS, true, unit(cross(e0 - s0, ev0 - sv0)), v1, v2)) {
            double vinfE = norm(v1 - (ev0 - sv0)), vinfT = norm(v2 - (tv1 - sv1));
            double push = sqrt(vinfE * vinfE + 2 * muE / cfg.parkingRadius) - sqrt(muE / cfg.parkingRadius);
            double brake = sqrt(vinfT * vinfT + 2 * muT / cfg.targetOrbitRadius) - sqrt(muT / cfg.targetOrbitRadius);
            text += fmt("Lambert cross-check (2-body Sun conic, Earth at T0 to %s at T0 + %.2f days): v-inf %.3f km/s at Earth,\n"
                        "  %.3f km/s at %s; implied push %.1f m/s, brake %.1f m/s (route: push %.1f m/s, brake %.1f m/s)\n",
                        targetName(cfg), (fa - f0) * eph.dt / 86400, vinfE * 1e3, vinfT * 1e3, targetName(cfg),
                        push * 1e6, brake * 1e6, r.dv1 * 1e6, r.brakeDv * 1e6);
        } else text += "Lambert cross-check: did not converge\n";
    }
    std::vector<double3> frames;
    const double deg = 57.29577951308232;
    if (r.found) {
        // Final route: the instant solutions re-solved with timed burns, verified with the full sum,
        // shortest verified one kept.
        progress("timed burns");
        auto tg0 = elapsed();
        std::string glog;
        std::vector<GradualRoute> gs = solveGradualRoutes(eph, cfg, r, cfg.engineAccel, glog);
        setFineTuneRecorder(nullptr);
        text += fmt("timed burns (engine %.2f m/s^2): %.2f s\n", cfg.engineAccel * 1e6, elapsed() - tg0) + glog;
        progress("verifying");
        bool have = false;
        RouteResult bestG;
        for (const GradualRoute& g : gs) {
            RouteResult rc = r;
            rc.gradual = true; rc.grad = g; rc.log.clear();
            std::vector<double3> fr;
            verifyRoute(eph, cfg, rc, &fr);
            text += rc.log;
            text += fmt("verify timed-burn %s route (full sum): cutoff at T0 + %.3f h, 10 orbits %.2f to %.2f km %s\n",
                        g.dir > 0 ? "prograde" : "retrograde", rc.verifyFlightTime / 3600, rc.altMinKm, rc.altMaxKm,
                        rc.verified ? "PASS" : "FAIL");
            if (rc.verified && (!have || g.flightTime < bestG.grad.flightTime)) { bestG = rc; frames = fr; have = true; }
        }
        if (have) {
            bestG.log.clear();
            r = bestG;
        } else {
            text += "no timed-burn route verified: the instant route is saved instead\n";
        }
    }
    if (r.found && r.gradual) {
        const GradualRoute& g = r.grad;
        const InstantSolution& I = g.inst;
        text += fmt("\nFINAL ROUTE, timed burns (start frame %d), engine %.2f m/s^2, no mass loss\n"
                    "  push            ignition at T0, %.1f s burn, %.2f m/s along the velocity relative to Earth, tilt %.5f deg\n"
                    "                  ship at %.4f deg on the parking orbit at ignition, %.2f deg travelled during the burn\n"
                    "  coast           %.3f h\n"
                    "  brake           ignition at T0 + %.4f h, %.1f s burn, %.2f m/s against the velocity relative to the Moon\n"
                    "                  cutoff at T0 + %.4f h on a %s %.0f km lunar orbit\n"
                    "  flight time     %.3f h (%.3f days), ignition to brake cutoff\n"
                    "  cutoff (refine model): radius %+.3f m, radial speed %+.3f mm/s, speed %+.3f mm/s off circular, out of plane %+.3f m;\n"
                    "                  out-of-plane velocity left %.3f m/s\n"
                    "  instant burns, same seed: push %.2f m/s at %.4f deg, flight %.3f h (to perilune), brake %.2f m/s\n"
                    "  timed - instant: flight %+.1f min, brake %+.2f m/s, total delta-v %+.2f m/s\n"
                    "  gravity loss: push %.2f m/s (the %.1f s push gives the orbit energy of an instant %.2f m/s push),\n"
                    "                brake %.2f m/s (vs an instant brake at the perilune of this flight, %.2f m/s)\n"
                    "verify (full 29-body 1.5PN sum, timed burns): flight %.3f h, cutoff radius %.6f Mm,\n"
                    "  cutoff errors radius %+.1f m, radial speed %+.2f m/s, speed %+.2f m/s, out of plane %+.1f m\n"
                    "  %d lunar orbits: altitude %.2f to %.2f km (limit %.0f +/- %.0f km)  %s\n",
                    f0, g.acc * 1e6,
                    g.tau1, g.dv1 * 1e6, g.beta * deg,
                    g.theta * deg, g.pushArcDeg,
                    g.coastTime / 3600,
                    (g.tBrake - r.T0) / 3600, g.tau2, g.brakeDv * 1e6,
                    g.flightTime / 3600, g.dir > 0 ? "prograde" : "retrograde", targetAltKm(cfg),
                    g.flightTime / 3600, g.flightTime / 86400,
                    g.res[0] * 1e6, g.res[1] * 1e9 / 1000, g.res[2] * 1e9 / 1000, g.res[3] * 1e6,
                    fabs(g.vzOut) * 1e6,
                    I.dv1 * 1e6, I.theta * deg, I.flightTime / 3600, I.brakeDv * 1e6,
                    (g.flightTime - I.flightTime) / 60, (g.brakeDv - I.brakeDv) * 1e6,
                    (g.dv1 + g.brakeDv - I.dv1 - I.brakeDv) * 1e6,
                    (g.dv1 - g.pushEquivDv) * 1e6, g.tau1, g.pushEquivDv * 1e6,
                    (g.brakeDv - g.brakeAtPeri) * 1e6, g.brakeAtPeri * 1e6,
                    r.verifyFlightTime / 3600, r.verifyRp,
                    r.verifyCut[0] * 1e6, r.verifyCut[1] / 1000 * 1e6, r.verifyCut[2] / 1000 * 1e6, r.verifyCut[3] * 1e6,
                    cfg.verifyLunarOrbits, r.altMinKm, r.altMaxKm, targetAltKm(cfg), cfg.verifyAltTolKm, r.verified ? "PASS" : "FAIL");
        text += fmt("whole stay to the end of the ephemeris (no burns): %.1f h, %.1f lunar orbits\n"
                    "  altitude        %.2f to %.2f km (first day %.2f-%.2f, last day %.2f-%.2f)\n"
                    "  eccentricity    %.2e after the brake, %.2e at the end, max %.2e\n",
                    r.stayHours, r.stayOrbits, r.stayAltMinKm, r.stayAltMaxKm,
                    r.firstDayAltMinKm, r.firstDayAltMaxKm, r.lastDayAltMinKm, r.lastDayAltMaxKm,
                    r.eccStart, r.eccEnd, r.eccMax);
    } else if (r.found) {
        progress("verifying");
        r.log.clear();
        verifyRoute(eph, cfg, r, &frames);
        text += r.log;
        text += fmt("\nROUTE, instant burns (start frame %d)\n"
                    "  flight time     %.3f h (%.3f days), perilune radius %.6f Mm, out of plane %.3f m\n"
                    "  push            %.2f m/s at %.4f deg on the parking orbit, tilt %.5f deg\n"
                    "  brake           %.2f m/s into a %s lunar orbit\n"
                    "verify (full 29-body 1.5PN sum): flight %.3f h, brake %.2f m/s, perilune %.6f Mm\n"
                    "  %d lunar orbits: altitude %.2f to %.2f km (limit %.0f +/- %.0f km)  %s\n",
                    f0, r.flightTime / 3600, r.flightTime / 86400, r.rp, r.z * 1e6,
                    r.dv1 * 1e6, r.theta * 57.29577951308232, r.beta * 57.29577951308232,
                    r.brakeDv * 1e6, r.dir > 0 ? "prograde" : "retrograde",
                    r.verifyFlightTime / 3600, r.verifyBrakeDv * 1e6, r.verifyRp,
                    cfg.verifyLunarOrbits, r.altMinKm, r.altMaxKm, targetAltKm(cfg), cfg.verifyAltTolKm, r.verified ? "PASS" : "FAIL");
        text += fmt("whole stay to the end of the ephemeris (no burns): %.1f h, %.1f lunar orbits\n"
                    "  altitude        %.2f to %.2f km (first day %.2f-%.2f, last day %.2f-%.2f)\n"
                    "  eccentricity    %.2e after the brake, %.2e at the end, max %.2e\n",
                    r.stayHours, r.stayOrbits, r.stayAltMinKm, r.stayAltMaxKm,
                    r.firstDayAltMinKm, r.firstDayAltMaxKm, r.lastDayAltMinKm, r.lastDayAltMaxKm,
                    r.eccStart, r.eccEnd, r.eccMax);
    } else {
        text += "\nNO ROUTE FOUND\n";
    }

    if (r.found && !targetOrbitsOrigin(eph, cfg, f0)) {
        // Departure and arrival planes (targets beside the origin).
        Basis Bb = searchBasis(eph, cfg, f0), Ba = arrivalBasis(eph, cfg, f0);
        double knob = r.gradual ? r.grad.beta : r.beta;
        int dirR = r.gradual ? r.grad.dir : r.dir;
        double3 an = r.gradual ? r.grad.inst.arrN : r.inst[dirR > 0 ? 0 : 1].arrN;
        text += fmt("planes: parking orbit tilted %+.4f deg to Earth's orbital plane (about the Sun-Earth line);\n"
                    "        arrival orbit %.4f deg to %s's orbital plane (%s)\n",
                    knob * deg, acos(fmin(1.0, fabs(dot(an, Ba.n)))) * deg, targetName(cfg), dirR > 0 ? "prograde" : "retrograde");
        // Departure direction: the ship's Earth-relative motion between days 2 and 4 (past the Earth's
        // pull, close to the hyperbola's asymptote), against Earth's orbital plane.
        int i2 = f0 + (int)lround(2 * 86400 / eph.dt), i4 = f0 + (int)lround(4 * 86400 / eph.dt);
        if (i4 < (int)frames.size()) {
            double3 d = (frames[i4] - eph.nav[i4].p[NB_EARTH]) - (frames[i2] - eph.nav[i2].p[NB_EARTH]);
            text += fmt("        departure direction (Earth-relative, days 2 to 4) %.3f deg out of Earth's orbital plane\n",
                        asin(fabs(dot(unit(d), Bb.n))) * deg);
        }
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
        // With zoom levels, half of each set shows the coarse level 1 (every path flown, the 360-degree
        // spray) and half the finer levels, drawn brighter.
        std::vector<CrossingRecord> fs, bs, sameT2;
        auto pick = [](const std::vector<CrossingRecord>& pool, size_t k, std::vector<CrossingRecord>& out) {
            for (size_t i = 0; i < k && !pool.empty() && i < pool.size(); i++) out.push_back(pool[i * pool.size() / std::min(k, pool.size())]);
        };
        if (fwd.levels > 1) {
            std::vector<CrossingRecord> l1, lz;
            for (auto& h : fwd.allRecords) (h.level > 1 ? lz : l1).push_back(h);
            std::sort(lz.begin(), lz.end(), [](const CrossingRecord& a, const CrossingRecord& b) { return a.dMin < b.dMin; });
            pick(l1, 64, fs); pick(lz, 64, fs);
        } else pick(fwd.hits, 128, fs);
        double t2 = m.seeds.empty() ? 0 : m.seeds.front().bwd.k0;
        if (bwd.levels > 1) {
            std::vector<CrossingRecord> l1, lz;
            for (auto& h : bwd.hits) if (h.dir == r.dir) (h.level > 1 ? lz : l1).push_back(h);
            pick(l1, 64, bs); pick(lz, 64, bs);
        } else {
            for (auto& h : bwd.hits) if (h.k0 == t2 && h.dir == r.dir) sameT2.push_back(h);
            pick(sameT2.empty() ? bwd.hits : sameT2, 128, bs);
        }
        // Fine-tune paths: every accepted step, at most kMaxFine (evenly thinned, each seed's last step kept).
        const size_t kMaxFine = 240;
        std::vector<FineShot> fineSel;
        if (fine.size() <= kMaxFine) fineSel = fine;
        else
            for (size_t i = 0; i < fine.size(); i++) {
                bool lastOfSeed = i + 1 == fine.size() || fine[i + 1].seed != fine[i].seed || fine[i].stage == 3;
                if (lastOfSeed || (i * kMaxFine) / fine.size() != ((i + 1) * kMaxFine) / fine.size()) fineSel.push_back(fine[i]);
            }
        if (fineSel.size() > kMaxFine) {   // many timed-burn steps count as last steps: thin evenly to the cap
            std::vector<FineShot> t;
            for (size_t i = 0; i < kMaxFine; i++) t.push_back(fineSel[i * fineSel.size() / kMaxFine]);
            fineSel = t;
        }
        writeSwarmFile(outDir + "route_swarm.bin", traceForward(eph, cfg, f0, fs), fs, traceBackward(eph, cfg, f0, bs), bs,
                       traceFineTune(eph, cfg, f0, fineSel, 1200));
        if (FILE* f = fopen((outDir + "route_info.txt").c_str(), "w")) {
            fprintf(f, "parkingAltKm %.3f\nlunarAltKm %.3f\n", parkingAltKm(cfg), targetAltKm(cfg));
            fprintf(f, "startFrame %d\nflightHours %.6f\npushMs %.4f\nbrakeMs %.4f\nverified %d\n",
                    f0, r.verifyFlightTime / 3600, (r.gradual ? r.grad.dv1 : r.dv1) * 1e6, r.verifyBrakeDv * 1e6, r.verified ? 1 : 0);
            if (r.gradual) {
                const GradualRoute& g = r.grad;
                fprintf(f, "gradual 1\nengineAccel %.9g\nburn1Start %.3f\nburn1End %.3f\nburn2Start %.3f\nburn2End %.3f\n"
                           "thetaDeg %.6f\ninstThetaDeg %.6f\ninstFlightHours %.6f\ninstPushMs %.4f\ninstBrakeMs %.4f\n",
                        g.acc * 1e6, r.T0, r.T0 + g.tau1, g.tBrake, g.tBrake + g.tau2,
                        g.theta * deg, g.inst.theta * deg, g.inst.flightTime / 3600, g.inst.dv1 * 1e6, g.inst.brakeDv * 1e6);
            }
            fclose(f);
        }
    }
    setFineTuneRecorder(nullptr);
    text += fmt("fine-tune swarm: %zu accepted refine steps recorded\n", fine.size());
    text += fmt("total search time %.2f s\n", elapsed());
    if (!targetOrbitsOrigin(eph, cfg, f0)) {
        // The report's words were written for the Moon; name the target instead.
        std::string T = targetName(cfg);
        const std::pair<std::string, std::string> words[] = {
            { "lunar orbits", T + " orbits" }, { "lunar orbit", T + " orbit" }, { "relative to the Moon", "relative to " + T },
            { "above the Moon", "above " + T }, { "perilune", "periapsis" }, { "about the Moon", "about " + T } };
        for (auto& w : words)
            for (size_t p = text.find(w.first); p != std::string::npos; p = text.find(w.first, p + w.second.size()))
                text.replace(p, w.first.size(), w.second);
    }
    if (FILE* f = fopen((outDir + "route_summary.txt").c_str(), "w")) { fputs(text.c_str(), f); fclose(f); }
    printf("%s", text.c_str());
    progress(r.found ? "done" : "no route");
    return r;
}

int checkFiniteBurn(Ephemeris& eph, const MissionConfig& cfg, int f0, std::string& rep) {
    const double deg = 57.29577951308232;
    rep = fmt("check finiteburn: start frame %d, engine %.2f m/s^2\n", f0, cfg.engineAccel * 1e6);
    SwarmResult fwd; runForwardSwarm(eph, cfg, f0, fwd);
    SwarmResult bwd; runBackwardSwarm(eph, cfg, f0, bwd, &fwd);
    MatchResult m = matchSwarms(eph, cfg, f0, fwd, bwd, cfg.matchKeepSeeds);
    if (m.seeds.empty()) { rep += "  no seeds  FAIL\n"; printf("%s", rep.c_str()); return 1; }
    RouteResult r = refineSeeds(eph, cfg, f0, m.seeds);
    if (!r.found) { rep += "  no instant route  FAIL\n"; printf("%s", rep.c_str()); return 1; }
    // Only the best direction.
    RouteResult one = r;
    int k = r.dir > 0 ? 0 : 1;
    one.inst[1 - k].found = false;
    const InstantSolution& I = one.inst[k];
    rep += fmt("  instant: push %.2f m/s at %.5f deg, flight %.4f h, brake %.3f m/s (%s)\n",
               I.dv1 * 1e6, I.theta * deg, I.flightTime / 3600, I.brakeDv * 1e6, I.dir > 0 ? "prograde" : "retrograde");
    int rc = 0;
    // The pass test is at x10000 (burns 0.03 s and 0.01 s). x1000 is printed too, with how much the
    // differences shrink from x1000 to x10000 (measured: about 10x, i.e. in proportion to the burn time).
    double prev[3] = { 0, 0, 0 };
    for (double scale : { 1000.0, 10000.0, 1.0 }) {
        std::string log;
        std::vector<GradualRoute> gs = solveGradualRoutes(eph, cfg, one, cfg.engineAccel * scale, log);
        if (gs.empty()) { rep += fmt("  engine x%.0f: no timed-burn solution  FAIL\n%s", scale, log.c_str()); rc = 1; continue; }
        const GradualRoute& g = gs[0];
        // Angle at mid-burn time (the impulse centroid); the ship speeds up, so not half the arc.
        double vc = sqrt(G_CONST * eph.mass[cfg.earthId] / cfg.parkingRadius), tau = g.tau1;
        double frac = (vc * tau / 2 + g.acc * tau * tau / 8) / (vc * tau + g.acc * tau * tau / 2);
        double thMid = g.theta + frac * g.pushArcDeg / deg;
        double dTh = remainder(thMid - I.theta, 2 * 3.14159265358979323846) * deg;
        double dFl = g.flightTime - I.flightTime;
        double dBr = g.brakeDv - I.brakeDv;
        rep += fmt("  engine x%-4.0f push %.3f s, brake %.3f s; ignition %.5f deg, mid-burn %.5f deg (%+.6f deg vs instant)\n"
                   "               flight %.4f h (%+.3f s vs instant), brake %.3f m/s (%+.3f m/s)\n",
                   scale, g.tau1, g.tau2, g.theta * deg, thMid * deg, dTh, g.flightTime / 3600, dFl, g.brakeDv * 1e6, dBr * 1e6);
        if (scale > 1) {
            rep += fmt("               gravity loss push %.4f m/s, brake %.4f m/s\n",
                       (g.dv1 - g.pushEquivDv) * 1e6, (g.brakeDv - g.brakeAtPeri) * 1e6);
            if (scale == 1000.0) { prev[0] = dTh; prev[1] = dFl; prev[2] = dBr; }
            else {
                bool ok = fabs(dTh) < 1e-3 && fabs(dFl) < 1.0 && fabs(dBr) < 0.1e-6;
                rep += fmt("               shrink from x1000: angle %.0fx, flight %.0fx\n",
                           fabs(prev[0] / dTh), fabs(prev[1] / dFl));
                rep += fmt("               limits at x10000: angle 0.001 deg, flight 1 s, brake 0.1 m/s  %s\n", ok ? "PASS" : "FAIL");
                if (!ok) rc = 1;
            }
        } else {
            rep += fmt("               real engine: gravity loss push %.2f m/s (energy of an instant %.2f m/s push), brake %.2f m/s;\n"
                       "               so the flight is %+.1f min longer and the brake %+.2f m/s smaller than the instant route\n",
                       (g.dv1 - g.pushEquivDv) * 1e6, g.pushEquivDv * 1e6, (g.brakeDv - g.brakeAtPeri) * 1e6,
                       dFl / 60, dBr * 1e6);
        }
    }
    printf("%s", rep.c_str());
    return rc;
}

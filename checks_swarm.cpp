// Checks for the two swarms (CPU side; re-flies GPU paths with the same shared code).
#include "checks.h"
#include "search.h"
#include <cstdio>
#include <cstdarg>
#include <cmath>
#include <algorithm>

static std::string fmt(const char* f, ...) {
    char buf[2048];
    va_list ap; va_start(ap, f); vsnprintf(buf, sizeof(buf), f, ap); va_end(ap);
    return buf;
}

std::string swarmSummary(const char* name, const SwarmResult& r) {
    std::string s = fmt("%s swarm: %lld paths launched", name, r.launched);
    if (r.pruned) s += fmt(" (%lld more pruned analytically before launch)", r.pruned);
    if (r.levels > 1) s += fmt(", %d zoom levels", r.levels);
    s += fmt(", %.2f s, %.0f paths/s, %.2e RK4 steps/s\n", r.seconds, r.launched / r.seconds, r.steps / r.seconds);
    for (int k = 1; k < 16; k++)
        if (r.statusCount[k]) s += fmt("  %-16s %lld\n", pathStatusName(k), r.statusCount[k]);
    return s;
}

int checkForwardCpuGpu(const Ephemeris& eph, const MissionConfig& cfg, int f0, const SwarmResult& fwd, std::string& report) {
    ShipForceNear f{ eph.hostNav() };
    Basis B = searchBasis(eph, cfg, f0);
    const NavFrame& F = eph.nav[f0];
    double vCirc = sqrt(G_CONST * eph.mass[cfg.earthId] / cfg.parkingRadius);
    double worstR = 0, worstT = 0;
    int n = std::min<int>(20, (int)fwd.hits.size());
    for (int i = 0; i < n; i++) {
        const CrossingRecord& g = fwd.hits[(size_t)i * fwd.hits.size() / n];
        ShipState s = departureState(B, F.p[NB_EARTH], F.v[NB_EARTH], cfg.parkingRadius, vCirc, f0 * eph.dt, g.k0, g.k1, g.k3);
        CrossingRecord c;
        flyForward(f, cfg, s, f0 * eph.dt + cfg.maxFlightDays * 86400.0, c, TraceSink{});
        worstR = fmax(worstR, norm(c.rho - g.rho));
        worstT = fmax(worstT, fabs(c.t - g.t));
    }
    bool pass = n > 0 && worstR * 1e6 < 1.0;
    report = fmt("forward CPU vs GPU: %d sphere crossings re-flown on the CPU, worst difference %.3e m, %.3e s  %s (limit 1 m)\n",
                 n, worstR * 1e6, worstT, pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

int checkBackFlight(const Ephemeris& eph, const MissionConfig& cfg, int f0, const SwarmResult& bwd, std::string& report) {
    ShipForceNear f{ eph.hostNav() };
    Basis B = arrivalBasis(eph, cfg, f0);
    double vCircMoon = sqrt(G_CONST * eph.mass[cfg.targetId] / cfg.targetOrbitRadius);
    int n = std::min<int>(50, (int)bwd.hits.size());
    double worst = 0, worstV = 0, worstGpu = 0, longest = 0;
    for (int i = 0; i < n; i++) {
        const CrossingRecord& g = bwd.hits[(size_t)i * bwd.hits.size() / n];
        NearState F = navSample(f.nav, g.k0);
        ShipState a = arrivalState(B, F.p[f.nav.target], F.v[f.nav.target], cfg.targetOrbitRadius, vCircMoon, g.k0, g.k1, g.k2, g.dir, g.k3);
        CrossingRecord c; ShipState out;
        flyBackward(f, cfg, a, f0 * eph.dt, c, TraceSink{}, &out);
        worstGpu = fmax(worstGpu, norm(c.rho - g.rho));
        longest = fmax(longest, a.t - out.t);
        // Fly forward again from outside the sphere to the arrival time.
        ShipState s = out;
        propagateTo(f, s, a.t, cfg.stepEta, cfg.stepMaxK);
        worst = fmax(worst, norm(s.r - a.r));
        worstV = fmax(worstV, norm(s.v - a.v));
    }
    bool pass = n > 0 && worst * 1e6 < 10.0;
    report = fmt("backward paths flown forward again: %d paths (up to %.1f h inside the sphere)\n"
                 "  worst return error %.4f m, %.3e m/s on the lunar orbit  %s (limit 10 m)\n"
                 "  CPU vs GPU crossing state: worst %.3e m\n",
                 n, longest / 3600, worst * 1e6, worstV * 1e6, pass ? "PASS" : "FAIL", worstGpu * 1e6);
    return pass ? 0 : 1;
}

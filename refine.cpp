// Refine (forward single shooting) and verify (full 29-body sum). CPU, same shared code as the GPU.
#include "search.h"
#include <cmath>
#include <cstdio>
#include <cstdarg>
#include <algorithm>

static const double kPi = 3.14159265358979323846;

static std::string fmt(const char* f, ...) {
    char buf[1024];
    va_list ap; va_start(ap, f); vsnprintf(buf, sizeof(buf), f, ap); va_end(ap);
    return buf;
}

static double moonRelDot(const NavTable& nav, const ShipState& s) {
    double3 rho, rd; relativeTo(nav, s, NB_MOON, rho, rd);
    return dot(rho, rd);
}

// Fly from a start state to the first perilune after entering the Moon sphere.
// states (optional) collects every step-end state, ending with the exact perilune state.
template <class F>
static Shot flyToPerilune(const F& f, const MissionConfig& cfg, const Basis& B, ShipState s, double tLimit,
                          std::vector<ShipState>* states) {
    const NavTable& nav = f.nav;
    Shot out;
    double tLo = s.t, tHi = std::min(tLimit, nav.tEnd());
    bool inside = false;
    double3 rho0, rd0; relativeTo(nav, s, NB_MOON, rho0, rd0);
    if (states) states->push_back(s);
    while (true) {
        double h = chooseStep(nav, s, 1, cfg.stepEta, cfg.stepMaxK, tLo, tHi);
        if (h == 0.0) { out.status = PS_TIME_LIMIT; return out; }
        ShipState prev = s;
        rk4Step(f, s, h);
        double3 rho1, rd1; relativeTo(nav, s, NB_MOON, rho1, rd1);
        if (!inside && norm(rho0) > cfg.moonSphereRadius && norm(rho1) <= cfg.moonSphereRadius) {
            inside = true;
            double u = locateRadius(rho0, rd0, rho1, rd1, h, cfg.moonSphereRadius);
            hermite(rho0, rd0, rho1, rd1, h, u, out.rhoEntry, out.vEntry);
            out.tEntry = prev.t + u * h;
        }
        if (inside && dot(rho0, rd0) < 0 && dot(rho1, rd1) >= 0) {
            // Perilune inside this step: Hermite guess, then polish with exact partial RK4 steps.
            double u = locateRadialZero(rho0, rd0, rho1, rd1, h);
            double ua = u, ub = std::min(1.0, u + 1e-3);
            auto g = [&](double uu, ShipState& st) { st = prev; if (uu > 0) rk4Step(f, st, uu * h); return moonRelDot(nav, st); };
            ShipState sa, sb;
            double ga = g(ua, sa), gb = g(ub, sb);
            for (int it = 0; it < 8 && fabs(gb - ga) > 0; it++) {
                double uc = ub - gb * (ub - ua) / (gb - ga);
                ua = ub; ga = gb; ub = uc; gb = g(ub, sb);
                if (fabs(gb) < 1e-18) break;
            }
            out.peri = sb;
            out.tPeri = sb.t;
            relativeTo(nav, sb, NB_MOON, out.rho, out.rhoDot);
            out.rp = norm(out.rho);
            out.z = dot(out.rho, B.n);
            out.hn = dot(cross(out.rho, out.rhoDot), B.n);
            out.status = PS_PERILUNE;
            out.ok = true;
            if (states) states->push_back(sb);
            return out;
        }
        if (states) states->push_back(s);
        double rE, rM; earthMoonDistances(nav, s, rE, rM);
        if (rE < cfg.earthRadius) { out.status = PS_EARTH_CRASH; return out; }
        if (rE > cfg.escapeRadius) { out.status = PS_ESCAPE; return out; }
        if (inside && norm(rho1) > cfg.moonSphereRadius) { out.status = PS_ESCAPE; return out; }
        rho0 = rho1; rd0 = rd1;
    }
}

static ShipState departure(const Ephemeris& eph, const MissionConfig& cfg, const Basis& B, int f0,
                           double th, double dv1, double beta) {
    const NavFrame& F = eph.nav[f0];
    double vCirc = sqrt(G_CONST * eph.mass[cfg.earthId] / cfg.parkingRadius);
    return departureState(B, F.p[NB_EARTH], F.v[NB_EARTH], cfg.parkingRadius, vCirc, f0 * eph.dt, th, dv1, beta);
}

Shot shootNear(const Ephemeris& eph, const MissionConfig& cfg, int f0, double th, double dv1, double beta) {
    ShipForceNear f{ eph.hostNav() };
    Basis B = searchBasis(eph, cfg, f0);
    return flyToPerilune(f, cfg, B, departure(eph, cfg, B, f0, th, dv1, beta), f0 * eph.dt + cfg.maxFlightDays * 86400.0, nullptr);
}

// Residuals for the Newton solve. Stage 0: signed B-plane impact parameter at sphere entry
// (smooth, defined even when the perilune is far off). Stage 1: true perilune radius.
// Both stages: perilune out-of-plane offset z.
static bool residual(const Ephemeris& eph, const MissionConfig& cfg, int f0, int stage, int dir,
                     double th, double dv1, double beta, double res[2], Shot* shotOut) {
    Shot s = shootNear(eph, cfg, f0, th, dv1, beta);
    if (shotOut) *shotOut = s;
    if (!s.ok) return false;
    Basis B = searchBasis(eph, cfg, f0);
    double mu = G_CONST * eph.mass[cfg.moonId];
    double R = cfg.lunarOrbitRadius;
    if (stage == 0) {
        double v2 = dot(s.vEntry, s.vEntry);
        double vinf2 = v2 - 2 * mu / norm(s.rhoEntry);
        if (vinf2 <= 0) return false;
        double vinf = sqrt(vinf2);
        double bSigned = dot(cross(s.rhoEntry, s.vEntry), B.n) / vinf;
        double bStar = R * sqrt(1 + 2 * mu / (R * vinf2));
        res[0] = bSigned - dir * bStar;
    } else {
        // Signed radius: the sign of the angular momentum tells which side of the Moon it passed.
        res[0] = (s.hn >= 0 ? 1.0 : -1.0) * s.rp - dir * R;
    }
    res[1] = s.z;
    return true;
}

// Damped Newton on (theta, beta) with dv1 fixed.
static bool solveFixedDv(const Ephemeris& eph, const MissionConfig& cfg, int f0, int dir, double dv1,
                         double& th, double& beta, Shot& shot, int& iters) {
    iters = 0;
    for (int stage = 0; stage < 2; stage++) {
        double tol = stage == 0 ? 1e-3 : cfg.refineTolRadius;   // stage 0 only needs to get close
        double r[2];
        if (!residual(eph, cfg, f0, stage, dir, th, dv1, beta, r, &shot)) return false;
        for (int it = 0; it < cfg.refineMaxIter; it++, iters++) {
            double nr = fmax(fabs(r[0]), fabs(r[1]));
            if (nr < tol) break;
            double J[2][2];
            const double d[2] = { 1e-8, 1e-8 };
            for (int k = 0; k < 2; k++) {
                double rp[2], rm[2];
                double tp = th + (k == 0 ? d[0] : 0), bp = beta + (k == 1 ? d[1] : 0);
                double tm = th - (k == 0 ? d[0] : 0), bm = beta - (k == 1 ? d[1] : 0);
                if (!residual(eph, cfg, f0, stage, dir, tp, dv1, bp, rp, nullptr)) return false;
                if (!residual(eph, cfg, f0, stage, dir, tm, dv1, bm, rm, nullptr)) return false;
                J[0][k] = (rp[0] - rm[0]) / (2 * d[k]);
                J[1][k] = (rp[1] - rm[1]) / (2 * d[k]);
            }
            double det = J[0][0] * J[1][1] - J[0][1] * J[1][0];
            if (fabs(det) < 1e-300) return false;
            double dth = -(J[1][1] * r[0] - J[0][1] * r[1]) / det;
            double dbe = -(-J[1][0] * r[0] + J[0][0] * r[1]) / det;
            // Damping: halve until the residual drops.
            double lam = 1.0; bool improved = false;
            for (int ls = 0; ls < 12; ls++, lam *= 0.5) {
                double rn[2]; Shot sn;
                if (residual(eph, cfg, f0, stage, dir, th + lam * dth, dv1, beta + lam * dbe, rn, &sn) &&
                    fmax(fabs(rn[0]), fabs(rn[1])) < nr) {
                    th += lam * dth; beta += lam * dbe; r[0] = rn[0]; r[1] = rn[1]; shot = sn; improved = true; break;
                }
            }
            if (!improved) return false;
        }
        if (fmax(fabs(r[0]), fabs(r[1])) >= tol) return false;
    }
    return true;
}

static double brakeFor(const Ephemeris& eph, const MissionConfig& cfg, int f0, const Shot& s, int dir) {
    Basis B = searchBasis(eph, cfg, f0);
    double mu = G_CONST * eph.mass[cfg.moonId];
    double3 rin = s.rho - dot(s.rho, B.n) * B.n;
    double3 tang = (double)dir * unit(cross(B.n, unit(rin)));
    double3 vc = sqrt(mu / norm(s.rho)) * tang;
    return norm(vc - s.rhoDot);
}

RouteResult refineSeeds(const Ephemeris& eph, const MissionConfig& cfg, int f0, const std::vector<Seed>& seeds) {
    RouteResult best;
    best.f0 = f0; best.T0 = f0 * eph.dt;
    std::vector<Seed> distinct;
    for (const Seed& s : seeds) {
        bool dup = false;
        for (const Seed& d : distinct)
            if (d.bwd.dir == s.bwd.dir && fabs(remainder(d.fwd.k0 - s.fwd.k0, 2 * kPi)) < 0.2 * kPi / 180 &&
                fabs(d.fwd.k1 - s.fwd.k1) < 1e-6) dup = true;
        if (!dup) distinct.push_back(s);
        if ((int)distinct.size() >= cfg.refineMaxSeeds) break;
    }
    for (const Seed& sd : distinct) {
        best.seedsTried++;
        int dir = sd.bwd.dir;
        double th = sd.fwd.k0, beta = 0.0, dv1 = sd.fwd.k1;
        Shot shot; int iters;
        bool ok = solveFixedDv(eph, cfg, f0, dir, dv1, th, beta, shot, iters);
        best.log += fmt("seed flight %.1f h, push %.1f m/s, dir %+d: %s after %d Newton steps",
                        sd.flightTime / 3600, dv1 * 1e6, dir, ok ? "converged" : "no convergence", iters);
        if (!ok) { best.log += "\n"; continue; }
        best.seedsConverged++;
        // Continuation along the solution family toward the push limit (shorter flight).
        double thPrev = th, bePrev = beta, dvPrev = dv1;
        double step = cfg.refineContinuationStep;
        while (dv1 < cfg.maxPushDv - 1e-12 && step > 1e-8) {
            double dvN = std::min(cfg.maxPushDv, dv1 + step);
            // Linear predictor from the last two solutions.
            double sl = (dv1 > dvPrev) ? (dvN - dv1) / (dv1 - dvPrev) : 0.0;
            double thN = th + sl * (th - thPrev), beN = beta + sl * (beta - bePrev);
            Shot sN; int it2;
            if (solveFixedDv(eph, cfg, f0, dir, dvN, thN, beN, sN, it2) && brakeFor(eph, cfg, f0, sN, dir) <= cfg.maxBrakeDv
                && sN.tPeri <= shot.tPeri + 1.0) {
                thPrev = th; bePrev = beta; dvPrev = dv1;
                th = thN; beta = beN; dv1 = dvN; shot = sN;
                step *= 1.5;
            } else step *= 0.5;
        }
        double flight = shot.tPeri - best.T0;
        double brake = brakeFor(eph, cfg, f0, shot, dir);
        best.log += fmt(" -> push %.2f m/s, flight %.3f h, brake %.1f m/s\n", dv1 * 1e6, flight / 3600, brake * 1e6);
        if (dv1 > cfg.maxPushDv + 1e-12 || brake > cfg.maxBrakeDv) continue;
        if (!best.found || flight < best.flightTime) {
            best.found = true;
            best.theta = th; best.dv1 = dv1; best.beta = beta; best.dir = dir;
            best.flightTime = flight; best.brakeDv = brake;
            best.rp = shot.rp; best.z = shot.z;
        }
    }
    return best;
}

void verifyRoute(const Ephemeris& eph, const MissionConfig& cfg, RouteResult& r, std::vector<double3>* framePos) {
    ShipForceFull f{ eph.hostNav(), eph.hostFull() };
    const NavTable& nav = f.nav;
    Basis B = searchBasis(eph, cfg, r.f0);
    std::vector<ShipState> states;
    ShipState s0 = departure(eph, cfg, B, r.f0, r.theta, r.dv1, r.beta);
    Shot shot = flyToPerilune(f, cfg, B, s0, r.T0 + cfg.maxFlightDays * 86400.0, &states);
    if (!shot.ok) { r.verified = false; r.log += "verify: full-sum flight did not reach a perilune\n"; return; }
    // Brake to the in-plane circular velocity, in the direction the ship is already going.
    double mu = G_CONST * eph.mass[cfg.moonId];
    double3 rin = shot.rho - dot(shot.rho, B.n) * B.n;
    int dir = shot.hn >= 0 ? 1 : -1;
    double3 tang = (double)dir * unit(cross(B.n, unit(rin)));
    NearState n = navSample(nav, shot.tPeri);
    ShipState s = shot.peri;
    double3 vNew = n.v[NB_MOON] + sqrt(mu / norm(shot.rho)) * tang;
    r.verifyBrakeDv = norm(vNew - s.v);
    r.verifyFlightTime = shot.tPeri - r.T0;
    r.verifyRp = shot.rp;
    s.v = vNew;
    states.back().v = vNew;   // the stored perilune state continues with the braked velocity
    // Lunar orbits with the full sum. First a partial step back onto the frame grid.
    double period = 2 * kPi * sqrt(pow(cfg.lunarOrbitRadius, 3) / mu);
    double tCheck = s.t + cfg.verifyLunarOrbits * period;
    double tNext = ceil(s.t / eph.dt) * eph.dt;
    if (tNext > s.t) { rk4Step(f, s, tNext - s.t); s.t = tNext; }
    states.push_back(s);
    double altMin = 1e9, altMax = -1e9;
    double tEnd = nav.tEnd();
    // Whole-stay statistics (reported, not part of the pass limit).
    const double tBrake = shot.tPeri, day = 86400.0;
    auto ecc = [&](const ShipState& st) {
        double3 rho, rd; relativeTo(nav, st, NB_MOON, rho, rd);
        double rr = norm(rho), v2 = dot(rd, rd);
        double3 e = ((v2 - mu / rr) * rho - dot(rho, rd) * rd) * (1.0 / mu);
        return norm(e);
    };
    double sMin = 1e9, sMax = -1e9, d1Min = 1e9, d1Max = -1e9, dLMin = 1e9, dLMax = -1e9, eMax = 0;
    auto stay = [&](const ShipState& st) {
        double3 rho, rd; relativeTo(nav, st, NB_MOON, rho, rd);
        double alt = (norm(rho) - cfg.moonRadius) * 1000.0;
        sMin = std::min(sMin, alt); sMax = std::max(sMax, alt);
        if (st.t <= tBrake + day) { d1Min = std::min(d1Min, alt); d1Max = std::max(d1Max, alt); }
        if (st.t >= tEnd - day) { dLMin = std::min(dLMin, alt); dLMax = std::max(dLMax, alt); }
        eMax = std::max(eMax, ecc(st));
    };
    r.eccStart = ecc(s);
    stay(s);
    while (s.t < tEnd - 1e-9) {
        double h = chooseStep(nav, s, 1, cfg.stepEta, cfg.stepMaxK, s.t, tEnd);
        if (h == 0.0) break;
        rk4Step(f, s, h);
        states.push_back(s);
        stay(s);
        if (s.t <= tCheck) {
            double3 rho, rd; relativeTo(nav, s, NB_MOON, rho, rd);
            double alt = (norm(rho) - cfg.moonRadius) * 1000.0;
            altMin = std::min(altMin, alt); altMax = std::max(altMax, alt);
        }
    }
    r.altMinKm = altMin; r.altMaxKm = altMax;
    r.eccEnd = ecc(s); r.eccMax = eMax;
    r.stayHours = (s.t - tBrake) / 3600.0; r.stayOrbits = (s.t - tBrake) / period;
    r.stayAltMinKm = sMin; r.stayAltMaxKm = sMax;
    r.firstDayAltMinKm = d1Min; r.firstDayAltMaxKm = d1Max; r.lastDayAltMinKm = dLMin; r.lastDayAltMaxKm = dLMax;
    double nominal = (cfg.lunarOrbitRadius - cfg.moonRadius) * 1000.0;
    r.verified = s.t >= tCheck - 1e-6 && altMin >= nominal - cfg.verifyAltTolKm && altMax <= nominal + cfg.verifyAltTolKm;
    if (s.t < tCheck - 1e-6) r.log += fmt("verify: ephemeris ended %.1f h into the %d lunar orbits\n", (s.t - shot.tPeri) / 3600, cfg.verifyLunarOrbits);

    if (!framePos) return;
    // Ship position at every frame: parking orbit before T0, Hermite between step ends after.
    framePos->assign(eph.numFrames, make_double3(0, 0, 0));
    double muE = G_CONST * eph.mass[cfg.earthId];
    double w = sqrt(muE / pow(cfg.parkingRadius, 3));
    for (int i = 0; i <= r.f0 && i < eph.numFrames; i++) {
        double a = r.theta + w * (i - r.f0) * eph.dt;
        (*framePos)[i] = eph.nav[i].p[NB_EARTH] + cfg.parkingRadius * (cos(a) * B.U + sin(a) * B.V);
    }
    size_t k = 0;
    for (int i = r.f0 + 1; i < eph.numFrames; i++) {
        double t = i * eph.dt;
        while (k + 1 < states.size() && states[k + 1].t < t) k++;
        if (k + 1 >= states.size()) { (*framePos)[i] = states.back().r; continue; }
        const ShipState& a = states[k]; const ShipState& b = states[k + 1];
        double h = b.t - a.t;
        if (h <= 0) { (*framePos)[i] = b.r; continue; }
        double3 p, v; hermite(a.r, a.v, b.r, b.v, h, (t - a.t) / h, p, v);
        (*framePos)[i] = p;
    }
}

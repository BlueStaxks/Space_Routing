// Refine (forward single shooting), timed burns and verify (full 29-body sum). CPU: the flights use the
// same formulas as the GPU swarms, through BodySum (body_sum.h), and independent flights run side by side.
#include "search.h"
#include "flight.h"
#include "parallel.h"
#include "solve.h"
#include "text.h"
#include <cmath>
#include <algorithm>

namespace {

using Track = std::vector<ShipState>;

// Forward single shot from T0 to the first perilune inside the target sphere.
struct Shot {
    bool ok = false;
    double3 rhoEntry, vEntry;          // target-relative at sphere entry
    ShipState peri;                    // heliocentric state at perilune
    double3 rho, rhoDot;               // target-relative at perilune
    double rp = 0, z = 0;              // perilune radius and out-of-plane offset (T0 basis)
    double hn = 0;                     // (rho x rhoDot) . n at perilune: + prograde, - retrograde
};

// Push and coast of a timed-burn flight, up to the small steps before the brake.
struct Approach {
    bool ok = false;
    ShipState s;
    double pushArc = 0;                // rad, angle travelled around Earth during the push
};

// The timed-burn flight at brake cutoff.
struct GradualCut {
    bool ok = false;
    ShipState s;
    double3 rho, rd;                   // target-relative at cutoff
    double res[4] = {};
    double hn = 0;
};

const double kResT = 1000.0;           // s: speed residuals are scaled by this (1 mm/s ~ 1 m)

double maxAbs4(const double* r) { return fmax(fmax(fabs(r[0]), fabs(r[1])), fmax(fabs(r[2]), fabs(r[3]))); }

// A force model, and which of its bodies are Earth and the target.
struct Force { BodySum sum; int earth, target; };

Force makeForce(BodySum sum, int sun, int earth, int moon, int target) {
    sum.setStepBodies({ sun, earth, moon, target });
    return { std::move(sum), earth, target };
}

struct SeedResult {
    bool converged = false, within = false;   // within: inside the push and brake limits
    InstantSolution sol;
    double rp = 0, z = 0;
    std::string log;
    std::vector<FineShot> fine;
};

struct GradualResult { GradualRoute g; std::string log; std::vector<FineShot> fine; };

}  // namespace

// ---------------------------------------------------------------------------
// One route problem: what stays the same from flight to flight, and the flights.
// ---------------------------------------------------------------------------
struct RouteSolver::Trip {
    const Ephemeris& eph;
    const MissionConfig& cfg;
    const int f0;
    const double T0, tEnd;               // start, end of the ephemeris
    const double tLimit;                 // latest arrival
    const double muE, muT, vCircPark;
    const bool satellite;                // the target orbits the origin (Moon)
    const Basis park, arrive;            // parking plane; base plane of the target orbit
    const Force near;                    // the swarms' force: near bodies exact, the rest as a far field

    Trip(const Ephemeris& e, const MissionConfig& c, int f)
        : eph(e), cfg(c), f0(f), T0(f * e.dt), tEnd(e.hostNav().tEnd()), tLimit(T0 + c.maxFlightDays * 86400.0),
          muE(G_CONST * e.mass[c.earthId]), muT(G_CONST * e.mass[c.targetId]), vCircPark(sqrt(muE / c.parkingRadius)),
          satellite(targetOrbitsOrigin(e, c, f)), park(searchBasis(e, c, f)), arrive(arrivalBasis(e, c, f)),
          near(makeForce(BodySum(e.hostNav()), NB_SUN, NB_EARTH, NB_MOON, e.hostNav().target)) {}
    Force fullForce() const { return makeForce(BodySum(eph.hostFull()), cfg.sunId, cfg.earthId, cfg.moonId, cfg.targetId); }

    // Steps
    double ruleStep(ShipFlight& f, double tLo, double tHi) const {
        return ladderStep(f.stepTau2(), f.state().t, 1, cfg.stepEta, cfg.stepMaxK, tLo, tHi);
    }
    void smallSteps(ShipFlight& f, const Engine* e, double dur, Track* st) const;
    // Start
    ShipState departure(double th, double dv1, double beta) const;
    Engine pushEngine(const Force& F, double beta, double acc, Basis& tilted) const;
    ShipFlight timedPush(const Force& F, double th, double dv1, double beta, double acc, Track* st, double* arc) const;
    ShipFlight pushed(const Force& F, double th, double dv1, double beta, double acc, Track* st = nullptr) const;
    // Instant brake
    Shot toPerilune(const Force& F, ShipFlight f, const Basis& B, Track* states) const;
    Shot shoot(double th, double dv1, double beta, double acc) const {
        return toPerilune(near, pushed(near, th, dv1, beta, acc), arrive, nullptr);
    }
    bool residual(const Shot& s, int stage, int dir, double res[2]) const;
    double3 arrivalNormal(const Shot& s, int dir) const;
    double3 circularAt(const Shot& s, int dir) const;
    double brakeFor(const Shot& s, int dir) const { return norm(circularAt(s, dir) - s.rhoDot); }
    bool solveFixedDv(int dir, double dv1, double acc, double& th, double& beta, Shot& shot, int& iters, std::vector<FineShot>& fine) const;
    SeedResult refineSeed(const Seed& sd) const;
    // Timed brake
    Approach approach(const Force& F, double acc, double dv1, double th, double beta, double tc, Track* st) const;
    GradualCut brakeFrom(const Force& F, const Approach& a, double acc, double tb, double tau2, double tc, double3 an, Track* st) const;
    bool solveGradualBrake(double acc, double dv1, int dir, double x[4], double tc, double3 an, GradualCut& cut, double& pushArc,
                           int& iters, std::vector<FineShot>& fine) const;
    GradualResult solveGradual(const InstantSolution& I, double acc) const;
    // Verify
    void verify(const Force& F, RouteResult& r, std::vector<double3>& framePos) const;
};

RouteSolver::RouteSolver(const Ephemeris& eph, const MissionConfig& cfg, int f0) : trip(std::make_unique<Trip>(eph, cfg, f0)) {}
RouteSolver::~RouteSolver() = default;

static void append(std::vector<FineShot>& to, const std::vector<FineShot>& from, int seed) {
    for (FineShot f : from) { f.seed = seed; to.push_back(f); }
}

// Equal steps of at most burnStepMax.
void RouteSolver::Trip::smallSteps(ShipFlight& f, const Engine* e, double dur, Track* st) const {
    if (dur <= 0) return;
    f.equalSteps(e, dur, cfg.burnStepMax, [&](int, bool) { if (st) st->push_back(f.state()); });
    if (st) st->back().t = f.state().t;
}

// ---------------------------------------------------------------------------
// Push
// ---------------------------------------------------------------------------
ShipState RouteSolver::Trip::departure(double th, double dv1, double beta) const {
    const NavFrame& F = eph.nav[f0];
    return departureState(park, F.p[NB_EARTH], F.v[NB_EARTH], cfg.parkingRadius, vCircPark, T0, th, dv1, beta);
}

// Constant acceleration along the velocity relative to Earth, tilted toward the parking plane's normal.
Engine RouteSolver::Trip::pushEngine(const Force& F, double beta, double acc, Basis& tilted) const {
    Engine e;
    departureFrame(park, beta, tilted, e.tilt);
    e.acc = acc; e.body = F.earth; e.normal = tilted.n;
    return e;
}

// On the circular parking orbit at angle th at T0, burn dv1/acc seconds, then one partial step back
// onto the frame grid. arc (optional): angle travelled around Earth during the burn (rad).
ShipFlight RouteSolver::Trip::timedPush(const Force& F, double th, double dv1, double beta, double acc, Track* st, double* arc) const {
    ShipFlight f(F.sum, departure(th, 0.0, beta));
    if (st) st->push_back(f.state());
    Basis D;
    const Engine e = pushEngine(F, beta, acc, D);
    smallSteps(f, &e, dv1 / acc, st);
    if (arc) {
        const double3 d = f.posFrom(F.earth);
        const double a = atan2(dot(d, D.V), dot(d, D.U)) - th;
        *arc = a - 2 * kPi * floor(a / (2 * kPi));
    }
    const double tNext = ceil(f.state().t / eph.dt - 1e-9) * eph.dt;
    if (tNext - f.state().t > 1e-9) {
        f.step(tNext - f.state().t);
        f.setTime(tNext);
        if (st) st->push_back(f.state());
    }
    return f;
}

// The ship after the push. acc > 0: a timed burn of dv1/acc seconds from T0; 0: instant.
ShipFlight RouteSolver::Trip::pushed(const Force& F, double th, double dv1, double beta, double acc, Track* st) const {
    return acc > 0 ? timedPush(F, th, dv1, beta, acc, st, nullptr) : ShipFlight(F.sum, departure(th, dv1, beta));
}

// ---------------------------------------------------------------------------
// Instant brake
// ---------------------------------------------------------------------------
// Flies on to the first perilune after entering the target sphere. B: the plane of Shot::z and hn.
// states (optional) collects every step-end state, ending with the exact perilune state.
Shot RouteSolver::Trip::toPerilune(const Force& F, ShipFlight f, const Basis& B, Track* states) const {
    Shot out;
    const double tLo = f.state().t, tHi = std::min(tLimit, tEnd);
    bool inside = false;
    double3 rho0 = f.posFrom(F.target), rd0 = f.velFrom(F.target);
    if (states) states->push_back(f.state());
    while (true) {
        const double h = ruleStep(f, tLo, tHi);
        if (h == 0.0) return out;
        const ShipState prev = f.state();
        f.step(h);
        const double3 rho1 = f.posFrom(F.target), rd1 = f.velFrom(F.target);
        const double rT = norm(rho1);
        if (!inside && norm(rho0) > cfg.targetSphereRadius && rT <= cfg.targetSphereRadius) {
            inside = true;
            const double u = locateRadius(rho0, rd0, rho1, rd1, h, cfg.targetSphereRadius);
            hermite(rho0, rd0, rho1, rd1, h, u, out.rhoEntry, out.vEntry);
        }
        if (inside && dot(rho0, rd0) < 0 && dot(rho1, rd1) >= 0) {
            // Perilune inside this step: Hermite guess, then polish with exact partial RK4 steps.
            ShipFlight part = f;
            auto climb = [&](double u) {   // radial motion after the fraction u of the step
                part = ShipFlight(F.sum, prev);
                if (u > 0) part.step(u * h);
                return dot(part.posFrom(F.target), part.velFrom(F.target));
            };
            double ua = locateRadialZero(rho0, rd0, rho1, rd1, h), ub = std::min(1.0, ua + 1e-3);
            double ga = climb(ua), gb = climb(ub);
            for (int it = 0; it < 8 && fabs(gb - ga) > 0; it++) {
                const double uc = ub - gb * (ub - ua) / (gb - ga);
                ua = ub; ga = gb; ub = uc; gb = climb(ub);
                if (fabs(gb) < 1e-18) break;
            }
            out.peri = part.state();
            out.rho = part.posFrom(F.target); out.rhoDot = part.velFrom(F.target);
            out.rp = norm(out.rho);
            out.z = dot(out.rho, B.n);
            out.hn = dot(cross(out.rho, out.rhoDot), B.n);
            out.ok = true;
            if (states) states->push_back(out.peri);
            return out;
        }
        if (states) states->push_back(f.state());
        const double rE = norm(f.posFrom(F.earth));
        if (rE < cfg.earthRadius || rE > cfg.escapeRadius || (inside && rT > cfg.targetSphereRadius)) return out;   // crashed or lost
        rho0 = rho1; rd0 = rd1;
    }
}

// What the Newton solve drives to zero. Stage 0: signed B-plane impact parameter at sphere entry
// (smooth, defined even when the perilune is far off). Stage 1: true perilune radius.
// Both stages: perilune out-of-plane offset z.
bool RouteSolver::Trip::residual(const Shot& s, int stage, int dir, double res[2]) const {
    if (!s.ok) return false;
    const Basis& B = arrive;
    const double mu = muT, R = cfg.targetOrbitRadius;
    double v2 = dot(s.vEntry, s.vEntry);
    double vinf2 = v2 - 2 * mu / norm(s.rhoEntry);
    if (stage == 0) {
        if (vinf2 <= 0) return false;
        double vinf = sqrt(vinf2);
        double3 h = cross(s.rhoEntry, s.vEntry);
        double bSigned = satellite ? dot(h, B.n) / vinf : (dot(h, B.n) >= 0 ? 1.0 : -1.0) * norm(h) / vinf;
        double bStar = R * sqrt(1 + 2 * mu / (R * vinf2));
        res[0] = bSigned - dir * bStar;
    } else {
        // Signed radius: the sign of the angular momentum tells which side of the target it passed.
        res[0] = (s.hn >= 0 ? 1.0 : -1.0) * s.rp - dir * R;
    }
    if (satellite) { res[1] = s.z; return true; }   // Moon: orbit in the parking plane
    // Target beside the origin (Mars): the orbit plane that contains the arrival asymptote and is tilted
    // least to the target's orbital plane (B.n). Its normal is B.n made perpendicular to the asymptote S;
    // the residual is the orbit normal's component along S x that normal (in Mm, scaled by the radius).
    if (vinf2 <= 0) return false;
    double3 r = s.rhoEntry, v = s.vEntry, h = cross(r, v);
    double3 ev = (1.0 / mu) * (cross(v, h) - (mu / norm(r)) * r);
    double e = norm(ev);
    if (e <= 1) return false;
    double3 eh = (1.0 / e) * ev, q = unit(cross(h, eh));
    double c = -1.0 / e, sn = sqrt(1 - c * c);
    double3 S = -1.0 * (c * eh - sn * q);            // incoming asymptote direction (velocity at -infinity)
    double3 nStar = unit(B.n - dot(B.n, S) * S);
    res[1] = dot(unit(h), unit(cross(S, nStar))) * R;
    return true;
}

// Orbit normal of the arrival (perilune) orbit, signed so that + is the direction dir chose:
// Moon: the parking plane normal; Mars: the flown orbit's own normal.
double3 RouteSolver::Trip::arrivalNormal(const Shot& s, int dir) const {
    return satellite ? park.n : (double)dir * unit(cross(s.rho, s.rhoDot));
}

// Velocity on the circular target orbit at the perilune, target-relative.
double3 RouteSolver::Trip::circularAt(const Shot& s, int dir) const {
    const double3 n = arrivalNormal(s, dir);
    const double3 rin = s.rho - dot(s.rho, n) * n;
    const double3 tang = (double)dir * unit(cross(n, unit(rin)));
    return sqrt(muT / norm(s.rho)) * tang;
}

// Damped Newton on (theta, beta) with dv1 fixed.
bool RouteSolver::Trip::solveFixedDv(int dir, double dv1, double acc, double& th, double& beta, Shot& shot, int& iters,
                                     std::vector<FineShot>& fine) const {
    iters = 0;
    shot = shoot(th, dv1, beta, acc);
    for (int stage = 0; stage < 2; stage++) {
        const double tol = stage == 0 ? 1e-3 : cfg.refineTolRadius;   // stage 0 only needs to get close
        double r[2];
        if (!residual(shot, stage, dir, r)) return false;
        for (int it = 0; it < cfg.refineMaxIter; it++, iters++) {
            const double nr = fmax(fabs(r[0]), fabs(r[1]));
            if (nr < tol) break;
            // Central differences: th + d, th - d, beta + d, beta - d.
            const double d = 1e-8;
            double side[4][2]; bool ok[4];
            parallelFor(4, [&](int i) {
                const double t = i == 0 ? th + d : i == 1 ? th - d : th, b = i == 2 ? beta + d : i == 3 ? beta - d : beta;
                ok[i] = residual(shoot(t, dv1, b, acc), stage, dir, side[i]);
            });
            if (!ok[0] || !ok[1] || !ok[2] || !ok[3]) return false;
            double J[2][2];
            for (int k = 0; k < 2; k++) for (int i = 0; i < 2; i++) J[i][k] = (side[2 * k][i] - side[2 * k + 1][i]) / (2 * d);
            const double det = J[0][0] * J[1][1] - J[0][1] * J[1][0];
            if (fabs(det) < 1e-300) return false;
            const double dth = -(J[1][1] * r[0] - J[0][1] * r[1]) / det;
            const double dbe = -(-J[1][0] * r[0] + J[0][0] * r[1]) / det;
            // Damping: halve until the residual drops.
            double lam = 1.0; bool improved = false;
            for (int ls = 0; ls < 12 && !improved; ls++, lam *= 0.5) {
                double rn[2];
                const Shot sn = shoot(th + lam * dth, dv1, beta + lam * dbe, acc);
                if (!residual(sn, stage, dir, rn) || !(fmax(fabs(rn[0]), fabs(rn[1])) < nr)) continue;
                th += lam * dth; beta += lam * dbe; r[0] = rn[0]; r[1] = rn[1]; shot = sn; improved = true;
                fine.push_back({ th, dv1, beta, acc, dir, acc > 0 ? 3 : 1, 0 });
            }
            if (!improved) return false;
        }
        if (fmax(fabs(r[0]), fabs(r[1])) >= tol) return false;
    }
    return true;
}

SeedResult RouteSolver::Trip::refineSeed(const Seed& sd) const {
    SeedResult out;
    const int dir = sd.bwd.dir;
    double th = sd.fwd.k0, beta = sd.fwd.k3, dv1 = sd.fwd.k1;
    out.fine.push_back({ th, dv1, beta, 0.0, dir, 0, 0 });
    Shot shot; int iters;
    out.converged = solveFixedDv(dir, dv1, 0, th, beta, shot, iters, out.fine);
    out.log = fmt("seed flight %.1f h, push %.1f m/s, dir %+d: %s after %d Newton steps",
                  sd.flightTime / 3600, dv1 * 1e6, dir, out.converged ? "converged" : "no convergence", iters);
    if (!out.converged) { out.log += "\n"; return out; }
    // Continuation along the solution family toward the push limit (shorter flight).
    double thPrev = th, bePrev = beta, dvPrev = dv1;
    double step = cfg.refineContinuationStep;
    while (dv1 < cfg.maxPushDv - 1e-12 && step > 1e-8) {
        const double dvN = std::min(cfg.maxPushDv, dv1 + step);
        // Linear predictor from the last two solutions.
        const double sl = (dv1 > dvPrev) ? (dvN - dv1) / (dv1 - dvPrev) : 0.0;
        double thN = th + sl * (th - thPrev), beN = beta + sl * (beta - bePrev);
        Shot sN; int it2;
        if (solveFixedDv(dir, dvN, 0, thN, beN, sN, it2, out.fine) && brakeFor(sN, dir) <= cfg.maxBrakeDv && sN.peri.t <= shot.peri.t + 1.0) {
            thPrev = th; bePrev = beta; dvPrev = dv1;
            th = thN; beta = beN; dv1 = dvN; shot = sN;
            out.fine.push_back({ th, dv1, beta, 0.0, dir, 2, 0 });
            step *= 1.5;
        } else step *= 0.5;
    }
    const double flight = shot.peri.t - T0, brake = brakeFor(shot, dir);
    out.log += fmt(" -> push %.2f m/s, flight %.3f h, brake %.1f m/s\n", dv1 * 1e6, flight / 3600, brake * 1e6);
    out.within = !(dv1 > cfg.maxPushDv + 1e-12 || brake > cfg.maxBrakeDv);
    InstantSolution& I = out.sol;
    I.found = true; I.dir = dir; I.theta = th; I.dv1 = dv1; I.beta = beta; I.flightTime = flight; I.brakeDv = brake;
    I.arrN = arrivalNormal(shot, dir);
    out.rp = shot.rp; out.z = shot.z;
    return out;
}

RouteResult RouteSolver::refineSeeds(const std::vector<Seed>& seeds) {
    const MissionConfig& cfg = trip->cfg;
    RouteResult best;
    best.f0 = trip->f0; best.T0 = trip->T0;
    std::vector<Seed> distinct;
    // Both arrival directions: if the matcher gave seeds for one direction only, the same forward paths
    // are also tried for the other (the two sides of the target; the refine picks the side itself).
    std::vector<Seed> all = seeds;
    for (int d = -1; d <= 1; d += 2) {
        bool have = false;
        for (const Seed& s : seeds) if (s.bwd.dir == d) have = true;
        if (!have) for (const Seed& s : seeds) { Seed m = s; m.bwd.dir = d; all.push_back(m); }
    }
    const int most = cfg.refineMaxSeeds + (int)(all.size() - seeds.size());
    for (const Seed& s : all) {
        bool dup = false;
        for (const Seed& d : distinct)
            if (d.bwd.dir == s.bwd.dir && fabs(remainder(d.fwd.k0 - s.fwd.k0, 2 * kPi)) < 0.2 * kPi / 180 &&
                fabs(d.fwd.k1 - s.fwd.k1) < 1e-6 && fabs(d.fwd.k3 - s.fwd.k3) < 0.2 * kPi / 180) dup = true;
        if (!dup) distinct.push_back(s);
        if ((int)distinct.size() >= most) break;
    }
    // Every seed on its own, then the results in seed order: the first of equal flights wins.
    std::vector<SeedResult> results(distinct.size());
    parallelFor((int)distinct.size(), [&](int i) { results[i] = trip->refineSeed(distinct[i]); });
    for (const SeedResult& s : results) {
        append(fine, s.fine, best.seedsTried);
        best.seedsTried++;
        best.log += s.log;
        if (s.converged) best.seedsConverged++;
        if (!s.within) continue;
        const InstantSolution& I = s.sol;
        InstantSolution& kept = best.inst[I.dir > 0 ? 0 : 1];
        if (!kept.found || I.flightTime < kept.flightTime) kept = I;
        if (!best.found || I.flightTime < best.flightTime) {
            best.found = true;
            best.theta = I.theta; best.dv1 = I.dv1; best.beta = I.beta; best.dir = I.dir;
            best.flightTime = I.flightTime; best.brakeDv = I.brakeDv;
            best.rp = s.rp; best.z = s.z;
        }
    }
    return best;
}

// ---------------------------------------------------------------------------
// Timed burns: push from T0, coast, brake from tb for tau2, evaluated at brake cutoff.
// ---------------------------------------------------------------------------
Approach RouteSolver::Trip::approach(const Force& F, double acc, double dv1, double th, double beta, double tc, Track* st) const {
    Approach out;
    ShipFlight f = timedPush(F, th, dv1, beta, acc, st, &out.pushArc);
    if (tc < f.state().t) return out;
    while (tc - f.state().t > 1e-9) {   // coast, rule-sized steps on the frame grid
        const double h = ruleStep(f, f.state().t, tc);
        if (h == 0.0) return out;
        f.step(h);
        if (st) st->push_back(f.state());
        const double rE = norm(f.posFrom(F.earth)), rT = norm(f.posFrom(F.target));
        if (rE < cfg.earthRadius || rT < cfg.targetRadius || rE > cfg.escapeRadius) return out;
    }
    f.setTime(tc);
    out.s = f.state();
    out.ok = true;
    return out;
}

GradualCut RouteSolver::Trip::brakeFrom(const Force& F, const Approach& a, double acc, double tb, double tau2, double tc,
                                        double3 an, Track* st) const {
    GradualCut out;
    if (!a.ok || tb < tc || tau2 <= 0) return out;
    ShipFlight f(F.sum, a.s);
    smallSteps(f, nullptr, tb - tc, st);                             // coast to ignition in small steps
    Engine e;
    e.acc = acc; e.body = F.target; e.sgn = -1.0;
    smallSteps(f, &e, tau2, st);                                     // brake
    out.rho = f.posFrom(F.target); out.rd = f.velFrom(F.target);
    const double r = norm(out.rho), R = cfg.targetOrbitRadius;
    out.res[0] = r - R;
    out.res[1] = dot(out.rho, out.rd) / r * kResT;
    out.res[2] = (norm(out.rd) - sqrt(muT / R)) * kResT;
    out.res[3] = dot(out.rho, an);
    out.hn = dot(cross(out.rho, out.rd), an);
    out.s = f.state();
    out.ok = r > cfg.targetRadius;
    return out;
}

// Damped Newton on x = (theta, beta, tb, tau2): cutoff on the circular target orbit, in the plane.
bool RouteSolver::Trip::solveGradualBrake(double acc, double dv1, int dir, double x[4], double tc, double3 an, GradualCut& cut,
                                          double& pushArc, int& iters, std::vector<FineShot>& fine) const {
    // tb and tau2 do not change the push and coast, so those are flown once for both.
    auto approachOf = [&](const double* y) { return approach(near, acc, dv1, y[0], y[1], tc, nullptr); };
    auto finish = [&](const Approach& a, const double* y, GradualCut& c) {
        c = brakeFrom(near, a, acc, y[2], y[3], tc, an, nullptr);
        return c.ok && (c.hn >= 0 ? 1 : -1) == dir && y[3] > 0 && acc * y[3] <= cfg.maxBrakeDv * 1.5;
    };
    iters = 0;
    Approach base = approachOf(x);
    if (!finish(base, x, cut)) return false;
    pushArc = base.pushArc;
    const double d[4] = { 1e-8, 1e-8, 1e-4 * fmin(1.0, x[3]), 1e-4 * fmin(1.0, x[3]) };
    for (; iters < cfg.refineMaxIter; iters++) {
        const double nr = maxAbs4(cut.res);
        if (nr < cfg.refineTolRadius) return true;
        GradualCut side[8]; bool ok[8];
        parallelFor(8, [&](int i) {   // unknown k + d, unknown k - d
            const int k = i / 2;
            double y[4] = { x[0], x[1], x[2], x[3] };
            if (i % 2) y[k] -= d[k]; else y[k] += d[k];
            ok[i] = finish(k < 2 ? approachOf(y) : base, y, side[i]);
        });
        for (bool one : ok) if (!one) return false;
        std::vector<double> J(16), dx;
        for (int k = 0; k < 4; k++) for (int i = 0; i < 4; i++) J[i * 4 + k] = (side[2 * k].res[i] - side[2 * k + 1].res[i]) / (2 * d[k]);
        if (!solveLinear(J, { -cut.res[0], -cut.res[1], -cut.res[2], -cut.res[3] }, 4, dx)) return false;
        double lam = 1.0; bool improved = false;
        for (int ls = 0; ls < 12 && !improved; ls++, lam *= 0.5) {
            double y[4]; GradualCut cn;
            for (int j = 0; j < 4; j++) y[j] = x[j] + lam * dx[j];
            const Approach a = approachOf(y);
            if (!finish(a, y, cn) || !(maxAbs4(cn.res) < nr)) continue;
            for (int j = 0; j < 4; j++) x[j] = y[j];
            base = a; cut = cn; pushArc = a.pushArc; improved = true;
            fine.push_back({ x[0], dv1, x[1], acc, dir, 3, 0 });
        }
        if (!improved) return false;
    }
    return maxAbs4(cut.res) < cfg.refineTolRadius;
}

GradualResult RouteSolver::Trip::solveGradual(const InstantSolution& I, double acc) const {
    GradualResult out;
    GradualRoute& g = out.g;
    std::string& log = out.log;
    g.dir = I.dir; g.acc = acc; g.dv1 = I.dv1; g.tau1 = I.dv1 / acc; g.inst = I;
    // Angle of the (2-body) burn arc at engine acceleration a.
    auto burnArc = [&](double a) { const double tau = I.dv1 / a; return (vCircPark * tau + 0.5 * I.dv1 * tau) / cfg.parkingRadius; };
    // Seed: ignition half a burn arc before the instant push point.
    double th = I.theta - 0.5 * burnArc(acc), be = I.beta;
    // Stage A: timed push, instant brake at perilune: hit the perilune radius in the plane.
    Shot shot;
    bool ok = solveFixedDv(I.dir, I.dv1, acc, th, be, shot, g.itersA, out.fine);
    int contSteps = 0;
    if (!ok) {
        // Continuation in the engine acceleration: start near an instant push (64 x acc) from the
        // instant solution and lower the acceleration in steps of 1.5x, each solve seeded by the last.
        // Needed where the arrival is very sensitive to the push (Mars: 1 deg of push angle moves the
        // arrival by about 4 Gm), so a seed from the 2-body burn arc misses the target sphere.
        th = I.theta; be = I.beta;
        double prevArc = 0;
        g.itersA = 0;
        for (double a = 64 * acc; ; a /= 1.5) {
            if (a < acc * 1.0001) a = acc;
            const double arcA = burnArc(a);
            th -= 0.5 * (arcA - prevArc);
            prevArc = arcA;
            int it = 0;
            ok = solveFixedDv(I.dir, I.dv1, a, th, be, shot, it, out.fine);
            g.itersA += it; contSteps++;
            if (!ok || a == acc) break;
        }
    }
    log += fmt("timed burns, %s: stage A (timed push, %.1f s) %s after %d Newton steps",
               I.dir > 0 ? "prograde" : "retrograde", g.tau1, ok ? "converged" : "no convergence", g.itersA);
    if (contSteps) log += fmt(" (%d continuation steps in the engine acceleration)", contSteps);
    if (!ok) { log += "\n"; return out; }
    double brakeA = brakeFor(shot, I.dir);
    log += fmt(", perilune at T0 + %.3f h, instant brake there %.2f m/s\n", (shot.peri.t - T0) / 3600, brakeA * 1e6);
    // Stage B: timed brake centred on that perilune; solve theta, beta, ignition time, burn time.
    // First guess x, returns tc: the frame-aligned start of the small steps before the brake.
    auto brakeSeed = [&](double t, double b, const Shot& s, double brake, double x[4]) {
        x[0] = t; x[1] = b; x[2] = s.peri.t - 0.5 * brake / acc; x[3] = brake / acc;
        return floor((x[2] - cfg.brakeLeadIn) / eph.dt) * eph.dt;
    };
    double x[4], pushArc = 0;
    g.tc = brakeSeed(th, be, shot, brakeA, x);
    GradualCut cut;
    ok = solveGradualBrake(acc, I.dv1, I.dir, x, g.tc, I.arrN, cut, pushArc, g.itersB, out.fine);
    log += fmt("  stage B (timed brake) %s after %d Newton steps", ok ? "converged" : "no convergence", g.itersB);
    if (!ok) { log += "\n"; return out; }
    // Push continuation with timed burns: the timed push loses energy to gravity, so with the instant
    // push's delta-v the flight comes out slower (Mars: about 12 days). Raise the push in steps, each
    // solve (stage A then B) seeded by the last, until the push limit or the timed brake limit binds.
    // (Moon: the instant push already sits on its limit, so nothing changes.)
    std::string raisedLog;
    if (I.dv1 < cfg.maxPushDv - 1e-12) {
        int raised = 0;
        double dvT = I.dv1, step = 20e-6;
        while (dvT < cfg.maxPushDv - 1e-12 && step >= 0.25e-6) {
            const double dvN = std::min(cfg.maxPushDv, dvT + step);
            double thN = x[0], beN = x[1], xN[4], arcN = 0; Shot sN; GradualCut cN; int itA = 0, itB = 0;
            bool okN = solveFixedDv(I.dir, dvN, acc, thN, beN, sN, itA, out.fine);
            if (okN) {
                const double bA = brakeFor(sN, I.dir);
                const double3 anN = arrivalNormal(sN, I.dir);
                const double tcN = brakeSeed(thN, beN, sN, bA, xN);
                okN = solveGradualBrake(acc, dvN, I.dir, xN, tcN, anN, cN, arcN, itB, out.fine) && acc * xN[3] <= cfg.maxBrakeDv;
                if (okN) {
                    dvT = dvN; g.inst.arrN = anN; cut = cN; pushArc = arcN; g.tc = tcN; brakeA = bA; raised++;
                    for (int j = 0; j < 4; j++) x[j] = xN[j];
                }
            }
            if (!okN) step *= 0.5;
        }
        g.dv1 = dvT; g.tau1 = dvT / acc;
        if (raised) raisedLog = fmt("  push raised to %.2f m/s in %d steps with timed burns (%s limit binds)\n", dvT * 1e6, raised,
                                    dvT >= cfg.maxPushDv - 1e-12 ? "push" : "brake");
    }
    g.theta = x[0]; g.beta = x[1]; g.tBrake = x[2]; g.tau2 = x[3];
    g.brakeDv = acc * g.tau2;
    g.flightTime = g.tBrake + g.tau2 - T0;
    g.coastTime = g.tBrake - (T0 + g.tau1);
    g.pushArcDeg = pushArc * 180 / kPi;
    for (int j = 0; j < 4; j++) g.res[j] = cut.res[j];
    g.vzOut = dot(cut.rd, g.inst.arrN);
    g.brakeAtPeri = brakeA;
    {   // Gravity loss of the push: energy (2-body, Earth) right after the burn vs an instant push.
        ShipFlight f(near.sum, departure(g.theta, 0.0, g.beta));
        Basis D;
        const Engine e = pushEngine(near, g.beta, acc, D);
        smallSteps(f, &e, g.tau1, nullptr);
        const double3 d = f.posFrom(near.earth), v = f.velFrom(near.earth);
        const double eps = 0.5 * dot(v, v) - muE / norm(d);
        g.pushEquivDv = sqrt(2 * (eps + muE / cfg.parkingRadius)) - vCircPark;
    }
    log += fmt(": brake %.1f s = %.2f m/s, cutoff at T0 + %.3f h\n", g.tau2, g.brakeDv * 1e6, g.flightTime / 3600) + raisedLog;
    if (g.brakeDv > cfg.maxBrakeDv) { log += "  brake over the limit, dropped\n"; return out; }
    g.found = true;
    return out;
}

std::vector<GradualRoute> RouteSolver::solveGradualRoutes(const RouteResult& r, double acc, std::string& log) {
    GradualResult results[2];
    parallelFor(2, [&](int k) { if (r.inst[k].found) results[k] = trip->solveGradual(r.inst[k], acc); });
    std::vector<GradualRoute> out;
    for (const GradualResult& g : results) {
        log += g.log;
        append(fine, g.fine, std::max(0, r.seedsTried - 1));
        if (g.g.found) out.push_back(g.g);
    }
    return out;
}

// ---------------------------------------------------------------------------
// Verify: the route flown with every body, then the whole stay in the target orbit.
// ---------------------------------------------------------------------------
namespace {
struct Range {
    double lo = 1e9, hi = -1e9;
    void add(double x) { lo = std::min(lo, x); hi = std::max(hi, x); }
};
}

void RouteSolver::Trip::verify(const Force& F, RouteResult& r, std::vector<double3>& framePos) const {
    const double dt = eph.dt, day = 86400.0;
    Track states;
    ShipState s;                 // right after the brake: at the perilune (instant) or the cutoff (timed)
    if (r.gradual) {
        const GradualRoute& g = r.grad;
        const Approach a = approach(F, g.acc, g.dv1, g.theta, g.beta, g.tc, &states);
        const GradualCut cut = brakeFrom(F, a, g.acc, g.tBrake, g.tau2, g.tc, g.inst.arrN, &states);
        if (!cut.ok) { r.verified = false; r.log += "verify: full-sum timed-burn flight failed before the brake cutoff\n"; return; }
        s = cut.s;
        r.verifyBrakeDv = g.brakeDv;
        r.verifyRp = norm(cut.rho);
        for (int j = 0; j < 4; j++) r.verifyCut[j] = cut.res[j];
    } else {
        const Shot shot = toPerilune(F, pushed(F, r.theta, r.dv1, r.beta, 0), arrive, &states);
        if (!shot.ok) { r.verified = false; r.log += "verify: full-sum flight did not reach a perilune\n"; return; }
        // Brake to the in-plane circular velocity, in the direction the ship is already going.
        s = shot.peri;
        const double3 vNew = ShipFlight(F.sum, s).bodies().vel(F.target) + circularAt(shot, shot.hn >= 0 ? 1 : -1);
        r.verifyBrakeDv = norm(vNew - s.v);
        r.verifyRp = shot.rp;
        s.v = vNew;
        states.back().v = vNew;   // the stored perilune state continues with the braked velocity
    }
    const double tBrake = s.t;
    r.verifyFlightTime = tBrake - r.T0;
    // Target orbits with the full sum. First a partial step back onto the frame grid.
    const double period = 2 * kPi * sqrt(pow(cfg.targetOrbitRadius, 3) / muT);
    const double tCheck = tBrake + cfg.verifyLunarOrbits * period;
    ShipFlight f(F.sum, s);
    const double tNext = ceil(s.t / dt) * dt;
    if (tNext > s.t) { f.step(tNext - s.t); f.setTime(tNext); }
    states.push_back(f.state());
    // Altitude and eccentricity after every step: for the check and for the whole stay (reported only).
    Range check, whole, firstDay, lastDay;
    double ecc = 0, eccMax = 0;
    auto look = [&]() {
        const double3 rho = f.posFrom(F.target), rd = f.velFrom(F.target);
        const double rr = norm(rho), v2 = dot(rd, rd), t = f.state().t;
        const double alt = (rr - cfg.targetRadius) * 1000.0;
        whole.add(alt);
        if (t <= tBrake + day) firstDay.add(alt);
        if (t >= tEnd - day) lastDay.add(alt);
        ecc = norm(((v2 - muT / rr) * rho - dot(rho, rd) * rd) * (1.0 / muT));
        eccMax = std::max(eccMax, ecc);
        return alt;
    };
    look();
    r.eccStart = ecc;
    while (f.state().t < tEnd - 1e-9) {
        const double h = ruleStep(f, f.state().t, tEnd);
        if (h == 0.0) break;
        f.step(h);
        states.push_back(f.state());
        const double alt = look();
        if (f.state().t <= tCheck) check.add(alt);
    }
    const double tStop = f.state().t;
    r.altMinKm = check.lo; r.altMaxKm = check.hi;
    r.eccEnd = ecc; r.eccMax = eccMax;
    r.stayHours = (tStop - tBrake) / 3600.0; r.stayOrbits = (tStop - tBrake) / period;
    r.stayAltMinKm = whole.lo; r.stayAltMaxKm = whole.hi;
    r.firstDayAltMinKm = firstDay.lo; r.firstDayAltMaxKm = firstDay.hi;
    r.lastDayAltMinKm = lastDay.lo; r.lastDayAltMaxKm = lastDay.hi;
    const double nominal = (cfg.targetOrbitRadius - cfg.targetRadius) * 1000.0;
    r.verified = tStop >= tCheck - 1e-6 && check.lo >= nominal - cfg.verifyAltTolKm && check.hi <= nominal + cfg.verifyAltTolKm;
    if (tStop < tCheck - 1e-6) r.log += fmt("verify: ephemeris ended %.1f h into the %d lunar orbits\n", (tStop - tBrake) / 3600, cfg.verifyLunarOrbits);

    // Ship position at every frame: parking orbit before T0, Hermite between step ends after.
    const int nf = eph.numFrames;
    framePos.assign(nf, make_double3(0, 0, 0));
    const double w = sqrt(muE / pow(cfg.parkingRadius, 3));
    Basis D; double tiltUnused;
    departureFrame(park, r.gradual ? r.grad.beta : r.beta, D, tiltUnused);   // the (possibly tilted) parking orbit
    for (int i = 0; i <= r.f0 && i < nf; i++) {
        const double a = (r.gradual ? r.grad.theta : r.theta) + w * (i - r.f0) * dt;
        framePos[i] = eph.nav[i].p[NB_EARTH] + cfg.parkingRadius * (cos(a) * D.U + sin(a) * D.V);
    }
    size_t k = 0;
    for (int i = r.f0 + 1; i < nf; i++) {
        const double t = i * dt;
        while (k + 1 < states.size() && states[k + 1].t < t) k++;
        if (k + 1 >= states.size()) { framePos[i] = states.back().r; continue; }
        const ShipState& a = states[k]; const ShipState& b = states[k + 1];
        const double h = b.t - a.t;
        if (h <= 0) { framePos[i] = b.r; continue; }
        double3 v; hermite(a.r, a.v, b.r, b.v, h, (t - a.t) / h, framePos[i], v);
    }
}

void RouteSolver::verifyRoutes(std::vector<RouteResult>& routes, std::vector<std::vector<double3>>& framePositions) const {
    framePositions.assign(routes.size(), {});
    if (routes.empty()) return;
    const Force full = trip->fullForce();
    parallelFor((int)routes.size(), [&](int i) { trip->verify(full, routes[i], framePositions[i]); });
}

std::vector<TracedPath> RouteSolver::traceFineTune(const std::vector<FineShot>& shots, int maxPoints) const {
    const Trip& T = *trip;
    std::vector<TracedPath> out(shots.size());
    parallelFor((int)shots.size(), [&](int j) {
        const FineShot& k = shots[j];
        Track st;
        const ShipFlight start = T.pushed(T.near, k.th, k.dv1, k.beta, k.acc, &st);
        T.toPerilune(T.near, start, T.park, &st);
        const int n = (int)st.size();
        const int stride = std::max(1, (n + maxPoints - 2) / (maxPoints - 1));
        auto keep = [&](const ShipState& s) { out[j].pos.push_back(s.r); out[j].t.push_back(s.t); };
        for (int i = 0; i < n; i += stride) keep(st[i]);
        if (n > 0 && (n - 1) % stride != 0) keep(st[n - 1]);
    });
    return out;
}

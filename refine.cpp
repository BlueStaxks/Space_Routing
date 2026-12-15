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
    double3 rho, rd; relativeTo(nav, s, nav.target, rho, rd);
    return dot(rho, rd);
}

static thread_local std::vector<FineShot>* tFineRec = nullptr;
static thread_local int tFineSeed = 0;
void setFineTuneRecorder(std::vector<FineShot>* rec) { tFineRec = rec; }
static void recordFine(double th, double dv1, double beta, double acc, int dir, int stage) {
    if (tFineRec) tFineRec->push_back({ th, dv1, beta, acc, dir, stage, tFineSeed });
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
    double3 rho0, rd0; relativeTo(nav, s, nav.target, rho0, rd0);
    if (states) states->push_back(s);
    while (true) {
        double h = chooseStep(nav, s, 1, cfg.stepEta, cfg.stepMaxK, tLo, tHi);
        if (h == 0.0) { out.status = PS_TIME_LIMIT; return out; }
        ShipState prev = s;
        rk4Step(f, s, h);
        double3 rho1, rd1; relativeTo(nav, s, nav.target, rho1, rd1);
        if (!inside && norm(rho0) > cfg.targetSphereRadius && norm(rho1) <= cfg.targetSphereRadius) {
            inside = true;
            double u = locateRadius(rho0, rd0, rho1, rd1, h, cfg.targetSphereRadius);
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
            relativeTo(nav, sb, nav.target, out.rho, out.rhoDot);
            out.rp = norm(out.rho);
            out.z = dot(out.rho, B.n);
            out.hn = dot(cross(out.rho, out.rhoDot), B.n);
            out.status = PS_PERILUNE;
            out.ok = true;
            if (states) states->push_back(sb);
            return out;
        }
        if (states) states->push_back(s);
        double rE, rM; earthTargetDistances(nav, s, rE, rM);
        if (rE < cfg.earthRadius) { out.status = PS_EARTH_CRASH; return out; }
        if (rE > cfg.escapeRadius) { out.status = PS_ESCAPE; return out; }
        if (inside && norm(rho1) > cfg.targetSphereRadius) { out.status = PS_ESCAPE; return out; }
        rho0 = rho1; rd0 = rd1;
    }
}

static ShipState departure(const Ephemeris& eph, const MissionConfig& cfg, const Basis& B, int f0,
                           double th, double dv1, double beta) {
    const NavFrame& F = eph.nav[f0];
    double vCirc = sqrt(G_CONST * eph.mass[cfg.earthId] / cfg.parkingRadius);
    return departureState(B, F.p[NB_EARTH], F.v[NB_EARTH], cfg.parkingRadius, vCirc, f0 * eph.dt, th, dv1, beta);
}

// ---------------------------------------------------------------------------
// Timed burns. Constant acceleration acc inside the force evaluation; direction along (sgn +1)
// or against (sgn -1) the velocity relative to one body, tilted by beta toward the plane normal.
// ---------------------------------------------------------------------------
template <class F>
struct ThrustForce {
    const F& base;
    int body;
    double sgn, acc, beta;
    double3 n;
    double3 accel(double t, double3 r, double3 v) const {
        double3 a = base.accel(t, r, v);
        NearState s = navSample(base.nav, t);
        double3 u = unit(v - s.v[body]);
        double3 d = u;
        if (beta != 0.0) {
            double3 np = n - dot(n, u) * u;
            d = cos(beta) * u + sin(beta) * unit(np);
        }
        return a + (sgn * acc) * d;
    }
};

// dur seconds in equal RK4 steps of at most hMax (so the end lands exactly on a step end).
template <class G>
static void fixedSteps(const G& g, ShipState& s, double dur, double hMax, std::vector<ShipState>* st) {
    if (dur <= 0) return;
    double t0 = s.t;
    int n = std::max(1, (int)ceil(dur / hMax - 1e-9));
    double h = dur / n;
    for (int i = 0; i < n; i++) {
        rk4Step(g, s, h);
        if (st) st->push_back(s);
    }
    s.t = t0 + dur;
    if (st) st->back().t = s.t;
}

// On the circular parking orbit at angle th at T0, burn dv1/acc seconds, then one partial step back
// onto the frame grid. arc (optional): angle travelled around Earth during the burn (rad).
template <class F>
static ShipState timedPush(const F& f, const Ephemeris& eph, const MissionConfig& cfg, const Basis& B, int f0,
                           double th, double dv1, double beta, double acc, std::vector<ShipState>* st, double* arc) {
    ShipState s = departure(eph, cfg, B, f0, th, 0.0, beta);
    if (st) st->push_back(s);
    Basis D; double tilt;
    departureFrame(B, beta, D, tilt);
    ThrustForce<F> thr{ f, NB_EARTH, 1.0, acc, tilt, D.n };
    fixedSteps(thr, s, dv1 / acc, cfg.burnStepMax, st);
    if (arc) {
        NearState n = navSample(f.nav, s.t);
        double3 d = s.r - n.p[NB_EARTH];
        double a = atan2(dot(d, D.V), dot(d, D.U)) - th;
        *arc = a - 2 * kPi * floor(a / (2 * kPi));
    }
    double tNext = ceil(s.t / eph.dt - 1e-9) * eph.dt;
    if (tNext - s.t > 1e-9) {
        rk4Step(f, s, tNext - s.t);
        s.t = tNext;
        if (st) st->push_back(s);
    }
    return s;
}

Shot shootNear(const Ephemeris& eph, const MissionConfig& cfg, int f0, double th, double dv1, double beta, double acc) {
    ShipForceNear f{ eph.hostNav() };
    Basis B = searchBasis(eph, cfg, f0);
    ShipState s0 = acc > 0 ? timedPush(f, eph, cfg, B, f0, th, dv1, beta, acc, nullptr, nullptr)
                           : departure(eph, cfg, B, f0, th, dv1, beta);
    return flyToPerilune(f, cfg, arrivalBasis(eph, cfg, f0), s0, f0 * eph.dt + cfg.maxFlightDays * 86400.0, nullptr);
}

// Residuals for the Newton solve. Stage 0: signed B-plane impact parameter at sphere entry
// (smooth, defined even when the perilune is far off). Stage 1: true perilune radius.
// Both stages: perilune out-of-plane offset z.
static bool residual(const Ephemeris& eph, const MissionConfig& cfg, int f0, int stage, int dir,
                     double th, double dv1, double beta, double res[2], Shot* shotOut, double acc = 0) {
    Shot s = shootNear(eph, cfg, f0, th, dv1, beta, acc);
    if (shotOut) *shotOut = s;
    if (!s.ok) return false;
    Basis B = arrivalBasis(eph, cfg, f0);
    double mu = G_CONST * eph.mass[cfg.targetId];
    double R = cfg.targetOrbitRadius;
    const bool satellite = targetOrbitsOrigin(eph, cfg, f0);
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
static double3 arrivalNormal(const Ephemeris& eph, const MissionConfig& cfg, int f0, const Shot& s, int dir) {
    if (targetOrbitsOrigin(eph, cfg, f0)) return searchBasis(eph, cfg, f0).n;
    return (double)dir * unit(cross(s.rho, s.rhoDot));
}

// Damped Newton on (theta, beta) with dv1 fixed.
static bool solveFixedDv(const Ephemeris& eph, const MissionConfig& cfg, int f0, int dir, double dv1,
                         double& th, double& beta, Shot& shot, int& iters, double acc = 0) {
    iters = 0;
    for (int stage = 0; stage < 2; stage++) {
        double tol = stage == 0 ? 1e-3 : cfg.refineTolRadius;   // stage 0 only needs to get close
        double r[2];
        if (!residual(eph, cfg, f0, stage, dir, th, dv1, beta, r, &shot, acc)) return false;
        for (int it = 0; it < cfg.refineMaxIter; it++, iters++) {
            double nr = fmax(fabs(r[0]), fabs(r[1]));
            if (nr < tol) break;
            double J[2][2];
            const double d[2] = { 1e-8, 1e-8 };
            for (int k = 0; k < 2; k++) {
                double rp[2], rm[2];
                double tp = th + (k == 0 ? d[0] : 0), bp = beta + (k == 1 ? d[1] : 0);
                double tm = th - (k == 0 ? d[0] : 0), bm = beta - (k == 1 ? d[1] : 0);
                if (!residual(eph, cfg, f0, stage, dir, tp, dv1, bp, rp, nullptr, acc)) return false;
                if (!residual(eph, cfg, f0, stage, dir, tm, dv1, bm, rm, nullptr, acc)) return false;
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
                if (residual(eph, cfg, f0, stage, dir, th + lam * dth, dv1, beta + lam * dbe, rn, &sn, acc) &&
                    fmax(fabs(rn[0]), fabs(rn[1])) < nr) {
                    th += lam * dth; beta += lam * dbe; r[0] = rn[0]; r[1] = rn[1]; shot = sn; improved = true;
                    recordFine(th, dv1, beta, acc, dir, acc > 0 ? 3 : 1);
                    break;
                }
            }
            if (!improved) return false;
        }
        if (fmax(fabs(r[0]), fabs(r[1])) >= tol) return false;
    }
    return true;
}

static double brakeFor(const Ephemeris& eph, const MissionConfig& cfg, int f0, const Shot& s, int dir) {
    double3 n = arrivalNormal(eph, cfg, f0, s, dir);
    double mu = G_CONST * eph.mass[cfg.targetId];
    double3 rin = s.rho - dot(s.rho, n) * n;
    double3 tang = (double)dir * unit(cross(n, unit(rin)));
    double3 vc = sqrt(mu / norm(s.rho)) * tang;
    return norm(vc - s.rhoDot);
}

RouteResult refineSeeds(const Ephemeris& eph, const MissionConfig& cfg, int f0, const std::vector<Seed>& seeds) {
    RouteResult best;
    best.f0 = f0; best.T0 = f0 * eph.dt;
    std::vector<Seed> distinct;
    // Both arrival directions: if the matcher gave seeds for one direction only, the same forward paths
    // are also tried for the other (the two sides of the target; the refine picks the side itself).
    std::vector<Seed> all = seeds;
    for (int d = -1; d <= 1; d += 2) {
        bool have = false;
        for (const Seed& s : seeds) if (s.bwd.dir == d) have = true;
        if (!have) for (const Seed& s : seeds) { Seed m = s; m.bwd.dir = d; all.push_back(m); }
    }
    for (const Seed& s : all) {
        bool dup = false;
        for (const Seed& d : distinct)
            if (d.bwd.dir == s.bwd.dir && fabs(remainder(d.fwd.k0 - s.fwd.k0, 2 * kPi)) < 0.2 * kPi / 180 &&
                fabs(d.fwd.k1 - s.fwd.k1) < 1e-6 && fabs(d.fwd.k3 - s.fwd.k3) < 0.2 * kPi / 180) dup = true;
        if (!dup) distinct.push_back(s);
        if ((int)distinct.size() >= cfg.refineMaxSeeds + (all.size() > seeds.size() ? (int)(all.size() - seeds.size()) : 0)) break;
    }
    for (const Seed& sd : distinct) {
        tFineSeed = best.seedsTried;
        best.seedsTried++;
        int dir = sd.bwd.dir;
        double th = sd.fwd.k0, beta = sd.fwd.k3, dv1 = sd.fwd.k1;
        recordFine(th, dv1, beta, 0.0, dir, 0);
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
                recordFine(th, dv1, beta, 0.0, dir, 2);
                step *= 1.5;
            } else step *= 0.5;
        }
        double flight = shot.tPeri - best.T0;
        double brake = brakeFor(eph, cfg, f0, shot, dir);
        best.log += fmt(" -> push %.2f m/s, flight %.3f h, brake %.1f m/s\n", dv1 * 1e6, flight / 3600, brake * 1e6);
        if (dv1 > cfg.maxPushDv + 1e-12 || brake > cfg.maxBrakeDv) continue;
        InstantSolution& I = best.inst[dir > 0 ? 0 : 1];
        if (!I.found || flight < I.flightTime) {
            I.found = true; I.dir = dir; I.theta = th; I.dv1 = dv1; I.beta = beta; I.flightTime = flight; I.brakeDv = brake;
            I.arrN = arrivalNormal(eph, cfg, f0, shot, dir);
        }
        if (!best.found || flight < best.flightTime) {
            best.found = true;
            best.theta = th; best.dv1 = dv1; best.beta = beta; best.dir = dir;
            best.flightTime = flight; best.brakeDv = brake;
            best.rp = shot.rp; best.z = shot.z;
        }
    }
    return best;
}

// ---------------------------------------------------------------------------
// Timed-burn route: push from T0, coast, brake from tb for tau2, evaluated at brake cutoff.
// ---------------------------------------------------------------------------
static const double kResT = 1000.0;   // s: speed residuals are scaled by this (1 mm/s ~ 1 m)

struct GradualCut {
    bool ok = false;
    ShipState s;
    double3 rho, rd;          // Moon-relative at cutoff
    double res[4] = {};
    double hn = 0;
    double pushArc = 0;       // rad
};

template <class F>
static GradualCut flyGradual(const F& f, const Ephemeris& eph, const MissionConfig& cfg, const Basis& B, int f0,
                             double acc, double dv1, double th, double beta, double tb, double tau2, double tc,
                             std::vector<ShipState>* st, double3 an) {
    GradualCut out;
    const NavTable& nav = f.nav;
    ShipState s = timedPush(f, eph, cfg, B, f0, th, dv1, beta, acc, st, &out.pushArc);
    if (tc < s.t || tb < tc || tau2 <= 0) return out;
    while (tc - s.t > 1e-9) {   // coast, rule-sized steps on the frame grid
        double h = chooseStep(nav, s, 1, cfg.stepEta, cfg.stepMaxK, s.t, tc);
        if (h == 0.0) return out;
        rk4Step(f, s, h);
        if (st) st->push_back(s);
        double rE, rM; earthTargetDistances(nav, s, rE, rM);
        if (rE < cfg.earthRadius || rM < cfg.targetRadius || rE > cfg.escapeRadius) return out;
    }
    s.t = tc;
    fixedSteps(f, s, tb - tc, cfg.burnStepMax, st);                  // coast to ignition in small steps
    ThrustForce<F> thr{ f, nav.target, -1.0, acc, 0.0, an };
    fixedSteps(thr, s, tau2, cfg.burnStepMax, st);                   // brake
    relativeTo(nav, s, nav.target, out.rho, out.rd);
    double r = norm(out.rho), mu = G_CONST * eph.mass[cfg.targetId], R = cfg.targetOrbitRadius;
    out.res[0] = r - R;
    out.res[1] = dot(out.rho, out.rd) / r * kResT;
    out.res[2] = (norm(out.rd) - sqrt(mu / R)) * kResT;
    out.res[3] = dot(out.rho, an);
    out.hn = dot(cross(out.rho, out.rd), an);
    out.s = s;
    out.ok = r > cfg.targetRadius;
    return out;
}

static double maxAbs4(const double* r) { return fmax(fmax(fabs(r[0]), fabs(r[1])), fmax(fabs(r[2]), fabs(r[3]))); }

// Gaussian elimination with partial pivoting, 4x4.
static bool solve4(double A[4][4], double b[4], double x[4]) {
    int p[4] = { 0, 1, 2, 3 };
    for (int c = 0; c < 4; c++) {
        int m = c;
        for (int r = c + 1; r < 4; r++) if (fabs(A[r][c]) > fabs(A[m][c])) m = r;
        if (fabs(A[m][c]) < 1e-300) return false;
        for (int k = 0; k < 4; k++) std::swap(A[c][k], A[m][k]);
        std::swap(b[c], b[m]);
        for (int r = c + 1; r < 4; r++) {
            double q = A[r][c] / A[c][c];
            for (int k = c; k < 4; k++) A[r][k] -= q * A[c][k];
            b[r] -= q * b[c];
        }
    }
    for (int r = 3; r >= 0; r--) {
        double v = b[r];
        for (int k = r + 1; k < 4; k++) v -= A[r][k] * x[k];
        x[r] = v / A[r][r];
    }
    (void)p;
    return true;
}

// Damped Newton on x = (theta, beta, tb, tau2): cutoff on the circular lunar orbit, in the plane.
static bool solveGradualBrake(const Ephemeris& eph, const MissionConfig& cfg, int f0, double acc, double dv1, int dir,
                              double x[4], double tc, GradualCut& cut, int& iters, double3 an) {
    ShipForceNear f{ eph.hostNav() };
    Basis B = searchBasis(eph, cfg, f0);
    auto eval = [&](const double* y, GradualCut& c) {
        c = flyGradual(f, eph, cfg, B, f0, acc, dv1, y[0], y[1], y[2], y[3], tc, nullptr, an);
        return c.ok && (c.hn >= 0 ? 1 : -1) == dir && y[3] > 0 && acc * y[3] <= cfg.maxBrakeDv * 1.5;
    };
    iters = 0;
    if (!eval(x, cut)) return false;
    const double d[4] = { 1e-8, 1e-8, 1e-4 * fmin(1.0, x[3]), 1e-4 * fmin(1.0, x[3]) };
    for (; iters < cfg.refineMaxIter; iters++) {
        double nr = maxAbs4(cut.res);
        if (nr < cfg.refineTolRadius) return true;
        double J[4][4];
        for (int k = 0; k < 4; k++) {
            double yp[4], ym[4];
            for (int j = 0; j < 4; j++) { yp[j] = x[j]; ym[j] = x[j]; }
            yp[k] += d[k]; ym[k] -= d[k];
            GradualCut cp, cm;
            if (!eval(yp, cp) || !eval(ym, cm)) return false;
            for (int i = 0; i < 4; i++) J[i][k] = (cp.res[i] - cm.res[i]) / (2 * d[k]);
        }
        double b[4] = { -cut.res[0], -cut.res[1], -cut.res[2], -cut.res[3] }, dx[4];
        if (!solve4(J, b, dx)) return false;
        double lam = 1.0; bool improved = false;
        for (int ls = 0; ls < 12; ls++, lam *= 0.5) {
            double y[4]; GradualCut cn;
            for (int j = 0; j < 4; j++) y[j] = x[j] + lam * dx[j];
            if (eval(y, cn) && maxAbs4(cn.res) < nr) {
                for (int j = 0; j < 4; j++) x[j] = y[j];
                cut = cn; improved = true;
                recordFine(x[0], dv1, x[1], acc, dir, 3);
                break;
            }
        }
        if (!improved) return false;
    }
    return maxAbs4(cut.res) < cfg.refineTolRadius;
}

std::vector<GradualRoute> solveGradualRoutes(const Ephemeris& eph, const MissionConfig& cfg, const RouteResult& r,
                                             double acc, std::string& log) {
    std::vector<GradualRoute> out;
    int f0 = r.f0;
    double T0 = f0 * eph.dt;
    double muE = G_CONST * eph.mass[cfg.earthId];
    Basis B = searchBasis(eph, cfg, f0);
    for (int k = 0; k < 2; k++) {
        const InstantSolution& I = r.inst[k];
        if (!I.found) continue;
        GradualRoute g;
        g.dir = I.dir; g.acc = acc; g.dv1 = I.dv1; g.tau1 = I.dv1 / acc; g.inst = I;
        // Seed: ignition half a (2-body) burn arc before the instant push point.
        double vc = sqrt(muE / cfg.parkingRadius);
        double arc = (vc * g.tau1 + 0.5 * I.dv1 * g.tau1) / cfg.parkingRadius;
        double th = I.theta - 0.5 * arc, be = I.beta;
        // Stage A: timed push, instant brake at perilune: hit the perilune radius in the plane.
        Shot shot;
        bool ok = solveFixedDv(eph, cfg, f0, I.dir, I.dv1, th, be, shot, g.itersA, acc);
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
                double tau = I.dv1 / a;
                double arcA = (vc * tau + 0.5 * I.dv1 * tau) / cfg.parkingRadius;
                th -= 0.5 * (arcA - prevArc);
                prevArc = arcA;
                int it = 0;
                ok = solveFixedDv(eph, cfg, f0, I.dir, I.dv1, th, be, shot, it, a);
                g.itersA += it; contSteps++;
                if (!ok || a == acc) break;
            }
        }
        log += fmt("timed burns, %s: stage A (timed push, %.1f s) %s after %d Newton steps",
                   I.dir > 0 ? "prograde" : "retrograde", g.tau1, ok ? "converged" : "no convergence", g.itersA);
        if (contSteps) log += fmt(" (%d continuation steps in the engine acceleration)", contSteps);
        if (!ok) { log += "\n"; continue; }
        double brakeA = brakeFor(eph, cfg, f0, shot, I.dir);
        log += fmt(", perilune at T0 + %.3f h, instant brake there %.2f m/s\n", (shot.tPeri - T0) / 3600, brakeA * 1e6);
        // Stage B: timed brake centred on that perilune; solve theta, beta, ignition time, burn time.
        double x[4] = { th, be, shot.tPeri - 0.5 * brakeA / acc, brakeA / acc };
        g.tc = floor((x[2] - cfg.brakeLeadIn) / eph.dt) * eph.dt;
        GradualCut cut;
        ok = solveGradualBrake(eph, cfg, f0, acc, I.dv1, I.dir, x, g.tc, cut, g.itersB, I.arrN);
        log += fmt("  stage B (timed brake) %s after %d Newton steps", ok ? "converged" : "no convergence", g.itersB);
        std::string raisedLog;
        if (!ok) { log += "\n"; continue; }
        // Push continuation with timed burns: the timed push loses energy to gravity, so with the instant
        // push's delta-v the flight comes out slower (Mars: about 12 days). Raise the push in steps, each
        // solve (stage A then B) seeded by the last, until the push limit or the timed brake limit binds.
        // (Moon: the instant push already sits on its limit, so nothing changes.)
        int raised = 0;
        double dvT = I.dv1;
        double3 an = I.arrN;
        if (dvT < cfg.maxPushDv - 1e-12) {
            double step = 20e-6;
            while (dvT < cfg.maxPushDv - 1e-12 && step >= 0.25e-6) {
                double dvN = std::min(cfg.maxPushDv, dvT + step);
                double thN = x[0], beN = x[1]; Shot sN; int itA = 0, itB = 0;
                bool okN = solveFixedDv(eph, cfg, f0, I.dir, dvN, thN, beN, sN, itA, acc);
                double xN[4], bA = 0, tcN = 0; double3 anN = an; GradualCut cN;
                if (okN) {
                    bA = brakeFor(eph, cfg, f0, sN, I.dir);
                    anN = arrivalNormal(eph, cfg, f0, sN, I.dir);
                    xN[0] = thN; xN[1] = beN; xN[2] = sN.tPeri - 0.5 * bA / acc; xN[3] = bA / acc;
                    tcN = floor((xN[2] - cfg.brakeLeadIn) / eph.dt) * eph.dt;
                    okN = solveGradualBrake(eph, cfg, f0, acc, dvN, I.dir, xN, tcN, cN, itB, anN) && acc * xN[3] <= cfg.maxBrakeDv;
                }
                if (okN) {
                    dvT = dvN; an = anN; cut = cN; g.tc = tcN; shot = sN; brakeA = bA; raised++;
                    for (int j = 0; j < 4; j++) x[j] = xN[j];
                } else step *= 0.5;
            }
            g.dv1 = dvT; g.tau1 = dvT / acc; g.inst.arrN = an;
            if (raised) raisedLog = fmt("  push raised to %.2f m/s in %d steps with timed burns (%s limit binds)\n", dvT * 1e6, raised,
                                   dvT >= cfg.maxPushDv - 1e-12 ? "push" : "brake");
        }
        g.theta = x[0]; g.beta = x[1]; g.tBrake = x[2]; g.tau2 = x[3];
        g.brakeDv = acc * g.tau2;
        g.flightTime = g.tBrake + g.tau2 - T0;
        g.coastTime = g.tBrake - (T0 + g.tau1);
        g.pushArcDeg = cut.pushArc * 180 / kPi;
        for (int j = 0; j < 4; j++) g.res[j] = cut.res[j];
        g.vzOut = dot(cut.rd, g.inst.arrN);
        g.brakeAtPeri = brakeA;
        {   // Gravity loss of the push: energy (2-body, Earth) right after the burn vs an instant push.
            ShipForceNear fn{ eph.hostNav() };
            ShipState sp = departure(eph, cfg, B, f0, g.theta, 0.0, g.beta);
            Basis D; double tilt;
            departureFrame(B, g.beta, D, tilt);
            ThrustForce<ShipForceNear> thr{ fn, NB_EARTH, 1.0, acc, tilt, D.n };
            fixedSteps(thr, sp, g.tau1, cfg.burnStepMax, nullptr);
            NearState n = navSample(fn.nav, sp.t);
            double3 d = sp.r - n.p[NB_EARTH], v = sp.v - n.v[NB_EARTH];
            double eps = 0.5 * dot(v, v) - muE / norm(d);
            g.pushEquivDv = sqrt(2 * (eps + muE / cfg.parkingRadius)) - vc;
        }
        log += fmt(": brake %.1f s = %.2f m/s, cutoff at T0 + %.3f h\n", g.tau2, g.brakeDv * 1e6, g.flightTime / 3600) + raisedLog;
        if (g.brakeDv > cfg.maxBrakeDv) { log += "  brake over the limit, dropped\n"; continue; }
        g.found = true;
        out.push_back(g);
    }
    return out;
}

void verifyRoute(const Ephemeris& eph, const MissionConfig& cfg, RouteResult& r, std::vector<double3>* framePos) {
    ShipForceFull f{ eph.hostNav(), eph.hostFull() };
    const NavTable& nav = f.nav;
    Basis B = searchBasis(eph, cfg, r.f0);
    std::vector<ShipState> states;
    double mu = G_CONST * eph.mass[cfg.targetId];
    ShipState s;
    double tArr;   // end of the brake: perilune (instant) or cutoff (timed)
    if (r.gradual) {
        const GradualRoute& g = r.grad;
        GradualCut cut = flyGradual(f, eph, cfg, B, r.f0, g.acc, g.dv1, g.theta, g.beta, g.tBrake, g.tau2, g.tc, &states, g.inst.arrN);
        if (!cut.ok) { r.verified = false; r.log += "verify: full-sum timed-burn flight failed before the brake cutoff\n"; return; }
        s = cut.s;
        tArr = s.t;
        r.verifyBrakeDv = g.brakeDv;
        r.verifyFlightTime = s.t - r.T0;
        r.verifyRp = norm(cut.rho);
        for (int j = 0; j < 4; j++) r.verifyCut[j] = cut.res[j];
    } else {
        Shot shot = flyToPerilune(f, cfg, arrivalBasis(eph, cfg, r.f0), departure(eph, cfg, B, r.f0, r.theta, r.dv1, r.beta),
                                  r.T0 + cfg.maxFlightDays * 86400.0, &states);
        if (!shot.ok) { r.verified = false; r.log += "verify: full-sum flight did not reach a perilune\n"; return; }
        // Brake to the in-plane circular velocity, in the direction the ship is already going.
        int dir = shot.hn >= 0 ? 1 : -1;
        double3 an = arrivalNormal(eph, cfg, r.f0, shot, dir);
        double3 rin = shot.rho - dot(shot.rho, an) * an;
        double3 tang = (double)dir * unit(cross(an, unit(rin)));
        NearState n = navSample(nav, shot.tPeri);
        s = shot.peri;
        double3 vNew = n.v[nav.target] + sqrt(mu / norm(shot.rho)) * tang;
        r.verifyBrakeDv = norm(vNew - s.v);
        r.verifyFlightTime = shot.tPeri - r.T0;
        r.verifyRp = shot.rp;
        s.v = vNew;
        states.back().v = vNew;   // the stored perilune state continues with the braked velocity
        tArr = shot.tPeri;
    }
    // Lunar orbits with the full sum. First a partial step back onto the frame grid.
    double period = 2 * kPi * sqrt(pow(cfg.targetOrbitRadius, 3) / mu);
    double tCheck = s.t + cfg.verifyLunarOrbits * period;
    double tNext = ceil(s.t / eph.dt) * eph.dt;
    if (tNext > s.t) { rk4Step(f, s, tNext - s.t); s.t = tNext; }
    states.push_back(s);
    double altMin = 1e9, altMax = -1e9;
    double tEnd = nav.tEnd();
    // Whole-stay statistics (reported, not part of the pass limit).
    const double tBrake = tArr, day = 86400.0;
    auto ecc = [&](const ShipState& st) {
        double3 rho, rd; relativeTo(nav, st, nav.target, rho, rd);
        double rr = norm(rho), v2 = dot(rd, rd);
        double3 e = ((v2 - mu / rr) * rho - dot(rho, rd) * rd) * (1.0 / mu);
        return norm(e);
    };
    double sMin = 1e9, sMax = -1e9, d1Min = 1e9, d1Max = -1e9, dLMin = 1e9, dLMax = -1e9, eMax = 0;
    auto stay = [&](const ShipState& st) {
        double3 rho, rd; relativeTo(nav, st, nav.target, rho, rd);
        double alt = (norm(rho) - cfg.targetRadius) * 1000.0;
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
            double3 rho, rd; relativeTo(nav, s, nav.target, rho, rd);
            double alt = (norm(rho) - cfg.targetRadius) * 1000.0;
            altMin = std::min(altMin, alt); altMax = std::max(altMax, alt);
        }
    }
    r.altMinKm = altMin; r.altMaxKm = altMax;
    r.eccEnd = ecc(s); r.eccMax = eMax;
    r.stayHours = (s.t - tBrake) / 3600.0; r.stayOrbits = (s.t - tBrake) / period;
    r.stayAltMinKm = sMin; r.stayAltMaxKm = sMax;
    r.firstDayAltMinKm = d1Min; r.firstDayAltMaxKm = d1Max; r.lastDayAltMinKm = dLMin; r.lastDayAltMaxKm = dLMax;
    double nominal = (cfg.targetOrbitRadius - cfg.targetRadius) * 1000.0;
    r.verified = s.t >= tCheck - 1e-6 && altMin >= nominal - cfg.verifyAltTolKm && altMax <= nominal + cfg.verifyAltTolKm;
    if (s.t < tCheck - 1e-6) r.log += fmt("verify: ephemeris ended %.1f h into the %d lunar orbits\n", (s.t - tBrake) / 3600, cfg.verifyLunarOrbits);

    if (!framePos) return;
    // Ship position at every frame: parking orbit before T0, Hermite between step ends after.
    framePos->assign(eph.numFrames, make_double3(0, 0, 0));
    double muE = G_CONST * eph.mass[cfg.earthId];
    double w = sqrt(muE / pow(cfg.parkingRadius, 3));
    Basis D; double tiltUnused;
    departureFrame(B, r.gradual ? r.grad.beta : r.beta, D, tiltUnused);   // the (possibly tilted) parking orbit
    for (int i = 0; i <= r.f0 && i < eph.numFrames; i++) {
        double a = (r.gradual ? r.grad.theta : r.theta) + w * (i - r.f0) * eph.dt;
        (*framePos)[i] = eph.nav[i].p[NB_EARTH] + cfg.parkingRadius * (cos(a) * D.U + sin(a) * D.V);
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

std::vector<TracedPath> traceFineTune(const Ephemeris& eph, const MissionConfig& cfg, int f0,
                                      const std::vector<FineShot>& shots, int maxPoints) {
    std::vector<TracedPath> out;
    ShipForceNear f{ eph.hostNav() };
    Basis B = searchBasis(eph, cfg, f0);
    for (const FineShot& k : shots) {
        std::vector<ShipState> st;
        ShipState s0 = k.acc > 0 ? timedPush(f, eph, cfg, B, f0, k.th, k.dv1, k.beta, k.acc, &st, nullptr)
                                 : departure(eph, cfg, B, f0, k.th, k.dv1, k.beta);
        flyToPerilune(f, cfg, B, s0, f0 * eph.dt + cfg.maxFlightDays * 86400.0, &st);
        TracedPath p;
        int n = (int)st.size();
        int stride = std::max(1, (n + maxPoints - 2) / (maxPoints - 1));
        for (int i = 0; i < n; i += stride) { p.pos.push_back(st[i].r); p.t.push_back(st[i].t); }
        if (n > 0 && (n - 1) % stride != 0) { p.pos.push_back(st[n - 1].r); p.t.push_back(st[n - 1].t); }
        out.push_back(std::move(p));
    }
    return out;
}

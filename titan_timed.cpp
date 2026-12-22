// --titan-timed: the three burns as timed burns (constant engine acceleration, no mass loss), closed as a
// chain like the seed and made as short as the limits allow (shortest.h), then one straight flight from the parking orbit tuned on the middle push and the
// brake, then verified with 10 Titan orbits.
//   push    from the parking orbit, along the Earth-relative velocity
//   middle  fixed direction in space, centred on td
//   brake   against the Titan-relative velocity, ends on the circular orbit (radius, speed, no radial speed)
#include "titan_chain.h"
#include "shortest.h"
#include "globals.h"
#include "parallel.h"
#include "solve.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <functional>
#include <map>
#include <sstream>

namespace titan {
namespace {

double halved(int times) { return ldexp(1.0, -times); }

// ---------------------------------------------------------------------------------------------
// The timed chain
// ---------------------------------------------------------------------------------------------
// Unknowns x (16): ignition angle before the old push point (0), push burn time (1), two turns of the
// parking plane (2, 3); middle push vector (4-6); Earth pass closest point (7-11, as Chain x[4-8]);
// circular-orbit point at the brake cutoff (12-14) and brake burn time (15).
// Joints (12): position and velocity just after the middle push and at tm.
constexpr int kNX = 16, kNY = 20, kNJ = 12;   // y: x, then ignition, middle push, pass and brake cutoff times

struct TimedChain {
    const BodySum* F;
    double acc;
    double tI, td, t2, tm, tA;            // s since frame 0
    double parkR, rT, muE, muT;
    double3 p0, q0;                       // parking plane basis (p0: the instant route's push point)
    // The step rule's 0.012 leaves ~1 km after an Earth pass at this speed; 0.003 leaves metres.
    double eta = 0.003, hMax = 10240, burnStep = 5.0;

    St body(int j, double t) const { return F->body(j, t); }
    void parkingBasis(const double* x, double3& p, double3& q) const {
        p = rotateAbout(rotateAbout(p0, q0, x[3]), p0, x[2]);
        q = rotateAbout(rotateAbout(q0, q0, x[3]), p0, x[2]);
    }
    St ignition(const double* x) const {
        double3 p, q; parkingBasis(x, p, q);
        St E = body(kEarth, tI);
        double vc = sqrt(muE / parkR), a = x[0];
        St s; s.t = tI; s.r = E.r + parkR * (cos(a) * p - sin(a) * q); s.v = E.v + vc * (sin(a) * p + cos(a) * q);
        return s;
    }
    St pass(const double* x) const {
        St B = body(kEarth, t2);
        double3 p = dirOf(x[7], x[8]), f1, f2; perp(p, f1, f2);
        double3 q = cos(x[9]) * f1 + sin(x[9]) * f2;
        St s; s.t = t2; s.r = B.r + x[10] * p; s.v = B.v + x[11] * q; return s;
    }
    St orbitEnd(const double* x) const {  // on the circular Titan orbit at the brake cutoff
        St T = body(kTitan, tA);
        double3 p = dirOf(x[12], x[13]), f1, f2; perp(p, f1, f2);
        double3 q = cos(x[14]) * f1 + sin(x[14]) * f2;
        St s; s.t = tA; s.r = T.r + rT * p; s.v = T.v + sqrt(muT / rT) * q; return s;
    }
    Engine pushEngine() const { return { acc, kEarth, 1.0, {} }; }
    Engine middleEngine(double3 dv) const { return { acc, -1, 1.0, unit(dv) }; }
    Engine brakeEngine() const { return { acc, kTitan, -1.0, {} }; }
    St afterPush(const double* x, Track* track = nullptr) const { return burned(pushEngine(), ignition(x), x[1], track); }
    St beforeBrake(const double* x) const { return burned(brakeEngine(), orbitEnd(x), -x[15]); }   // backward through the brake
    St burned(const Engine& e, const St& s, double dur, Track* track = nullptr) const {
        Flight f(*F, s, eta, hMax);
        f.burn(e, dur, burnStep, track);
        return f.state();
    }

    // The flights of one try. A burn is flown again only if its start or its length changed.
    struct Burn { St from{}, to{}; double dur = -1; };
    struct Arcs {
        Burn push, brake;
        Arc out;                  // push cutoff to middle push ignition
        St afterMiddle{};
        Arc passBack, passOn;     // from the Earth pass back to the middle push cutoff and on to tm
        Arc titanBack;            // from the brake ignition back to tm
    };
    void residual(const double* x, double* r, Arcs& o, const Arcs* known = nullptr, bool keepSteps = true) const {
        const double3 dv = make_double3(x[4], x[5], x[6]);
        const double tau = norm(dv) / acc, tMiddle = td - 0.5 * tau;
        const St P = pass(x);
        auto burn = [&](const Engine& e, const St& from, double dur, const Burn* b) {
            if (b && sameBits(b->from, from) && sameBits(b->dur, dur)) return *b;
            return Burn{ from, burned(e, from, dur), dur };
        };
        parallelFor(4, [&](int i) {
            if (i == 0) {
                o.push = burn(pushEngine(), ignition(x), x[1], known ? &known->push : nullptr);
                o.out = flyArc(*F, o.push.to, tMiddle, eta, hMax, known ? &known->out : nullptr, keepSteps);
                o.afterMiddle = burned(middleEngine(dv), o.out.to, tau);
            }
            if (i == 1) o.passBack = flyArc(*F, P, tMiddle + tau, eta, hMax, known ? &known->passBack : nullptr, keepSteps);
            if (i == 2) o.passOn = flyArc(*F, P, tm, eta, hMax, known ? &known->passOn : nullptr, keepSteps);
            if (i == 3) {
                o.brake = burn(brakeEngine(), orbitEnd(x), -x[15], known ? &known->brake : nullptr);
                o.titanBack = flyArc(*F, o.brake.to, tm, eta, hMax, known ? &known->titanBack : nullptr, keepSteps);
            }
        });
        const St &a = o.afterMiddle, &bj = o.passBack.to, &bm = o.passOn.to, &cm = o.titanBack.to;
        const double3 d[4] = { a.r - bj.r, 1e5 * (a.v - bj.v), bm.r - cm.r, 1e5 * (bm.v - cm.v) };
        for (int i = 0; i < 4; i++) { r[3 * i] = d[i].x; r[3 * i + 1] = d[i].y; r[3 * i + 2] = d[i].z; }
    }
};

const double kDiff[kNY] = { 1e-6, 1e-2, 1e-7, 1e-7, 1e-7, 1e-7, 1e-7, 1e-6, 1e-6, 1e-6, 1e-4, 1e-7, 1e-6, 1e-6, 1e-6, 1e-2, 60, 60, 60, 60 };
const double kSize[kNY] = { 1, 100, 0.1, 0.1, 1e-3, 1e-3, 1e-3, 0.01, 0.01, 0.01, 0.1, 1e-3, 0.01, 0.01, 0.01, 100, 86400, 86400, 86400, 86400 };
double weighBySize(double a, int j) { return a * kSize[j] * kSize[j]; }

// The timed chain with free event times, for shortenFlight (tm held).
struct FreeTimedChain {
    static constexpr int NY = kNY, NJ = kNJ, NH = RouteLimits::N, iStart = 16, iEnd = 19;
    struct State {
        double y[NY];                             // x[0-15], tI, td, t2, tA
        double push, middle, brake, passAlt;      // Mm/s, Mm above the ground
        double r[NJ], h[NH];                      // joint misses (km); limits
        TimedChain::Arcs arcs;
    };
    const TimedChain& C; const RouteLimits& L; double earthR;

    static double size(int j) { return kSize[j]; }
    static const double* joints(const State& p) { return p.r; }
    static const double* limits(const State& p) { return p.h; }
    static double miss(const State& p) { return rms(p.r, NJ); }

    // known: any state near y (its arcs are used again).
    State at(const double* y, const State* known, bool keepSteps = true) const {
        TimedChain c = C; c.tI = y[16]; c.td = y[17]; c.t2 = y[18]; c.tA = y[19];
        State p; std::copy(y, y + NY, p.y);
        c.residual(y, p.r, p.arcs, known ? &known->arcs : nullptr, keepSteps);
        for (double& a : p.r) a *= 1e3;
        p.push = C.acc * y[1]; p.middle = norm(make_double3(y[4], y[5], y[6])); p.brake = C.acc * y[15]; p.passAlt = y[10] - earthR;
        L.over(p.push, p.middle, p.brake, p.passAlt, y[16], y[19], p.h);
        return p;
    }
    State moved(const State& p, const double* y) const { return at(y, &p); }
    // Central differences (less step-rule noise).
    void derivatives(const State& p, double* J) const {
        struct Side { double r[NJ], h[NH]; };
        std::vector<Side> s(2 * NY);
        parallelFor(2 * NY, [&](int k) {
            const int j = k / 2;
            double y[NY]; std::copy(p.y, p.y + NY, y);
            y[j] = k % 2 == 0 ? p.y[j] + kDiff[j] : p.y[j] - kDiff[j];
            const State q = at(y, &p, false);
            std::copy(q.r, q.r + NJ, s[k].r); std::copy(q.h, q.h + NH, s[k].h);
        });
        for (int j = 0; j < NY; j++) {
            const Side &a = s[2 * j], &b = s[2 * j + 1];
            for (int i = 0; i < NJ; i++) J[i * NY + j] = (a.r[i] - b.r[i]) / (2 * kDiff[j]);
            for (int i = 0; i < NH; i++) J[(NJ + i) * NY + j] = (a.h[i] - b.h[i]) / (2 * kDiff[j]);
        }
    }
    // Newton on the joint misses only, least scaled change. Stalled under 5 km: good enough, the one-flight
    // fine-tune takes it from there.
    // near: derivatives at a state near p, used as long as they bring the misses down fast (they save 40 flights).
    bool close(State& p, const double* near = nullptr) const {
        p = at(State(p).y, &p);
        for (int it = 0; it < 12; it++) {
            const double m0 = miss(p);
            if (m0 < 1e-2) return true;
            double J[(NJ + NH) * NY], g[NY];
            if (!near) derivatives(p, J);
            if (!leastChange(near ? near : J, NJ, NY, p.r, weighBySize, [&](std::vector<double>& A) {
                    double tr = 0; for (int i = 0; i < NJ; i++) tr += A[i * NJ + i];
                    for (int i = 0; i < NJ; i++) A[i * NJ + i] += 1e-12 * tr / NJ; }, g)) return false;
            if (near) {
                double y[NY]; for (int j = 0; j < NY; j++) y[j] = p.y[j] + weighBySize(g[j], j);
                State q;
                const bool better = y[1] > 0 && y[15] > 0 && miss(q = at(y, &p)) < 0.2 * m0;
                if (better) p = std::move(q); else near = nullptr;
                it--;
                continue;
            }
            std::vector<State> tries(10);         // step lengths 1, 1/2 ... 1/512
            const int k = firstThatPasses((int)tries.size(), 2, [&](int k) {
                double y[NY]; for (int j = 0; j < NY; j++) y[j] = p.y[j] + weighBySize(halved(k) * g[j], j);
                if (y[1] <= 0 || y[15] <= 0) return false;
                tries[k] = at(y, &p);
                return miss(tries[k]) < m0;
            });
            if (k < 0) return m0 < 5.0;
            p = std::move(tries[k]);
        }
        return miss(p) < 5.0;
    }
};

// Five values u fitted so that a flight passes through a given state (6 misses: position in Mm, velocity
// x 1e5 s), by least squares. flyTo(u) gives the flight's state.
void fitEnd(double* u, const double* hu, const St& goal, const std::function<St(const double*)>& flyTo,
            const std::function<void(int, double, const double*)>& report) {
    struct Try { double u[5], r[6]; };
    auto miss = [&](Try& t) {
        const St s = flyTo(t.u);
        const double3 d1 = s.r - goal.r, d2 = 1e5 * (s.v - goal.v);
        t.r[0] = d1.x; t.r[1] = d1.y; t.r[2] = d1.z; t.r[3] = d2.x; t.r[4] = d2.y; t.r[5] = d2.z;
    };
    Try now; std::copy(u, u + 5, now.u); miss(now);
    for (int it = 0; it < 30; it++) {
        const double m0 = rms(now.r, 6);
        report(it, m0, now.u);
        if (m0 < 1e-6) break;
        double J[6 * 5];
        parallelFor(5, [&](int j) {
            Try t = now; t.u[j] += hu[j]; miss(t);
            for (int i = 0; i < 6; i++) J[i * 5 + j] = (t.r[i] - now.r[i]) / hu[j];
        });
        std::vector<double> dx;
        if (!leastSquares(J, 6, 5, now.r, 1e-9, dx)) break;
        Try tries[14];   // step lengths 1, 1/2 ... 1/8192
        const int k = firstThatPasses(14, 7, [&](int k) {
            for (int j = 0; j < 5; j++) tries[k].u[j] = now.u[j] + halved(k) * dx[j];
            miss(tries[k]);
            return rms(tries[k].r, 6) < m0;
        });
        if (k < 0) break;
        now = tries[k];
    }
    std::copy(now.u, now.u + 5, u);
}

// ---------------------------------------------------------------------------------------------
// One straight flight: parking orbit -> push -> middle push -> Earth pass -> Titan -> brake -> orbits
// ---------------------------------------------------------------------------------------------
struct ShotParams { double3 dv; double tBrake, tau2; };   // middle push vector; brake ignition, burn time
enum class ShotEnd { AtPassTime, AtIgnition, AtCutoff };
struct Shot {
    bool ok = false;
    St cut{};             // brake cutoff
    double res[3] = {};   // radius - rT (Mm), radial speed x1e3 s, speed - circular x1e3 s (Mm)
    double passAlt = 0;   // closest Earth approach after the middle push (Mm above the surface)
    double tPass = 0;
    St atT2{}, atIgn{};   // the ship at the chain's pass time and at the brake ignition
    // Kept for the next try: the flight up to two days after the Earth pass, and the coast to the brake.
    double3 dv{};
    bool pastPass = false;
    St afterPass{};
    Arc coast;
    double miss() const { return sqrt(res[0] * res[0] + res[1] * res[1] + res[2] * res[2]); }
};

struct StraightFlight {
    const TimedChain& C;
    St pre;               // coasting, before the middle push ignition
    double earthR;
    St passGoal, ignGoal; // aim points of the fine-tune: the chain's Earth pass and brake ignition

    // From pre through the middle push, the Earth pass and the brake, as far as `end`. known: a shot from
    // the same pre; what it has in common with this one is not flown again.
    Shot shoot(const ShotParams& sp, ShotEnd end = ShotEnd::AtCutoff, const Shot* known = nullptr, Track* track = nullptr) const {
        Shot o; o.dv = sp.dv;
        const double tau = norm(sp.dv) / C.acc;
        Flight f(*C.F, pre, C.eta, C.hMax);
        if (known && known->pastPass && !track && sameBits(known->dv, sp.dv)) {
            o.passAlt = known->passAlt; o.tPass = known->tPass; o.atT2 = known->atT2; o.afterPass = known->afterPass;
        } else {
            f.coast(C.td - 0.5 * tau, track);
            f.burn(C.middleEngine(sp.dv), tau, C.burnStep, track);
            // Coast past the Earth pass, recording the closest approach (steps of at most 60 s near it).
            double best = 1e300, tb = 0;
            f.coast(C.t2 - 2 * 86400.0, track);
            bool at2 = false;
            while (f.state().t < C.t2 + 2 * 86400.0) {
                double h = fmin(f.ruleStep(), 60.0);
                const double t = f.state().t;
                if (!at2 && t + h >= C.t2) { h = C.t2 - t; at2 = true; }
                f.coast(t + h, track);
                if (at2 && f.state().t == C.t2) { o.atT2 = f.state(); if (end == ShotEnd::AtPassTime) return o; }
                double d = norm(f.state().r - f.bodyPos(kEarth));
                if (d < best) { best = d; tb = f.state().t; }
            }
            o.passAlt = best - earthR; o.tPass = tb;
            o.afterPass = f.state();
        }
        o.pastPass = true;
        if (track) f.coast(sp.tBrake, track);
        else {
            o.coast = flyArc(*C.F, o.afterPass, sp.tBrake, C.eta, C.hMax, known ? &known->coast : nullptr);
            f = Flight(*C.F, o.coast.to, C.eta, C.hMax);
        }
        o.atIgn = f.state();
        if (end == ShotEnd::AtIgnition) return o;
        f.burn(C.brakeEngine(), sp.tau2, C.burnStep, track);
        const St s = f.state(), Ti = C.body(kTitan, s.t);
        const double3 rho = s.r - Ti.r, rd = s.v - Ti.v;
        const double r = norm(rho);
        o.res[0] = r - C.rT;
        o.res[1] = dot(rho, rd) / r * 1e3;
        o.res[2] = (norm(rd) - sqrt(C.muT / C.rT)) * 1e3;
        o.cut = s; o.ok = r > 2.5748;
        return o;
    }

    // Fine-tune of the middle push vector and the brake (ignition, burn time) so that the brake ends on the
    // circular orbit: least-change Newton on 3 conditions over 5 values. Returns the last shot.
    // fixBrake (the check at half the step sizes): the 3 conditions leave a 2-value family of solutions, so
    // the brake timing is made 100 times stiffer and the fit moves to the nearest solution, mostly with the
    // middle push.
    Shot tune(ShotParams& sp, bool fixBrake) const;

private:
    static ShotParams moved(const ShotParams& p, const double* d, double lam) {
        ShotParams q = p;
        q.dv.x += lam * d[0]; q.dv.y += lam * d[1]; q.dv.z += lam * d[2]; q.tBrake += lam * d[3]; q.tau2 += lam * d[4];
        return q;
    }
    Shot aim(ShotParams& sp, ShotEnd stage) const;
};

// Aims with the middle push alone: at the chain's Earth pass point (3 x 3 Newton), or across the track at
// its brake ignition point (2 conditions, least change; being early or late along the track is left to the
// brake ignition time, which the full fit moves).
Shot StraightFlight::aim(ShotParams& sp, ShotEnd stage) const {
    const bool atPass = stage == ShotEnd::AtPassTime;
    const double hs = atPass ? 1e-11 : 1e-14;   // 10 um/s; the coast to Titan is linear only for 10 nm/s (420 km there)
    const St& goal = atPass ? passGoal : ignGoal;
    const int m = atPass ? 3 : 2;
    const double3 w = unit(goal.v), p1 = unit(cross(w, fabs(w.z) < 0.9 ? make_double3(0, 0, 1) : make_double3(1, 0, 0))), p2 = cross(w, p1);
    struct Try { ShotParams sp; Shot shot; double r[3]; };
    auto miss = [&](Try& t) {
        t.shot = shoot(t.sp, stage);
        const double3 d = 1e3 * ((atPass ? t.shot.atT2.r : t.shot.atIgn.r) - goal.r);
        if (atPass) { t.r[0] = d.x; t.r[1] = d.y; t.r[2] = d.z; }
        else { t.r[0] = dot(d, p1); t.r[1] = dot(d, p2); t.r[2] = 0; }
    };
    auto size = [](const double* r) { return sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]); };
    Try now{ sp }; miss(now);
    for (int it = 0; it < 40; it++) {
        const double m0 = size(now.r);
        printf("  aim at the %s: miss %.4f km, middle push %.4f m/s\n", atPass ? "Earth pass" : "brake ignition", m0, norm(now.sp.dv) * 1e6);
        if (m0 < (atPass ? 0.01 : 0.2)) break;
        Try side[6];
        parallelFor(6, [&](int k) {
            double d[5] = {}; d[k / 2] = k % 2 == 0 ? hs : -hs;
            side[k].sp = moved(now.sp, d, 1); miss(side[k]);
        });
        double J[3 * 3], z[5] = {};
        for (int j = 0; j < 3; j++) for (int i = 0; i < 3; i++) J[i * 3 + j] = (side[2 * j].r[i] - side[2 * j + 1].r[i]) / (2 * hs);
        if (!leastChange(J, m, 3, now.r, [](double a, int) { return a; }, [](std::vector<double>&) {}, z)) break;
        std::vector<Try> tries(14);   // step lengths 1, 1/2 ... 1/8192
        const int k = firstThatPasses((int)tries.size(), 7, [&](int k) {
            tries[k].sp = moved(now.sp, z, halved(k)); miss(tries[k]);
            return size(tries[k].r) < m0;
        });
        if (k < 0) break;
        now = std::move(tries[k]);
    }
    sp = now.sp;
    return now.shot;
}

Shot StraightFlight::tune(ShotParams& sp, bool fixBrake) const {
    // Differences: 10 nm/s of middle push already moves the brake ignition by up to 420 km, and the orbit after
    // the brake is not linear in more, so the push is varied by no more than that.
    const double hs[5] = { 1e-14, 1e-14, 1e-14, 1e-3, 1e-3 };
    const double ss[5] = { 1e-12, 1e-12, 1e-12, fixBrake ? 1.0 : 100, fixBrake ? 1.0 : 100 };   // step scales: 1 um/s against 100 s of brake timing
    aim(sp, ShotEnd::AtPassTime);   // the full fit then starts close
    Shot next = aim(sp, ShotEnd::AtIgnition);
    next = shoot(sp, ShotEnd::AtCutoff, &next);
    Shot now;
    int slow = 0;
    for (int it = 0; it < 40; it++) {
        now = next;
        const double m0 = now.miss();
        printf("  fine-tune %2d: radius %+.4f km, radial %+.5f m/s, speed %+.5f m/s | middle %.4f m/s, brake %.4f m/s, pass %.2f km\n", it,
               now.res[0] * 1e3, now.res[1] * 1e3, now.res[2] * 1e3, norm(sp.dv) * 1e6, C.acc * sp.tau2 * 1e6, now.passAlt * 1e3);
        if (now.ok && fabs(now.res[0]) < 1e-5 && fabs(now.res[1]) < 1e-5 && fabs(now.res[2]) < 1e-5) break;   // 1 cm, 1 cm/s
        Shot side[10];
        parallelFor(10, [&](int k) {
            double d[5] = {}; d[k / 2] = k % 2 == 0 ? hs[k / 2] : -hs[k / 2];
            side[k] = shoot(moved(sp, d, 1), ShotEnd::AtCutoff, &now);
        });
        double J[3 * 5], d[5];
        for (int j = 0; j < 5; j++) for (int i = 0; i < 3; i++) J[i * 5 + j] = (side[2 * j].res[i] - side[2 * j + 1].res[i]) / (2 * hs[j]);
        if (!leastChange(J, 3, 5, now.res, [&](double a, int j) { return a * ss[j] * ss[j]; }, [](std::vector<double>&) {}, d)) {
            printf("  fine-tune: singular\n"); break;
        }
        for (int j = 0; j < 5; j++) d[j] *= ss[j] * ss[j];
        std::vector<Shot> tries(14);   // step lengths 1, 1/2 ... 1/8192
        const int k = firstThatPasses((int)tries.size(), 7, [&](int k) {
            tries[k] = shoot(moved(sp, d, halved(k)), ShotEnd::AtCutoff, &now);
            return tries[k].ok && tries[k].miss() < m0;
        });
        if (k < 0) { printf("  fine-tune: no step reduces the miss\n"); break; }
        sp = moved(sp, d, halved(k));
        next = std::move(tries[k]);
        slow = next.miss() > 0.98 * m0 ? slow + 1 : 0;
        if (slow >= 3) { now = next; printf("  fine-tune: converged as far as the step size allows\n"); break; }
    }
    return now;
}

// The whole flight at one step size: push, fine-tuned middle push and brake, 10 Titan orbits.
struct TunedFlight {
    ShotParams sp;
    Shot shot;
    St pre{};             // 600 s before the middle push
    double lo = 1e300, hi = 0;   // altitude over the 10 orbits, Mm
    Track track;          // the flight's own steps (if asked for)
};
TunedFlight flyTuned(const TimedChain& C0, const double* x, const ShotParams& start, double eta, double burnStep, double earthR, double titanR,
                     bool fixBrake, bool wantTrack) {
    TimedChain C = C0;
    TunedFlight o; o.sp = start;
    const St passGoal = C.pass(x), ignGoal = C.beforeBrake(x);   // at the chain's own step sizes
    C.eta = eta; C.burnStep = burnStep;
    Track* track = wantTrack ? &o.track : nullptr;
    if (track) track->push_back(C.ignition(x));
    o.pre = fly(*C.F, C.afterPush(x, track), C.td - 600.0, eta, C.hMax, track);
    const StraightFlight S{ C, o.pre, earthR, passGoal, ignGoal };
    o.shot = S.tune(o.sp, fixBrake);
    // 10 Titan orbits after the cutoff, and the track of the tuned flight.
    Track orbits;
    parallelFor(wantTrack ? 2 : 1, [&](int i) {
        if (i == 1) { S.shoot(o.sp, ShotEnd::AtCutoff, nullptr, track); return; }
        const double period = 2 * kPi * sqrt(pow(C.rT, 3) / C.muT);
        const double tEnd = o.shot.cut.t + 10 * period;
        Flight f(*C.F, o.shot.cut, eta, C.hMax);
        while (f.state().t < tEnd) {
            const double t = f.state().t;
            f.coast(t + fmin(f.ruleStep(), tEnd - t));
            const double alt = norm(f.state().r - f.bodyPos(kTitan)) - titanR;
            o.lo = fmin(o.lo, alt); o.hi = fmax(o.hi, alt);
            if (wantTrack) orbits.push_back(f.state());
        }
    });
    o.track.insert(o.track.end(), orbits.begin(), orbits.end());
    return o;
}

// ---------------------------------------------------------------------------------------------
// Files for the viewer (route_files.h, as for the Moon and Mars routes):
//   route.bin        the ship's position at every ephemeris frame (parking orbit before the push; after the
//                    10 verified orbits the flight goes on around Titan to the end)
//   route_swarm.bin  the route line from the flight's own steps (finer than the 600 s frames) and the three burns
//   route_info.txt   the numbers the viewer shows
// ---------------------------------------------------------------------------------------------
struct Parked { double tEnd = 0, days = 0, lo = 1e300, hi = 0, tilt = 0; };

// Everything after the 10 orbits: the parked days (same force model and step as the check, eta 0.0015;
// kept every 60 s), then on around Titan to the end of the bodies (not verified), as frames.
struct ViewerFlight {
    Track steps;                    // the flight's steps in time order, up to the end of the parked days
    Parked parked;
    std::vector<double3> frames;    // the ship at every ephemeris frame
};
ViewerFlight flyForViewer(const World& w, const TimedChain& C, const double* x, const TunedFlight& T, double titanR, double parkedDays) {
    ViewerFlight o;
    Track pts = T.track;
    std::stable_sort(pts.begin(), pts.end(), [](const St& a, const St& b) { return a.t < b.t; });
    Track& u = o.steps;
    for (auto& q : pts) if (u.empty() || q.t > u.back().t + 1e-6) u.push_back(q);
    const double dt = w.eph.dt; const int nf = w.eph.numFrames;
    const St& cut = T.shot.cut;
    // Altitude and the orbit plane's drift (angle of the orbit's normal, Titan-relative, from the one at the cutoff).
    Parked& P = o.parked;
    P.tEnd = fmin(cut.t + fmax(parkedDays, 0.0) * 86400.0, (nf - 1) * dt);
    P.days = (P.tEnd - cut.t) / 86400.0;
    auto normalAt = [&](const St& a) { St Ti = C.body(kTitan, a.t); return unit(cross(a.r - Ti.r, a.v - Ti.v)); };
    const double3 n0 = normalAt(cut);
    auto noteTilt = [&](const St& a) { P.tilt = fmax(P.tilt, acos(fmin(1.0, dot(n0, normalAt(a))))); };
    for (auto& a : u) if (a.t >= cut.t) {
        const double alt = norm(a.r - C.body(kTitan, a.t).r) - titanR;
        P.lo = fmin(P.lo, alt); P.hi = fmax(P.hi, alt);
        noteTilt(a);
    }
    {
        Flight f(*C.F, u.back(), 0.0015, C.hMax);
        double lastKeep = f.state().t;
        while (f.state().t < P.tEnd) {
            const double t = f.state().t;
            f.coast(t + fmin(f.ruleStep(), P.tEnd - t));
            const St& s = f.state();
            const double alt = norm(s.r - f.bodyPos(kTitan)) - titanR;
            P.lo = fmin(P.lo, alt); P.hi = fmax(P.hi, alt);
            if (s.t - lastKeep >= 60.0 || s.t >= P.tEnd) { noteTilt(s); u.push_back(s); lastKeep = s.t; }
        }
    }
    o.frames.resize(nf);
    double3 p, q; C.parkingBasis(x, p, q);
    const double vc = sqrt(C.muE / C.parkR), rate = vc / C.parkR;
    const int startFrame = (int)floor(C.tI / dt);
    for (int i = 0; i <= startFrame && i < nf; i++) {    // on the parking orbit
        const double t = i * dt, a = -x[0] + rate * (t - C.tI);
        o.frames[i] = C.body(kEarth, t).r + C.parkR * (cos(a) * p + sin(a) * q);
    }
    size_t k = 0;
    int i = startFrame + 1;
    for (; i < nf && i * dt <= u.back().t; i++) {        // cubic Hermite between the flight's own steps
        const double t = i * dt;
        while (k + 1 < u.size() && u[k + 1].t < t) k++;
        const St& A = u[k]; const St& B = u[std::min(k + 1, u.size() - 1)];
        const double h = B.t - A.t, s1 = h > 0 ? (t - A.t) / h : 0, s2 = s1 * s1, s3 = s2 * s1;
        o.frames[i] = (2 * s3 - 3 * s2 + 1) * A.r + (h * (s3 - 2 * s2 + s1)) * A.v + (-2 * s3 + 3 * s2) * B.r + (h * (s3 - s2)) * B.v;
    }
    Flight f(*C.F, u.back(), 0.006, C.hMax);             // on around Titan
    for (; i < nf; i++) { f.coast(i * dt); o.frames[i] = f.state().r; }
    return o;
}

// The drawn route line: a point whenever the ship has moved 1% of its distance to Earth, Saturn or Titan
// (at most 2 h apart; parked: every 60 s) and whenever the direction of flight has turned 0.0005 rad
// (burns, bends), in pieces the viewer can hold.
std::vector<Track> routeLine(const TimedChain& C, const Track& u, double tCut, double tLine) {
    std::vector<Track> pieces;
    Track line;
    double lastT = -1e300;
    for (size_t j = 0; j < u.size() && u[j].t <= tLine; j++) {
        const St& a = u[j];
        double near = 1e300, vrel = 1e-9;
        for (int b : { kEarth, kSaturn, kTitan }) {
            const St B = C.body(b, a.t); const double d = norm(a.r - B.r);
            if (d < near) { near = d; vrel = fmax(norm(a.v - B.v), 1e-9); }
        }
        const bool last = j + 1 == u.size() || u[j + 1].t > tLine;
        const double every = a.t > tCut ? 60.0 : fmin(2 * 3600.0, 0.01 * near / vrel);
        const bool turned = !line.empty() && dot(unit(a.v), unit(line.back().v)) < cos(5e-4);
        if (line.empty() || last || turned || a.t - lastT >= every - 1e-6) { line.push_back(a); lastT = a.t; }
        if ((int)line.size() == SWARM_POINTS - 8) { pieces.push_back(line); line = { line.back() }; }
    }
    if (line.size() > 1) pieces.push_back(line);
    return pieces;
}

// How far the straight segments of the line pass from the flight (the stored steps between line points).
void reportLine(const World& w, const TimedChain& C, const std::vector<Track>& pieces, const Track& u, double tLine, double tPass, double tBrake,
                double tCut) {
    double worst = 0, wT = 0, wPass = 0, wBrake = 0, wPark = 0, wMid = 0;
    Track all; for (auto& pc : pieces) for (auto& a : pc) if (all.empty() || a.t > all.back().t) all.push_back(a);
    size_t j = 0;
    for (auto& a : u) {
        if (a.t > tLine) break;
        while (j + 1 < all.size() && all[j + 1].t < a.t) j++;
        if (j + 1 >= all.size()) break;
        const St& A = all[j]; const St& B = all[j + 1];
        const double3 e = B.r - A.r; const double L2 = dot(e, e);
        const double uu = L2 > 0 ? fmin(1.0, fmax(0.0, dot(a.r - A.r, e) / L2)) : 0;
        const double d = norm(a.r - (A.r + uu * e));
        if (d > worst) { worst = d; wT = a.t; }
        if (fabs(a.t - tPass) < 86400.0) wPass = fmax(wPass, d);
        if (fabs(a.t - C.td) < 86400.0) wMid = fmax(wMid, d);
        if (a.t > tBrake - 86400.0 && a.t <= tCut) wBrake = fmax(wBrake, d);
        if (a.t > tCut) wPark = fmax(wPark, d);
    }
    printf("  route line: %zu points; its straight segments pass at most %.3f km from the flight (at %s); within a day of the Earth"
           " pass %.3f km, of the middle push %.3f km, the last day to the orbit (brake) %.3f km, parked %.3f km\n", all.size(), worst * 1e3,
           w.dateOf(wT).c_str(), wPass * 1e3, wMid * 1e3, wBrake * 1e3, wPark * 1e3);
}

}  // namespace
}  // namespace titan

int runTitanTimed(const std::string& seedResult, const std::string& ephPath, const BodySet& bodies, const std::string& outDir, const TitanParams& tp) {
    using namespace titan;
    setvbuf(stdout, nullptr, _IONBF, 0);
    std::map<std::string, double> kv;
    {
        std::ifstream in(seedResult);
        if (!in) { printf("Cannot read %s\n", seedResult.c_str()); return 1; }
        std::string k; double v; std::string line;
        while (std::getline(in, line)) { if (line.empty() || line[0] == '#') continue; std::istringstream ss(line); if (ss >> k >> v) kv[k] = v; }
    }
    auto world = loadWorld(ephPath, bodies);
    if (!world) return 1;
    const World& w = *world;
    const BodySum& F = *w.force;
    const double earthR = bodies.radius[kEarth], titanR = bodies.radius[kTitan];

    // ---- Instant seed -> timed guesses.
    Chain S; S.setOrbits(w, bodies, tp);
    S.t0 = kv["t0"]; S.td = kv["td"]; S.t2 = kv["t2"]; S.tm = kv["tm"]; S.tA = kv["tA"];
    const bool fromSwarm = kv.count("from_swarm") && kv["from_swarm"] > 0.5;
    const char* how = fromSwarm ? "route found by the swarm search (unaimed swarms A, B, C, matched), closed and fine-tuned"
                                : "route found by the route designer, closed and fine-tuned";
    double xs[13]; for (int i = 0; i < 13; i++) xs[i] = kv["x" + std::to_string(i)];
    const St dep = S.departure(xs, nullptr), E0 = S.body(kEarth, S.t0);
    double3 dsm;
    { double r9[9]; Chain::Arcs arcs; S.residual(xs, r9, arcs); dsm = arcs.bBack.to.v - arcs.a.to.v; }

    TimedChain C; C.F = &F; C.acc = tp.engineAccelMs2 * 1e-6;
    C.parkR = S.parkR; C.rT = S.rTitanOrbit; C.muE = S.muE; C.muT = S.muT;
    C.p0 = unit(dep.r - E0.r); C.q0 = cross(unit(cross(dep.r - E0.r, dep.v - E0.v)), C.p0);
    C.td = S.td; C.t2 = S.t2; C.tm = S.tm;
    const double pushInst = norm(dep.v - E0.v) - sqrt(C.muE / C.parkR);
    const double rate = sqrt(C.muE / C.parkR) / C.parkR;
    double x[kNX];
    x[1] = timedPush(C.muE, C.parkR, pushInst, C.acc) / C.acc;
    x[0] = 0.65 * rate * x[1]; x[2] = 0; x[3] = 0;
    C.tI = S.t0 - x[0] / rate;
    x[4] = dsm.x; x[5] = dsm.y; x[6] = dsm.z;
    for (int i = 0; i < 5; i++) x[7 + i] = xs[4 + i];
    {
        const St T = S.arrival(xs), Ti = S.body(kTitan, S.tA);
        const double3 p = unit(T.r - Ti.r), q = unit(T.v - Ti.v);
        const double brakeInst = xs[12] - sqrt(C.muT / C.rT);
        x[15] = timedPush(C.muT, C.rT, brakeInst, C.acc) / C.acc;
        const double d = 0.28 * x[15] / 500.0;
        const double3 p2 = cos(d) * p + sin(d) * q, q2 = cos(d) * q - sin(d) * p;
        anglesOf(p2, x[12], x[13]);
        double3 f1, f2; perp(p2, f1, f2);
        x[14] = atan2(dot(q2, f2), dot(q2, f1));
        C.tA = S.tA + 0.5 * x[15];
    }
    printf("Timed burns, engine %.1f m/s^2. Start: push %.1f s, middle %.1f s, brake %.1f s\n", C.acc * 1e6, x[1], norm(dsm) / C.acc, x[15]);

    // Departure alone first: ignition angle, burn time, plane turns and ignition time so that 3 days later
    // the ship is where the instant push put it.
    {
        const double tc = S.t0 + 3 * 86400.0;
        double u[5] = { x[0], x[1], x[2], x[3], C.tI };
        const double hu[5] = { 1e-6, 1e-3, 1e-7, 1e-7, 1e-2 };
        fitEnd(u, hu, fly(F, dep, tc, C.eta, C.hMax), [&](const double* uu) {
            TimedChain c = C; c.tI = uu[4];
            double xx[kNX]; std::copy(x, x + kNX, xx); std::copy(uu, uu + 4, xx);
            return fly(F, c.afterPush(xx), tc, C.eta, C.hMax);
        }, [](int it, double m, const double* uu) {
            printf("  departure fit %2d: rms %.6g km (ignition angle %.4f rad, burn %.2f s)\n", it, m * 1e3, uu[0], uu[1]); });
        std::copy(u, u + 4, x);
        C.tI = u[4];
    }
    // Titan end likewise: orbit point at the cutoff, brake time and cutoff time so that 2 days before the
    // instant arrival the backward flight is where the instant arc is.
    {
        const double tc = S.tA - 2 * 86400.0;
        double u[5] = { x[12], x[13], x[14], x[15], C.tA };
        const double hu[5] = { 1e-7, 1e-7, 1e-7, 1e-3, 1e-2 };
        fitEnd(u, hu, fly(F, S.arrival(xs), tc, C.eta, C.hMax), [&](const double* uu) {
            TimedChain c = C; c.tA = uu[4];
            double xx[kNX]; std::copy(x, x + kNX, xx); std::copy(uu, uu + 4, xx + 12);
            return fly(F, c.beforeBrake(xx), tc, C.eta, C.hMax);
        }, [](int it, double m, const double* uu) { printf("  Titan end fit %2d: rms %.6g km (brake %.2f s)\n", it, m * 1e3, uu[3]); });
        std::copy(u, u + 4, x + 12);
        C.tA = u[4];
    }

    // ---- The chain with timed burns: the shortest flight within the limits (0.1 m/s and 0.1 km inside them, for
    // what the fine-tune still moves).
    RouteLimits L(w, tp);
    L.push -= 1e-7; L.middle -= 1e-7; L.brake -= 1e-7; L.passAlt += 1e-4;
    L.from += 240; L.to -= 240;                  // s: more than the 0.05 h let through below
    const FreeTimedChain T{ C, L, earthR };
    FreeTimedChain::State p;
    {
        double y[kNY]; std::copy(x, x + kNX, y);
        y[16] = C.tI; y[17] = C.td; y[18] = C.t2; y[19] = C.tA;
        p = T.at(y, nullptr);
        const double* r = p.r;   // km, km after 1e5 s
        printf("  joints before closing: after the middle push %.0f km, %.3f m/s; at tm %.0f km, %.3f m/s\n", norm(make_double3(r[0], r[1], r[2])),
               1e-2 * norm(make_double3(r[3], r[4], r[5])), norm(make_double3(r[6], r[7], r[8])), 1e-2 * norm(make_double3(r[9], r[10], r[11])));
    }
    // Where the burns do not fit (they cost more with a weak engine), the arrival goes one Titan orbit later.
    Log log;
    bool fits = false;
    for (int k = 0; k <= 3 && !fits; k++) {
        FreeTimedChain::State q = p;
        q.y[19] += k * S.titanPeriod(S.tA);
        if (k > 0) printf("  arrival %d Titan orbit%s later:\n", k, k > 1 ? "s" : "");
        if (!T.close(q)) { printf("  the joints do not close\n"); continue; }
        shortenFlight(T, q, 0.02, 60, &log);
        fits = excess(q.h) < 0.05;               // m/s, km, h
        if (fits) p = std::move(q); else printf("  does not fit the limits\n");
    }
    if (!fits) { printf("\nThe timed-burn chain does not fit the limits.\n"); return 2; }
    std::copy(p.y, p.y + kNX, x);
    C.tI = p.y[16]; C.td = p.y[17]; C.t2 = p.y[18]; C.tA = p.y[19];
    printf("\nTimed chain: flight %.4f days, joints %.3f m rms | push %.4f middle %.4f brake %.4f km/s, pass %.1f km\n", (C.tA - C.tI) / 86400,
           T.miss(p) * 1e3, p.push * 1e3, p.middle * 1e3, p.brake * 1e3, p.passAlt * 1e3);

    // ---- One straight flight from the parking orbit. The ship's state before the middle push comes from
    // the push as flown; the middle push vector and the brake are then tuned on that state (the middle push
    // is aimed from where the ship really is). Close Earth passes need small steps: the flight is flown at
    // eta 0.0015 (burns in 1 s steps) and, as a check, flown and tuned again at half the step sizes.
    printf("\nOne straight flight (eta 0.0015, burns in 1 s steps), fine-tune of the middle push and the brake:\n");
    const TunedFlight one = flyTuned(C, x, { make_double3(x[4], x[5], x[6]), C.tA - x[15], x[15] }, 0.0015, 1.0, earthR, titanR, false, true);
    printf("Check at half the step sizes (eta 0.00075, burns in 0.5 s steps; nearest solution):\n");
    TunedFlight half;
    ViewerFlight view;
    parallelFor(2, [&](int i) {
        if (i == 0) half = flyTuned(C, x, one.sp, 0.00075, 0.5, earthR, titanR, true, false);
        else view = flyForViewer(w, C, x, one, titanR, tp.parkedDays);
    });

    const double period = 2 * kPi * sqrt(pow(C.rT, 3) / C.muT);
    const double push = C.acc * x[1], brake = C.acc * one.sp.tau2, mid = norm(one.sp.dv), tauM = mid / C.acc;
    const double tol = 0.02, alt = tp.orbitAltKm * 1e-3;   // 20 km
    auto inBand = [&](const TunedFlight& t) { return fabs(t.lo - alt) < tol && fabs(t.hi - alt) < tol; };
    const bool conv = norm(half.sp.dv - one.sp.dv) < 0.01e-6 && fabs(half.shot.passAlt - one.shot.passAlt) < 0.1e-3 &&
                      fabs(half.sp.tBrake - one.sp.tBrake) < 1.0 && inBand(half);
    const bool ok = one.shot.ok && half.shot.ok && push <= tp.pushKms * 1e-3 && mid <= tp.middleKms * 1e-3 && brake <= tp.brakeKms * 1e-3 &&
                    one.shot.passAlt >= tp.passMinKm * 1e-3 && inBand(one) && conv;
    printf("\nTimed-burn route, one straight flight in the full force model (29 bodies, 1.5PN, Saturn J2):\n");
    printf("  push    ignition %s, %.2f s, %.2f m/s (limit %g)\n", w.dateOf(C.tI).c_str(), x[1], push * 1e6, tp.pushKms * 1e3);
    printf("  middle  ignition %s, %.2f s, %.2f m/s (limit %g), %.3f AU from the Sun\n", w.dateOf(C.td - 0.5 * tauM).c_str(), tauM, mid * 1e6,
           tp.middleKms * 1e3, norm(one.pre.r - C.body(kSun, one.pre.t).r) / 149597.8707);
    printf("  Earth   closest %s, %.2f km up (floor %g)\n", w.dateOf(one.shot.tPass).c_str(), one.shot.passAlt * 1e3, tp.passMinKm);
    printf("  brake   ignition %s, %.2f s, %.2f m/s (limit %g)\n", w.dateOf(one.sp.tBrake).c_str(), one.sp.tau2, brake * 1e6, tp.brakeKms * 1e3);
    printf("  in orbit %s: radius error %.4f km, radial %.4f m/s, speed %.4f m/s\n", w.dateOf(one.shot.cut.t).c_str(), one.shot.res[0] * 1e3,
           one.shot.res[1] * 1e3, one.shot.res[2] * 1e3);
    printf("  10 Titan orbits (%.2f h each): altitude %.2f to %.2f km (allowed %g +- %.0f)\n", period / 3600, one.lo * 1e3, one.hi * 1e3, tp.orbitAltKm, tol * 1e3);
    printf("  half step sizes: middle push differs by %.4f mm/s, brake ignition by %.3f s, burn by %.3f s, pass altitude by %.4f km;"
           " 10 orbits %.2f to %.2f km\n", norm(half.sp.dv - one.sp.dv) * 1e9, half.sp.tBrake - one.sp.tBrake, half.sp.tau2 - one.sp.tau2,
           (half.shot.passAlt - one.shot.passAlt) * 1e3, half.lo * 1e3, half.hi * 1e3);
    printf("  %s\n", how);
    printf("  check: %s\n", ok ? "PASS" : "FAIL");
    if (FILE* f = fopen((outDir + "titan_route.txt").c_str(), "w")) {
        fprintf(f, "# Titan route, timed burns (times: s since frame 0 TDB; Mm, Mm/s). %s.\n", how);
        fprintf(f, "check %s\nengine_acc %.17g\nignition %.9f\n", ok ? "PASS" : "FAIL", C.acc, C.tI);
        for (int i = 0; i < 4; i++) fprintf(f, "dep%d %.17g\n", i, x[i]);
        fprintf(f, "p0 %.17g %.17g %.17g\nq0 %.17g %.17g %.17g\n", C.p0.x, C.p0.y, C.p0.z, C.q0.x, C.q0.y, C.q0.z);
        fprintf(f, "middle_centre %.9f\nmiddle_dv %.17g %.17g %.17g\nbrake_ignition %.9f\nbrake_s %.9f\n", C.td, one.sp.dv.x, one.sp.dv.y, one.sp.dv.z,
                one.sp.tBrake, one.sp.tau2);
        fprintf(f, "push_ms %.4f\npush_s %.4f\nmiddle_ms %.4f\nmiddle_s %.4f\nbrake_ms %.4f\n", push * 1e6, x[1], mid * 1e6, tauM, brake * 1e6);
        fprintf(f, "parked_days %.3f\n", tp.parkedDays);
        fprintf(f, "earth_pass %.3f\npass_alt_km %.4f\ncutoff %.3f\norbit_alt_km %.3f %.3f\nhalf_step_orbit_alt_km %.3f %.3f\n", one.shot.tPass,
                one.shot.passAlt * 1e3, one.shot.cut.t, one.lo * 1e3, one.hi * 1e3, half.lo * 1e3, half.hi * 1e3);
        fclose(f);
    }

    // ---- Files for the viewer
    const Parked& parked = view.parked;
    printf("  parked %.1f days after the cutoff (same model and step): altitude %.2f to %.2f km, orbit plane turned by at most %.3f deg\n",
           parked.days, parked.lo * 1e3, parked.hi * 1e3, parked.tilt * 180 / kPi);
    const int nf = (int)view.frames.size();
    writeShipFrames(outDir + "route.bin", view.frames);

    // The swarm paths of --titan-swarm first (the viewer dims them), then the route line and the burns with every
    // stored point.
    std::vector<DrawnPath> paths = readPaths(outDir + "titan_swarm_paths.bin");
    const double tCut = one.shot.cut.t, tLine = fmax(parked.tEnd, tCut + period);
    const std::vector<Track> line = routeLine(C, view.steps, tCut, tLine);
    reportLine(w, C, line, view.steps, tLine, one.shot.tPass, one.sp.tBrake, tCut);
    for (auto& piece : line) paths.push_back(drawnPath(PATH_ROUTE, piece));
    const double burns[3][2] = { { C.tI, C.tI + x[1] }, { C.td - 0.5 * tauM, C.td + 0.5 * tauM }, { one.sp.tBrake, one.sp.tBrake + one.sp.tau2 } };
    for (auto& b : burns) {
        Track seg;
        for (auto& a : view.steps) if (a.t >= b[0] - 1e-6 && a.t <= b[1] + 1e-6) seg.push_back(a);
        paths.push_back(drawnPath(PATH_BURN, seg));
    }
    writePaths(outDir + "route_swarm.bin", paths);
    if (FILE* f = fopen((outDir + "route_info.txt").c_str(), "w")) {
        fprintf(f, "startFrame %d\nflightHours %.6f\npushMs %.4f\nbrakeMs %.4f\nmiddleMs %.4f\nverified %d\ngradual 1\n", (int)floor(C.tI / w.eph.dt),
                (tCut - C.tI) / 3600.0, push * 1e6, brake * 1e6, mid * 1e6, ok ? 1 : 0);
        fprintf(f, "burn1Start %.6f\nburn1End %.6f\nburn2Start %.6f\nburn2End %.6f\nburn3Start %.6f\nburn3End %.6f\npassTime %.6f\n", burns[0][0], burns[0][1],
                burns[2][0], burns[2][1], burns[1][0], burns[1][1], one.shot.tPass);
        fprintf(f, "parkingAltKm %.3f\nlunarAltKm %.3f\ntarget 16\ndenseRoute 1\npassAltKm %.4f\nfromSwarm %d\n", (C.parkR - earthR) * 1e3,
                (C.rT - titanR) * 1e3, one.shot.passAlt * 1e3, fromSwarm ? 1 : 0);
        fprintf(f, "inOrbitT %.3f\ncheckPass %d\nplayEndT %.3f\nparkedDays %.4f\nparkedLoKm %.3f\nparkedHiKm %.3f\n", tCut, ok ? 1 : 0,
                parked.tEnd, parked.days, parked.lo * 1e3, parked.hi * 1e3);
        fclose(f);
    }
    printf("  viewer files: %sroute.bin (%d frames), route_swarm.bin (%d paths), route_info.txt\n", outDir.c_str(), nf, (int)paths.size());
    return ok ? 0 : 3;
}

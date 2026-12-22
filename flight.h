#pragma once
// One ship in flight on the CPU: the same RK4 step as rk4Step (propagator.cuh) with the pull from BodySum.
// The bodies' states and the pull at the current point are kept between steps, so nothing is computed
// twice. The Moon/Mars refine (refine.cpp) and the Titan solvers (titan_flight.h) add their step rules.
#include "body_sum.h"
#include <algorithm>
#include <cmath>

// Constant engine acceleration: along a fixed direction, or along (sgn +1) or against (sgn -1) the
// velocity relative to one body, tilted by `tilt` toward `normal`.
struct Engine {
    double acc = 0;
    int body = -1;             // -1: fixed direction dir
    double sgn = 1;
    double3 dir = { 0, 0, 0 };
    double tilt = 0;
    double3 normal = { 0, 0, 0 };
};

class ShipFlight {
public:
    ShipFlight(const BodySum& F, const ShipState& start) : F(&F), s(start) {}
    // Carries what every sum of a step rounds off (time, place, velocity) over to the next one, so the rounding
    // errors of thousands of steps do not add up. low: what was left over at `start`.
    ShipFlight(const BodySum& F, const ShipState& start, const ShipState& low) : F(&F), s(start), low(low), carry(true) {}
    const ShipState& leftOver() const { return low; }
    const ShipState& state() const { return s; }
    const BodiesAt& bodies() { if (at[cur].t != s.t) F->sample(s.t, at[cur]); return at[cur]; }   // now
    double3 posFrom(int body) { return s.r - bodies().pos(body); }
    double3 velFrom(int body) { return s.v - bodies().vel(body); }
    // The smallest r^3 / GM over the bodies that set the step.
    double stepTau2() { findPull(); return tau2; }
    // One RK4 step of signed length h.
    void step(double h, const Engine* e = nullptr);
    // dur seconds (either sign) in equal steps of at most stepMax, so the end lands exactly on a step end.
    // each(i, last): after every step (the last one's clock is put right after that call).
    template <class Each> void equalSteps(const Engine* e, double dur, double stepMax, const Each& each) {
        if (dur == 0) return;
        const int n = std::max(1, (int)ceil(fabs(dur) / stepMax - 1e-9));
        const double h = dur / n, t0 = s.t;
        for (int i = 0; i < n; i++) {
            step(h, e);
            each(i, i == n - 1);
        }
        setTime(t0 + dur);
    }
    // Same place, the clock put right (sums of steps end within rounding of a round time).
    // With carry, the difference stays in the left over time.
    void setTime(double t) { if (s.t != t) { if (carry) low.t += s.t - t; s.t = t; havePull = false; } }
    long long steps = 0;

private:
    const BodySum* F;
    ShipState s, low = { 0, { 0, 0, 0 }, { 0, 0, 0 } };
    bool carry = false;
    BodiesAt at[2], mid;       // at[cur]: the bodies at the ship's time
    int cur = 0;
    bool havePull = false;     // pull and tau2 belong to the current state
    double3 pull = { 0, 0, 0 };
    double tau2 = 0;
    void findPull() { if (!havePull) { pull = F->accel(bodies(), s.r, s.v, &tau2); havePull = true; } }
};

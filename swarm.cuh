#pragma once
// Shared path loops for the two swarms (host and device). The kernels in swarm_forward.cu and
// swarm_backward.cu only map a thread to its knobs and call these; CPU checks call them too.
#include "propagator.cuh"

// What a path leaves at the Moon sphere (or why it stopped). Moon-relative, physical velocity.
struct CrossingRecord {
    double t;            // crossing time (s since frame 0)
    double3 rho, rhoDot; // ship - Moon, ship velocity - Moon velocity
    double k0, k1, k2;   // knobs. forward: theta, dv1, 0. backward: t2, theta2, dv2
    double k3;           // tilt. forward: push tilt beta out of the parking plane. backward: orbit tilt gamma
    int dir;             // backward: target orbit direction +1 / -1. forward: 0
    int status;          // PathStatus
    int steps;
    int level;           // zoom level that flew it (1 = the coarse grid covering everything)
    double dMin, tMin;   // forward: closest approach to the target and its time (also for paths that miss)
};

// Optional recording of a path for the viewer: positions and times at every step end.
struct TraceSink {
    double3* pos = nullptr;
    double* t = nullptr;
    int* count = nullptr;
    int maxPts = 0;
    int slot = -1;       // -1: not traced
    HD void put(const ShipState& s) const {
        if (slot < 0) return;
        int c = count[slot];
        if (c < maxPts) { pos[(size_t)slot * maxPts + c] = s.r; t[(size_t)slot * maxPts + c] = s.t; count[slot] = c + 1; }
    }
};

// Plane basis and body states the start states need.
// planeTilt 1 (target beside the origin, e.g. Mars): the departure knob beta tilts the parking orbit
// plane itself about U (the Sun-to-Earth line), and the push stays along the velocity. planeTilt 0
// (Moon): the parking orbit stays in the base plane and beta tilts the push out of it.
struct Basis { double3 U, V, n; int planeTilt = 0; };

// Parking-orbit frame and thrust tilt for the departure knob beta.
HD inline void departureFrame(const Basis& B, double beta, Basis& D, double& thrustTilt) {
    D = B;
    thrustTilt = beta;
    if (B.planeTilt) {
        double c = cos(beta), s = sin(beta);
        D.V = c * B.V + s * B.n;
        D.n = c * B.n - s * B.V;
        thrustTilt = 0.0;
    }
}

// Departure from the circular parking orbit: position angle theta, push dv1, departure knob beta
// (see Basis::planeTilt).
HD inline ShipState departureState(const Basis& B0, double3 earthP, double3 earthV, double radius, double vCirc,
                                   double t0, double theta, double dv1, double beta0) {
    Basis B; double beta;
    departureFrame(B0, beta0, B, beta);
    double3 radial = cos(theta) * B.U + sin(theta) * B.V;
    double3 tang = -sin(theta) * B.U + cos(theta) * B.V;
    ShipState s;
    s.t = t0;
    s.r = earthP + radius * radial;
    s.v = earthV + vCirc * tang + dv1 * (cos(beta) * tang + sin(beta) * B.n);
    return s;
}

// State just before the brake on the target orbit at t2: periapsis angle theta2, direction dir,
// speed vCircMoon + dv2 along the orbit. gamma tilts the orbit plane about the velocity direction
// (the periapsis rises gamma out of the base plane; 0 = in the plane, the Moon trip's only value).
HD inline ShipState arrivalState(const Basis& B, double3 moonP, double3 moonV, double radius, double vCircMoon,
                                 double t2, double theta2, double dv2, int dir, double gamma = 0.0) {
    double3 radial = cos(theta2) * B.U + sin(theta2) * B.V;
    double3 tang = (double)dir * (-sin(theta2) * B.U + cos(theta2) * B.V);
    if (gamma != 0.0) radial = cos(gamma) * radial + sin(gamma) * B.n;
    ShipState s;
    s.t = t2;
    s.r = moonP + radius * radial;
    s.v = moonV + (vCircMoon + dv2) * tang;
    return s;
}

// Forward path: from the departure state until it crosses the Moon sphere inbound,
// crashes, escapes, falls back toward Earth, or runs out of time/data.
template <class F>
HD inline int flyForward(const F& f, const MissionConfig& cfg, ShipState s, double tLimit,
                         CrossingRecord& rec, const TraceSink& trace) {
    const NavTable& nav = f.nav;
    double tLo = s.t, tHi = fmin(tLimit, nav.tEnd());
    typename F::Bodies at;
    f.sample(s.t, at);
    double3 rho0, rhoDot0;
    relativeTo(at, s, nav.target, rho0, rhoDot0);
    double r0 = norm(rho0);   // distance to the target at the start of the step
    rec.status = PS_RUNNING; rec.steps = 0;
    rec.dMin = r0; rec.tMin = s.t;
    trace.put(s);
    while (true) {
        double h = chooseStep(nav, at, s, 1, cfg.stepEta, cfg.stepMaxK, tLo, tHi);
        if (h == 0.0) { rec.status = (tHi < nav.tEnd()) ? PS_TIME_LIMIT : PS_END_OF_DATA; break; }
        rk4Step(f, s, at, h);
        rec.steps++;
        trace.put(s);
        double3 rho1, rhoDot1;
        relativeTo(at, s, nav.target, rho1, rhoDot1);
        double rM = norm(rho1);
        if (rM < rec.dMin) { rec.dMin = rM; rec.tMin = s.t; }
        if (r0 > cfg.targetSphereRadius && rM <= cfg.targetSphereRadius) {
            double u = locateRadius(rho0, rhoDot0, rho1, rhoDot1, h, cfg.targetSphereRadius);
            hermite(rho0, rhoDot0, rho1, rhoDot1, h, u, rec.rho, rec.rhoDot);
            rec.t = s.t - h + u * h;
            rec.status = PS_SPHERE;
            break;
        }
        double3 e, ev;
        relativeTo(at, s, NB_EARTH, e, ev);
        double rE = norm(e);
        if (rE < cfg.earthRadius) { rec.status = PS_EARTH_CRASH; break; }
        if (rM < cfg.targetRadius) { rec.status = PS_TARGET_CRASH; break; }
        if (rE > cfg.escapeRadius) { rec.status = PS_ESCAPE; break; }
        if (rE > cfg.fallBackRadius && dot(e, ev) < 0.0) { rec.status = PS_FELL_BACK; break; }
        rho0 = rho1; rhoDot0 = rhoDot1; r0 = rM;
    }
    rec.t = (rec.status == PS_SPHERE) ? rec.t : s.t;
    return rec.status;
}

// Backward path: from the arrival state, time reversed, until it leaves the Moon sphere.
// lastOutside returns the frame-aligned state at the end of the exit step (outside the sphere).
template <class F>
HD inline int flyBackward(const F& f, const MissionConfig& cfg, ShipState s, double tFloor,
                          CrossingRecord& rec, const TraceSink& trace, ShipState* lastOutside) {
    const NavTable& nav = f.nav;
    double tLo = fmax(tFloor, 0.0), tHi = s.t;
    typename F::Bodies at;
    f.sample(s.t, at);
    double3 rho0, rhoDot0;
    relativeTo(at, s, nav.target, rho0, rhoDot0);
    double r0 = norm(rho0);
    rec.status = PS_RUNNING; rec.steps = 0;
    trace.put(s);
    while (true) {
        double h = chooseStep(nav, at, s, -1, cfg.stepEta, cfg.stepMaxK, tLo, tHi);
        if (h == 0.0) { rec.status = PS_END_OF_DATA; break; }
        rk4Step(f, s, at, h);
        rec.steps++;
        trace.put(s);
        double3 rho1, rhoDot1;
        relativeTo(at, s, nav.target, rho1, rhoDot1);
        double rM = norm(rho1);
        if (r0 <= cfg.targetSphereRadius && rM > cfg.targetSphereRadius) {
            double u = locateRadius(rho0, rhoDot0, rho1, rhoDot1, h, cfg.targetSphereRadius);
            hermite(rho0, rhoDot0, rho1, rhoDot1, h, u, rec.rho, rec.rhoDot);
            rec.t = s.t - h + u * h;
            rec.status = PS_SPHERE;
            if (lastOutside) *lastOutside = s;
            break;
        }
        if (rM < cfg.targetRadius) { rec.status = PS_TARGET_CRASH; break; }
        if (norm(s.r - at.p[NB_EARTH]) < cfg.earthRadius) { rec.status = PS_EARTH_CRASH; break; }
        rho0 = rho1; rhoDot0 = rhoDot1; r0 = rM;
    }
    if (rec.status != PS_SPHERE) rec.t = s.t;
    return rec.status;
}

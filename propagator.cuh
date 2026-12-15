#pragma once
// The one ship integrator: classical RK4 on (position, velocity) in the heliocentric frame,
// the one step-size rule and the one set of event helpers. Host and device.
// Backward runs use the same code with a negative step; nothing in the force model changes sign.
#include "force_model.cuh"

struct ShipState {
    double t;     // seconds since frame 0
    double3 r, v; // heliocentric position (Mm) and velocity (Mm/s)
};

// One RK4 step of length h (signed). With t on a frame and h an even number of frames,
// every stage lands on a stored frame (no ephemeris interpolation). Other h interpolate by Hermite.
template <class F>
HD inline void rk4Step(const F& f, ShipState& s, double h) {
    double hh = 0.5 * h;
    double3 a1 = f.accel(s.t, s.r, s.v);
    double3 r2 = s.r + hh * s.v,  v2 = s.v + hh * a1;
    double3 a2 = f.accel(s.t + hh, r2, v2);
    double3 r3 = s.r + hh * v2,   v3 = s.v + hh * a2;
    double3 a3 = f.accel(s.t + hh, r3, v3);
    double3 r4 = s.r + h * v3,    v4 = s.v + h * a3;
    double3 a4 = f.accel(s.t + h, r4, v4);
    s.r = s.r + (h / 6.0) * (s.v + 2.0 * v2 + 2.0 * v3 + v4);
    s.v = s.v + (h / 6.0) * (a1 + 2.0 * a2 + 2.0 * a3 + a4);
    s.t = s.t + h;
}

// Distances to Earth and Moon (for the step rule and the crash/escape events).
HD inline void earthMoonDistances(const NavTable& nav, const ShipState& s, double& rE, double& rM) {
    NearState n = navSample(nav, s.t);
    rE = norm(s.r - n.p[NB_EARTH]);
    rM = norm(s.r - n.p[NB_MOON]);
}

// The one step-size rule. tau = min(sqrt(rE^3/GM_E), sqrt(rM^3/GM_M)); the step is the
// largest h = m frames (m = 2*maxK, ... 4, 2, 1; 640 s down to 10 s) with h <= eta * tau,
// shrunk so that t + h stays inside [tLo, tHi]. Returns the signed step, or 0 if not even
// one frame fits. With m even the RK4 midpoint lands on a stored frame; the 10 s step
// (m = 1, only close to Earth or the Moon) puts it half way and interpolates by Hermite.
HD inline double chooseStep(const NavTable& nav, const ShipState& s, int dir, double eta, int maxK,
                            double tLo, double tHi) {
    double rE, rM;
    earthMoonDistances(nav, s, rE, rM);
    double tauE = sqrt(rE * rE * rE / (G_CONST * nav.mass[NB_EARTH]));
    double tauM = sqrt(rM * rM * rM / (G_CONST * nav.mass[NB_MOON]));
    double hMax = eta * fmin(tauE, tauM);
    for (int m = 2 * maxK; m >= 1; m >>= 1) {
        double h = m * nav.dt;
        if (h > hMax && m > 1) continue;
        double tn = s.t + dir * h;
        if (tn >= tLo - 1e-9 && tn <= tHi + 1e-9) return dir * h;
    }
    return 0.0;
}

// Takes rule-sized steps until exactly tTarget (a frame-aligned time). Returns false if the
// ephemeris ends first. Used by the checks and by CPU flights between events.
template <class F>
HD inline bool propagateTo(const F& f, ShipState& s, double tTarget, double eta, int maxK) {
    int dir = (tTarget >= s.t) ? 1 : -1;
    double lo = dir > 0 ? s.t : tTarget, hi = dir > 0 ? tTarget : s.t;
    while (dir * (tTarget - s.t) > 1e-9) {
        double h = chooseStep(f.nav, s, dir, eta, maxK, lo, hi);
        if (h == 0.0) return false;
        rk4Step(f, s, h);
    }
    s.t = tTarget;
    return true;
}

// ---------------------------------------------------------------------------
// Events. Each is located on one step by cubic Hermite through the step's two end
// states (relative to the body), s in [0, 1] along the step, h signed.
// ---------------------------------------------------------------------------

// |p(s)| = R, given that |p| - R changes sign over the step.
HD inline double locateRadius(double3 p0, double3 v0, double3 p1, double3 v1, double h, double R) {
    double lo = 0.0, hi = 1.0;
    double g0 = norm(p0) - R;
    for (int it = 0; it < 60; it++) {
        double m = 0.5 * (lo + hi);
        double3 p, v;
        hermite(p0, v0, p1, v1, h, m, p, v);
        double g = norm(p) - R;
        if ((g < 0) == (g0 < 0)) { lo = m; g0 = g; } else hi = m;
    }
    return 0.5 * (lo + hi);
}

// p . v = 0 (periapsis or apoapsis), given that p . v changes sign over the step.
HD inline double locateRadialZero(double3 p0, double3 v0, double3 p1, double3 v1, double h) {
    double lo = 0.0, hi = 1.0;
    double g0 = dot(p0, v0);
    for (int it = 0; it < 60; it++) {
        double m = 0.5 * (lo + hi);
        double3 p, v;
        hermite(p0, v0, p1, v1, h, m, p, v);
        double g = dot(p, v);
        if ((g < 0) == (g0 < 0)) { lo = m; g0 = g; } else hi = m;
    }
    return 0.5 * (lo + hi);
}

// Ship state relative to a near body at the state's time.
HD inline void relativeTo(const NavTable& nav, const ShipState& s, int body, double3& rho, double3& rhoDot) {
    NearState n = navSample(nav, s.t);
    rho = s.r - n.p[body];
    rhoDot = s.v - n.v[body];
}

// Event codes shared by every kernel and CPU flight.
enum PathStatus {
    PS_RUNNING = 0,
    PS_SPHERE = 1,        // crossed the Moon sphere (inbound forward / outbound backward)
    PS_EARTH_CRASH = 2,
    PS_MOON_CRASH = 3,
    PS_ESCAPE = 4,
    PS_END_OF_DATA = 5,
    PS_FELL_BACK = 6,     // forward path passed apogee short of the sphere and is falling back
    PS_TIME_LIMIT = 7,
    PS_PERILUNE = 8,
};

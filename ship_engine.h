#pragma once
// The ship's engine, and the ship getting lighter as it burns its fuel (Mm, s, Mm/s).
//
// The exhaust leaves at one speed, so what the engine has given so far (`given`: all burns added up) says how heavy the
// ship still is, however the burns were split: mass = mass at the start x exp(-given / exhaust). The thrust stays the same,
// so a lighter ship speeds up faster, until the engine is throttled to spare the crew.
#include "vec3.cuh"
#include <algorithm>
#include <cmath>

// One burn: the acceleration by time, along a fixed direction, or along (sgn +1) or against (sgn -1) the velocity
// relative to one body.
struct Engine {
    double acc = 0, growth = 0;        // at time t0, and by how much of itself it grows in a second there
    double t0 = 0, tMost = 1e300;      // from tMost on it is throttled to `most`
    double most = 0;
    int body = -1;                     // -1: fixed direction dir
    double sgn = 1;
    double3 dir = { 0, 0, 0 };

    double accAt(double t) const { return t < tMost ? acc / (1 - growth * (t - t0)) : most; }
    // A burn from t on for dur seconds (either sign) in two parts, before and after the engine is throttled (or the other
    // way round, backwards): each of them is smooth. A part may be 0.
    void parts(double t, double dur, double (&part)[2]) const {
        const double first = dur > 0 ? std::min(dur, std::max(0.0, tMost - t)) : std::max(dur, std::min(0.0, tMost - t));
        part[0] = first; part[1] = dur - first;
    }
};

struct ShipEngine {
    double first = 1.05e-5;            // acceleration with full tanks
    double exhaust = 8.8e-3;           // speed of the exhaust
    double most = 1e300;               // never more acceleration than this

    double massLeft(double given) const { return exp(-given / exhaust); }                // of the mass at the start
    double accAt(double given) const { return std::min(most, first * exp(given / exhaust)); }
    double throttledFrom() const { return exhaust * log(most / first); }                 // from this much given on
    // How long a burn of dv takes, when the ship has given `given` before it.
    double timeFor(double given, double dv) const {
        if (dv < 0) return -timeFor(given + dv, -dv);
        const double free = freePart(given, dv);
        return -exhaust / (first * exp(given / exhaust)) * expm1(-free / exhaust) + (dv - free) / most;
    }
    // What a burn of that time gives.
    double givenIn(double given, double time) const {
        const double left = throttledFrom() - given;
        if (left <= 0) return time * most;
        const double full = timeFor(given, left);
        return time > full ? left + (time - full) * most : -exhaust * log1p(-first * exp(given / exhaust) * time / exhaust);
    }
    // The time from the start of a burn to its middle: a push of dv in an instant there moves the ship as far as the burn does.
    double middleOf(double given, double dv) const {
        const double T = timeFor(given, dv), free = freePart(given, dv), rest = dv - free, d = free / exhaust;
        if (!(dv > 0)) return 0;
        // The way made good in the burn (the sum of what was given so far over its time), less than 1e-8 of it off.
        const double tFree = T - rest / most, series = d * d * (0.5 - d * (1.0 / 3 - d / 8));
        const double way = exhaust * exhaust / (first * exp(given / exhaust)) * (d < 1e-3 ? series : 1 - (1 + d) * exp(-d)) + (free + 0.5 * rest) * (T - tFree);
        return T - way / dv;
    }
    // The engine during a burn that begins at time t.
    Engine burnFrom(double given, double t) const {
        Engine e;
        e.t0 = t; e.most = most;
        const double left = throttledFrom() - given;
        if (left <= 0) { e.acc = most; e.tMost = -1e300; return e; }
        e.acc = first * exp(given / exhaust); e.growth = e.acc / exhaust;
        if (most < 1e299) e.tMost = t + timeFor(given, left);
        return e;
    }

private:
    // The part of a burn that is not throttled.
    double freePart(double given, double dv) const { return std::min(dv, std::max(0.0, throttledFrom() - given)); }
};

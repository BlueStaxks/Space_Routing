#pragma once
// Where the bodies of an ephemeris are at any time (host and device), and the state of a ship among them.
// Time t is seconds since frame 0 of the loaded file. Stored frames are dt apart.
#include "vec3.cuh"

struct ShipState {
    double t;     // seconds since frame 0
    double3 r, v; // heliocentric position (Mm) and velocity (Mm/s)
};

// All 29 bodies (positions only, body-major). Velocities are central differences.
struct FullEphem {
    const double3* pos = nullptr;
    int numBodies = 0;
    int numFrames = 0;
    int before = 0;   // so many of the frames come before time 0
    double dt = 10.0;
    const double* mass = nullptr;
    const double3* spin = nullptr;
};

// Cubic Hermite on one interval: s in [0, 1], interval length h.
HD inline void hermite(double3 p0, double3 v0, double3 p1, double3 v1, double h, double s,
                       double3& p, double3& v) {
    double s2 = s * s, s3 = s2 * s;
    double h00 = 2 * s3 - 3 * s2 + 1, h10 = s3 - 2 * s2 + s, h01 = -2 * s3 + 3 * s2, h11 = s3 - s2;
    p = h00 * p0 + (h10 * h) * v0 + h01 * p1 + (h11 * h) * v1;
    double d00 = 6 * s2 - 6 * s, d10 = 3 * s2 - 4 * s + 1, d01 = -6 * s2 + 6 * s, d11 = 3 * s2 - 2 * s;
    v = (d00 / h) * p0 + d10 * v0 + (d01 / h) * p1 + d11 * v1;
}

// Split t into a frame index and a fraction. Frame-aligned times give frac == 0 exactly.
HD inline void frameOf(double t, double dt, int before, int numFrames, int& i, double& frac) {
    double x = t / dt;
    double fl = floor(x);
    i = (int)fl + before;
    frac = x - fl;
    if (i < 0) { i = 0; frac = 0.0; }
    if (i >= numFrames - 1) {
        if (i > numFrames - 1 || frac > 0.0) { i = numFrames - 1; frac = 0.0; }
    }
}

// Position and velocity of body j at frame i (central differences).
HD inline void fullFrameState(const FullEphem& E, int j, int i, double3& p, double3& v) {
    const double3* P = E.pos + (size_t)j * E.numFrames;
    p = P[i];
    // Ends: second-order one-sided differences (the first-order ones were off by a * dt / 2, 0.03 m/s
    // for Earth at 10 s frames, 0.18 m/s at 60 s).
    if (i == 0) v = (0.5 / E.dt) * (4.0 * P[1] - 3.0 * P[0] - P[2]);
    else if (i == E.numFrames - 1) v = (0.5 / E.dt) * (3.0 * P[i] - 4.0 * P[i - 1] + P[i - 2]);
    else v = (0.5 / E.dt) * (P[i + 1] - P[i - 1]);
}

HD inline void fullSample(const FullEphem& E, int j, double t, double3& p, double3& v) {
    int i; double f;
    frameOf(t, E.dt, E.before, E.numFrames, i, f);
    double3 p0, v0;
    fullFrameState(E, j, i, p0, v0);
    if (f == 0.0) { p = p0; v = v0; return; }
    double3 p1, v1;
    fullFrameState(E, j, i + 1, p1, v1);
    hermite(p0, v0, p1, v1, E.dt, f, p, v);
}

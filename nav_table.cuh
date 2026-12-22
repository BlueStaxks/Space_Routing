#pragma once
// Ephemeris views used by the ship code (host and device). Built by ephemeris.cpp.
// Time t is seconds since frame 0 of the loaded file. Stored frames are dt apart.
#include "vec3.cuh"

// Near bodies of the nav table: slots 0..nNear-1, all summed exactly by the force. Slot nav.target
// is the destination. Moon trip: Sun, Earth, Moon (nNear 3, target 2), as before Mars existed.
// Mars trip: Sun, Earth, Moon, Mars, then the big perturbers Venus, Jupiter, Saturn, Mercury
// (nNear 8, target 3). Every other body is in the far field.
enum NearBody { NB_SUN = 0, NB_EARTH = 1, NB_MOON = 2, NB_COUNT = 8 };

// One frame of the nav table: the near bodies, the Earth-Moon barycenter B,
// and the far-field terms of the other bodies at B.
struct NavFrame {
    double3 p[NB_COUNT];   // positions
    double3 v[NB_COUNT];   // velocities (central difference, one-sided at the ends)
    double3 bP, bV;        // Earth-Moon barycenter
    double3 aFar;          // 1.5PN pull of the 26 far bodies on a point at B moving with B
    double g[6];           // far-field Newtonian gradient at B: xx, xy, xz, yy, yz, zz
};

struct NavTable {
    const NavFrame* frames = nullptr;
    int numFrames = 0;
    double dt = 10.0;
    double mass[NB_COUNT] = { 0, 0, 0, 0, 0, 0, 0, 0 };
    double3 spin[NB_COUNT];
    int nNear = 3;       // slots in use (interpolated and summed)
    int target = NB_MOON;
    int useFarField = 1;
    HD double tEnd() const { return (numFrames - 1) * dt; }
};

// All 29 bodies (positions only, body-major). Velocities are central differences.
struct FullEphem {
    const double3* pos = nullptr;
    int numBodies = 0;
    int numFrames = 0;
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
HD inline void frameOf(double t, double dt, int numFrames, int& i, double& frac) {
    double x = t / dt;
    double fl = floor(x);
    i = (int)fl;
    frac = x - fl;
    if (i < 0) { i = 0; frac = 0.0; }
    if (i >= numFrames - 1) {
        if (i > numFrames - 1 || frac > 0.0) { i = numFrames - 1; frac = 0.0; }
    }
}

struct NearState {
    double3 p[NB_COUNT], v[NB_COUNT];
    double3 bP, bV, aFar;
    double g[6];
};

HD inline void navSample(const NavTable& T, double t, NearState& s) {
    int i; double f;
    frameOf(t, T.dt, T.numFrames, i, f);
    const NavFrame& a = T.frames[i];
    if (f == 0.0) {
        for (int b = 0; b < T.nNear; b++) { s.p[b] = a.p[b]; s.v[b] = a.v[b]; }
        s.bP = a.bP; s.bV = a.bV; s.aFar = a.aFar;
        for (int k = 0; k < 6; k++) s.g[k] = a.g[k];
        return;
    }
    const NavFrame& c = T.frames[i + 1];
    for (int b = 0; b < T.nNear; b++) hermite(a.p[b], a.v[b], c.p[b], c.v[b], T.dt, f, s.p[b], s.v[b]);
    hermite(a.bP, a.bV, c.bP, c.bV, T.dt, f, s.bP, s.bV);
    s.aFar = (1.0 - f) * a.aFar + f * c.aFar;
    for (int k = 0; k < 6; k++) s.g[k] = (1.0 - f) * a.g[k] + f * c.g[k];
}
HD inline NearState navSample(const NavTable& T, double t) { NearState s; navSample(T, t, s); return s; }

// Position and velocity of body j of the full ephemeris at frame i (central differences).
HD inline void fullFrameState(const FullEphem& E, int j, int i, double3& p, double3& v) {
    const double3* P = E.pos + (size_t)j * E.numFrames;
    p = P[i];
    // Ends: second-order one-sided differences (the first-order ones were off by a * dt / 2, 0.03 m/s
    // for Earth at 10 s frames, 0.18 m/s at 60 s, and every route starts at frame 0).
    if (i == 0) v = (0.5 / E.dt) * (4.0 * P[1] - 3.0 * P[0] - P[2]);
    else if (i == E.numFrames - 1) v = (0.5 / E.dt) * (3.0 * P[i] - 4.0 * P[i - 1] + P[i - 2]);
    else v = (0.5 / E.dt) * (P[i + 1] - P[i - 1]);
}

HD inline void fullSample(const FullEphem& E, int j, double t, double3& p, double3& v) {
    int i; double f;
    frameOf(t, E.dt, E.numFrames, i, f);
    double3 p0, v0;
    fullFrameState(E, j, i, p0, v0);
    if (f == 0.0) { p = p0; v = v0; return; }
    double3 p1, v1;
    fullFrameState(E, j, i + 1, p1, v1);
    hermite(p0, v0, p1, v1, E.dt, f, p, v);
}

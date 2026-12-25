#pragma once
// The bodies' pull on the ship, several bodies at a time (CPU).
//
// Same numbers as the plain force model (force_model.cuh) body by body, to the last bit: every body goes
// through the same operations in the same order, only side by side in one SIMD register, and the pulls are
// then added one by one in body order. --check bodysum compares the two. A route with slingshots magnifies an
// early difference about 100 million times, so "to the last bit" matters.
//
// The bodies' states are a separate object (BodiesAt), because one RK4 step needs them at only two new
// times: stages 2 and 3 share the midpoint, and the last stage's time is the next step's first.
#include "full_ephem.cuh"
#include <memory>
#include <vector>

constexpr int kBodySlots = 32;   // 29 bodies, padded to whole SIMD registers

struct alignas(64) BodiesAt {
    double px[kBodySlots], py[kBodySlots], pz[kBodySlots];
    double vx[kBodySlots], vy[kBodySlots], vz[kBodySlots];
    double t = -1e300;           // the time they belong to
    double3 pos(int j) const { return make_double3(px[j], py[j], pz[j]); }
    double3 vel(int j) const { return make_double3(vx[j], vy[j], vz[j]); }
};

class BodySum {
public:
    // Instruction sets: 0 plain scalar code, 1 AVX2, 2 AVX-512.
    static int bestLevel();   // the widest this processor runs
    // Every body of E, with the planets' flattening that `flags` names (force_model.cuh). E's arrays must outlive this object.
    BodySum(const FullEphem& E, int flags = 0, int level = bestLevel());
    // The pulls alone, without a table: the caller fills BodiesAt itself (bodies_cpu.cpp), sample() is not used.
    BodySum(const double* mass, const double3* spin, int numBodies, int level = bestLevel());

    // The same with some bodies left out of the pull (they stay in the table, which both share).
    BodySum without(const std::vector<int>& bodies) const;

    void sample(double t, BodiesAt& b) const { sampleFn(*this, t, b); b.t = t; }
    // Pull on a ship at (r, v). tau2 (optional): the smallest r^3 / GM over the bodies, for the step rules.
    double3 accel(const BodiesAt& b, double3 r, double3 v, double* tau2 = nullptr) const { return accelFn(*this, b, r, v, tau2); }
    // One body alone (made from a FullEphem only).
    ShipState body(int j, double t) const { ShipState s; s.t = t; fullSample(full, j, t, s.r, s.v); return s; }
    FullEphem full;

    // The tables the kernels read (body_sum.cpp).
    struct alignas(64) Eight { double v[8]; };
    std::shared_ptr<Eight[]> table;              // per frame: every slot's x, then y, then z
    const double* frame(int i) const { return table[(size_t)i * 3 * (slots / 8)].v; }
    struct alignas(64) Constants {
        double gm[kBodySlots], negGm[kBodySlots], fourGm[kBodySlots];
        double sx[kBodySlots], sy[kBodySlots], sz[kBodySlots], hasSpin[kBodySlots];
        double flat[kBodySlots], kx[kBodySlots], ky[kBodySlots], kz[kBodySlots];   // 1.5 J2 GM R^2 and the pole, 0: a point
    } c = {};
    int numBodies = 0, slots = 0;                // slots: numBodies, padded
    int numFrames = 0;
    double dt = 0;
    // The flattened planets, by body.
    struct Flat { double J2 = 0, R = 0; double3 pole = { 0, 0, 0 }; } flat[kBodySlots];   // J2 = 0: a point
    int flatEnd = 0;                             // they are among the first so many

private:
    void setUp(const double* mass, const double3* spin, int level);
    void setMass(int j, double gm);
    void (*sampleFn)(const BodySum&, double, BodiesAt&) = nullptr;
    double3 (*accelFn)(const BodySum&, const BodiesAt&, double3, double3, double*) = nullptr;
};

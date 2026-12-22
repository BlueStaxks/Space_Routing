#pragma once
// The bodies' pull on the ship, several bodies at a time (CPU).
//
// Same numbers as the plain force model body by body, to the last bit: every body goes through the same
// operations in the same order, only side by side in one SIMD register, and the pulls are then added one
// by one in body order. Two force models:
//   all bodies of an ephemeris          = ShipForceFull (+ oblateJ2Accel)
//   the near bodies and the far field   = ShipForceNear (the one the GPU swarms fly in)
// --check bodysum compares both. The Titan route magnifies an early difference about 100 million times,
// so "to the last bit" matters.
//
// The bodies' states are a separate object (BodiesAt), because one RK4 step needs them at only two new
// times: stages 2 and 3 share the midpoint, and the last stage's time is the next step's first.
#include "propagator.cuh"
#include <initializer_list>
#include <memory>

constexpr int kBodySlots = 32;   // 29 bodies, padded to whole SIMD registers

struct alignas(64) BodiesAt {
    double px[kBodySlots], py[kBodySlots], pz[kBodySlots];
    double vx[kBodySlots], vy[kBodySlots], vz[kBodySlots];
    double t = -1e300;           // the time they belong to
    double3 farAt, farPull;      // the far bodies: their pull at the point farAt ...
    double farGrad[6];           // ... and its gradient there (NavFrame::g)
    double3 pos(int j) const { return make_double3(px[j], py[j], pz[j]); }
    double3 vel(int j) const { return make_double3(vx[j], vy[j], vz[j]); }
};

class BodySum {
public:
    // Instruction sets: 0 plain scalar code, 1 AVX2, 2 AVX-512.
    static int bestLevel();   // the widest this processor runs
    // Every body of E. j2Body: the body whose flattening is added (Saturn, with its pole), or -1 for none.
    // E's arrays must outlive this object.
    BodySum(const FullEphem& E, int j2Body = -1, double3 j2Pole = { 0, 0, 0 }, int level = bestLevel());
    // The near bodies of the nav table (body j is slot j) and its far field. nav must outlive this object.
    explicit BodySum(const NavTable& nav, int level = bestLevel());
    // The pulls alone, without a table: the caller fills BodiesAt itself (bodies_cpu.cpp), sample() is not used.
    BodySum(const double* mass, const double3* spin, int numBodies, int level = bestLevel());

    // The same bodies with some moons put into their planets: into[j] >= 0 gives moon j's mass to that body, which moves
    // to the centre of mass of both (-1: left as it is). It has a table of its own. mass: as given at the start.
    BodySum merged(const double* mass, const int* into) const;

    void sample(double t, BodiesAt& b) const { sampleFn(*this, t, b); if (nav.frames) sampleFar(t, b); b.t = t; }
    // Pull on a ship at (r, v). tau2 (optional): the smallest r^3 / GM over the bodies that set the step.
    double3 accel(const BodiesAt& b, double3 r, double3 v, double* tau2 = nullptr) const {
        double3 a = accelFn(*this, b, r, v, tau2);
        if (nav.frames && nav.useFarField) {
            const double3 d = r - b.farAt;
            const double* g = b.farGrad;
            a += b.farPull;
            a += make_double3(g[0] * d.x + g[1] * d.y + g[2] * d.z, g[1] * d.x + g[3] * d.y + g[4] * d.z, g[2] * d.x + g[4] * d.y + g[5] * d.z);
        }
        return a;
    }
    // Only these bodies set the step (default: all of them).
    void setStepBodies(std::initializer_list<int> ids);
    // One body alone.
    ShipState body(int j, double t) const {
        ShipState s; s.t = t;
        if (full.pos) { fullSample(full, j, t, s.r, s.v); return s; }
        BodiesAt b; sample(t, b); s.r = b.pos(j); s.v = b.vel(j); return s;
    }
    FullEphem full;

    // The tables the kernels read (body_sum.cpp).
    struct alignas(64) Eight { double v[8]; };
    std::shared_ptr<Eight[]> table;              // per frame: every slot's x, then y, then z
    const double* frame(int i) const { return table[(size_t)i * 3 * (slots / 8)].v; }
    struct alignas(64) Constants {
        double gm[kBodySlots], negGm[kBodySlots], fourGm[kBodySlots], stepGm[kBodySlots];
        double sx[kBodySlots], sy[kBodySlots], sz[kBodySlots], hasSpin[kBodySlots];
    } c = {};
    int numBodies = 0, slots = 0;                // slots: numBodies, padded
    int numFrames = 0;
    double dt = 0;
    int j2Body = -1;
    double3 j2Pole = { 0, 0, 0 };

private:
    void setUp(const double* mass, const double3* spin, int level);
    void setMass(int j, double gm);
    void sampleFar(double t, BodiesAt& b) const;
    NavTable nav;                                // frames null: no far field
    void (*sampleFn)(const BodySum&, double, BodiesAt&) = nullptr;
    double3 (*accelFn)(const BodySum&, const BodiesAt&, double3, double3, double*) = nullptr;
};

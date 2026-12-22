#pragma once
// The one force model: 1.5PN (Newton + 1PN + Lense-Thirring) pull of one body on another.
// Shared by the N-body kernel, every ship kernel and every CPU check.
#include <cuda_runtime.h>
#include "globals.h"
#include "vec3.cuh"

// Pieces of the 1.5PN pull of a source (p2, v2, mass2, spin2) on a target (p1, v1).
// Reference: IERS Conventions 2010, eq. 10.12 with beta = gamma = 1, written with
// r = target - source and v = target velocity - source velocity:
//   a_N   = -GM r / r^3
//   a_1PN =  GM/(c^2 r^3) * [ (4GM/r - v^2) r + 4 (r.v) v ]
//   a_LT  =  2G/(c^2 r^3) * [ (3/r^2) (r x v) (r.S) + (v x S) ]   (= lt1 + lt2)
// The 1e-6 Mm^2 softening is the original model's and is kept.
struct PNTerms { double3 newton, pn1, lt1, lt2; };

HD inline PNTerms relativisticTerms(double3 p1, double3 v1, double3 p2, double3 v2, double mass2, double3 spin2) {
    const double c2 = C_SPEED * C_SPEED;
    double3 r = p1 - p2;
    double3 v = v1 - v2;
    double distSqr = dot(r, r) + 1e-6;
    double invDist = 1.0 / sqrt(distSqr);
    double dist = distSqr * invDist;
    double invDist3 = invDist * invDist * invDist;
    double GM = G_CONST * mass2;

    PNTerms t;
    t.newton = (-GM * invDist3) * r;
    t.pn1 = (GM * invDist3 / c2) * ((4.0 * GM / dist - dot(v, v)) * r + (4.0 * dot(r, v)) * v);
    if (spin2.x != 0.0 || spin2.y != 0.0 || spin2.z != 0.0) {
        double LT = (2.0 * G_CONST / c2) * invDist3;
        t.lt1 = (LT * 3.0 * dot(r, spin2) / distSqr) * cross(r, v);
        t.lt2 = LT * cross(v, spin2);
    } else {
        t.lt1 = make_double3(0, 0, 0);
        t.lt2 = make_double3(0, 0, 0);
    }
    return t;
}

HD inline double3 calculateRelativisticAccel(double3 p1, double3 v1, double3 p2, double3 v2, double mass2, double3 spin2) {
    PNTerms t = relativisticTerms(p1, v1, p2, v2, mass2, spin2);
    return t.newton + t.pn1 + t.lt1 + t.lt2;
}

// Saturn's flattening, J2 term only (approximation: no higher zonal terms, no other planet's flattening).
// J2 = 16290.573e-6 at reference radius 60330 km: Iess et al. 2019, Science 364, eaat2965 (Cassini Grand
// Finale gravity field). Pull on a body at r = body - Saturn, pole unit vector k (Saturn's spin axis):
//   a = (3 J2 GM R^2 / (2 r^5)) * [ (5 z^2 / r^2 - 1) r - 2 z k ],   z = r . k
// Saturn feels the equal and opposite force (mass-weighted).
#define SATURN_ID 6
constexpr double SATURN_J2 = 16290.573e-6;
constexpr double SATURN_J2_R = 60.330;          // Mm
HD inline double3 oblateJ2Accel(double3 r, double3 k, double GM, double J2, double R) {
    double r2 = dot(r, r), rr = sqrt(r2);
    double z = dot(r, k);
    double f = 1.5 * J2 * GM * R * R / (r2 * r2 * rr);
    return f * ((5.0 * z * z / r2 - 1.0) * r - (2.0 * z) * k);
}

// The original code's signs (before 2026-12-15): 1PN bracket and first Lense-Thirring term flipped.
// Kept ONLY so --check mercury can show the difference. Nothing else may call it.
HD inline double3 calculateRelativisticAccelOldSign(double3 p1, double3 v1, double3 p2, double3 v2, double mass2, double3 spin2) {
    PNTerms t = relativisticTerms(p1, v1, p2, v2, mass2, spin2);
    return t.newton - t.pn1 - t.lt1 + t.lt2;
}

#include "nav_table.cuh"

// ---------------------------------------------------------------------------
// The force models a ship flies in. Both use calculateRelativisticAccel; they differ only in which bodies
// are summed. Each has the type Bodies (what it needs to know about the bodies at one time), sample(t, bodies)
// to look them up, and accel(bodies, r, v), the pull on a ship there. An RK4 step needs the bodies at only two
// new times, and the sums over them are most of the work.
// ---------------------------------------------------------------------------

// Near/far split: the nav table's near bodies exact (Moon trip: Sun, Earth, Moon; Mars trip: also
// Mars, Venus, Jupiter, Saturn, Mercury); the others as aFar + GFar (x - B).
struct ShipForceNear {
    NavTable nav;
    typedef NearState Bodies;
    HD void sample(double t, NearState& s) const { navSample(nav, t, s); }
    HD double3 accel(const NearState& s, double3 r, double3 v) const {
        double3 a = make_double3(0, 0, 0);
        for (int b = 0; b < nav.nNear; b++)
            a += calculateRelativisticAccel(r, v, s.p[b], s.v[b], nav.mass[b], nav.spin[b]);
        if (nav.useFarField) {
            double3 d = r - s.bP;
            a += s.aFar;
            a += make_double3(s.g[0] * d.x + s.g[1] * d.y + s.g[2] * d.z,
                              s.g[1] * d.x + s.g[3] * d.y + s.g[4] * d.z,
                              s.g[2] * d.x + s.g[4] * d.y + s.g[5] * d.z);
        }
        return a;
    }
};

// Every body of the ephemeris, exact: what the near/far split is checked against.
struct ShipForceFull {
    NavTable nav;     // for the step rule and events
    FullEphem full;
    struct Bodies : NearState { double t; };
    HD void sample(double t, Bodies& s) const { navSample(nav, t, s); s.t = t; }
    HD double3 accel(const Bodies& s, double3 r, double3 v) const {
        double3 a = make_double3(0, 0, 0);
        for (int j = 0; j < full.numBodies; j++) {
            double3 p, w;
            fullSample(full, j, s.t, p, w);
            a += calculateRelativisticAccel(r, v, p, w, full.mass[j], full.spin[j]);
        }
        return a;
    }
};

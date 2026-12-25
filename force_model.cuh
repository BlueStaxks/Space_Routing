#pragma once
// The one force model: 1.5PN (Newton + 1PN + Lense-Thirring) pull of one body on another.
// Shared by the N-body kernel (nbody.cu) and the checks; body_sum.cpp is the same several bodies at a time.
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

// The flattening of the planets that turn fast: the J2 term only (approximation: no higher terms). J2 belongs to its reference
// radius R.
//   Earth    EGM2008 (Pavlis et al. 2012)
//   Mars     MRO110B2 (Konopliv et al. 2011), normalized C20 = -8.750219729e-4
//   Jupiter  Juno (Durante et al. 2020)
//   Saturn   Cassini Grand Finale (Iess et al. 2019, Science 364, eaat2965)
//   Uranus   ring occultations (French et al. 2024)
//   Neptune  regular moons (Brozovic et al. 2020)
struct Flattened { int body; double J2, R; };   // R in Mm
constexpr int kFlattened = 6;
HD constexpr Flattened flattened(int k) {
    return k == 0 ? Flattened{ 3, 1082.6262e-6, 6.3781363 } : k == 1 ? Flattened{ 4, 1956.6086e-6, 3.396 } : k == 2 ? Flattened{ 5, 14696.5735e-6, 71.492 }
         : k == 3 ? Flattened{ 6, 16290.573e-6, 60.330 } : k == 4 ? Flattened{ 7, 3510.561e-6, 25.559 } : Flattened{ 8, 3409.138e-6, 25.225 };
}
// physicsFlags of the bodies files.
constexpr int kSaturnFlat = 1;                  // Saturn's flattening alone (files before 2026-12-25)
constexpr int kAllFlat = 2;                     // that of all six
HD constexpr bool isFlat(int flags, int k) { return (flags & kAllFlat) || ((flags & kSaturnFlat) && flattened(k).body == 6); }

// Pull on a body at r = body - planet, pole unit vector k (the planet's spin axis):
//   a = (3 J2 GM R^2 / (2 r^5)) * [ (5 z^2 / r^2 - 1) r - 2 z k ],   z = r . k
// The planet feels the equal and opposite force (mass-weighted).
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

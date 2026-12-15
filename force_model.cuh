#pragma once
// The one force model: 1.5PN (Newton + 1PN + Lense-Thirring) pull of one body on another.
// Shared by the N-body kernel, every ship kernel and every CPU check.
#include <cuda_runtime.h>
#include "globals.h"

#ifdef __CUDACC__
#define HD __host__ __device__
#else
#define HD
#endif

// p1, v1: target (being pulled). p2, v2: source (doing the pulling), mass2, spin2.
HD inline double3 calculateRelativisticAccel(
    double3 p1, double3 v1,
    double3 p2, double3 v2,
    double mass2, double3 spin2
) {
    double c2 = C_SPEED * C_SPEED;

    double dx = p2.x - p1.x;
    double dy = p2.y - p1.y;
    double dz = p2.z - p1.z;
    double distSqr = dx * dx + dy * dy + dz * dz + 1e-6;
    double invDist = 1.0 / sqrt(distSqr);
    double r = distSqr * invDist;

    double3 dv = make_double3(v1.x - v2.x, v1.y - v2.y, v1.z - v2.z);
    double v2_mag = dv.x * dv.x + dv.y * dv.y + dv.z * dv.z;
    double dot_dx_dv = dx * dv.x + dy * dv.y + dz * dv.z;

    double GM = G_CONST * mass2;
    double newtonian_scalar = GM / (distSqr * r);

    // --- 1PN GR Correction ---
    double term1 = (4.0 * GM / r) - v2_mag;
    double term2 = 4.0 * dot_dx_dv;
    double a_PN_x = (term1 * dx + term2 * dv.x) / c2;
    double a_PN_y = (term1 * dy + term2 * dv.y) / c2;
    double a_PN_z = (term1 * dz + term2 * dv.z) / c2;

    double3 accel;
    accel.x = newtonian_scalar * (dx + a_PN_x);
    accel.y = newtonian_scalar * (dy + a_PN_y);
    accel.z = newtonian_scalar * (dz + a_PN_z);

    // --- 1.5PN Lense-Thirring (Frame-Dragging) ---
    if (spin2.x != 0.0 || spin2.y != 0.0 || spin2.z != 0.0) {
        double dot_R_S = dx * spin2.x + dy * spin2.y + dz * spin2.z;
        double3 v_cross_R = make_double3(dv.y * dz - dv.z * dy, dv.z * dx - dv.x * dz, dv.x * dy - dv.y * dx);
        double3 v_cross_S = make_double3(dv.y * spin2.z - dv.z * spin2.y, dv.z * spin2.x - dv.x * spin2.z, dv.x * spin2.y - dv.y * spin2.x);

        double LT_scalar = (2.0 * G_CONST) / (c2 * r * distSqr);
        double term3 = 3.0 * dot_R_S / distSqr;

        accel.x += LT_scalar * (term3 * v_cross_R.x + v_cross_S.x);
        accel.y += LT_scalar * (term3 * v_cross_R.y + v_cross_S.y);
        accel.z += LT_scalar * (term3 * v_cross_R.z + v_cross_S.z);
    }

    return accel;
}

// Full 29-body sum on a ship, with body velocities by backward difference (legacy, Euler era).
HD inline double3 shipAccelFullSumLegacy(const double3* history, int frame, double dt,
                                          const double* mass, const double3* spin,
                                          double3 pos, double3 vel) {
    double3 accel = make_double3(0.0, 0.0, 0.0);
    for (int j = 0; j < NUM_BODIES; j++) {
        double3 bodyPos = history[j * HISTORY_FRAMES + frame];
        double3 bodyPrev = (frame > 0) ? history[j * HISTORY_FRAMES + frame - 1] : bodyPos;
        double3 bodyVel = make_double3((bodyPos.x - bodyPrev.x) / dt,
            (bodyPos.y - bodyPrev.y) / dt,
            (bodyPos.z - bodyPrev.z) / dt);

        double3 bodyAccel = calculateRelativisticAccel(pos, vel, bodyPos, bodyVel, mass[j], spin[j]);

        accel.x += bodyAccel.x;
        accel.y += bodyAccel.y;
        accel.z += bodyAccel.z;
    }
    return accel;
}

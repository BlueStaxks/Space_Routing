#pragma once
// The one ship integration step. (Step 1 of the refactor: still the legacy semi-implicit Euler.)
#include "force_model.cuh"

// Semi-implicit Euler: velocity first, then position with the new velocity.
HD inline void legacyEulerStep(double3& pos, double3& vel, double3 accel, double dt) {
    vel.x += accel.x * dt;
    vel.y += accel.y * dt;
    vel.z += accel.z * dt;
    pos.x += vel.x * dt; pos.y += vel.y * dt; pos.z += vel.z * dt;
}

// One full legacy ship step at a stored frame: 29-body force, thrust (thrustAccel = 0 when the engine is off), Euler update.
HD inline void legacyShipStep(const double3* history, int frame, double dt,
                              const double* mass, const double3* spin,
                              double3& pos, double3& vel, double3 thrustDir, double thrustAccel) {
    double3 accel = shipAccelFullSumLegacy(history, frame, dt, mass, spin, pos, vel);
    accel.x += thrustDir.x * thrustAccel;
    accel.y += thrustDir.y * thrustAccel;
    accel.z += thrustDir.z * thrustAccel;
    legacyEulerStep(pos, vel, accel, dt);
}

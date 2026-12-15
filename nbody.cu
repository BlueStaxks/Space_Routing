// Live solar-system N-body kernel (produces the ephemeris).
#include "nbody.cuh"
#include "force_model.cuh"
#include <device_launch_parameters.h>

// =====================================================================
// MAIN: N-Body Physics Kernel
// =====================================================================
__global__ void physicsKernel(double3* pos, double3* vel, double* mass, double3* spin, double3* history, int historyHead, int numBodies, double dt, int subSteps) {
    int i = threadIdx.x;

    // Safety check (assuming exactly 1 block of NUM_BODIES threads)
    if (i >= NUM_BODIES) return;

    // SoA Shared Memory Allocation
    __shared__ double s_posX[NUM_BODIES]; __shared__ double s_posY[NUM_BODIES]; __shared__ double s_posZ[NUM_BODIES];
    __shared__ double s_velX[NUM_BODIES]; __shared__ double s_velY[NUM_BODIES]; __shared__ double s_velZ[NUM_BODIES];
    __shared__ double s_spinX[NUM_BODIES]; __shared__ double s_spinY[NUM_BODIES]; __shared__ double s_spinZ[NUM_BODIES];
    __shared__ double s_mass[NUM_BODIES];

    // Load global state into shared memory
    s_posX[i] = pos[i].x; s_posY[i] = pos[i].y; s_posZ[i] = pos[i].z;
    s_velX[i] = vel[i].x; s_velY[i] = vel[i].y; s_velZ[i] = vel[i].z;
    s_spinX[i] = spin[i].x; s_spinY[i] = spin[i].y; s_spinZ[i] = spin[i].z;
    s_mass[i] = mass[i];
    __syncthreads();

    for (int step = 0; step < subSteps; step++) {

        // Construct current body's state vectors
        double3 p1 = make_double3(s_posX[i], s_posY[i], s_posZ[i]);
        double3 v1 = make_double3(s_velX[i], s_velY[i], s_velZ[i]);

        // ==========================================
        // STEP 1: Calculate Acceleration (a_n)
        // ==========================================
        double3 accel = make_double3(0.0, 0.0, 0.0);

#pragma unroll
        for (int j = 0; j < NUM_BODIES; j++) {
            if (i == j) continue;

            double3 p2 = make_double3(s_posX[j], s_posY[j], s_posZ[j]);
            double3 v2 = make_double3(s_velX[j], s_velY[j], s_velZ[j]);
            double3 spin2 = make_double3(s_spinX[j], s_spinY[j], s_spinZ[j]);

            double3 bodyAccel = calculateRelativisticAccel(p1, v1, p2, v2, s_mass[j], spin2);

            accel.x += bodyAccel.x;
            accel.y += bodyAccel.y;
            accel.z += bodyAccel.z;
        }

        // ==========================================
        // STEP 2 & 3: Position, Half-Velocity, & Predictor
        // ==========================================
        // Store half-velocity in fast local thread registers
        double3 v_half = make_double3(
            s_velX[i] + 0.5 * accel.x * dt,
            s_velY[i] + 0.5 * accel.y * dt,
            s_velZ[i] + 0.5 * accel.z * dt
        );

        // Update shared position to full step (r_n+1)
        s_posX[i] += s_velX[i] * dt + 0.5 * accel.x * dt * dt;
        s_posY[i] += s_velY[i] * dt + 0.5 * accel.y * dt * dt;
        s_posZ[i] += s_velZ[i] * dt + 0.5 * accel.z * dt * dt;

        // Calculate predicted full-step velocity and overwrite shared memory
        s_velX[i] = v_half.x + 0.5 * accel.x * dt;
        s_velY[i] = v_half.y + 0.5 * accel.y * dt;
        s_velZ[i] = v_half.z + 0.5 * accel.z * dt;

        // Synchronize so all threads can see the predicted positions/velocities
        __syncthreads();

        // Update current body's state vectors for the next calculation
        p1 = make_double3(s_posX[i], s_posY[i], s_posZ[i]);
        v1 = make_double3(s_velX[i], s_velY[i], s_velZ[i]); // Now holds PREDICTED velocities

        // ==========================================
        // STEP 4: Recalculate Acceleration (a_n+1)
        // ==========================================
        double3 accelNext = make_double3(0.0, 0.0, 0.0);

#pragma unroll
        for (int j = 0; j < NUM_BODIES; j++) {
            if (i == j) continue;

            double3 p2 = make_double3(s_posX[j], s_posY[j], s_posZ[j]);
            double3 v2 = make_double3(s_velX[j], s_velY[j], s_velZ[j]);
            double3 spin2 = make_double3(s_spinX[j], s_spinY[j], s_spinZ[j]);

            double3 bodyAccel = calculateRelativisticAccel(p1, v1, p2, v2, s_mass[j], spin2);

            accelNext.x += bodyAccel.x;
            accelNext.y += bodyAccel.y;
            accelNext.z += bodyAccel.z;
        }

        // ==========================================
        // STEP 5: Complete Velocity Corrector
        // ==========================================
        // Pull v_half from registers and apply the final corrected acceleration
        s_velX[i] = v_half.x + 0.5 * accelNext.x * dt;
        s_velY[i] = v_half.y + 0.5 * accelNext.y * dt;
        s_velZ[i] = v_half.z + 0.5 * accelNext.z * dt;

        int currentWriteIdx = (historyHead + step) % HISTORY_FRAMES;
        history[i * HISTORY_FRAMES + currentWriteIdx] = make_double3(s_posX[i], s_posY[i], s_posZ[i]);

        __syncthreads();
    }

    // Write final integrated state back to global memory
    pos[i] = make_double3(s_posX[i], s_posY[i], s_posZ[i]);
    vel[i] = make_double3(s_velX[i], s_velY[i], s_velZ[i]);
}

void physicsWorker(double3* d_pos, double3* d_vel, double* d_mass, double3* d_spin, double3* d_history,
    int numBodies, double dt, int stepsPerFrame) {

    int localHistoryHead = 0;
    while (simulationRunning) {
        // Launch the kernel, now passing d_spin for General Relativity
        physicsKernel << <1, numBodies >> > (d_pos, d_vel, d_mass, d_spin, d_history,
            localHistoryHead, numBodies, dt, stepsPerFrame);

        localHistoryHead = (localHistoryHead + stepsPerFrame) % HISTORY_FRAMES;
        sharedHistoryHead.store(localHistoryHead);

        // Track time progress
        totalSteps.fetch_add(stepsPerFrame);

        cudaDeviceSynchronize();
    }
}


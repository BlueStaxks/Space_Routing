#include "compute.cuh"
#include "globals.h"
#include "data_io.h"
#include <device_launch_parameters.h>
#include <cuda_gl_interop.h>

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"
#include <vector>
#include <cstdint>
#include <chrono>
#include <string>

void exportPorkchopPlot(double* d_heatmapDistances, int totalSims, const char* filename) {
    int gridDim = round(sqrt((double)totalSims));

    // Pull the massive distance array back to the CPU
    std::vector<double> h_distances(totalSims);
    cudaMemcpy(h_distances.data(), d_heatmapDistances, totalSims * sizeof(double), cudaMemcpyDeviceToHost);

    // Create an image buffer (3 channels: R, G, B)
    std::vector<uint8_t> image(gridDim * gridDim * 3);

    for (int y = 0; y < gridDim; y++) {
        for (int x = 0; x < gridDim; x++) {
            // Note: y_idx is velAngle (Y-axis), p_idx is posAngle (X-axis)
            int idx = y * gridDim + x;
            double dM = h_distances[idx];

            int pixelOffset = (y * gridDim + x) * 3;

            if (dM >= 66.0) {
                // FAILED / PRUNED: Paint it White
                image[pixelOffset + 0] = 255; // R
                image[pixelOffset + 1] = 255; // G
                image[pixelOffset + 2] = 255; // B
            }
            else {
                // SURVIVOR: Gradient from Green (66 Mm) to Red (0 Mm)
                // Ratio goes from 0.0 (perfect hit) to 1.0 (barely survived)
                float ratio = (float)(dM / 66.0);

                image[pixelOffset + 0] = (uint8_t)((1.0f - ratio) * 255); // Red gets stronger as distance drops
                image[pixelOffset + 1] = (uint8_t)(ratio * 255);          // Green gets stronger as distance rises
                image[pixelOffset + 2] = 0;                               // Blue is 0
            }
        }
    }

    // Write out the PNG
    stbi_write_png(filename, gridDim, gridDim, 3, image.data(), gridDim * 3);
    printf("--> Porkchop Plot saved to %s (%dx%d resolution)\n", filename, gridDim, gridDim);
}

// =====================================================================
// HELPER: 1.5PN Relativistic Acceleration
// =====================================================================
__device__ double3 calculateRelativisticAccel(
    double3 p1, double3 v1,           // Target Body (being pulled)
    double3 p2, double3 v2,           // Source Body (doing the pulling)
    double mass2, double3 spin2       // Source Body Mass and Spin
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

__global__ void observationKernel(float4* vbo, double3* history, double* radius, int currentFrame, int numBodies, double dt, double3 camPos) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= numBodies) return;

    // Start with an initial guess: 0 delay
    double lightTravelTime = 0.0;
    double3 observedPos;

    // Iteratively refine the light travel time
    // 3 iterations is the standard for high-precision space sims (e.g., Celestia/Elite)
    for (int iter = 0; iter < 3; iter++) {
        int framesBack = (int)(lightTravelTime / dt);
        if (framesBack >= HISTORY_FRAMES) framesBack = HISTORY_FRAMES - 1;

        int targetFrame = currentFrame - framesBack;
        if (targetFrame < 0) targetFrame += HISTORY_FRAMES;

        // Get the position of the planet at that specific past frame
        observedPos = history[i * HISTORY_FRAMES + targetFrame];

        // Calculate the distance from that PAST position to the CURRENT camera
        double dx = observedPos.x - camPos.x;
        double dy = observedPos.y - camPos.y;
        double dz = observedPos.z - camPos.z;
        double distToCam = sqrt(dx * dx + dy * dy + dz * dz);

        // Update the travel time for the next iteration
        lightTravelTime = distToCam / C_SPEED;
    }

    // Final observed position sent to OpenGL
    vbo[i] = make_float4((float)observedPos.x, (float)observedPos.y, (float)observedPos.z, (float)radius[i]);
}

__global__ void updateSwarmVboKernel(float4* swarmVbo, double3* swarmHistory, const double3* history, int totalFrames, int pointsPerPath, int trailFocusID) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= 128) return;

    int vboOffset = tid * pointsPerPath;
    int ptIdx = 0;

    // --- NEW: COLOR ASSIGNMENT ---
    // tid % 8 gives 0-7. We add 1 to get 1-8 (Mercury through Neptune colors).
    // We avoid 0 (Sun) because its shader glows bright yellow and hides the other dots!
    float colorID = (float)((tid % 8) + 1);

    for (int f = 0; f < totalFrames; f += 100) {
        double3 p = swarmHistory[tid * totalFrames + f];

        double3 focusPos = make_double3(0.0, 0.0, 0.0);
        if (trailFocusID >= 0 && trailFocusID < 29) {
            focusPos = history[trailFocusID * HISTORY_FRAMES + f];
        }

        // Pass the colorID instead of the hardcoded 4.0f
        swarmVbo[vboOffset + ptIdx] = make_float4((float)(p.x - focusPos.x), (float)(p.y - focusPos.y), (float)(p.z - focusPos.z), colorID);
        ptIdx++;
    }
}

__global__ void updateTrailKernel(float4* trailVbo, double3* history, int currentFrame, int trailHead, int numBodies, int maxTrailLength, int trailFocusID) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= numBodies) return;

    // 1. Get the target planet's position at this frame
    double3 myPos = history[i * HISTORY_FRAMES + currentFrame];

    // 2. Get the Focus Planet's position at this EXACT SAME frame
    double3 focusPos = make_double3(0.0, 0.0, 0.0);
    if (trailFocusID >= 0 && trailFocusID < numBodies) {
        focusPos = history[trailFocusID * HISTORY_FRAMES + currentFrame];
    }

    // 3. Calculate and store the RELATIVE position (Planet - FocusPlanet)
    float relX = (float)(myPos.x - focusPos.x);
    float relY = (float)(myPos.y - focusPos.y);
    float relZ = (float)(myPos.z - focusPos.z);

    trailVbo[i * maxTrailLength + trailHead] = make_float4(relX, relY, relZ, (float)i);
}

__global__ void updateShipTrailKernel(float4* shipTrailVbo, double3* shipHistory, double3* planetHistory, int currentFrame, int trailHead, int maxTrailLength, int trailFocusID) {
    // 1. Get Ship Position
    double3 myPos = shipHistory[currentFrame];

    // 2. Get Focus Planet Position
    double3 focusPos = make_double3(0.0, 0.0, 0.0);
    if (trailFocusID >= 0) {
        focusPos = planetHistory[trailFocusID * HISTORY_FRAMES + currentFrame];
    }

    // 3. Calculate Relative Position
    float relX = (float)(myPos.x - focusPos.x);
    float relY = (float)(myPos.y - focusPos.y);
    float relZ = (float)(myPos.z - focusPos.z);

    // 4. Store in trail buffer (Body ID 4.0f makes it Mars-Red so it stands out!)
    shipTrailVbo[trailHead] = make_float4(relX, relY, relZ, 4.0f);
}

// --- PHASE 1: TRANS-LUNAR INJECTION (TLI) SEARCH ---
__global__ void phase1TLI_Kernel(
    const double3* history, const double* mass, const double3* spin, const double* radius,
    int totalFrames, double dt,
    double3 initialPos, double3 initialVel, double engineAccel,
    double3 planeU, double3 planeV,
    double minPosAngle, double maxPosAngle,
    double minVelAngle, double maxVelAngle,
    int searchMode, int numCoarseSurvivors,                   // <--- NEW: Mode control
    const double* coarsePitchIn, const double* coarseYawIn,   // <--- NEW: Seed points for Fine search
    int* survivorCount, double* survivorPitch, double* survivorYaw,
    double3* swarmHistory, int batchOffset, double* heatmapDistances, int totalSims
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int globalTid = batchOffset + tid;
    if (globalTid >= totalSims) return;

    double posAngle = 0.0;
    double velAngle = 0.0;

    // ==========================================
    // GRID MAPPING LOGIC
    // ==========================================
    if (searchMode == 0) {
        // MODE 0: Standard Coarse Screen-Space Grid
        int gridDim1D = round(sqrt((double)totalSims));
        int p_idx = globalTid % gridDim1D;
        int y_idx = globalTid / gridDim1D;

        posAngle = minPosAngle + (maxPosAngle - minPosAngle) * ((double)p_idx / (double)max(1, gridDim1D - 1));
        velAngle = minVelAngle + (maxVelAngle - minVelAngle) * ((double)y_idx / (double)max(1, gridDim1D - 1));
    }
    else {
        // MODE 1: Micro-Grid Refinement (100% efficiency)
        int threadsPerSurvivor = totalSims / numCoarseSurvivors;
        int survivorIdx = globalTid / threadsPerSurvivor;
        int localIdx = globalTid % threadsPerSurvivor;

        if (survivorIdx >= numCoarseSurvivors) return;

        // 1. Get the base coordinate of the Coarse Survivor (The colored pixel)
        double baseP = coarsePitchIn[survivorIdx];
        double baseY = coarseYawIn[survivorIdx];

        // 2. Explode a tiny NxN grid around this specific pixel
        int microGridDim = round(sqrt((double)threadsPerSurvivor));
        int mx = localIdx % microGridDim;
        int my = localIdx / microGridDim;

        // --- NEW: DYNAMIC MICRO-WIDTH ---
        // Calculate the Coarse grid resolution to ensure we cover the gaps!
        int coarseGridDim = round(sqrt((double)totalSims));
        double coarseGapP = (maxPosAngle - minPosAngle) / (double)max(1, coarseGridDim - 1);
        double coarseGapY = (maxVelAngle - minVelAngle) / (double)max(1, coarseGridDim - 1);

        // Take the larger gap, and multiply by 1.5 to guarantee overlap between adjacent micro-grids
        double microWidth = max(coarseGapP, coarseGapY) * 1.5;

        double deltaP = -(microWidth / 2.0) + microWidth * ((double)mx / (double)max(1, microGridDim - 1));
        double deltaY = -(microWidth / 2.0) + microWidth * ((double)my / (double)max(1, microGridDim - 1));

        posAngle = baseP + deltaP;
        velAngle = baseY + deltaY;
    }

    double R_parking = 6.556;

    // The radial direction (pointing from Earth out to the ship)
    double3 radial = make_double3(
        cos(posAngle) * planeU.x + sin(posAngle) * planeV.x,
        cos(posAngle) * planeU.y + sin(posAngle) * planeV.y,
        cos(posAngle) * planeU.z + sin(posAngle) * planeV.z
    );

    double3 relPos = make_double3(radial.x * R_parking, radial.y * R_parking, radial.z * R_parking);
    double3 pos = make_double3(initialPos.x + relPos.x, initialPos.y + relPos.y, initialPos.z + relPos.z);

    // ==========================================
    // 2. CONSTRUCT THE LOCAL TANGENT PLANE
    // ==========================================

    // Tangent 1: Prograde vector (90 degrees / pi/2 ahead of radial in the UV plane)
    // Mathematically, cos(x + pi/2) = -sin(x), and sin(x + pi/2) = cos(x)
    double3 t1 = make_double3(
        -sin(posAngle) * planeU.x + cos(posAngle) * planeV.x,
        -sin(posAngle) * planeU.y + cos(posAngle) * planeV.y,
        -sin(posAngle) * planeU.z + cos(posAngle) * planeV.z
    );

    // Tangent 2: Normal vector (Out-of-plane direction)
    // This is the cross product of planeU and planeV
    double3 t2 = make_double3(
        planeU.y * planeV.z - planeU.z * planeV.y,
        planeU.z * planeV.x - planeU.x * planeV.z,
        planeU.x * planeV.y - planeU.y * planeV.x
    );

    // ==========================================
    // 3. EXECUTE THE 360 TANGENT SEARCH
    // ==========================================

    // The burn direction is now a circle mapped purely onto the t1/t2 tangent plane!
    double3 burnDir = make_double3(
        cos(velAngle) * t1.x + sin(velAngle) * t2.x,
        cos(velAngle) * t1.y + sin(velAngle) * t2.y,
        cos(velAngle) * t1.z + sin(velAngle) * t2.z
    );

    double3 vel = initialVel;
    vel.x += burnDir.x * 0.007797;
    vel.y += burnDir.y * 0.007797;
    vel.z += burnDir.z * 0.007797;

    double min_dM = 1e9;
    bool crashed = false;

    // Dynamic Swarm Sampling (Works with any totalSims)
    int swarmIndex = -1;
    int swarmStep = max(1, totalSims / SWARM_SIZE);

    if (globalTid % swarmStep == 0) {
        int tempIdx = globalTid / swarmStep;
        if (tempIdx < SWARM_SIZE) {
            swarmIndex = tempIdx;
        }
    }

    for (int frame = 0; frame < totalFrames; frame++) {
        // --- 1. Earth/Moon Reference Data ---
        double3 earthPos = history[3 * HISTORY_FRAMES + frame];
        double3 moonPos = history[9 * HISTORY_FRAMES + frame];

        double3 earthPrev = (frame > 0) ? history[3 * HISTORY_FRAMES + frame - 1] : earthPos;
        double3 earthVel = make_double3((earthPos.x - earthPrev.x) / dt,
            (earthPos.y - earthPrev.y) / dt,
            (earthPos.z - earthPrev.z) / dt);

        double dxE = earthPos.x - pos.x; double dyE = earthPos.y - pos.y; double dzE = earthPos.z - pos.z;
        double dxM = moonPos.x - pos.x;  double dyM = moonPos.y - pos.y;  double dzM = moonPos.z - pos.z;

        double rE = sqrt(dxE * dxE + dyE * dyE + dzE * dzE);
        double dM = sqrt(dxM * dxM + dyM * dyM + dzM * dzM);

        if (dM < min_dM) min_dM = dM;

        // Visual Thread Recording
        if (swarmIndex >= 0 && swarmIndex < SWARM_SIZE) {
            swarmHistory[swarmIndex * totalFrames + frame] = pos;
        }

        // Earth Crash Check
        if (rE < 6.371) {
            crashed = true;
        }

        if (!crashed) {
            // --- 2. Full 1.5PN 29-Body Gravity Integration ---
            double3 accel = make_double3(0.0, 0.0, 0.0);

            for (int j = 0; j < NUM_BODIES; j++) {
                double3 bodyPos = history[j * HISTORY_FRAMES + frame];
                double3 bodyPrev = (frame > 0) ? history[j * HISTORY_FRAMES + frame - 1] : bodyPos;
                double3 bodyVel = make_double3((bodyPos.x - bodyPrev.x) / dt,
                    (bodyPos.y - bodyPrev.y) / dt,
                    (bodyPos.z - bodyPrev.z) / dt);

                double3 bodyAccel = calculateRelativisticAccel(
                    pos, vel,               // Spaceship state
                    bodyPos, bodyVel,       // Planet state
                    mass[j], spin[j]        // Planet properties
                );

                accel.x += bodyAccel.x;
                accel.y += bodyAccel.y;
                accel.z += bodyAccel.z;
            }

            // --- 3. Apply Engine Thrust ---
            if (frame * dt <= 300.0) {
                accel.x += burnDir.x * engineAccel;
                accel.y += burnDir.y * engineAccel;
                accel.z += burnDir.z * engineAccel;
            }

            // Integrate Velocity and Position
            vel.x += accel.x * dt;
            vel.y += accel.y * dt;
            vel.z += accel.z * dt;
            pos.x += vel.x * dt; pos.y += vel.y * dt; pos.z += vel.z * dt;
        }

        // ==========================================
        // 4. AGGRESSIVE PRUNING (Includes Swarms)
        // ==========================================
        bool pruned = false;

        // Only evaluate pruning if it hasn't succeeded yet
        if (!crashed && min_dM > 66.0) {
            double3 v_rel = make_double3(vel.x - earthVel.x, vel.y - earthVel.y, vel.z - earthVel.z);

            // Rule 1: Energy Check (Immediately after burn completes)
            if (frame == 31) {
                double v2_rel = v_rel.x * v_rel.x + v_rel.y * v_rel.y + v_rel.z * v_rel.z;
                double mu_E = G_CONST * mass[3];
                double specific_energy = (v2_rel / 2.0) - (mu_E / rE);

                if (specific_energy < 0.0) {
                    double apogee_estimate = (-mu_E / specific_energy) - rE;
                    // Moon is ~384 Mm away. If max altitude is < 300 Mm, it's impossible to reach.
                    if (apogee_estimate < 300.0) pruned = true;
                }
            }
            // Rule 2 & 3: Post-burn flight trajectory checks
            else if (frame > 31) {
                double r_dot_v = (-dxE * v_rel.x) + (-dyE * v_rel.y) + (-dzE * v_rel.z);

                if (r_dot_v < 0.0 && rE > 50.0) {
                    // Rule 2: Reached apogee and is falling back to Earth. 
                    pruned = true;
                }
                else if (rE > 450.0) {
                    // Rule 3: Flew past the Moon's orbit and into deep space.
                    pruned = true;
                }
            }
        }

        // --- TERMINATION HANDLER ---
        if (pruned || crashed) {
            crashed = true; // Ensure it fails the final survivor check

            // Cleanly pad the visual thread with NaNs so OpenGL stops drawing the line
            if (swarmIndex >= 0 && swarmIndex < SWARM_SIZE) {
                for (int pad = frame + 1; pad < totalFrames; pad++) {
                    swarmHistory[swarmIndex * totalFrames + pad] = make_double3(nan(""), nan(""), nan(""));
                }
            }
            break; // Kill the thread to save GPU time
        }
    }

    // --- HEATMAP RECORDER ---
    // Save the final distance for EVERY thread (1e9 if crashed/pruned)
    // The fine pass passes no heatmap (NULL); writing to it crashed the old code.
    if (heatmapDistances) heatmapDistances[globalTid] = crashed ? 1e9 : min_dM;

    if (!crashed && min_dM < 66.0) {
        int idx = atomicAdd(survivorCount, 1);
        if (idx < SURVIVOR_CAP) {
            survivorPitch[idx] = posAngle; // Store mapped parameter!
            survivorYaw[idx] = velAngle;
        }
    }
}

// --- PHASE 2: LUNAR ORBIT INSERTION (LOI) DYNAMIC BUBBLES ---
__global__ void phase2LOI_Kernel(
    const double3* history, // <--- ADDED MASS & SPIN
    int totalFrames, double dt,
    double3 initialPos, double3 initialVel, double engineAccel,
    int numSurvivors, int threadsPerSurvivor,
    const double* survivorPitch, const double* survivorYaw,
    double* bestMissDist, double* bestPitch, double* bestYaw,
    int* bestBurnFrame, double* bestBurnDirPitch, double* bestBurnDirYaw,
    int batchOffset // <--- NEW PARAMETER
) {
    // Add the offset to the global ID
    int globalTid = batchOffset + blockIdx.x * blockDim.x + threadIdx.x;

    if (globalTid >= numSurvivors * threadsPerSurvivor) return;

    // Map the global thread ID back to a specific survivor and a local task
    int survivorIdx = globalTid / threadsPerSurvivor;
    int localTid = globalTid % threadsPerSurvivor;

    // --- DYNAMIC BUBBLE CONSTRUCTION ---
    // We lock the bubble to a high-density 512-direction sphere
    int NUM_DIRS = 512;
    int dirIdx = localTid % NUM_DIRS;
    int shellIdx = localTid / NUM_DIRS;
    int totalShells = threadsPerSurvivor / NUM_DIRS;

    // Failsafe just in case you somehow get hundreds of thousands of survivors
    if (totalShells == 0) { totalShells = 1; NUM_DIRS = threadsPerSurvivor; }

    // Denser spherical distribution mapping (16 vertical slices, 32 horizontal)
    int numPitch = 16;
    int numYaw = NUM_DIRS / numPitch;
    double bPitch = -1.5708 + 3.14159 * ((dirIdx % numPitch) / (double)max(1, numPitch - 1));
    double bYaw = 6.28318 * ((dirIdx / numPitch) / (double)max(1, numYaw));
    double3 burnDir = make_double3(cos(bPitch) * sin(bYaw), sin(bPitch), cos(bPitch) * cos(bYaw));

    // Phase 1 Flight Data
    double basePitch = survivorPitch[survivorIdx];
    double baseYaw = survivorYaw[survivorIdx];
    double3 thrustDir = make_double3(cos(basePitch) * sin(baseYaw), sin(basePitch), cos(basePitch) * cos(baseYaw));

    double3 pos = initialPos;
    double3 vel = initialVel;
    bool crashed = false;

    double TARGET_RADIUS = 1.837;
    double TARGET_SPEED = sqrt((G_CONST * 0.07346) / TARGET_RADIUS);

    double finalFitness = 1e9;
    int localBurnStartFrame = -1;

    // --- HIGH-RESOLUTION ALTITUDE TRIGGERS ---
    // Because we have dozens/hundreds of shells now, we can check a huge sweep of altitudes.
    // Start deploying bubbles at 10.0 Mm out, down to 1.8 Mm (grazing the surface)
    double triggerDistance = 10.0 - (shellIdx * (8.2 / max(1, totalShells - 1)));

    int pushBudget = 50;
    double randomPushPower = engineAccel;//0.00005;
    int postBurnCounter = -1;

    for (int frame = 0; frame < totalFrames; frame++) {
        double3 earthPos = history[3 * HISTORY_FRAMES + frame];
        double3 moonPos = history[9 * HISTORY_FRAMES + frame];

        double3 moonPrevPos = (frame > 0) ? history[9 * HISTORY_FRAMES + frame - 1] : moonPos;
        double3 moonVel = make_double3((moonPos.x - moonPrevPos.x) / dt, (moonPos.y - moonPrevPos.y) / dt, (moonPos.z - moonPrevPos.z) / dt);

        double dxE = earthPos.x - pos.x; double dyE = earthPos.y - pos.y; double dzE = earthPos.z - pos.z;
        double dxM = moonPos.x - pos.x;  double dyM = moonPos.y - pos.y;  double dzM = moonPos.z - pos.z;
        double dM = sqrt(dxM * dxM + dyM * dyM + dzM * dzM);

        if (dM < 1.737) { crashed = true; break; }

        double3 currentThrust = make_double3(0.0, 0.0, 0.0);

        if (frame * dt <= 300.0) {
            currentThrust = make_double3(thrustDir.x * engineAccel, thrustDir.y * engineAccel, thrustDir.z * engineAccel);
        }

        // 1. Handling the Burn (WITH DYNAMIC ENGINE CUTOFF)
        if (dM <= triggerDistance && pushBudget > 0) {
            currentThrust = make_double3(burnDir.x * randomPushPower, burnDir.y * randomPushPower, burnDir.z * randomPushPower);
            pushBudget--;
            if (localBurnStartFrame == -1) localBurnStartFrame = frame;

            // --- ONBOARD GUIDANCE COMPUTER ---
            // Calculate instantaneous orbit parameters while burning
            double3 v_rel = make_double3(vel.x - moonVel.x, vel.y - moonVel.y, vel.z - moonVel.z);
            double v_rel_mag = sqrt(v_rel.x * v_rel.x + v_rel.y * v_rel.y + v_rel.z * v_rel.z);
            double p_dot_v = (dxM * v_rel.x + dyM * v_rel.y + dzM * v_rel.z);

            double radiusError = abs(dM - TARGET_RADIUS);
            double speedError = abs(v_rel_mag - TARGET_SPEED);
            double orthoError = abs(p_dot_v) / (dM * v_rel_mag);

            // Calculate instantaneous fitness
            double currentFitness = (radiusError * 1000.0) + (speedError * 20000.0) + (orthoError * 5000.0);

            // If we hit the "Goldilocks" zone early, CUT THE ENGINES!
            // A score under 150 means we are extremely close to a perfect circular orbit.
            if (currentFitness < 150.0) {
                pushBudget = 0; // Trigger MECO early
            }

            // If engines are cut (either early or we ran out of fuel), start the stability clock
            if (pushBudget == 0) postBurnCounter = 0;
        }

        // 2. Stability Clock
        if (postBurnCounter >= 0) postBurnCounter++;

        // 3. THE JUDGE (Only triggers 500 frames AFTER the engine cutoff)
        if (postBurnCounter == 500) {
            double3 v_rel = make_double3(vel.x - moonVel.x, vel.y - moonVel.y, vel.z - moonVel.z);
            double v_rel_mag = sqrt(v_rel.x * v_rel.x + v_rel.y * v_rel.y + v_rel.z * v_rel.z);
            double p_dot_v = (dxM * v_rel.x + dyM * v_rel.y + dzM * v_rel.z);

            double radiusError = abs(dM - TARGET_RADIUS);
            double speedError = abs(v_rel_mag - TARGET_SPEED);
            double orthoError = abs(p_dot_v) / (dM * v_rel_mag);

            finalFitness = (radiusError * 1000.0) + (speedError * 20000.0) + (orthoError * 5000.0);
            break;
        }

        double rE_inv = rsqrt(dxE * dxE + dyE * dyE + dzE * dzE + 1e-6);
        double fE = (G_CONST * 5.972167) * (rE_inv * rE_inv * rE_inv);
        double rM_inv = rsqrt(dxM * dxM + dyM * dyM + dzM * dzM + 1e-6);
        double fM = (G_CONST * 0.07346) * (rM_inv * rM_inv * rM_inv);

        vel.x += (fE * dxE + fM * dxM + currentThrust.x) * dt;
        vel.y += (fE * dyE + fM * dyM + currentThrust.y) * dt;
        vel.z += (fE * dzE + fM * dzM + currentThrust.z) * dt;
        pos.x += vel.x * dt; pos.y += vel.y * dt; pos.z += vel.z * dt;
    }

    bestMissDist[globalTid] = crashed ? 1e9 : finalFitness;
    bestPitch[globalTid] = basePitch;
    bestYaw[globalTid] = baseYaw;
    bestBurnFrame[globalTid] = localBurnStartFrame;
    bestBurnDirPitch[globalTid] = bPitch;
    bestBurnDirYaw[globalTid] = bYaw;
}

// --- PREVIEW: GENERATE SURVIVOR SWARM ---
__global__ void generateSurvivorPreview_Kernel(
    const double3* history, const double* mass, const double3* spin, // <--- ADDED MASS & SPIN
    int totalFrames, double dt,
    double3 initialPos, double3 initialVel, double engineAccel,
    double3 planeU, double3 planeV,
    int numSurvivors, const double* survivorPitch, const double* survivorYaw,
    double3* swarmHistory
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= 128 || tid >= numSurvivors) return;

    int s_idx = (numSurvivors / 128) * tid;
    if (s_idx >= numSurvivors) s_idx = numSurvivors - 1;

    double posAngle = survivorPitch[s_idx];
    double velAngle = survivorYaw[s_idx];

    double R_parking = 6.556;
    double3 radial = make_double3(
        cos(posAngle) * planeU.x + sin(posAngle) * planeV.x,
        cos(posAngle) * planeU.y + sin(posAngle) * planeV.y,
        cos(posAngle) * planeU.z + sin(posAngle) * planeV.z
    );

    double3 relPos = make_double3(radial.x * R_parking, radial.y * R_parking, radial.z * R_parking);
    double3 pos = make_double3(initialPos.x + relPos.x, initialPos.y + relPos.y, initialPos.z + relPos.z);

    // ---> ADD THE MISSING TANGENT PLANE MATH BACK IN <---
    double3 t1 = make_double3(
        -sin(posAngle) * planeU.x + cos(posAngle) * planeV.x,
        -sin(posAngle) * planeU.y + cos(posAngle) * planeV.y,
        -sin(posAngle) * planeU.z + cos(posAngle) * planeV.z
    );

    double3 t2 = make_double3(
        planeU.y * planeV.z - planeU.z * planeV.y,
        planeU.z * planeV.x - planeU.x * planeV.z,
        planeU.x * planeV.y - planeU.y * planeV.x
    );

    // Apply the velAngle to the t1/t2 plane, NOT planeU/planeV
    double3 burnDir = make_double3(
        cos(velAngle) * t1.x + sin(velAngle) * t2.x,
        cos(velAngle) * t1.y + sin(velAngle) * t2.y,
        cos(velAngle) * t1.z + sin(velAngle) * t2.z
    );

    double3 vel = initialVel;
    vel.x += burnDir.x * 0.007797;
    vel.y += burnDir.y * 0.007797;
    vel.z += burnDir.z * 0.007797;

    bool crashed = false;

    for (int frame = 0; frame < totalFrames; frame++) {
        if (crashed) {
            swarmHistory[tid * totalFrames + frame] = make_double3(nan(""), nan(""), nan(""));
            continue;
        }

        swarmHistory[tid * totalFrames + frame] = pos;

        double3 earthPos = history[3 * HISTORY_FRAMES + frame];
        double dxE = earthPos.x - pos.x; double dyE = earthPos.y - pos.y; double dzE = earthPos.z - pos.z;

        // Earth Crash Check
        if (sqrt(dxE * dxE + dyE * dyE + dzE * dzE) < 6.371) {
            crashed = true; continue;
        }

        // --- Full 1.5PN 29-Body Gravity Integration ---
        double3 accel = make_double3(0.0, 0.0, 0.0);

        for (int j = 0; j < NUM_BODIES; j++) {
            double3 bodyPos = history[j * HISTORY_FRAMES + frame];
            double3 bodyPrev = (frame > 0) ? history[j * HISTORY_FRAMES + frame - 1] : bodyPos;
            double3 bodyVel = make_double3((bodyPos.x - bodyPrev.x) / dt,
                (bodyPos.y - bodyPrev.y) / dt,
                (bodyPos.z - bodyPrev.z) / dt);

            // Using the shared helper function
            double3 bodyAccel = calculateRelativisticAccel(
                pos, vel,
                bodyPos, bodyVel,
                mass[j], spin[j]
            );

            accel.x += bodyAccel.x;
            accel.y += bodyAccel.y;
            accel.z += bodyAccel.z;
        }

        // Apply Engine Thrust
        if (frame * dt <= 300.0) {
            accel.x += burnDir.x * engineAccel;
            accel.y += burnDir.y * engineAccel;
            accel.z += burnDir.z * engineAccel;
        }

        vel.x += accel.x * dt;
        vel.y += accel.y * dt;
        vel.z += accel.z * dt;
        pos.x += vel.x * dt; pos.y += vel.y * dt; pos.z += vel.z * dt;
    }
}

// --- WINNING TRAJECTORY GENERATOR KERNEL ---
__global__ void generateShipHistoryKernel(
    const double3* history, const double* mass, const double3* spin, // <--- ADDED MASS & SPIN
    double3* shipHistory, int totalFrames, double dt,
    double3 initialPos, double3 initialVel, double engineAccel,
    double3 planeU, double3 planeV,
    double posAngle, double velAngle, int burnFrame, double burnDirPitch, double burnDirYaw
) {
    // This kernel only needs a single thread to generate the single winning path
    if (threadIdx.x != 0 || blockIdx.x != 0) return;

    double R_parking = 6.556;
    double3 relPos = make_double3(
        R_parking * (cos(posAngle) * planeU.x + sin(posAngle) * planeV.x),
        R_parking * (cos(posAngle) * planeU.y + sin(posAngle) * planeV.y),
        R_parking * (cos(posAngle) * planeU.z + sin(posAngle) * planeV.z)
    );
    double3 pos = make_double3(initialPos.x + relPos.x, initialPos.y + relPos.y, initialPos.z + relPos.z);

    // ---> ADD THE TANGENT PLANE MATH <---
    double3 t1 = make_double3(
        -sin(posAngle) * planeU.x + cos(posAngle) * planeV.x,
        -sin(posAngle) * planeU.y + cos(posAngle) * planeV.y,
        -sin(posAngle) * planeU.z + cos(posAngle) * planeV.z
    );
    double3 t2 = make_double3(
        planeU.y * planeV.z - planeU.z * planeV.y,
        planeU.z * planeV.x - planeU.x * planeV.z,
        planeU.x * planeV.y - planeU.y * planeV.x
    );

    // Apply velAngle to the t1/t2 plane
    double3 burnDir = make_double3(
        cos(velAngle) * t1.x + sin(velAngle) * t2.x,
        cos(velAngle) * t1.y + sin(velAngle) * t2.y,
        cos(velAngle) * t1.z + sin(velAngle) * t2.z
    );

    double3 vel = initialVel;
    vel.x += burnDir.x * 0.007797;
    vel.y += burnDir.y * 0.007797;
    vel.z += burnDir.z * 0.007797;

    double3 bDir = make_double3(cos(burnDirPitch) * sin(burnDirYaw), sin(burnDirPitch), cos(burnDirPitch) * cos(burnDirYaw));
    bool crashed = false;
    int pushBudget = 50;
    double randomPushPower = engineAccel;

    for (int frame = 0; frame < totalFrames; frame++) {
        if (!crashed) {
            // We still need the Moon's position strictly for crash detection
            double3 moonPos = history[9 * HISTORY_FRAMES + frame];
            double dxM = moonPos.x - pos.x;
            double dyM = moonPos.y - pos.y;
            double dzM = moonPos.z - pos.z;
            double dM = sqrt(dxM * dxM + dyM * dyM + dzM * dzM);

            // --- Full 1.5PN 29-Body Gravity Integration ---
            double3 accel = make_double3(0.0, 0.0, 0.0);

            for (int j = 0; j < NUM_BODIES; j++) {
                double3 bodyPos = history[j * HISTORY_FRAMES + frame];
                double3 bodyPrev = (frame > 0) ? history[j * HISTORY_FRAMES + frame - 1] : bodyPos;

                // Calculate planet velocity dynamically from history
                double3 bodyVel = make_double3((bodyPos.x - bodyPrev.x) / dt,
                    (bodyPos.y - bodyPrev.y) / dt,
                    (bodyPos.z - bodyPrev.z) / dt);

                // Apply the General Relativity helper function
                double3 bodyAccel = calculateRelativisticAccel(
                    pos, vel,               // Spaceship state
                    bodyPos, bodyVel,       // Planet state
                    mass[j], spin[j]        // Planet properties
                );

                accel.x += bodyAccel.x;
                accel.y += bodyAccel.y;
                accel.z += bodyAccel.z;
            }

            // --- Engine Thrust Logic ---
            double3 currentThrust = make_double3(0.0, 0.0, 0.0);

            if (frame * dt <= 300.0) {
                // Phase 1: Trans-Lunar Injection Burn
                currentThrust = make_double3(burnDir.x * engineAccel, burnDir.y * engineAccel, burnDir.z * engineAccel);
            }
            else if (burnFrame != -1 && frame >= burnFrame && pushBudget > 0) {
                // Phase 2: Lunar Orbit Insertion Burn
                currentThrust = make_double3(bDir.x * randomPushPower, bDir.y * randomPushPower, bDir.z * randomPushPower);
                pushBudget--;
            }

            // Add engine thrust to gravitational acceleration
            accel.x += currentThrust.x;
            accel.y += currentThrust.y;
            accel.z += currentThrust.z;

            // --- Integrate Velocity and Position ---
            vel.x += accel.x * dt;
            vel.y += accel.y * dt;
            vel.z += accel.z * dt;

            pos.x += vel.x * dt;
            pos.y += vel.y * dt;
            pos.z += vel.z * dt;

            // Check if the ship lithobraked into the lunar surface (Moon radius ~1.737 Mm)
            if (dM < 1.737) crashed = true;
        }

        // Save the frame. If crashed is true, it just repeats the last safe position so the visual dot stops moving.
        shipHistory[frame] = pos;
    }
}

__global__ void updateShipVboKernel(float4* shipVbo, double3* shipHistory, int currentFrame) {
    double3 p = shipHistory[currentFrame];

    // The 4th component (.w) is the RADIUS. 
    // 0.2f makes it 200 km wide (much smaller and more manageable on screen!)
    shipVbo[0] = make_float4((float)p.x, (float)p.y, (float)p.z, 0.2f);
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

// Headless runs have no window; a null window never asks to close.
static bool windowWantsClose(GLFWwindow* w) { return w != nullptr && glfwWindowShouldClose(w); }

void searchWorkerPhase1(NavState* state, GPUResources* res, double dt) {
    state->isSearchingPhase1 = true;
    const int totalSims = state->legacyTotalSims;
    auto tCoarse = std::chrono::steady_clock::now();
    int threadsPerBlock = 256;
    int blocks = (BATCH_SIZE + threadsPerBlock - 1) / threadsPerBlock;

    int leadFrame = 25920;
    if (leadFrame >= state->ephemerisFrames) leadFrame = state->ephemerisFrames - 1;

    // Calculate Coplanar Basis (U and V)
    double3 earthStart, moonStart, earthFuture, moonFuture;
    cudaMemcpy(&earthStart, &res->d_history[3 * HISTORY_FRAMES + 0], sizeof(double3), cudaMemcpyDeviceToHost);
    cudaMemcpy(&moonStart, &res->d_history[9 * HISTORY_FRAMES + 0], sizeof(double3), cudaMemcpyDeviceToHost);
    cudaMemcpy(&earthFuture, &res->d_history[3 * HISTORY_FRAMES + leadFrame], sizeof(double3), cudaMemcpyDeviceToHost);
    cudaMemcpy(&moonFuture, &res->d_history[9 * HISTORY_FRAMES + leadFrame], sizeof(double3), cudaMemcpyDeviceToHost);

    double3 r1 = make_double3(moonStart.x - earthStart.x, moonStart.y - earthStart.y, moonStart.z - earthStart.z);
    double3 r2 = make_double3(moonFuture.x - earthFuture.x, moonFuture.y - earthFuture.y, moonFuture.z - earthFuture.z);

    double3 n = make_double3(r1.y * r2.z - r1.z * r2.y, r1.z * r2.x - r1.x * r2.z, r1.x * r2.y - r1.y * r2.x);
    double n_mag = sqrt(n.x * n.x + n.y * n.y + n.z * n.z);
    n.x /= n_mag; n.y /= n_mag; n.z /= n_mag;

    double r1_mag = sqrt(r1.x * r1.x + r1.y * r1.y + r1.z * r1.z);
    state->planeU = make_double3(r1.x / r1_mag, r1.y / r1_mag, r1.z / r1_mag);
    state->planeV = make_double3(
        n.y * state->planeU.z - n.z * state->planeU.y,
        n.z * state->planeU.x - n.x * state->planeU.z,
        n.x * state->planeU.y - n.y * state->planeU.x
    );

    // ==========================================
    // PASS 1: COARSE SEARCH (Full 360 Degrees)
    // ==========================================
    printf("\n--- EXECUTING PHASE 1A: COARSE TLI SEARCH ---\n");
    state->currentSearchBatch = 0;
    int zero = 0;
    cudaMemcpy(res->d_survivorCount, &zero, sizeof(int), cudaMemcpyHostToDevice);

    // --- ALLOCATE HEATMAP MEMORY ---
    double* d_heatmapDistances;
    cudaMalloc(&d_heatmapDistances, totalSims * sizeof(double));

    while (state->currentSearchBatch.load() < totalSims && !windowWantsClose(state->window)) {
        phase1TLI_Kernel << <blocks, threadsPerBlock >> > (
            res->d_history, res->d_mass, res->d_spin, res->d_radius,
            state->ephemerisFrames, dt,
            state->initialPos, state->initialVel, state->engineAccel,
            state->planeU, state->planeV,
            0.0, 6.28318530718,            // min/max Pos
            -3.14159265358, 3.14159265358, // min/max Vel
            0, 0, NULL, NULL,              // <--- searchMode 0 (Coarse), empty seed params
            res->d_survivorCount, res->d_survivorPitch, res->d_survivorYaw,
            res->d_swarmHistory, state->currentSearchBatch.load(), d_heatmapDistances, totalSims
            );
        cudaDeviceSynchronize();
        state->currentSearchBatch.fetch_add(BATCH_SIZE);

        int h_survivors = 0;
        cudaMemcpy(&h_survivors, res->d_survivorCount, sizeof(int), cudaMemcpyDeviceToHost);
        printf("\r[COARSE %03.1f%%] Intersectors: %d", (float)state->currentSearchBatch.load() * 100.0f / totalSims, h_survivors);
        fflush(stdout);
    }
    printf("\n");
    state->coarseSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - tCoarse).count();
    // --- EXPORT THE PNG ---
    exportPorkchopPlot(d_heatmapDistances, totalSims, (state->outDir + "tli_porkchop_coarse.png").c_str());
    if (state->headless) {
        // Raw coarse heatmap, so later refactors can be compared bit for bit.
        std::vector<double> h(totalSims);
        cudaMemcpy(h.data(), d_heatmapDistances, totalSims * sizeof(double), cudaMemcpyDeviceToHost);
        FILE* f = fopen((state->outDir + "phase1_coarse_heatmap.bin").c_str(), "wb");
        if (f) { fwrite(h.data(), sizeof(double), h.size(), f); fclose(f); }
    }
    // Free the memory since we don't need the massive array anymore
    cudaFree(d_heatmapDistances);

    // ==========================================
    // PREPARE MICRO-GRID SEEDS
    // ==========================================
    int coarseCount = 0;
    cudaMemcpy(&coarseCount, res->d_survivorCount, sizeof(int), cudaMemcpyDeviceToHost);
    if (coarseCount > SURVIVOR_CAP) coarseCount = SURVIVOR_CAP;
    state->coarseSurvivorCount = coarseCount;

    if (coarseCount == 0) {
        printf("ERROR: Coarse search failed to find any intersectors.\n");
        state->isSearchingPhase1 = false;
        return;
    }

    // Allocate temporary read-only buffers for the Fine kernel to use as seeds
    double* d_seedPitch;
    double* d_seedYaw;
    cudaMalloc(&d_seedPitch, coarseCount * sizeof(double));
    cudaMalloc(&d_seedYaw, coarseCount * sizeof(double));

    // Copy the results of Phase 1A into the seed buffers
    cudaMemcpy(d_seedPitch, res->d_survivorPitch, coarseCount * sizeof(double), cudaMemcpyDeviceToDevice);
    cudaMemcpy(d_seedYaw, res->d_survivorYaw, coarseCount * sizeof(double), cudaMemcpyDeviceToDevice);

    // ==========================================
    // PASS 2: HIGH-RESOLUTION REFINEMENT
    // ==========================================
    printf("\n--- EXECUTING PHASE 1B: MICRO-GRID REFINEMENT ---\n");
    auto tFine = std::chrono::steady_clock::now();
    state->currentSearchBatch = 0;
    cudaMemcpy(res->d_survivorCount, &zero, sizeof(int), cudaMemcpyHostToDevice); // Reset counter for Phase 1B!

    while (state->currentSearchBatch.load() < totalSims && !windowWantsClose(state->window)) {
        phase1TLI_Kernel << <blocks, threadsPerBlock >> > (
            res->d_history, res->d_mass, res->d_spin, res->d_radius,
            state->ephemerisFrames, dt,
            state->initialPos, state->initialVel, state->engineAccel,
            state->planeU, state->planeV,
            0.0, 6.28318530718,            // <--- MUST MATCH COARSE SEARCH
            -3.14159265358, 3.14159265358, // <--- MUST MATCH COARSE SEARCH
            1, coarseCount, d_seedPitch, d_seedYaw,
            res->d_survivorCount, res->d_survivorPitch, res->d_survivorYaw,
            res->d_swarmHistory, state->currentSearchBatch.load(), NULL, totalSims
            );
        cudaDeviceSynchronize();
        state->currentSearchBatch.fetch_add(BATCH_SIZE);

        int h_survivors = 0;
        cudaMemcpy(&h_survivors, res->d_survivorCount, sizeof(int), cudaMemcpyDeviceToHost);
        printf("\r[FINE %03.1f%%] Intersectors: %d", (float)state->currentSearchBatch.load() * 100.0f / totalSims, h_survivors);
        fflush(stdout);
    }
    printf("\n");

    state->fineSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - tFine).count();

    // Save and Finish
    int finalCount = 0;
    cudaMemcpy(&finalCount, res->d_survivorCount, sizeof(int), cudaMemcpyDeviceToHost);

    // --- SAFETY CLAMP ---
    if (finalCount > SURVIVOR_CAP) finalCount = SURVIVOR_CAP;
    state->survivorCount = finalCount;
    exportSurvivors(*res, state->outDir + "phase1_survivors.bin");
    cudaMemcpy(&state->survivorCount, res->d_survivorCount, sizeof(int), cudaMemcpyDeviceToHost);
    state->isSearchingPhase1 = false;
    state->phase1Complete = true;
    cudaFree(d_seedPitch);
    cudaFree(d_seedYaw);
}

void searchWorkerPhase2(NavState* state, GPUResources* res, double dt) {
    int numSurvivors = 0;
    cudaMemcpy(&numSurvivors, res->d_survivorCount, sizeof(int), cudaMemcpyDeviceToHost);

    if (numSurvivors <= 0) {
        printf("ERROR: No survivors found. Cannot run Phase 2.\n");
        return;
    }

    state->isSearchingPhase2 = true;
    if (numSurvivors > SURVIVOR_CAP) numSurvivors = SURVIVOR_CAP;

    int threadsPerSurvivor = TOTAL_SIMS / numSurvivors;
    int actualTotalSims = numSurvivors * threadsPerSurvivor;

    printf("\n--- EXECUTING PHASE 2: ORBIT BOUNDARY SPHERES (%d Survivors) ---\n", numSurvivors);
    printf("Allocating %d dynamic threads per survivor (Total Threads: %d)\n", threadsPerSurvivor, actualTotalSims);

    // Clear output buffer with max distances
    double* h_initDist = new double[actualTotalSims];
    std::fill_n(h_initDist, actualTotalSims, 1e12);
    cudaMemcpy(res->d_bestMissDist, h_initDist, actualTotalSims * sizeof(double), cudaMemcpyHostToDevice);
    delete[] h_initDist;

    int phase2ThreadsPerBlock = 256;
    state->currentSearchBatch = 0; // Reset batch counter for Phase 2

    // --- BATCH PROCESSING LOOP ---
    while (state->currentSearchBatch.load() < actualTotalSims) {

        int currentOffset = state->currentSearchBatch.load();
        int remaining = actualTotalSims - currentOffset;

        // Don't launch more than the remaining threads, or more than BATCH_SIZE
        int launchSize = (remaining > BATCH_SIZE) ? BATCH_SIZE : remaining;
        int phase2Blocks = (launchSize + phase2ThreadsPerBlock - 1) / phase2ThreadsPerBlock;

        phase2LOI_Kernel << <phase2Blocks, phase2ThreadsPerBlock >> > (
            res->d_history, state->ephemerisFrames, dt,
            state->initialPos, state->initialVel, state->engineAccel,
            numSurvivors, threadsPerSurvivor,
            res->d_survivorPitch, res->d_survivorYaw,
            res->d_bestMissDist, res->d_bestPitch, res->d_bestYaw,
            res->d_bestBurnFrame, res->d_bestBurnDirPitch, res->d_bestBurnDirYaw,
            currentOffset // <--- Pass the chunk offset
            );

        cudaDeviceSynchronize();

        // Safety check to stop if the GPU crashes
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) {
            printf("\n[FATAL CUDA ERROR IN PHASE 2]: %s\n", cudaGetErrorString(err));
            break;
        }

        state->currentSearchBatch.fetch_add(launchSize);

        // Terminal Progress Update using '\r' to overwrite the same line
        float progress = (float)state->currentSearchBatch.load() * 100.0f / actualTotalSims;
        printf("\r[PHASE 2 %03.1f%%] Processing Spheres...", progress);
        fflush(stdout); // Force the terminal to print immediately
    }

    printf("\n"); // Move to a new line when 100% is reached

    // Ensure the CPU evaluation logic knows exactly how many sims to check
    state->currentSearchBatch = actualTotalSims;
    state->isSearchingPhase2 = false;
    state->phase2Complete = true;
    state->searchComplete = true;
}

void updateVisualBuffers(GPUResources& res, NavState& s, int renderFrame, double dt, double3 camPosCUDA) {
    // 1. Update Planet Positions for the shader
    float4* d_vbo_pos;
    size_t num_bytes;
    cudaGraphicsMapResources(1, &res.cudaVboResource, 0);
    cudaGraphicsResourceGetMappedPointer((void**)&d_vbo_pos, &num_bytes, res.cudaVboResource);

    observationKernel << <1, NUM_BODIES >> > (d_vbo_pos, res.d_history, res.d_radius, renderFrame, NUM_BODIES, dt, camPosCUDA);

    cudaGraphicsUnmapResources(1, &res.cudaVboResource, 0);

    // 2. Update Trails
    // REMOVE the static ints here, use the ones from NavState!
    if (s.trailCounter++ % 2 == 0) {
        float4* d_trail_vbo_pos;
        size_t trail_bytes;

        cudaGraphicsMapResources(1, &res.cudaTrailVboResource, 0);
        cudaGraphicsResourceGetMappedPointer((void**)&d_trail_vbo_pos, &trail_bytes, res.cudaTrailVboResource);
        updateTrailKernel << <1, NUM_BODIES >> > (d_trail_vbo_pos, res.d_history, renderFrame, s.trailHead, NUM_BODIES, TRAIL_LENGTH, s.trailFocusID);
        cudaGraphicsUnmapResources(1, &res.cudaTrailVboResource, 0);

        // Ship Trail
        if (s.isNavMode && s.searchComplete && res.d_shipHistory != nullptr) {
            float4* d_ship_trail_vbo_pos;
            cudaGraphicsMapResources(1, &res.cudaShipTrailVboResource, 0);
            cudaGraphicsResourceGetMappedPointer((void**)&d_ship_trail_vbo_pos, &trail_bytes, res.cudaShipTrailVboResource);
            updateShipTrailKernel << <1, 1 >> > (d_ship_trail_vbo_pos, res.d_shipHistory, res.d_history, renderFrame, s.trailHead, TRAIL_LENGTH, s.trailFocusID);
            cudaGraphicsUnmapResources(1, &res.cudaShipTrailVboResource, 0);
        }

        // NEW: Fill the buffer up to its maximum capacity
        if (s.validTrailPoints < TRAIL_LENGTH) {
            s.validTrailPoints++;
        }

        // Advance the head inside the state
        s.trailHead = (s.trailHead + 1) % TRAIL_LENGTH;
    }

    // 3. Update the Ship Dot (Add this inside updateVisualBuffers)
    if (s.isNavMode && s.searchComplete && res.d_shipHistory != nullptr) {
        float4* d_ship_vbo_pos;
        size_t bytes;
        cudaGraphicsMapResources(1, &res.cudaShipVboResource, 0);
        cudaGraphicsResourceGetMappedPointer((void**)&d_ship_vbo_pos, &bytes, res.cudaShipVboResource);

        updateShipVboKernel << <1, 1 >> > (d_ship_vbo_pos, res.d_shipHistory, renderFrame);

        cudaGraphicsUnmapResources(1, &res.cudaShipVboResource, 0);
    }
}

void initNavBuffers(GPUResources& res, int totalSims, int swarmSize, int frames) {
    cudaMalloc(&res.d_bestMissDist, totalSims * sizeof(double));
    cudaMalloc(&res.d_bestPitch, totalSims * sizeof(double));
    cudaMalloc(&res.d_bestYaw, totalSims * sizeof(double));
    cudaMalloc(&res.d_swarmHistory, swarmSize * frames * sizeof(double3));

    // --- NEW: Phase 1 Survivor Buffers (Cap at 100,000 for memory safety) ---
    cudaMalloc(&res.d_survivorCount, sizeof(int));
    cudaMalloc(&res.d_survivorPitch, SURVIVOR_CAP * sizeof(double));
    cudaMalloc(&res.d_survivorYaw, SURVIVOR_CAP * sizeof(double));

    // --- NEW: Phase 2 Output Buffers ---
    cudaMalloc(&res.d_bestBurnFrame, totalSims * sizeof(int));
    cudaMalloc(&res.d_bestBurnDirPitch, totalSims * sizeof(double));
    cudaMalloc(&res.d_bestBurnDirYaw, totalSims * sizeof(double));

    // Initial fill for distances
    double* h_initDist = new double[totalSims];
    std::fill_n(h_initDist, totalSims, 1e12);
    cudaMemcpy(res.d_bestMissDist, h_initDist, totalSims * sizeof(double), cudaMemcpyHostToDevice);
    delete[] h_initDist;
}

void findWinnerOnCPU(NavState& s, GPUResources& res) {
    int totalToSearch = s.currentSearchBatch.load();
    if (totalToSearch > TOTAL_SIMS) totalToSearch = TOTAL_SIMS;

    double* h_fitness = new double[totalToSearch];
    cudaMemcpy(h_fitness, res.d_bestMissDist, totalToSearch * sizeof(double), cudaMemcpyDeviceToHost);

    double bestScore = 1e12;
    s.bestId = -1;

    for (int i = 0; i < totalToSearch; i++) {
        if (h_fitness[i] < bestScore) {
            bestScore = h_fitness[i];
            s.bestId = i;
        }
    }

    if (s.bestId != -1 && bestScore < 10000.0) {
        cudaMemcpy(&s.bestPitch, &res.d_bestPitch[s.bestId], sizeof(double), cudaMemcpyDeviceToHost);
        cudaMemcpy(&s.bestYaw, &res.d_bestYaw[s.bestId], sizeof(double), cudaMemcpyDeviceToHost);
        cudaMemcpy(&s.bestBurnFrame, &res.d_bestBurnFrame[s.bestId], sizeof(int), cudaMemcpyDeviceToHost);
        cudaMemcpy(&s.bestBurnDirPitch, &res.d_bestBurnDirPitch[s.bestId], sizeof(double), cudaMemcpyDeviceToHost);
        cudaMemcpy(&s.bestBurnDirYaw, &res.d_bestBurnDirYaw[s.bestId], sizeof(double), cudaMemcpyDeviceToHost);

        printf("\nWINNER FOUND: ORBIT ACHIEVED!\n");
        printf("ID %d | Fitness: %.3f\n", s.bestId, bestScore);
        printf("TLI Params: Pitch %.3f, Yaw %.3f\n", s.bestPitch, s.bestYaw);
        printf("LOI Params: Frame %d, Pitch %.3f, Yaw %.3f\n", s.bestBurnFrame, s.bestBurnDirPitch, s.bestBurnDirYaw);
    }
    else {
        printf("\nSEARCH COMPLETE: ALL PATHS PRUNED OR FAILED.\n");
    }
    delete[] h_fitness;
}


void launchSurvivorPreview(GPUResources& res, NavState& s) {
    int previewThreads = (s.survivorCount < SWARM_SIZE) ? s.survivorCount : SWARM_SIZE;
    generateSurvivorPreview_Kernel << <1, previewThreads >> > (
        res.d_history, res.d_mass, res.d_spin,  // <--- Added mass and spin here
        s.ephemerisFrames, s.dt,
        s.initialPos, s.initialVel, s.engineAccel, s.planeU, s.planeV,
        s.survivorCount, res.d_survivorPitch, res.d_survivorYaw,
        res.d_swarmHistory
        );
    cudaDeviceSynchronize();
}

void launchSwarmVboUpdate(GPUResources& res, NavState& s) {
    float4* d_swarm_vbo_pos;
    size_t bytes;
    cudaGraphicsMapResources(1, &res.cudaSwarmVboResource, 0);
    cudaGraphicsResourceGetMappedPointer((void**)&d_swarm_vbo_pos, &bytes, res.cudaSwarmVboResource);

    int pointsPerPath = (s.ephemerisFrames - 1) / 100 + 1;
    updateSwarmVboKernel << <1, SWARM_SIZE >> > (
        d_swarm_vbo_pos, res.d_swarmHistory, res.d_history,
        s.ephemerisFrames, pointsPerPath, s.trailFocusID
        );

    cudaGraphicsUnmapResources(1, &res.cudaSwarmVboResource, 0);
}

void launchShipHistoryGeneration(GPUResources& res, NavState& s) {
    generateShipHistoryKernel << <1, 1 >> > (
        res.d_history, res.d_mass, res.d_spin, res.d_shipHistory, // <--- Added mass and spin
        s.ephemerisFrames, s.dt,
        s.initialPos, s.initialVel, s.engineAccel, s.planeU, s.planeV,
        s.bestPitch, s.bestYaw,
        s.bestBurnFrame, s.bestBurnDirPitch, s.bestBurnDirYaw
        );
    cudaDeviceSynchronize();
}
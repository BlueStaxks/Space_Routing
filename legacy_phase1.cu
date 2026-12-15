// Legacy Phase 1: finite-burn TLI search on the old Euler step.
// Kept only so the refactor can be checked against the recorded baseline (--bench phase1).
#include "legacy_phase1.cuh"
#include "propagator.cuh"
#include "config.h"
#include "data_io.h"
#include <device_launch_parameters.h>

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

// --- PHASE 1: TRANS-LUNAR INJECTION (TLI) SEARCH ---
__global__ void phase1TLI_Kernel(
    const double3* history, const double* mass, const double3* spin, const double* radius,
    int totalFrames, double dt,
    double3 initialPos, double3 initialVel, double engineAccel,
    double3 planeU, double3 planeV, MissionConfig cfg,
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

    double R_parking = cfg.parkingRadius;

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
    vel.x += burnDir.x * cfg.legacyKickSpeed;
    vel.y += burnDir.y * cfg.legacyKickSpeed;
    vel.z += burnDir.z * cfg.legacyKickSpeed;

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
        double3 earthPos = history[cfg.earthId * HISTORY_FRAMES + frame];
        double3 moonPos = history[cfg.moonId * HISTORY_FRAMES + frame];

        double3 earthPrev = (frame > 0) ? history[cfg.earthId * HISTORY_FRAMES + frame - 1] : earthPos;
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
        if (rE < cfg.earthRadius) {
            crashed = true;
        }

        if (!crashed) {
            double thrustAccel = (frame * dt <= cfg.legacyBurnSeconds) ? engineAccel : 0.0;
            legacyShipStep(history, frame, dt, mass, spin, pos, vel, burnDir, thrustAccel);
        }

        // ==========================================
        // 4. AGGRESSIVE PRUNING (Includes Swarms)
        // ==========================================
        bool pruned = false;

        // Only evaluate pruning if it hasn't succeeded yet
        if (!crashed && min_dM > cfg.legacyCaptureDistance) {
            double3 v_rel = make_double3(vel.x - earthVel.x, vel.y - earthVel.y, vel.z - earthVel.z);

            // Rule 1: Energy Check (Immediately after burn completes)
            if (frame == cfg.legacyEnergyCheckFrame) {
                double v2_rel = v_rel.x * v_rel.x + v_rel.y * v_rel.y + v_rel.z * v_rel.z;
                double mu_E = G_CONST * mass[cfg.earthId];
                double specific_energy = (v2_rel / 2.0) - (mu_E / rE);

                if (specific_energy < 0.0) {
                    double apogee_estimate = (-mu_E / specific_energy) - rE;
                    // Moon is ~384 Mm away. If max altitude is < 300 Mm, it's impossible to reach.
                    if (apogee_estimate < cfg.legacyMinApogee) pruned = true;
                }
            }
            // Rule 2 & 3: Post-burn flight trajectory checks
            else if (frame > cfg.legacyEnergyCheckFrame) {
                double r_dot_v = (-dxE * v_rel.x) + (-dyE * v_rel.y) + (-dzE * v_rel.z);

                if (r_dot_v < 0.0 && rE > cfg.legacyFallbackRadius) {
                    // Rule 2: Reached apogee and is falling back to Earth. 
                    pruned = true;
                }
                else if (rE > cfg.legacyEscapeRadius) {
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

    if (!crashed && min_dM < cfg.legacyCaptureDistance) {
        int idx = atomicAdd(survivorCount, 1);
        if (idx < SURVIVOR_CAP) {
            survivorPitch[idx] = posAngle; // Store mapped parameter!
            survivorYaw[idx] = velAngle;
        }
    }
}

// --- PREVIEW: GENERATE SURVIVOR SWARM ---
__global__ void generateSurvivorPreview_Kernel(
    const double3* history, const double* mass, const double3* spin, // <--- ADDED MASS & SPIN
    int totalFrames, double dt,
    double3 initialPos, double3 initialVel, double engineAccel,
    double3 planeU, double3 planeV, MissionConfig cfg,
    int numSurvivors, const double* survivorPitch, const double* survivorYaw,
    double3* swarmHistory
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= 128 || tid >= numSurvivors) return;

    int s_idx = (numSurvivors / 128) * tid;
    if (s_idx >= numSurvivors) s_idx = numSurvivors - 1;

    double posAngle = survivorPitch[s_idx];
    double velAngle = survivorYaw[s_idx];

    double R_parking = cfg.parkingRadius;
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
    vel.x += burnDir.x * cfg.legacyKickSpeed;
    vel.y += burnDir.y * cfg.legacyKickSpeed;
    vel.z += burnDir.z * cfg.legacyKickSpeed;

    bool crashed = false;

    for (int frame = 0; frame < totalFrames; frame++) {
        if (crashed) {
            swarmHistory[tid * totalFrames + frame] = make_double3(nan(""), nan(""), nan(""));
            continue;
        }

        swarmHistory[tid * totalFrames + frame] = pos;

        double3 earthPos = history[cfg.earthId * HISTORY_FRAMES + frame];
        double dxE = earthPos.x - pos.x; double dyE = earthPos.y - pos.y; double dzE = earthPos.z - pos.z;

        // Earth Crash Check
        if (sqrt(dxE * dxE + dyE * dyE + dzE * dzE) < cfg.earthRadius) {
            crashed = true; continue;
        }

        double thrustAccel = (frame * dt <= cfg.legacyBurnSeconds) ? engineAccel : 0.0;
        legacyShipStep(history, frame, dt, mass, spin, pos, vel, burnDir, thrustAccel);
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
            state->planeU, state->planeV, state->cfg,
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
            state->planeU, state->planeV, state->cfg,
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

void initNavBuffers(GPUResources& res, int totalSims, int swarmSize, int frames) {
    cudaMalloc(&res.d_swarmHistory, (size_t)swarmSize * frames * sizeof(double3));
    cudaMalloc(&res.d_survivorCount, sizeof(int));
    cudaMalloc(&res.d_survivorPitch, SURVIVOR_CAP * sizeof(double));
    cudaMalloc(&res.d_survivorYaw, SURVIVOR_CAP * sizeof(double));
}

void launchSurvivorPreview(GPUResources& res, NavState& s) {
    int previewThreads = (s.survivorCount < SWARM_SIZE) ? s.survivorCount : SWARM_SIZE;
    generateSurvivorPreview_Kernel << <1, previewThreads >> > (
        res.d_history, res.d_mass, res.d_spin,  // <--- Added mass and spin here
        s.ephemerisFrames, s.dt,
        s.initialPos, s.initialVel, s.engineAccel, s.planeU, s.planeV, s.cfg,
        s.survivorCount, res.d_survivorPitch, res.d_survivorYaw,
        res.d_swarmHistory
        );
    cudaDeviceSynchronize();
}


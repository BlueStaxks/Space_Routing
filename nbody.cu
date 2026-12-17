// Live solar-system N-body kernel (produces the ephemeris).
#include "nbody.cuh"
#include "force_model.cuh"
#include "ephemeris.h"
#include <device_launch_parameters.h>

// =====================================================================
// MAIN: N-Body Physics Kernel
// =====================================================================
// Saturn's flattening on body i (flags & 1): the J2 pull on every other body, and on Saturn the
// equal and opposite reaction of all of them.
__device__ inline double3 saturnJ2(int i, const double* px, const double* py, const double* pz, const double* m, double3 k) {
    double3 a = make_double3(0, 0, 0);
    const double GM = G_CONST * m[SATURN_ID];
    double3 ps = make_double3(px[SATURN_ID], py[SATURN_ID], pz[SATURN_ID]);
    if (i != SATURN_ID) return oblateJ2Accel(make_double3(px[i], py[i], pz[i]) - ps, k, GM, SATURN_J2, SATURN_J2_R);
    for (int j = 0; j < NUM_BODIES; j++) {
        if (j == SATURN_ID) continue;
        a -= (m[j] / m[SATURN_ID]) * oblateJ2Accel(make_double3(px[j], py[j], pz[j]) - ps, k, GM, SATURN_J2, SATURN_J2_R);
    }
    return a;
}

__global__ void physicsKernel(double3* pos, double3* vel, double* mass, double3* spin, double3* history, int historyHead, int numBodies, double dt, int subSteps, int flags) {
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
    double3 satPole = make_double3(s_spinX[SATURN_ID], s_spinY[SATURN_ID], s_spinZ[SATURN_ID]);
    satPole = (1.0 / sqrt(dot(satPole, satPole))) * satPole;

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
        if (flags & 1) accel += saturnJ2(i, s_posX, s_posY, s_posZ, s_mass, satPole);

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
        if (flags & 1) accelNext += saturnJ2(i, s_posX, s_posY, s_posZ, s_mass, satPole);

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
            localHistoryHead, numBodies, dt, stepsPerFrame, 0);

        localHistoryHead = (localHistoryHead + stepsPerFrame) % HISTORY_FRAMES;
        sharedHistoryHead.store(localHistoryHead);

        // Track time progress
        totalSteps.fetch_add(stepsPerFrame);

        cudaDeviceSynchronize();
    }
}


// =====================================================================
// --generate-ephemeris: the same kernel, run in chunks without a window
// =====================================================================
#include <cstdio>
#include <vector>
#include <chrono>
#include <algorithm>
#include <ctime>

struct NBodyGpu {
    double3 *pos = nullptr, *vel = nullptr, *spin = nullptr, *hist = nullptr; double* mass = nullptr;
    int flags = 0;   // 1: Saturn's flattening (J2)
    NBodyGpu(const BodySet& b, const double3* p, const double3* v) {
        const int n = NUM_BODIES;
        cudaMalloc(&pos, n * sizeof(double3)); cudaMalloc(&vel, n * sizeof(double3));
        cudaMalloc(&spin, n * sizeof(double3)); cudaMalloc(&mass, n * sizeof(double));
        cudaMalloc(&hist, (size_t)n * HISTORY_FRAMES * sizeof(double3));
        cudaMemcpy(pos, p, n * sizeof(double3), cudaMemcpyHostToDevice);
        cudaMemcpy(vel, v, n * sizeof(double3), cudaMemcpyHostToDevice);
        cudaMemcpy(spin, b.spin, n * sizeof(double3), cudaMemcpyHostToDevice);
        cudaMemcpy(mass, b.mass, n * sizeof(double), cudaMemcpyHostToDevice);
    }
    ~NBodyGpu() { cudaFree(pos); cudaFree(vel); cudaFree(spin); cudaFree(mass); cudaFree(hist); }
    // k <= HISTORY_FRAMES steps; history slots 0..k-1 hold the states after each step.
    bool steps(int k, double dt) {
        physicsKernel<<<1, NUM_BODIES>>>(pos, vel, mass, spin, hist, 0, NUM_BODIES, dt, k, flags);
        return cudaDeviceSynchronize() == cudaSuccess;
    }
    bool advance(long long n, double dt) {
        for (long long done = 0; done < n; ) {
            int k = (int)std::min<long long>(8640, n - done);   // one day per launch: under the watchdog
            if (!steps(k, dt)) return false;
            done += k;
        }
        return true;
    }
    void get(double3* p, double3* v) {
        cudaMemcpy(p, pos, NUM_BODIES * sizeof(double3), cudaMemcpyDeviceToHost);
        cudaMemcpy(v, vel, NUM_BODIES * sizeof(double3), cudaMemcpyDeviceToHost);
    }
};

bool runNBody(const BodySet& b, double3* pos, double3* vel, long long steps, double dt) {
    NBodyGpu g(b, pos, vel);
    bool ok = g.advance(steps, dt);
    if (ok) g.get(pos, vel);
    else printf("CUDA error: %s\n", cudaGetErrorString(cudaGetLastError()));
    return ok;
}

EphKey ephemerisKey(const BodySet& b, double dt, int physicsFlags) {
    EphKey k;
    k.integrationDt = dt; k.physicsFlags = physicsFlags;
    unsigned long long h = 1469598103934665603ull;
    auto mix = [&](const void* p, size_t n) { const unsigned char* c = (const unsigned char*)p; for (size_t i = 0; i < n; i++) { h ^= c[i]; h *= 1099511628211ull; } };
    mix(b.pos, sizeof(double3) * NUM_BODIES); mix(b.vel, sizeof(double3) * NUM_BODIES);
    mix(b.mass, sizeof(double) * NUM_BODIES); mix(b.spin, sizeof(double3) * NUM_BODIES);
    mix(&b.epochJD, sizeof(double)); mix(&b.frame0OffsetSec, sizeof(b.frame0OffsetSec));
    k.sourceHash = h;
    time_t now = time(nullptr); tm lt; localtime_s(&lt, &now);
    strftime(k.built, sizeof k.built, "%Y-%m-%d %H:%M", &lt);
    return k;
}

bool generateEphemeris(const BodySet& b, double startDay, double days, double dt, const char* outPath, int storeEvery, int physicsFlags) {
    const int n = NUM_BODIES;
    const long long skipSteps = llround(startDay * 86400.0 / dt);
    if (storeEvery < 1 || storeEvery > HISTORY_FRAMES) { printf("Bad stored frame step\n"); return false; }
    const double frameDt = dt * storeEvery;   // integration stays at dt; every storeEvery-th state is stored
    const long long frames = llround(days * 86400.0 / frameDt);
    if (skipSteps < 0 || frames < 2 || frames > 0x7fffffff / 2) { printf("Bad --start-day/--days\n"); return false; }
    const int chunk = 8640;

    NBodyGpu g(b, b.pos, b.vel);
    g.flags = physicsFlags;
    if (physicsFlags & 1) printf("Physics: Saturn's flattening (J2 %.6e, R %.0f km) on\n", SATURN_J2, SATURN_J2_R * 1e3);
    auto t0 = std::chrono::steady_clock::now();
    bool ok = g.advance(skipSteps, dt);
    auto t1 = std::chrono::steady_clock::now();

    BodySet start = b;
    g.get(start.pos, start.vel);
    start.epochJD = b.epochJD + (b.frame0OffsetSec + skipSteps * dt) / 86400.0;
    start.frame0OffsetSec = 0;

    std::vector<double3> out((size_t)n * frames);
    for (int i = 0; i < n; i++) out[(size_t)i * frames] = start.pos[i];   // frame 0 = start state
    // Each launch runs k stored frames = k * storeEvery steps (at most one day of steps per launch, under the
    // watchdog); history slot j holds the state after step j + 1, so stored frame m is slot m * storeEvery - 1.
    const int framesPerLaunch = std::max(1, chunk / storeEvery);
    std::vector<double3> tmp;
    // Progress about once a minute: console and <out>.progress.txt (percent, date reached, minutes left).
    const std::string progPath = std::string(outPath) + ".progress.txt";
    auto lastProg = std::chrono::steady_clock::now();
    auto progress = [&](long long done, bool final) {
        double frac = (double)done / (double)frames;
        double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
        double left = frac > 0 ? el * (1 - frac) / frac / 60.0 : 0;
        char line[256];
        snprintf(line, sizeof line, "bodies: %5.1f%% done, reached %s, %.1f min elapsed, about %.1f min left%s",
                 100 * frac, calendarAll(start.epochJD + done * frameDt / 86400.0).c_str(), el / 60, left, final ? " (finished)" : "");
        printf("%s\n", line); fflush(stdout);
        if (FILE* pf = fopen(progPath.c_str(), "w")) { fprintf(pf, "%s\n", line); fclose(pf); }
    };
    for (long long done = 1; ok && done < frames; ) {
        if (std::chrono::duration<double>(std::chrono::steady_clock::now() - lastProg).count() >= 60) {
            progress(done, false); lastProg = std::chrono::steady_clock::now();
        }
        int k = (int)std::min<long long>(framesPerLaunch, frames - done);
        ok = g.steps(k * storeEvery, dt);
        if (!ok) break;
        for (int i = 0; i < n; i++) {
            if (storeEvery == 1) {
                cudaMemcpy(&out[(size_t)i * frames + done], g.hist + (size_t)i * HISTORY_FRAMES, k * sizeof(double3), cudaMemcpyDeviceToHost);
            } else {   // one contiguous copy, then every storeEvery-th state (a strided GPU copy was 3x slower)
                tmp.resize((size_t)k * storeEvery);
                cudaMemcpy(tmp.data(), g.hist + (size_t)i * HISTORY_FRAMES, tmp.size() * sizeof(double3), cudaMemcpyDeviceToHost);
                for (int m = 0; m < k; m++) out[(size_t)i * frames + done + m] = tmp[(size_t)m * storeEvery + storeEvery - 1];
            }
        }
        done += k;
    }
    auto t2 = std::chrono::steady_clock::now();
    if (ok) progress(frames, true);
    if (!ok) { printf("CUDA error: %s\n", cudaGetErrorString(cudaGetLastError())); return false; }

    FILE* f = fopen(outPath, "wb");
    if (!f) { printf("Cannot write %s\n", outPath); return false; }
    int nb = n, nf = (int)frames, magic = kEphMagic, version = 2;
    EphKey key = ephemerisKey(b, dt, physicsFlags);
    key.startJD = start.epochJD;
    bool w = fwrite(&magic, sizeof(int), 1, f) == 1 && fwrite(&version, sizeof(int), 1, f) == 1
        && fwrite(&nb, sizeof(int), 1, f) == 1 && fwrite(&nf, sizeof(int), 1, f) == 1
        && fwrite(&frameDt, sizeof(double), 1, f) == 1
        && fwrite(&key, sizeof(EphKey), 1, f) == 1
        && fwrite(out.data(), sizeof(double3), out.size(), f) == out.size();
    fclose(f);
    if (!w) { printf("Write to %s failed\n", outPath); return false; }
    char note[256];
    snprintf(note, sizeof(note), "ephemeris %s: frame 0 is this epoch, %g s per frame (integrated at %g s), %d frames", outPath, frameDt, dt, nf);
    if (!writeBodyFile(bodySidecar(outPath), start, note)) return false;
    printf("Ephemeris: from %s, fast-forward %.3f days (%lld steps) in %.1f s, recorded %.3f days (%d frames) in %.1f s -> %s\n"
           "  frame 0 = %s; masses, spins and epoch in %s\n",
        b.source.c_str(), startDay, skipSteps, std::chrono::duration<double>(t1 - t0).count(), days, nf,
        std::chrono::duration<double>(t2 - t1).count(), outPath, calendarAll(start.epochJD).c_str(), bodySidecar(outPath).c_str());
    return true;
}

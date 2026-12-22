// --bench engine: raw GPU throughput of the shared RK4 propagator on translunar paths.
#include "bench_engine.h"
#include "propagator.cuh"
#include <device_launch_parameters.h>
#include <chrono>
#include <cstdio>

__global__ void benchEngineKernel(NavTable nav, MissionConfig cfg, int n, double t0, double tEnd,
                                  double3 earthP, double3 earthV, double3 U, double3 V,
                                  double vCirc, int* steps, double3* finalPos) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    ShipForceNear f{ nav };
    double th = 6.283185307179586 * i / n;
    double dv1 = 3.10e-3 + 0.10e-3 * ((i * 7919) % n) / (double)n;
    double3 rad = cos(th) * U + sin(th) * V, tan_ = -sin(th) * U + cos(th) * V;
    ShipState s; s.t = t0; s.r = earthP + cfg.parkingRadius * rad; s.v = earthV + (vCirc + dv1) * tan_;
    NearState at;
    f.sample(s.t, at);
    int k = 0;
    while (true) {
        double h = chooseStep(nav, at, s, 1, cfg.stepEta, cfg.stepMaxK, t0, tEnd);
        if (h == 0.0) break;
        rk4Step(f, s, at, h); k++;
        if (norm(s.r - at.p[NB_EARTH]) < cfg.earthRadius || norm(s.r - at.p[nav.target]) < cfg.targetRadius) break;
    }
    steps[i] = k;
    finalPos[i] = s.r;
}

std::string benchEngine(Ephemeris& eph, const MissionConfig& cfg, int n, double days) {
    NavTable nav = eph.deviceNav();
    double3 U, V, nn; eph.planeBasis(0, cfg, U, V, nn);
    double vCirc = sqrt(G_CONST * eph.mass[cfg.earthId] / cfg.parkingRadius);
    double tEnd = fmin(days * 86400.0, eph.nav.size() * eph.dt - eph.dt);
    int* d_steps; double3* d_fp;
    cudaMalloc(&d_steps, n * sizeof(int)); cudaMalloc(&d_fp, n * sizeof(double3));
    auto t0 = std::chrono::steady_clock::now();
    benchEngineKernel<<<(n + 127) / 128, 128>>>(nav, cfg, n, 0.0, tEnd, eph.nav[0].p[NB_EARTH], eph.nav[0].v[NB_EARTH], U, V, vCirc, d_steps, d_fp);
    cudaError_t err = cudaDeviceSynchronize();
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::vector<int> steps(n);
    cudaMemcpy(steps.data(), d_steps, n * sizeof(int), cudaMemcpyDeviceToHost);
    cudaFree(d_steps); cudaFree(d_fp);
    long long total = 0; for (int s : steps) total += s;
    char buf[512];
    snprintf(buf, sizeof(buf),
        "bench engine: %d translunar paths, up to %.1f days each (%s)\n"
        "  time %.2f s, %lld RK4 steps (%.0f per path), %.2e steps/s, %.0f path-days/s\n",
        n, tEnd / 86400.0, err == cudaSuccess ? "ok" : cudaGetErrorString(err),
        sec, total, (double)total / n, total / sec, n * (tEnd / 86400.0) / sec);
    return buf;
}

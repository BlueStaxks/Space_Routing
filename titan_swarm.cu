// GPU flights for the Titan swarms. See titan_swarm_gpu.h.
#include "titan_swarm_gpu.h"
#include "force_model.cuh"
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <cstdio>
#include <cmath>

namespace {

constexpr int kTSN = 11;
const int kTSId[kTSN] = { 0, 1, 2, 3, 9, 4, 5, 6, 16, 7, 8 };   // Sun, Mercury, Venus, Earth, Moon, Mars, Jupiter, Saturn, Titan, Uranus, Neptune
constexpr int kSlotSun = 0, kSlotSaturn = 7;

struct TSView {
    const double3* pos;   // slot-major positions
    int nf; double dt;
    double gm[kTSN], rad[kTSN], mass[kTSN];
    double3 spin[kTSN];
    double3 satPole;
};

__device__ inline void tsState(const TSView& V, int j, double t, double3& p, double3& v) {
    FullEphem E; E.pos = V.pos; E.numBodies = kTSN; E.numFrames = V.nf; E.dt = V.dt;
    fullSample(E, j, t, p, v);
}

__device__ inline double3 tsAccel(const TSView& V, double t, double3 r, double3 v) {
    double3 a = make_double3(0, 0, 0);
    for (int j = 0; j < kTSN; j++) {
        double3 p, w; tsState(V, j, t, p, w);
        if (j == kSlotSun) { a += calculateRelativisticAccel(r, v, p, w, V.mass[j], V.spin[j]); continue; }
        double3 d = p - r; double r2 = dot(d, d);
        a += (V.gm[j] / (r2 * sqrt(r2))) * d;
        if (j == kSlotSaturn) a += oblateJ2Accel(r - p, V.satPole, V.gm[j], SATURN_J2, SATURN_J2_R);
    }
    return a;
}

__global__ void tsFlyKernel(TSView V, TSState* s, const double* tEnd, int* ok, int n, double eta, double hMax, long long maxSteps) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    TSState x = s[i];
    double te = tEnd[i];
    int dir = te >= x.t ? 1 : -1;
    long long k = 0;
    int good = 1;
    while (dir * (te - x.t) > 1e-9) {
        double tau2 = 1e300; bool near = false;
        for (int j = 0; j < kTSN; j++) {
            double3 p, w; tsState(V, j, x.t, p, w);
            double3 d = x.r - p; double r2 = dot(d, d);
            if (r2 < V.rad[j] * V.rad[j]) near = true;
            tau2 = fmin(tau2, r2 * sqrt(r2) / V.gm[j]);
        }
        if (near) { good = 0; break; }
        double h = fmax(1.0, fmin(hMax, eta * sqrt(tau2)));
        if (dir * (x.t + dir * h - te) > 0) h = dir * (te - x.t);
        double hs = dir * h, hh = 0.5 * hs;
        double3 a1 = tsAccel(V, x.t, x.r, x.v);
        double3 r2 = x.r + hh * x.v, v2 = x.v + hh * a1; double3 a2 = tsAccel(V, x.t + hh, r2, v2);
        double3 r3 = x.r + hh * v2, v3 = x.v + hh * a2;  double3 a3 = tsAccel(V, x.t + hh, r3, v3);
        double3 r4 = x.r + hs * v3, v4 = x.v + hs * a3;  double3 a4 = tsAccel(V, x.t + hs, r4, v4);
        x.r = x.r + (hs / 6.0) * (x.v + 2.0 * v2 + 2.0 * v3 + v4);
        x.v = x.v + (hs / 6.0) * (a1 + 2.0 * a2 + 2.0 * a3 + a4);
        x.t += hs;
        if (++k > maxSteps) { good = 0; break; }
    }
    if (good) x.t = te;
    s[i] = x; ok[i] = good;
}

TSView gView;
double3* gPos = nullptr;
bool gReady = false;

bool cudaOk(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return true;
    printf("CUDA error in %s: %s\n", what, cudaGetErrorString(e));
    return false;
}

}  // namespace

bool tsGpuInit(const FullEphem& full, const double* radius, double3 saturnPole) {
    if (gReady) return true;
    size_t nf = (size_t)full.numFrames;
    std::vector<double3> h((size_t)kTSN * nf);
    for (int j = 0; j < kTSN; j++)
        for (size_t i = 0; i < nf; i++) h[(size_t)j * nf + i] = full.pos[(size_t)kTSId[j] * nf + i];
    if (!cudaOk(cudaMalloc(&gPos, h.size() * sizeof(double3)), "malloc ephemeris")) return false;
    if (!cudaOk(cudaMemcpy(gPos, h.data(), h.size() * sizeof(double3), cudaMemcpyHostToDevice), "copy ephemeris")) return false;
    gView.pos = gPos; gView.nf = (int)nf; gView.dt = full.dt; gView.satPole = saturnPole;
    for (int j = 0; j < kTSN; j++) {
        int id = kTSId[j];
        gView.mass[j] = full.mass[id]; gView.gm[j] = G_CONST * full.mass[id]; gView.rad[j] = radius[id]; gView.spin[j] = full.spin[id];
    }
    gReady = true;
    printf("  GPU swarm gravity set uploaded: 11 bodies x %zu frames (%.0f MB)\n", nf, h.size() * sizeof(double3) / 1e6);
    return true;
}

bool tsGpuFly(std::vector<TSState>& s, const std::vector<double>& tEnd, std::vector<int>& ok, double eta, double hMax, long long maxSteps) {
    int n = (int)s.size();
    ok.assign(n, 0);
    if (n == 0) return true;
    TSState* dS = nullptr; double* dT = nullptr; int* dO = nullptr;
    bool good = cudaOk(cudaMalloc(&dS, n * sizeof(TSState)), "malloc states") && cudaOk(cudaMalloc(&dT, n * sizeof(double)), "malloc times") &&
                cudaOk(cudaMalloc(&dO, n * sizeof(int)), "malloc flags");
    if (good) good = cudaOk(cudaMemcpy(dS, s.data(), n * sizeof(TSState), cudaMemcpyHostToDevice), "copy states") &&
                     cudaOk(cudaMemcpy(dT, tEnd.data(), n * sizeof(double), cudaMemcpyHostToDevice), "copy times");
    if (good) {
        int bs = 64;
        tsFlyKernel<<<(n + bs - 1) / bs, bs>>>(gView, dS, dT, dO, n, eta, hMax, maxSteps);
        good = cudaOk(cudaGetLastError(), "launch") && cudaOk(cudaDeviceSynchronize(), "kernel");
    }
    if (good) good = cudaOk(cudaMemcpy(s.data(), dS, n * sizeof(TSState), cudaMemcpyDeviceToHost), "copy back") &&
                     cudaOk(cudaMemcpy(ok.data(), dO, n * sizeof(int), cudaMemcpyDeviceToHost), "copy flags");
    cudaFree(dS); cudaFree(dT); cudaFree(dO);
    return good;
}

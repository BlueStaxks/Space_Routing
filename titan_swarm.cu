// GPU flights for the Titan swarms. See titan_swarm_gpu.h.
#include "titan_swarm_gpu.h"
#include "force_model.cuh"
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace {

constexpr int kTSN = 11;
const int kTSId[kTSN] = { 0, 1, 2, 3, 9, 4, 5, 6, 16, 7, 8 };   // Sun, Mercury, Venus, Earth, Moon, Mars, Jupiter, Saturn, Titan, Uranus, Neptune
constexpr int kSlotSun = 0, kSlotSaturn = 7;
constexpr int kBlock = 32;                                      // lanes per block (one warp)
constexpr long long kFirstRound = 1000, kLongestRound = 16000;  // steps per round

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

__global__ void tsFlyKernel(TSView V, ShipState* s, const double* tEnd, int* ok, int n, double eta, double hMax, long long maxSteps) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    ShipState x = s[i];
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

bool cudaOk(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return true;
    printf("CUDA error in %s: %s\n", what, cudaGetErrorString(e));
    return false;
}

// Device copies of the paths one launch flies.
struct Lanes {
    ShipState* s = nullptr; double* tEnd = nullptr; int* ok = nullptr;
    bool reserve(size_t n) {
        return cudaOk(cudaMalloc(&s, n * sizeof(ShipState)), "malloc states") && cudaOk(cudaMalloc(&tEnd, n * sizeof(double)), "malloc times") &&
               cudaOk(cudaMalloc(&ok, n * sizeof(int)), "malloc flags");
    }
    ~Lanes() { cudaFree(s); cudaFree(tEnd); cudaFree(ok); }
};

}  // namespace

bool tsGpuInit(const FullEphem& full, const double* radius, double3 saturnPole) {
    if (gPos) return true;
    size_t nf = (size_t)full.numFrames;
    std::vector<double3> h((size_t)kTSN * nf);
    for (int j = 0; j < kTSN; j++)
        for (size_t i = 0; i < nf; i++) h[(size_t)j * nf + i] = full.pos[(size_t)kTSId[j] * nf + i];
    if (!cudaOk(cudaMalloc(&gPos, h.size() * sizeof(double3)), "malloc ephemeris")) { gPos = nullptr; return false; }
    if (!cudaOk(cudaMemcpy(gPos, h.data(), h.size() * sizeof(double3), cudaMemcpyHostToDevice), "copy ephemeris")) { tsGpuFree(); return false; }
    gView.pos = gPos; gView.nf = (int)nf; gView.dt = full.dt; gView.satPole = saturnPole;
    for (int j = 0; j < kTSN; j++) {
        int id = kTSId[j];
        gView.mass[j] = full.mass[id]; gView.gm[j] = G_CONST * full.mass[id]; gView.rad[j] = radius[id]; gView.spin[j] = full.spin[id];
    }
    printf("  GPU swarm gravity set uploaded: 11 bodies x %zu frames (%.0f MB)\n", nf, h.size() * sizeof(double3) / 1e6);
    return true;
}

void tsGpuFree() { cudaFree(gPos); gPos = nullptr; }

// Neighbouring lanes run in lockstep, so one path that circles Saturn for 400,000 steps holds up 31
// others. The paths are therefore flown in rounds of limited length: after each round the finished ones
// leave and the rest are sorted by the steps they probably still need. The kernel writes back its whole
// state when it reaches the round's limit, so a path flown in rounds takes exactly the steps it takes in
// one go, and a path fails after maxSteps + 1 steps either way.
bool tsGpuFly(std::vector<ShipState>& s, const std::vector<double>& tEnd, std::vector<int>& ok, double eta, double hMax, long long maxSteps) {
    const int total = (int)s.size();
    ok.assign(total, 0);
    if (total == 0) return true;
    Lanes d;
    if (!d.reserve(total)) return false;
    std::vector<int> live(total);
    for (int i = 0; i < total; i++) live[i] = i;
    std::vector<ShipState> x(total);
    std::vector<double> te(total), left(total);
    std::vector<int> good(total);
    long long done = 0;
    for (long long round = kFirstRound; !live.empty(); round = round * 2 < kLongestRound ? round * 2 : kLongestRound) {
        const int n = (int)live.size();
        const long long limit = round < maxSteps - done ? round : maxSteps - done;
        const bool last = limit == maxSteps - done;
        for (int k = 0; k < n; k++) { x[k] = s[live[k]]; te[k] = tEnd[live[k]]; }
        if (!cudaOk(cudaMemcpy(d.s, x.data(), n * sizeof(ShipState), cudaMemcpyHostToDevice), "copy states") ||
            !cudaOk(cudaMemcpy(d.tEnd, te.data(), n * sizeof(double), cudaMemcpyHostToDevice), "copy times")) return false;
        tsFlyKernel<<<(n + kBlock - 1) / kBlock, kBlock>>>(gView, d.s, d.tEnd, d.ok, n, eta, hMax, limit);
        if (!cudaOk(cudaGetLastError(), "launch") || !cudaOk(cudaDeviceSynchronize(), "kernel") ||
            !cudaOk(cudaMemcpy(x.data(), d.s, n * sizeof(ShipState), cudaMemcpyDeviceToHost), "copy back") ||
            !cudaOk(cudaMemcpy(good.data(), d.ok, n * sizeof(int), cudaMemcpyDeviceToHost), "copy flags")) return false;
        std::vector<int> on;
        for (int k = 0; k < n; k++) {
            const int i = live[k];
            // Steps taken this round: all of them (limit + 1), unless it ended inside a body, which only
            // shows as a round without a single step.
            const double flown = fabs(x[k].t - s[i].t);
            const bool stuck = memcmp(&x[k], &s[i], sizeof(ShipState)) == 0;
            s[i] = x[k]; ok[i] = good[k];
            if (good[k] || stuck || last) continue;
            left[i] = fabs(tEnd[i] - x[k].t) / flown;
            on.push_back(i);
        }
        std::sort(on.begin(), on.end(), [&](int a, int b) { return left[a] != left[b] ? left[a] < left[b] : a < b; });
        live.swap(on);
        done += limit + 1;
    }
    return true;
}

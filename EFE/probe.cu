#include "probe.h"
#include "gpu.h"

namespace {

struct Place { int slot, i, j, k; float t[3]; double idx; };

// Six points in a row, from two before to three after: the weights for the value and for the slope at t (0 to 1).
__device__ __forceinline__ void weights(double t, double w[6], double d[6]) {
    for (int m = 0; m < 6; m++) {
        double value = 1, slope = 0;
        for (int n = 0; n < 6; n++) {
            if (n == m) continue;
            const double q = 1.0 / (m - n);
            slope = slope * (t - (n - 2)) * q + value * q;
            value *= (t - (n - 2)) * q;
        }
        w[m] = value;
        d[m] = slope;
    }
}

__global__ void probeKernel(const real* U, size_t vs, int nv, const Place* places, int count, double* out) {
    const int n = blockIdx.x;
    if (n >= count) return;
    const Place& p = places[n];
    for (int v = threadIdx.x; v < nv; v += blockDim.x) {
        double s[4] = { 0, 0, 0, 0 };
        if (p.slot >= 0) {
            double wx[6], wy[6], wz[6], dx[6], dy[6], dz[6];
            weights(p.t[0], wx, dx); weights(p.t[1], wy, dy); weights(p.t[2], wz, dz);
            const real* c = U + v * vs + (size_t)p.slot * BP3 + at(p.i, p.j, p.k);
            for (int k = 0; k < 6; k++) for (int j = 0; j < 6; j++) {
                double a = 0, b = 0;
                for (int i = 0; i < 6; i++) { const double f = c[(i - 2) + (j - 2) * SY + (k - 2) * SZ]; a += wx[i] * f; b += dx[i] * f; }
                s[0] += wz[k] * wy[j] * a;
                s[1] += wz[k] * wy[j] * b;
                s[2] += wz[k] * dy[j] * a;
                s[3] += dz[k] * wy[j] * a;
            }
        }
        double* o = out + 4 * (n * (size_t)nv + v);
        o[0] = s[0]; o[1] = s[1] * p.idx; o[2] = s[2] * p.idx; o[3] = s[3] * p.idx;
    }
}

} // namespace

std::vector<std::vector<double>> probe(const Grid& grid, const std::vector<std::vector<double>>& places) {
    const int count = (int)places.size(), nv = grid.variables;
    std::vector<Place> h(count);
    for (int n = 0; n < count; n++) {
        double local[3];
        Place& p = h[n];
        p.slot = grid.locate(places[n].data(), local);
        if (p.slot < 0) { p.i = p.j = p.k = 0; p.t[0] = p.t[1] = p.t[2] = 0; p.idx = 0; continue; }
        p.i = (int)local[0]; p.j = (int)local[1]; p.k = (int)local[2];
        p.t[0] = (float)(local[0] - p.i); p.t[1] = (float)(local[1] - p.j); p.t[2] = (float)(local[2] - p.k);
        p.idx = 1 / grid.infos[p.slot].dx;
    }
    std::vector<std::vector<double>> out(count, std::vector<double>(4 * nv));
    if (!count) return out;
    // kept from call to call: this runs at every step
    static Place* dPlaces = nullptr;
    static double* dOut = nullptr;
    static int room = 0;
    if (count * nv > room) {
        if (dPlaces) { GPU(cudaFree(dPlaces)); GPU(cudaFree(dOut)); }
        room = count * nv;
        dPlaces = gpuNew<Place>(room);
        dOut = gpuNew<double>(4 * (size_t)room);
    }
    gpuPut(dPlaces, h);
    probeKernel<<<count, 32>>>(grid.U, grid.stride(), nv, dPlaces, count, dOut);
    std::vector<double> flat(4 * (size_t)count * nv);
    gpuGet(flat.data(), dOut, flat.size());
    for (int n = 0; n < count; n++) std::copy(flat.begin() + 4 * (size_t)n * nv, flat.begin() + 4 * (size_t)(n + 1) * nv, out[n].begin());
    return out;
}

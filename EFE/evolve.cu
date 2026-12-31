#include "evolve.h"
#include "flow.h"
#include "gpu.h"
#include "stencil.cuh"

namespace {

constexpr int kThreads = BN * BN;            // one slice of a cube per thread group

// Waves leave through the world's edge: d_t f = -speed (d_r f + f / r). edges: which edges this point is on (bits as in BlockInfo).
__device__ __forceinline__ real leaving(const real* c, real idx, const real x[3], int edges, real speed) {
    const real r = sqrt(x[0] * x[0] + x[1] * x[1] + x[2] * x[2]);
    const real sum = x[0] * edgeSlope<real>(c, SX, edges & 1, edges & 2) + x[1] * edgeSlope<real>(c, SY, edges & 4, edges & 8)
                   + x[2] * edgeSlope<real>(c, SZ, edges & 16, edges & 32);
    return -speed * (sum * idx + c[0]) / r;
}

__device__ __forceinline__ Gas<real> gasHere(const real* c, size_t vs) { return { c[0], { c[vs], c[2 * vs], c[3 * vs] }, c[4 * vs], c[5 * vs] }; }

template <bool SCALAR, bool GAS>
__global__ void changeKernel(const real* U, real* dU, size_t vs, size_t dvs, const int* active, const BlockInfo* info,
                             PhysicsOf<real> ph, real keep, real dt) {
    constexpr int NV = SCALAR ? NV_SCALAR : NV_GRAVITY;
    const int slot = active[blockIdx.x / BN], i = threadIdx.x % BN, j = threadIdx.x / BN, k = blockIdx.x % BN;
    const BlockInfo& b = info[slot];
    const real idx = (real)(1.0 / b.dx);
    const real* c = U + (size_t)slot * BP3 + at(i, j, k);
    real rhs[NV];
    if (const int edges = edgesOf(b, i, j, k)) {
        const real x[3] = { (real)(b.x0[0] + i * b.dx), (real)(b.x0[1] + j * b.dx), (real)(b.x0[2] + k * b.dx) };
        for (int v = 0; v < NV; v++) rhs[v] = leaving(c + v * vs, idx, x, edges, (v == vAlpha || v == vK) ? real(1.4142135623730951) : real(1));
    } else {
        Point<real> p;
        ScalarPoint<real> f;
        Geometry<real> g;
        Matter<real> m;
        real moving[NV];
        readPoint<real, SCALAR>(c, vs, idx, ph.dissipation * real(1.0 / 64), p, f, moving);
        curvature(p, g);
        m.clear();
        if (SCALAR) scalarMatter(p, g, f, ph, m);
        if (GAS) gasMatter<real>(p, gasHere(c + NV * vs, vs), ph.gasG, m, nullptr);
        einstein(p, g, m, ph, rhs);
        if (SCALAR) scalarRhs(p, g, f, ph, rhs[NV - 2], rhs[NV - 1]);
        for (int v = 0; v < NV; v++) rhs[v] += moving[v];
    }
    real* d = dU + (size_t)slot * BN3 + i + BN * (j + BN * k);
    if (keep == 0) for (int v = 0; v < NV; v++) d[v * dvs] = dt * rhs[v];
    else for (int v = 0; v < NV; v++) d[v * dvs] = keep * d[v * dvs] + dt * rhs[v];
}

// a + b + c + more, where a, b and c almost cancel and nothing may be lost.
__device__ __forceinline__ real sum3(real a, real b, real c, real more) {
    const real s = a + b, y = s - a, t = s + c, z = t - s;
    return t + ((a - (s - y)) + (b - y) + (s - (t - z)) + (c - z) + more);
}

__device__ __forceinline__ void tidyPoint(real* c, real* k, size_t vs, size_t dvs) {
    // det(1 + e) - 1, written so that nothing of a tiny e is lost
    real e[6], a[6], hu[6];
    for (int s = 0; s < 6; s++) { e[s] = c[(vH + s) * vs]; a[s] = c[(vA + s) * vs]; }
    const real m = e[0] * e[3] + e[0] * e[5] + e[3] * e[5] - e[1] * e[1] - e[2] * e[2] - e[4] * e[4];
    const real d = sum3(e[0], e[3], e[5], k[vH * dvs] + k[(vH + 3) * dvs] + k[(vH + 5) * dvs]) + m + det3(e);
    const real f = expm1(-log1p(d) * real(1.0 / 3));
    for (int s = 0; s < 6; s++) {
        const real one = (s == 0 || s == 3 || s == 5) ? real(1) : real(0);
        addTo(c[(vH + s) * vs], k[(vH + s) * dvs], f * (e[s] + one));
        e[s] = c[(vH + s) * vs];
    }
    inverseDeviation(e, hu);
    const real tr = (sum3(a[0], a[3], a[5], k[vA * dvs] + k[(vA + 3) * dvs] + k[(vA + 5) * dvs]) + contract(hu, a)) * real(-1.0 / 3);
    for (int s = 0; s < 6; s++) addTo(c[(vA + s) * vs], k[(vA + s) * dvs], tr * (e[s] + ((s == 0 || s == 3 || s == 5) ? real(1) : real(0))));
    if (c[vW * vs] < real(-0.9999)) c[vW * vs] = real(-0.9999);
    if (c[vAlpha * vs] < real(-0.9999)) c[vAlpha * vs] = real(-0.9999);
}

__global__ void applyKernel(real* U, const real* dU, real* rest, size_t vs, size_t dvs, int nv, const int* active, real weight) {
    const int slot = active[blockIdx.x / BN], i = threadIdx.x % BN, j = threadIdx.x / BN, k = blockIdx.x % BN;
    const size_t n = (size_t)slot * BN3 + i + BN * (j + BN * k);
    real* c = U + (size_t)slot * BP3 + at(i, j, k);
    if (weight != 0) for (int v = 0; v < nv; v++) addTo(c[v * vs], rest[v * dvs + n], weight * dU[v * dvs + n]);
    tidyPoint(c, rest + n, vs, dvs);
}

struct Sums { double energy, momentum, volume; };

template <bool SCALAR, bool GAS>
__global__ void constraintKernel(const real* U, size_t vs, const int* active, const BlockInfo* info, PhysicsOf<real> ph,
                                 real minW, double within, Sums* out) {
    const int n = blockIdx.x / BN, slot = active[n], i = threadIdx.x % BN, j = threadIdx.x / BN, k = blockIdx.x % BN;
    const BlockInfo& b = info[slot];
    const real* c = U + (size_t)slot * BP3 + at(i, j, k);
    const double r2 = sq(b.x0[0] + i * b.dx) + sq(b.x0[1] + j * b.dx) + sq(b.x0[2] + k * b.dx);
    if (b.edge || !(r2 < within * within)) return;
    if (real(1) + c[vW * vs] < minW) return;             // a NaN goes on, so that it is seen
    const real idx = (real)(1.0 / b.dx);
    Point<real> p;
    ScalarPoint<real> f;
    Geometry<real> g;
    Matter<real> m;
    constexpr int NV = SCALAR ? NV_SCALAR : NV_GRAVITY;
    real moving[NV], dA[3][6], ddh[6][6], ham, mom[3];
    readPoint<real, SCALAR>(c, vs, idx, 0, p, f, moving);
    const real none[3] = { 0, 0, 0 };
    for (int s = 0; s < 6; s++) {
        const Slopes<real> q = slopes<real>(c + (vA + s) * vs, idx, none, 0);
        for (int a = 0; a < 3; a++) dA[a][s] = q.d1[a];
        hessian<real>(c + (vH + s) * vs, slopes<real>(c + (vH + s) * vs, idx, none, 0), idx, ddh[s]);
    }
    constraintGeometry(p, ddh, g);
    m.clear();
    if (SCALAR) scalarMatter(p, g, f, ph, m);
    if (GAS) gasMatter<real>(p, gasHere(c + NV * vs, vs), ph.gasG, m, nullptr);
    constraints(p, g, m, ph, dA, ham, mom);
    const double dV = b.dx * b.dx * b.dx;
    atomicAdd(&out[n].energy, dV * ham * ham);
    atomicAdd(&out[n].momentum, dV * (mom[0] * mom[0] + mom[1] * mom[1] + mom[2] * mom[2]));
    atomicAdd(&out[n].volume, dV);
}

} // namespace

void stepForward(Grid& grid, const Physics& physics, double dt, const GasRules& rules) {
    const int groups = grid.blockCount() * BN;
    const PhysicsOf<real> ph = physics.as<real>();
    const bool gas = grid.gasAt < grid.variables;
    const auto change = grid.gasAt >= NV_SCALAR ? (gas ? changeKernel<true, true> : changeKernel<true, false>) : (gas ? changeKernel<false, true> : changeKernel<false, false>);
    for (int s = 0; s < 5; s++) {
        grid.fillGhosts();
        if (gas && s == 0) findGas(grid);
        if (!physics.still) change<<<groups, kThreads>>>(grid.U, grid.dU, grid.stride(), grid.changeStride(), grid.dActive, grid.dInfo, ph, (real)kKeep[s], (real)dt);
        if (gas) gasChange(grid, rules, kKeep[s], dt);
        if (!physics.still) applyKernel<<<groups, kThreads>>>(grid.U, grid.dU, grid.rest, grid.stride(), grid.changeStride(), grid.gasAt, grid.dActive, (real)kAdd[s]);
        if (gas) gasApply(grid, rules, kAdd[s]);
    }
    GPU(cudaGetLastError());
}

void tidy(Grid& grid) {
    applyKernel<<<grid.blockCount() * BN, kThreads>>>(grid.U, grid.dU, grid.rest, grid.stride(), grid.changeStride(), grid.gasAt, grid.dActive, 0);
    GPU(cudaGetLastError());
}

ConstraintError constraintError(const Grid& grid, const Physics& physics, double minW, double within) {
    const int n = grid.blockCount();
    Sums* d = gpuNew<Sums>(n);
    GPU(cudaMemset(d, 0, n * sizeof(Sums)));
    const PhysicsOf<real> ph = physics.as<real>();
    grid.fillGhosts();
    const bool gas = grid.gasAt < grid.variables;
    const auto kernel = grid.gasAt >= NV_SCALAR ? (gas ? constraintKernel<true, true> : constraintKernel<true, false>) : (gas ? constraintKernel<false, true> : constraintKernel<false, false>);
    kernel<<<n * BN, kThreads>>>(grid.U, grid.stride(), grid.dActive, grid.dInfo, ph, (real)minW, within, d);
    std::vector<Sums> h(n);
    gpuGet(h.data(), d, n);
    GPU(cudaFree(d));
    Sums t{ 0, 0, 0 };
    for (const Sums& s : h) { t.energy += s.energy; t.momentum += s.momentum; t.volume += s.volume; }
    ConstraintError e;
    e.energy = sqrt(t.energy / t.volume);
    e.momentum = sqrt(t.momentum / t.volume);
    e.finite = std::isfinite(t.energy) && std::isfinite(t.momentum) && t.volume > 0;
    return e;
}

#include "flow.h"
#include "gpu.h"
#include "stencil.cuh"

namespace {

constexpr int kThreads = BN * BN;
constexpr int NF = BN + 1, kFaces = NF * BN;        // faces in a row of points; faces across one axis in a slice
constexpr float kDeep = 0.1f, kBottom = 0.02f;      // lapse: from here on inside a hole for sure; here the gas is taken away
constexpr real kPush = 6;                           // see heating
constexpr real kJump = 4;                           // more than this between the densities of two points is treated as an edge
constexpr real kSmooth = 0.7f;                      // densities that differ by less are not treated as a jump at the border of finer cubes

// The gas on one side of a face, from the five points a b c d e; c is the one beside the face on this side, d on the other.
__device__ __forceinline__ void side(const real* c, size_t vs, int s, bool plain, Gas<real>& g) {
    real* out = &g.rho;                              // rho, u[3], p, s lie in a row
    if (!(c[0] > 0)) { for (int v = 0; v < kGas; v++) out[v] = 0; return; }
    // Thin gas right beside thick gas: values between the two would let more matter than momentum flow out, until what is left flies off.
    if (!plain && fmax(c[s], c[-s]) < kJump * c[0]) {
        for (int v = 0; v < kGas; v++) {
            // density and pressure in units of their value here: the thinnest gas is treated like the thickest
            const real* q = c + v * vs;
            const real unit = v == 0 || v == 4 ? q[0] : real(1), k = real(1) / unit;
            out[v] = unit * halfway(k * q[-2 * s], k * q[-s], k * q[0], k * q[s], k * q[2 * s]);
        }
        // More entropy than on either side cannot be. Close to an edge nothing else is trusted beyond the two sides either. And a clump only
        // one or two points wide, in far thinner gas on both sides, has its own speed alone: with some of the speed of the gas that rushes in
        // it would never push back, and swallow all that comes.
        const bool edge = fmax(c[2 * s], c[-2 * s]) > kJump * c[0] || kJump * fmin(fmin(c[s], c[-s]), fmin(c[2 * s], c[-2 * s])) < c[0];
        for (int v = edge ? 0 : 5; v < kGas; v++) {
            const bool clump = kJump * fmax(c[s], c[-s]) < c[0] || real(16) * fmax(c[s], c[-2 * s]) < c[0];
            const real a = c[v * vs], b = v == 0 || v == 4 || (c[s] > 0 && (v == 5 || !clump)) ? c[v * vs + s] : a;
            out[v] = fmax(fmin(a, b), fmin(fmax(a, b), out[v]));
        }
        if (g.rho > real(0.2) * c[0] && g.p > real(0.2) * c[4 * vs]) return;
    }
    for (int v = 0; v < kGas; v++) out[v] = c[v * vs];
}

// What flows through the face between the points c - s and c, across axis d (HLLE).
__device__ __noinline__ void face(const real* c, size_t vs, int gasAt, int s, int d, real G, real out[kGas]) {
    const real* q = c + gasAt * vs;
    if (!(q[0] > 0) && !(q[-s] > 0)) { for (int n = 0; n < kGas; n++) out[n] = 0; return; }
    const auto between = [&](int v) { const real* f = c + v * vs; return (real(7) * (f[-s] + f[0]) - (f[-2 * s] + f[s])) * real(1.0 / 12); };
    const real W = fmax(real(1) + between(vW), real(1e-3)), alpha = fmax(real(1) + between(vAlpha), real(1e-4)), beta = between(vBeta + d);
    real h[6], hu[6];
    for (int n = 0; n < 6; n++) h[n] = between(vH + n) + ((n == 0 || n == 3 || n == 5) ? real(1) : real(0));
    inverse3(h, hu);
    Gas<real> a, b;
    side(q - s, vs, s, alpha < kDeep, a);
    side(q, vs, -s, alpha < kDeep, b);
    real ca[kGas], cb[kGas], fa[kGas], fb[kGas], slowA, slowB, fastA, fastB;
    flow(a, W, h, hu[sym(d, d)], alpha, beta, d, G, ca, fa, slowA, fastA);
    flow(b, W, h, hu[sym(d, d)], alpha, beta, d, G, cb, fb, slowB, fastB);
    const real up = fmax(fmax(fastA, fastB), real(0)), down = fmin(fmin(slowA, slowB), real(0)), k = real(1) / (up - down + real(1e-20));
    for (int n = 0; n < kGas; n++) out[n] = k * ((up * fa[n] - down * fb[n]) + up * down * (cb[n] - ca[n]));
}

// What the pressure at the point o carries and pushes along the axis d: the flow of its gas without the matter. (A function of its own, not
// inlined: else the kernel needs more registers than its 272 threads can have.)
__device__ __noinline__ void pressureFlow(const real* o, size_t vs, int gasAt, int d, real G, real out[kGas]) {
    const Gas<real> light{ real(1e-30), { o[(gasAt + 1) * vs], o[(gasAt + 2) * vs], o[(gasAt + 3) * vs] }, o[(gasAt + 4) * vs], 0 };
    real h[6], has[kGas], slow, fast;
    for (int n = 0; n < 6; n++) h[n] = o[(vH + n) * vs] + ((n == 0 || n == 3 || n == 5) ? real(1) : real(0));
    const real W = fmax(real(1) + o[vW * vs], real(1e-3)), alpha = fmax(real(1) + o[vAlpha * vs], real(1e-4));
    flow(light, W, h, real(1), alpha, o[(vBeta + d) * vs], d, G, has, out, slow, fast);
}

// What flows through the outermost face of a cube beside its point p (0 or BN - 1 along the axis d), if there are finer cubes behind it and the gas
// jumps there: as much as through theirs, on average. Else a shock could stick at the border, and the gas that runs into it would be lost. Their
// faces lie a quarter of our step farther along the axis than ours: see perWidth. False: the usual way is better.
__device__ __noinline__ bool finerFace(const real* U, size_t vs, int gasAt, int slot, const BlockInfo& b, const int* finer, const int p[3], int d, real G, real out[kGas]) {
    const bool up = p[d] > 0;
    const int nb = b.nb[direction(d == 0 ? 2 * up - 1 : 0, d == 1 ? 2 * up - 1 : 0, d == 2 ? 2 * up - 1 : 0)];
    if (nb > BlockInfo::kFiner) return false;
    const int step[3] = { SX, SY, SZ }, s = up ? step[d] : -step[d], e = (d + 1) % 3, f = (d + 2) % 3;
    const real* q = U + gasAt * vs + (size_t)slot * BP3 + at(p[0], p[1], p[2]);
    real high = 0, low = real(1e30);
    for (int n = 0; n < 36; n++) {                       // our point, the one before it and the two behind it, and the same in the eight rows around
        const real r = q[(n / 9 - 1) * s + (n % 3 - 1) * step[e] + (n / 3 % 3 - 1) * step[f]];
        high = fmax(high, r);
        low = fmin(low, r);
    }
    if (!(low < real(kSmooth) * high)) return false;
    for (int n = 0; n < kGas; n++) out[n] = 0;
    for (int m = 0; m < 9; m++) {
        int i[3], child = up ? 0 : 1 << d;
        i[d] = up ? 0 : BN;
        i[e] = 2 * p[e] + m % 3 - 1;
        i[f] = 2 * p[f] + m / 3 - 1;
        if (i[e] >= BN) { i[e] -= BN; child += 1 << e; }
        if (i[f] >= BN) { i[f] -= BN; child += 1 << f; }
        real part[kGas];
        const real* there = U + (size_t)finer[8 * (BlockInfo::kFiner - nb) + child] * BP3 + at(i[0], i[1], i[2]);
        face(there, vs, gasAt, step[d], d, G, part);
        real share = (m % 3 == 1 ? real(0.5) : real(0.25)) * (m / 3 == 1 ? real(0.5) : real(0.25));
        if ((up ? part[0] : -part[0]) > 0) {             // One of their faces can lie between two or four of our points. What goes out there comes
            const real* beside = q + (m % 3 - 1) * step[e];         // from those that have gas: an empty one cannot give any
            const int over = (m / 3 - 1) * step[f];
            const real all = q[0] + q[over] + beside[0] + beside[over];
            const real even = share;
            share *= all > 0 ? real(4) * q[0] / all : real(0);
            // What the pressure carries and pushes comes from those that have pressure: else gas at rest beside thicker gas would start to blow.
            const real *o = up ? there - step[d] : there, *r = q + 4 * vs, *t = beside + 4 * vs, press = r[0] + r[over] + t[0] + t[over];
            real warm[kGas];
            pressureFlow(o, vs, gasAt, d, G, warm);
            if (press > 0) for (int n = 1; n < 5; n++) out[n] += (even * real(4) * r[0] / press - share) * warm[n];
        }
        for (int n = 0; n < kGas; n++) out[n] += share * part[n];
    }
    return true;
}

// How the pressure at a point is to be worked out a moment later (see recover in gas.h). out[0]: the most entropy of the gas there and right
// beside it now: more cannot arrive. out[1]: kTrust where the energy can be trusted: the pressure is nearly the same all around, and not tiny
// beside the energy of the motion. Elsewhere the most entropy that a collision can give: where gas runs into gas with a jump in speed, the
// pressure behind the shock is at most the one in front + density in front * jump * ((G + 1) / 2 * jump + the sound's speed in front). (A shock
// is about three points wide, so two points see only a part of the jump: hence kPush.) Only as much of the jump counts as the gas is squeezed
// by in all directions together: gas that is only sheared runs into nothing. And a shock makes gas at most (G * Lorentz factor + 1) / (G - 1)
// times denser, at first a little more, and there is more gas to come: otherwise it is the edge of a star, where the last two or three points
// are always a little out of step. Below 0: the same, but the energy may only add to the entropy. So it is beside far denser gas: thin gas there
// gets a little of its energy wrong, and would seem too cold.
__device__ __noinline__ void heating(const real* c, size_t vs, int gasAt, real G, real cold, real out[2]) {
    const real h[6] = { real(1) + c[vH * vs], c[(vH + 1) * vs], c[(vH + 2) * vs], real(1) + c[(vH + 3) * vs], c[(vH + 4) * vs], real(1) + c[(vH + 5) * vs] };
    const int step[3] = { SX, SY, SZ };
    const real* q = c + gasAt * vs;
    const real rho = q[0], own[3] = { q[vs], q[2 * vs], q[3 * vs] };
    real most = rho > 0 ? q[5 * vs] : real(0), push = 0, high = q[4 * vs], low = high, squeeze = 0, jump2 = 0, front = 0, wave = 0, base = 0;
    bool edge = false;
    for (int d = 0; d < 3; d++) {
        real thick[5], v[5], sound[5], fast = 0;
        const real left = q[-3 * step[d]], right = q[3 * step[d]];
        for (int n = 0; n < 5; n++) {
            const real* b = q + (n - 2) * step[d];
            thick[n] = b[0];
            if (!(b[0] > 0)) continue;
            v[n] = b[(1 + d) * vs] * sqrt(h[sym(d, d)]);
            sound[n] = sqrt(G * b[4 * vs] / (b[0] + G / (G - real(1)) * b[4 * vs]));
            if (n == 1 || n == 3) most = fmax(most, b[5 * vs]);
            if (b[0] > kJump * rho) edge = true;
        }
        high = fmax(high, fmax(q[4 * vs - step[d]], q[4 * vs + step[d]]));
        low = fmin(low, fmin(q[4 * vs - step[d]], q[4 * vs + step[d]]));
        if (rho > 0) for (int n = 0; n < 3; n++) if (thick[n] > 0 && thick[n + 2] > 0) {
            const bool up = thick[n + 2] > thick[n];                                   // the thin side comes from the left
            const real into = v[n] - v[n + 2], thin = up ? thick[n] : thick[n + 2], behind = up ? (n ? thick[n - 1] : left) : (n < 2 ? thick[n + 3] : right);
            if (into > real(0.1) * fmax(sound[n], sound[n + 2]) && behind > real(0.5) * thin
                && real(3) * (G * sqrt(real(1) + into * into) + real(1)) * thin > (G - real(1)) * fmax(thick[n], thick[n + 2])) {
                const int m = up ? n : n + 2;
                fast = fmax(fast, into);
                if (thin > front) { front = thin; wave = sound[m]; base = q[4 * vs + (m - 2) * step[d]]; }
            }
        }
        jump2 += fast * fast;
        int a = 0, b = 4;                                                              // the outermost points with gas
        while (a < 2 && !(thick[a] > 0)) a++;
        while (b > 2 && !(thick[b] > 0)) b--;
        if (rho > 0) squeeze += v[a] - v[b];
    }
    const real jump = fmin(sqrt(jump2), squeeze);
    if (jump > real(0.3) * wave) push = base + front * jump * (kPush * jump + real(2) * wave);
    out[0] = most;
    const real limit = push > 0 ? fmax(log(push) - log(cold) - G * log(rho), real(0)) : real(0);        // (push / cold can be too small for a float)
    out[1] = high < real(1.5) * low && q[4 * vs] > real(0.01) * rho * quad(h, own, own) ? real(kTrust) : edge ? -limit : limit;
}

// One group of 17 x 16 threads per cube.
__global__ void gasChangeKernel(const real* U, const real* C, real* dU, real* heat, size_t vs, size_t dvs, int gasAt, const int* list, const BlockInfo* info, const int* finer,
                                real G, real cold, real keep, real dt) {
    __shared__ real acrossX[kFaces][kGas], acrossY[kFaces][kGas];
    __shared__ bool other[4][BN];                    // whether what flows through the outermost faces (low x, high x, low y, high y) is that of finer cubes
    const int slot = list[blockIdx.x], t = threadIdx.x, f = t % NF, r = t / NF, i = t % BN, j = t / BN;
    const real idx = (real)(1.0 / info[slot].dx);
    const real* u = U + (size_t)slot * BP3;
    const bool mine = t < BN * BN;
    const auto outermost = [&](int x, int y, int z, int d, real out[kGas]) { const int p[3] = { x, y, z }; return finerFace(U, vs, gasAt, slot, info[slot], finer, p, d, G, out); };
    const bool ends = f == 0 || f == BN;
    const int last = f ? BN - 1 : 0;
    real below[kGas], above[kGas];
    const bool under = mine && outermost(i, j, 0, 2, below);
    if (mine && !under) face(u + at(i, j, 0), vs, gasAt, SZ, 2, G, below);
    for (int k = 0; k < BN; k++) {
        const bool inX = ends && outermost(last, r, k, 0, acrossX[t]), inY = ends && outermost(r, last, k, 1, acrossY[t]), over = mine && k == BN - 1 && outermost(i, j, k, 2, above);
        if (ends) { other[f ? 1 : 0][r] = inX; other[f ? 3 : 2][r] = inY; }
        if (!inX) face(u + at(f, r, k), vs, gasAt, SX, 0, G, acrossX[t]);
        if (!inY) face(u + at(r, f, k), vs, gasAt, SY, 1, G, acrossY[t]);
        if (mine && !over) face(u + at(i, j, k + 1), vs, gasAt, SZ, 2, G, above);
        __syncthreads();
        if (mine) {
            const real* c = u + at(i, j, k);
            const size_t n0 = (size_t)slot * BN3 + i + BN * (j + BN * k);
            real source[kGas] = { 0, 0, 0, 0, 0, 0 }, limits[2];
            heating(c, vs, gasAt, G, cold, limits);
            heat[n0] = limits[0];
            heat[dvs + n0] = limits[1];
            const bool low[3] = { i == 0 && other[0][j], j == 0 && other[2][i], k == 0 && under }, high[3] = { i == BN - 1 && other[1][j], j == BN - 1 && other[3][i], over };
            const int step[3] = { SX, SY, SZ };
            for (int e = 0; e < 4; e++) {        // The middle of a cell that ends at finer cubes lies an eighth of a step farther along that axis: there gravity is needed.
                const real share = e < 3 ? (low[e] || high[e] ? real(0.125) : real(0)) : real(1) - real(0.125) * ((low[0] || high[0]) + (low[1] || high[1]) + (low[2] || high[2]));
                const real *at = e < 3 ? c + step[e] : c, *own = c + gasAt * vs;       // gravity from there, but it pulls at the point's own gas
                const Gas<real> g{ own[0], { own[vs], own[2 * vs], own[3 * vs] }, own[4 * vs], 0 };
                if (share == 0 || !(g.rho > 0)) continue;
                Point<real> p;
                Matter<real> m;
                p.W = real(1) + at[vW * vs];
                p.K = at[vK * vs];
                p.alpha = real(1) + at[vAlpha * vs];
                const real i12 = idx * real(1.0 / 12);
                const auto slope = [&](int v, int a) { const real* q = at + v * vs; const int s = step[a]; return i12 * (real(8) * (q[s] - q[-s]) - (q[2 * s] - q[-2 * s])); };
                for (int n = 0; n < 6; n++) { p.h[n] = at[(vH + n) * vs] + ((n == 0 || n == 3 || n == 5) ? real(1) : real(0)); p.A[n] = at[(vA + n) * vs]; }
                for (int a = 0; a < 3; a++) {
                    p.dW[a] = slope(vW, a);
                    p.dAlpha[a] = slope(vAlpha, a);
                    for (int n = 0; n < 3; n++) p.dBeta[a][n] = slope(vBeta + n, a);
                    for (int n = 0; n < 6; n++) p.dh[a][n] = slope(vH + n, a);
                }
                m.clear();
                real part[kGas];
                gasMatter(p, g, G, m, part);
                for (int n = 0; n < kGas; n++) source[n] += share * part[n];
            }
            const auto perWidth = [](bool low, bool high) { return real(1) / (real(1) - (low ? real(0.25) : real(0)) + (high ? real(0.25) : real(0))); };
            const real px = perWidth(low[0], high[0]), py = perWidth(low[1], high[1]), pz = perWidth(low[2], high[2]);
            for (int n = 0; n < kGas; n++) {
                real rate = source[n] - idx * (px * (acrossX[i + 1 + NF * j][n] - acrossX[i + NF * j][n]) + py * (acrossY[j + 1 + NF * i][n] - acrossY[j + NF * i][n]) + pz * (above[n] - below[n]));
                if (real(1) + c[vAlpha * vs] < kBottom) rate -= real(0.2) * C[n * dvs + n0];
                real& d = dU[(gasAt + n) * dvs + n0];
                d = keep == 0 ? dt * rate : keep * d + dt * rate;
                below[n] = above[n];
            }
        }
        __syncthreads();
    }
}

__global__ void gasApplyKernel(real* U, real* C, const real* dU, const real* heat, real* rest, size_t vs, size_t dvs, int gasAt, const int* list, GasRules rules, real weight) {
    const int slot = list[blockIdx.x / BN], i = threadIdx.x % BN, j = threadIdx.x / BN, k = blockIdx.x % BN;
    const size_t n0 = (size_t)slot * BN3 + i + BN * (j + BN * k);
    const real* u = U + (size_t)slot * BP3 + at(i, j, k);
    real* show = U + gasAt * vs + (size_t)slot * BP3 + at(i, j, k);
    const real* d = dU + gasAt * dvs + n0;
    real* w = rest + gasAt * dvs + n0;
    real* c = C + n0;
    if (c[0] == 0 && d[0] == 0 && show[0] == 0) return;                     // nothing was here and nothing came
    double x[kGas], before[kGas], h[6];
    for (int n = 0; n < kGas; n++) {
        if (weight != 0) addTo(c[n * dvs], w[n * dvs], weight * d[n * dvs]);
        x[n] = before[n] = (double)c[n * dvs] + (double)w[n * dvs];         // the two together are good to 14 digits
    }
    for (int n = 0; n < 6; n++) h[n] = (double)u[(vH + n) * vs] + ((n == 0 || n == 3 || n == 5) ? 1.0 : 0.0);
    Gas<double> g;
    const double W = fmax(1.0 + (double)u[vW * vs], 1e-3);
    recover(x, W, h, rules, 1.0 + u[vAlpha * vs] < kDeep ? 3.0 : rules.fastest, (double)heat[n0], (double)heat[dvs + n0], g);
    for (int n = 0; n < kGas; n++) if (x[n] != before[n]) { c[n * dvs] = (real)x[n]; w[n * dvs] = (real)(x[n] - (double)c[n * dvs]); }
    show[0] = (real)g.rho;
    for (int n = 0; n < 3; n++) show[(1 + n) * vs] = (real)g.u[n];
    show[4 * vs] = (real)g.p;
    show[5 * vs] = (real)g.s;
}

__global__ void gasStartKernel(real* U, real* C, real* rest, size_t vs, size_t dvs, int gasAt, const int* list, GasRules rules) {
    const int slot = list[blockIdx.x / BN], i = threadIdx.x % BN, j = threadIdx.x / BN, k = blockIdx.x % BN;
    const size_t n0 = (size_t)slot * BN3 + i + BN * (j + BN * k);
    const real* u = U + (size_t)slot * BP3 + at(i, j, k);
    real* q = U + gasAt * vs + (size_t)slot * BP3 + at(i, j, k);
    double x[kGas] = { 0, 0, 0, 0, 0, 0 }, h[6];
    for (int n = 0; n < 6; n++) h[n] = (double)u[(vH + n) * vs] + ((n == 0 || n == 3 || n == 5) ? 1.0 : 0.0);
    q[5 * vs] = q[0] > 0 ? (real)fmax(log((double)q[4 * vs] / (rules.coldest * pow((double)q[0], rules.G))), 0.0) : real(0);
    if (q[0] > 0) conserved(Gas<double>{ q[0], { q[vs], q[2 * vs], q[3 * vs] }, q[4 * vs], q[5 * vs] }, fmax(1.0 + (double)u[vW * vs], 1e-3), h, rules.G, x);
    for (int n = 0; n < kGas; n++) { real& c = C[n * dvs + n0]; c = (real)x[n]; rest[(gasAt + n) * dvs + n0] = (real)(x[n] - (double)c); }
}

// Whether a cube or its copies have any gas; the largest density and the smallest lapse there.
__global__ void stateKernel(const real* U, size_t vs, int gasAt, bool gas, const int* active, CubeState* out) {
    __shared__ float dense[256], slow[256];
    const int slot = active[blockIdx.x], t = threadIdx.x;
    const real* r = U + (size_t)slot * BP3;
    float a = 0, b = 1e30f;
    for (int n = t; n < BP3; n += 256) { if (gas) a = fmaxf(a, (float)r[gasAt * vs + n]); b = fminf(b, 1 + (float)r[vAlpha * vs + n]); }
    dense[t] = a; slow[t] = b;
    __syncthreads();
    for (int w = 128; w; w >>= 1) {
        if (t < w) { dense[t] = fmaxf(dense[t], dense[t + w]); slow[t] = fminf(slow[t], slow[t + w]); }
        __syncthreads();
    }
    if (t == 0) out[blockIdx.x] = { dense[0], slow[0] };
}

struct Part { double matter, at[3]; };

__global__ void sumKernel(const real* U, const real* C, size_t vs, int gasAt, const int* active, const BlockInfo* info, double3 middle, double reach, Part* out) {
    // one thread per cube: only looked at now and then
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    const int slot = active[n];
    if (slot < 0) return;
    const BlockInfo& b = info[slot];
    const double dV = b.dx * b.dx * b.dx;
    // beside finer cubes a cell ends where theirs begin
    const auto width = [&](int n, int x, int y, int z) {
        return n == 0 && b.nb[direction(-x, -y, -z)] <= BlockInfo::kFiner ? 0.75 : n == BN - 1 && b.nb[direction(x, y, z)] <= BlockInfo::kFiner ? 1.25 : 1.0;
    };
    Part p{};
    for (int k = 0; k < BN; k++) for (int j = 0; j < BN; j++) for (int i = 0; i < BN; i++) {
        const real* q = U + gasAt * vs + (size_t)slot * BP3 + at(i, j, k);
        if (!(q[0] > 0)) continue;
        const double x[3] = { b.x0[0] + i * b.dx, b.x0[1] + j * b.dx, b.x0[2] + k * b.dx };
        if (sq(x[0] - middle.x) + sq(x[1] - middle.y) + sq(x[2] - middle.z) > reach * reach) continue;
        const double m = dV * width(i, 1, 0, 0) * width(j, 0, 1, 0) * width(k, 0, 0, 1) * C[(size_t)slot * BN3 + i + BN * (j + BN * k)];
        p.matter += m;
        for (int a = 0; a < 3; a++) p.at[a] += m * x[a];
    }
    out[n] = p;
}

std::vector<Part> parts(const Grid& grid, const double at[3], double reach) {
    std::vector<int> list = grid.active;
    while (list.size() % 64) list.push_back(-1);
    const int n = (int)list.size();
    int* dList = gpuNew<int>(n);
    gpuPut(dList, list);
    Part* d = gpuNew<Part>(n);
    GPU(cudaMemset(d, 0, n * sizeof(Part)));
    sumKernel<<<n / 64, 64>>>(grid.U, grid.C, grid.stride(), grid.gasAt, dList, grid.dInfo, make_double3(at[0], at[1], at[2]), reach, d);
    std::vector<Part> h(n);
    gpuGet(h.data(), d, n);
    GPU(cudaFree(d));
    GPU(cudaFree(dList));
    return h;
}

} // namespace

std::vector<CubeState> cubeStates(const Grid& grid) {
    const int n = grid.blockCount();
    CubeState* d = gpuNew<CubeState>(n);
    stateKernel<<<n, 256>>>(grid.U, grid.stride(), grid.gasAt, grid.gasAt < grid.variables, grid.dActive, d);
    std::vector<CubeState> h(n), bySlot(grid.maxBlocks, { 0, 1 });
    gpuGet(h.data(), d, n);
    GPU(cudaFree(d));
    for (int a = 0; a < n; a++) bySlot[grid.active[a]] = h[a];
    return bySlot;
}

void findGas(Grid& grid) {
    const std::vector<CubeState> s = cubeStates(grid);
    std::vector<int> list;
    for (int slot : grid.active) if (s[slot].densest > 0) list.push_back(slot);
    grid.gasCubes = (int)list.size();
    gpuPut(grid.dGas, list);
}

void gasChange(Grid& grid, const GasRules& rules, double keep, double dt) {
    if (grid.gasCubes) gasChangeKernel<<<grid.gasCubes, kFaces>>>(grid.U, grid.C, grid.dU, grid.heat, grid.stride(), grid.changeStride(), grid.gasAt, grid.dGas, grid.dInfo, grid.dFiner,
                                                                  (real)rules.G, (real)rules.coldest, (real)keep, (real)dt);
}

void gasApply(Grid& grid, const GasRules& rules, double weight) {
    if (grid.gasCubes) gasApplyKernel<<<grid.gasCubes * BN, kThreads>>>(grid.U, grid.C, grid.dU, grid.heat, grid.rest, grid.stride(), grid.changeStride(), grid.gasAt, grid.dGas, rules, (real)weight);
}

void gasStart(Grid& grid, const GasRules& rules, const std::vector<int>& slots) {
    if (slots.empty()) return;
    int* d = gpuNew<int>(slots.size());
    gpuPut(d, slots);
    gasStartKernel<<<(int)slots.size() * BN, kThreads>>>(grid.U, grid.C, grid.rest, grid.stride(), grid.changeStride(), grid.gasAt, d, rules);
    GPU(cudaDeviceSynchronize());
    GPU(cudaFree(d));
}

double gasMass(const Grid& grid) {
    const double none[3] = { 0, 0, 0 };
    double m = 0;
    for (const Part& p : parts(grid, none, 1e30)) m += p.matter;
    return m;
}

bool gasMiddle(const Grid& grid, double at[3], double reach) {
    double m = 0, x[3] = { 0, 0, 0 };
    for (const Part& p : parts(grid, at, reach)) { m += p.matter; for (int a = 0; a < 3; a++) x[a] += p.at[a]; }
    if (!(m > 0)) return false;
    for (int a = 0; a < 3; a++) at[a] = x[a] / m;
    return true;
}

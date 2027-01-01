// Gas in flat space: a wall between dense hot gas and thin cold gas is taken away (Marti and Mueller's problem 1). A shock
// runs off at 0.83 of the speed of light. The exact solution is known. Run along x, y and z, at two spacings, and once
// through cubes of different size.
#include "../evolve.h"
#include "../flow.h"
#include "../gpu.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <random>

constexpr double G = 5.0 / 3, kTime = 0.2;
struct State { double rho, v, p; };

static State exact(double xi) {                 // at x / t
    const double rhoL = 10, pL = 13.33, pStar = 1.4476858, vStar = 0.71399025, left = 2.6394078, right = 5.0706176, s = sqrt(G - 1);
    if (xi > 0.82837274) return { 1, 0, 1e-6 };
    if (xi > vStar) return { right, vStar, pStar };
    if (xi > 0.16722183) return { left, vStar, pStar };
    const auto sound = [](double rho, double p) { return sqrt(G * p / (rho + G / (G - 1) * p)); };
    const double c0 = sound(rhoL, pL), K = pL / pow(rhoL, G);
    if (xi < -c0) return { rhoL, 0, pL };
    // inside the fan: v + the sound's invariant stays, and x / t = (v - c) / (1 - v c)
    const auto F = [&](double c) { return log((s + c) / (s - c)) / s; };
    double lo = 1e-6, hi = c0;
    for (int n = 0; n < 100; n++) {
        const double c = 0.5 * (lo + hi), v = tanh(F(c0) - F(c));
        if ((v - c) / (1 - v * c) > xi) lo = c; else hi = c;
    }
    const double c = 0.5 * (lo + hi), h = 1 / (1 - c * c / (G - 1)), t = (h - 1) * (G - 1) / G, rho = pow(t / K, 1 / (G - 1));
    return { rho, tanh(F(c0) - F(c)), rho * t };
}

struct Result { double rho, v, p, matter, peak; int cubes; };

static Result run(int axis, int level, bool mixed) {
    GridShape shape;
    shape.halfWidth = 0.5;
    shape.maxLevel = level;
    const int gas = NV_GRAVITY;
    Grid grid(shape, gas + kGas, level > 1 ? 4100 : 520, gas, G);
    grid.arrange([&](const double c[3], double, int l, bool) { return l < (mixed && c[axis] < 0.0625 ? level - 1 : level); });
    std::vector<real> host(BP3);
    for (int slot : grid.active) {
        const BlockInfo& b = grid.infos[slot];
        for (int v = 0; v < kGas; v += 4) {
            std::fill(host.begin(), host.end(), real(0));
            for (int k = 0; k < BN; k++) for (int j = 0; j < BN; j++) for (int i = 0; i < BN; i++) {
                const double x[3] = { b.x0[0] + i * b.dx, b.x0[1] + j * b.dx, b.x0[2] + k * b.dx };
                host[at(i, j, k)] = (real)(x[axis] < 0 ? (v ? 13.33 : 10) : (v ? 1e-6 : 1));
            }
            gpuPut(grid.U + (size_t)(gas + v) * grid.stride() + (size_t)slot * BP3, host.data(), BP3);
        }
    }
    const GasRules rules{ G, 1e-8, 1e-8, 50 };
    gasStart(grid, rules, grid.active);
    Physics ph;
    ph.still = 1;
    ph.gasG = G;
    Result r{ 0, 0, 0, 0, 0, grid.blockCount() };
    const double before = gasMass(grid);
    const int steps = (int)ceil(kTime / (0.35 * grid.finestSpacing()));
    for (int n = 0; n < steps; n++) stepForward(grid, ph, kTime / steps, rules);
    r.matter = gasMass(grid) / before - 1;
    // along the middle line
    std::vector<real> u(BP3), rho(BP3), p(BP3);
    for (int slot : grid.active) {
        const BlockInfo& b = grid.infos[slot];
        const int e = (axis + 1) % 3, f = (axis + 2) % 3;
        if (!(b.x0[e] > 0 && b.x0[e] < b.dx && b.x0[f] > 0 && b.x0[f] < b.dx)) continue;
        gpuGet(rho.data(), grid.U + (size_t)gas * grid.stride() + (size_t)slot * BP3, BP3);
        gpuGet(u.data(), grid.U + (size_t)(gas + 1 + axis) * grid.stride() + (size_t)slot * BP3, BP3);
        gpuGet(p.data(), grid.U + (size_t)(gas + 4) * grid.stride() + (size_t)slot * BP3, BP3);
        for (int n = 0; n < BN; n++) {
            int q[3];
            q[axis] = n; q[e] = q[f] = 0;
            const double x = b.x0[axis] + n * b.dx;
            if (fabs(x) > 0.3) continue;
            State s{ 0, 0, 0 };
            for (int m = 0; m < 20; m++) { const State t = exact((x + ((m + 0.5) / 20 - 0.5) * b.dx) / kTime); s.rho += t.rho / 20; s.v += t.v / 20; s.p += t.p / 20; }
            const int c = at(q[0], q[1], q[2]);
            r.rho += b.dx * fabs(rho[c] - s.rho);
            r.v += b.dx * fabs(u[c] / sqrt(1 + sq(u[c])) - s.v);
            r.p += b.dx * fabs(p[c] - s.p);
            if (x > 0.12) r.peak = std::max(r.peak, (double)rho[c]);
        }
    }
    return r;
}

// A smooth lump of density, carried along at half the speed of light for a time of 0.4. The average error along the middle line.
enum Cubes { kCoarse, kFine, kCoarseThenFine, kFineThenCoarse };
static double lumpError(Cubes kind) {
    GridShape shape;
    shape.halfWidth = 0.5;
    shape.maxLevel = 1;
    const int gas = NV_GRAVITY;
    Grid grid(shape, gas + kGas, 600, gas, G);
    grid.arrange([&](const double c[3], double, int, bool) { return kind == kFine || (kind == kCoarseThenFine && c[0] > 0) || (kind == kFineThenCoarse && c[0] < 0); });
    const auto lump = [](double x) { return 1 + 0.5 * exp(-x * x / (2 * 0.05 * 0.05)); };
    std::vector<real> host(BP3);
    for (int slot : grid.active) for (int v = 0; v < kGas; v++) {
        const BlockInfo& b = grid.infos[slot];
        std::fill(host.begin(), host.end(), real(0));
        for (int k = 0; k < BN; k++) for (int j = 0; j < BN; j++) for (int i = 0; i < BN; i++) {
            const double all[kGas] = { lump(b.x0[0] + i * b.dx + 0.1), 0.5 / sqrt(0.75), 0, 0, 0.5 };
            host[at(i, j, k)] = (real)all[v];
        }
        gpuPut(grid.U + (size_t)(gas + v) * grid.stride() + (size_t)slot * BP3, host.data(), BP3);
    }
    const GasRules rules{ G, 1e-8, 1e-8, 50 };
    gasStart(grid, rules, grid.active);
    Physics ph;
    ph.still = 1;
    ph.gasG = G;
    const int steps = (int)ceil(0.4 / (0.35 / 128));
    for (int n = 0; n < steps; n++) stepForward(grid, ph, 0.4 / steps, rules);
    double error = 0;
    for (int slot : grid.active) {
        const BlockInfo& b = grid.infos[slot];
        if (!(b.x0[1] > 0 && b.x0[1] < b.dx && b.x0[2] > 0 && b.x0[2] < b.dx)) continue;
        gpuGet(host.data(), grid.U + (size_t)gas * grid.stride() + (size_t)slot * BP3, BP3);
        for (int n = 0; n < BN; n++) {
            const double x = b.x0[0] + n * b.dx;
            if (x > -0.13 && x < 0.4) error += b.dx * fabs(host[at(n, 0, 0)] - lump(x - 0.1));         // farther left the world's edge makes itself felt
        }
    }
    return error;
}

// Two streams of cold gas that run into each other along an axis, u upward and u downward. Between two shocks that move outward the gas stands
// still, (G * w + 1) / (G - 1) times as dense (w: Lorentz factor of the streams), with heat w - 1. Returns density and pressure there / exact, how
// far the shocks are from their right places at most, and by how much the matter along the middle line has changed.
// frame: all this seen from a frame that moves upward at this speed. The middle then drifts downward through the mesh. meet: where they
// run into each other. cubes: with fine cubes on one side only, a shock has to get across the border at 0.
struct Crash { double rho, p, off, matter; };
static Crash streams(double gasG, double u, double frame, int axis = 0, Cubes cubes = kFine, double meet = 0) {
    GridShape shape;
    shape.halfWidth = 0.5;
    shape.maxLevel = 1;
    const int gas = NV_GRAVITY, e = (axis + 1) % 3, f = (axis + 2) % 3;
    Grid grid(shape, gas + kGas, 520, gas, gasG);
    grid.arrange([&](const double c[3], double, int, bool) { return cubes == kFine || (cubes == kCoarseThenFine ? c[axis] > 0 : c[axis] < 0); });
    std::vector<real> host(BP3);
    const double w = sqrt(1 + u * u), rho = (gasG * w + 1) / (gasG - 1), p = (gasG - 1) * rho * (w - 1), seen = 1 / sqrt(1 - frame * frame);
    std::mt19937 dice(1);
    for (int slot : grid.active) for (int v : { 0, 1 + axis, 4 }) {
        const BlockInfo& b = grid.infos[slot];
        std::fill(host.begin(), host.end(), real(0));
        for (int k = 0; k < BN; k++) for (int j = 0; j < BN; j++) for (int i = 0; i < BN; i++) {
            const double x = b.x0[axis] + (axis == 0 ? i : axis == 1 ? j : k) * b.dx, noise = 1e-4 * (dice() / 4294967296.0 - 0.5);     // no two rows are quite the same
            host[at(i, j, k)] = (real)(v == 0 ? 1 + noise : v == 4 ? 1e-3 : seen * ((x < meet ? u : -u) - frame * w));
        }
        gpuPut(grid.U + (size_t)(gas + v) * grid.stride() + (size_t)slot * BP3, host.data(), BP3);
    }
    const GasRules rules{ gasG, 1e-8, 1e-3, 50 };
    gasStart(grid, rules, grid.active);
    Physics ph;
    ph.still = 1;
    ph.gasG = gasG;
    const auto middle = [&](const BlockInfo& b) { return b.x0[e] > 0 && b.x0[e] < b.dx && b.x0[f] > 0 && b.x0[f] < b.dx; };
    const auto matter = [&] {
        double sum = 0;
        std::vector<real> d(BN3);
        for (int slot : grid.active) if (middle(grid.infos[slot])) {
            const BlockInfo& b = grid.infos[slot];
            const int up = b.nb[direction(axis == 0, axis == 1, axis == 2)], down = b.nb[direction(-(axis == 0), -(axis == 1), -(axis == 2))];
            gpuGet(d.data(), grid.C + (size_t)slot * BN3, BN3);
            for (int n = 0; n < BN; n++) {                        // (beside finer cubes a cell ends where theirs begin)
                const double width = n == 0 && down <= BlockInfo::kFiner ? 0.75 : n == BN - 1 && up <= BlockInfo::kFiner ? 1.25 : 1;
                sum += b.dx * width * d[n * (axis == 0 ? 1 : axis == 1 ? BN : BN * BN)];
            }
        }
        return sum;
    };
    const double before = matter();
    const int steps = (int)ceil(0.6 / (0.35 / 128));
    for (int n = 0; n < steps; n++) stepForward(grid, ph, 0.6 / steps, rules);
    double sum[2] = { 0, 0 }, first = 1, last = -1;
    int count = 0;
    std::vector<real> a(BP3), c(BP3);
    for (int slot : grid.active) if (middle(grid.infos[slot])) {
        const BlockInfo& b = grid.infos[slot];
        gpuGet(a.data(), grid.U + (size_t)gas * grid.stride() + (size_t)slot * BP3, BP3);
        gpuGet(c.data(), grid.U + (size_t)(gas + 4) * grid.stride() + (size_t)slot * BP3, BP3);
        for (int n = 0; n < BN; n++) {
            const double x = b.x0[axis] + n * b.dx;
            const int q = at(axis == 0 ? n : 0, axis == 1 ? n : 0, axis == 2 ? n : 0);
            if (fabs(x - meet + 0.6 * frame) < 4 * b.dx) { sum[0] += a[q]; sum[1] += c[q]; count++; }
            if (a[q] > 0.5 * rho) { first = std::min(first, x); last = std::max(last, x); }
        }
    }
    const double speed = u / (rho - w);                                        // of the shocks: what comes in fills what they leave behind
    const auto place = [&](double v) { return meet + 0.6 * (v - frame) / (1 - v * frame); };
    return { sum[0] / count / rho, sum[1] / count / p, std::max(fabs(first - place(-speed)), fabs(last - place(speed))), matter() / before - 1 };
}

int main() {
    bool good = true;
    for (double gasG : { 4.0 / 3, 5.0 / 3, 2.0 }) for (double frame : { 0.0, 0.019, 0.047 }) {
        const Crash r = streams(gasG, 0.6, frame);
        printf("cold streams at half the speed of light, G = %.3f, the middle drifts at %.3f: density %.3f and pressure %.3f of the exact ones, shocks off by %.3f\n", gasG, frame, r.rho, r.p, r.off);
        good = good && fabs(r.rho - 1) < 0.1 && fabs(r.p - 1) < 0.05 && r.off < 0.02;
        fflush(stdout);
    }
    // the same beside a border between two sizes of cubes, along x, y and z. In the last two cases a shock draws back into the finer cubes.
    struct Case { double gasG, frame, meet; Cubes cubes; int axis; };
    for (const Case& t : { Case{ 4.0 / 3, 0, -0.04, kCoarseThenFine, 0 }, Case{ 4.0 / 3, 0, 0.04, kFineThenCoarse, 1 }, Case{ 5.0 / 3, 0, -0.04, kCoarseThenFine, 2 },
                           Case{ 5.0 / 3, 0, 0.04, kFineThenCoarse, 0 }, Case{ 4.0 / 3, -0.3, -0.02, kCoarseThenFine, 1 }, Case{ 5.0 / 3, -0.3, -0.02, kCoarseThenFine, 0 } }) {
        const Crash r = streams(t.gasG, 0.6, t.frame, t.axis, t.cubes, t.meet);
        printf("beside a border, G = %.3f along %c, finer cubes %s, drift %.1f: density %.3f and pressure %.3f of the exact ones, shocks off by %.4f, matter %+.4f\n", t.gasG, 'x' + t.axis,
               t.cubes == kCoarseThenFine ? "above" : "below", fabs(t.frame), r.rho, r.p, r.off, r.matter);
        good = good && fabs(r.rho - 1) < 0.15 && fabs(r.p - 1) < 0.15 && r.off < 0.016 && fabs(r.matter) < 0.015;
        fflush(stdout);
    }
    Result a[2];
    for (int level = 1; level <= 2; level++) for (int axis = 0; axis < (level == 1 ? 3 : 1); axis++) {
        const auto t0 = std::chrono::steady_clock::now();
        const Result r = run(axis, level, false);
        printf("along %c, %3d points: error of density %.3e, speed %.3e, pressure %.3e, shell %.3f (exact 5.071), matter %+.4f, %d cubes, %.1f s\n", 'x' + axis, 64 << level, r.rho, r.v, r.p, r.peak, r.matter, r.cubes,
               std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        if (axis == 0) a[level - 1] = r;
        else good = good && fabs(r.rho / a[0].rho - 1) < 1e-3 && fabs(r.p / a[0].p - 1) < 1e-3;
        fflush(stdout);
    }
    // The wall stands right on the border. (In all runs much of the gas leaves through the world's edges, so only the difference counts.)
    const Result m = run(0, 2, true);
    printf("through cubes of two sizes: error of density %.3e, speed %.3e, pressure %.3e, shell %.3f, matter %+.4f, %d cubes\n", m.rho, m.v, m.p, m.peak, m.matter, m.cubes);
    good = good && a[1].rho < 0.65 * a[0].rho && a[1].v < 0.65 * a[0].v && m.rho < 2 * a[0].rho && fabs(m.peak / 5.071 - 1) < 0.15 && fabs(m.matter - a[0].matter) < 0.01;
    const double coarse = lumpError(kCoarse), fine = lumpError(kFine), in = lumpError(kCoarseThenFine), out = lumpError(kFineThenCoarse);
    printf("a smooth lump: error %.2e on coarse cubes, %.2e on fine ones, %.2e from coarse to fine, %.2e from fine to coarse\n", coarse, fine, in, out);
    good = good && fine < 0.15 * coarse && in < coarse && out < coarse;
    printf(good ? "all good\n" : "SOMETHING IS WRONG\n");
    return !good;
}

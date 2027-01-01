// A wormhole that is pushed a little (tests\run worm push levels end detail courant). A clock floats in the middle of the
// throat. What it shows when the throat has shrunk or grown to a given size does not depend on the coordinates, so it can be
// compared with an exact calculation of the same start in one dimension (characteristic code, good to 1e-4).
// A closed wormhole must end as a black hole with a horizon radius of 0.45 b (Gonzalez, Guzman, Sarbach 2009).
#include "../horizon.h"
#include "../probe.h"
#include "../scenes.h"
#include "../simulation.h"
#include <chrono>

int main(int argc, char** argv) {
    const double push = argc > 1 ? atof(argv[1]) : -0.01, end = argc > 3 ? atof(argv[3]) : 16;
    World w = wormhole(push);
    w.lamps.clear();
    w.grid.maxLevel = argc > 2 ? atoi(argv[2]) : 7;
    w.detail = argc > 4 ? atof(argv[4]) : 1.6;
    if (argc > 5) w.courant = atof(argv[5]);
    w.maxBlocks = 2500;
    Simulation s(w);
    const double b = w.wormholes[0].throat, n[3] = { 0.36, 0.48, 0.8 };
    struct Row { double push, size[3], clock[3]; };
    const Row rows[] = { { -0.01, { 0.9, 0.7, 0.5 }, { 2.6271, 3.3704, 3.7222 } }, { 0.01, { 1.1, 1.5, 2 }, { 2.5481, 3.6738, 4.2174 } },
                         { -0.001, { 0.9, 0.7, 0.5 }, { 4.2670, 5.1281, 5.5039 } }, { 0.001, { 1.1, 1.5, 2 }, { 4.2708, 5.6279, 6.2388 } } };
    const Row* row = nullptr;
    for (const Row& q : rows) if (q.push == push) row = &q;
    const auto t0 = std::chrono::steady_clock::now();
    double r = 0.5 * b, tau = 0, lastR = 0, lastTau = 0, speed = 0, rate = 0, said = -1;
    int next = 0;
    bool closed = false;
    for (;;) {
        s.grid->fillGhosts();
        const auto f = probe(*s.grid, { { r * n[0], r * n[1], r * n[2] } })[0];
        const double W = 1 + f[4 * vW], alpha = 1 + f[4 * vAlpha];
        double g[6], back = 0;
        for (int c = 0; c < 6; c++) g[c] = f[4 * (vH + c)] + (c == 0 || c == 3 || c == 5 ? 1 : 0);
        for (int c = 0; c < 3; c++) back -= f[4 * (vBeta + c)] * n[c];
        const double across = 0.5 * (g[0] + g[3] + g[5] - quad(g, n, n)), R = r * sqrt(across) / W / b;
        if (row && next < 3 && lastR > 0 && (R - row->size[next]) * (lastR - row->size[next]) <= 0) {
            const double at = (lastTau + (tau - lastTau) * (row->size[next] - lastR) / (R - lastR)) / b;
            printf("   the throat is %.1f times its width when its clock shows %.4f b/c, exact %.4f (%+.2f%%)\n", row->size[next], at, row->clock[next], 100 * (at / row->clock[next] - 1));
            next++;
        }
        if (s.time() - said >= 1 - 1e-9 || s.time() >= end) {
            said = s.time();
            const ConstraintError e = constraintError(*s.grid, w.physics, 0.3, 50);
            const Horizon h = findHorizon(*s.grid, s.tracks[0].at, 0.7 * b);
            const auto m = probe(*s.grid, { { 0, 0, 0 } })[0];
            printf("t %6.2f  middle: W %.2e lapse %.4f  %d cubes  errors %.1e %.1e", s.time(), 1 + m[4 * vW], 1 + m[4 * vAlpha], s.grid->blockCount(), e.energy, e.momentum);
            if (!closed) printf("  clock %.3f b/c  throat %.5f b  at r %.4f  lapse %.4f", tau / b, R, r, alpha);
            if (h.found) printf("  horizon %.4f b, mass %.4f b", 2 * h.irreducibleMass / b, h.mass / b);
            printf("  %.0f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
            fflush(stdout);
            if (!e.finite || s.time() >= end) return !e.finite;
        }
        closed = closed || R < 0.35;                 // time stands still there from now on
        lastR = R; lastTau = tau;
        // the clock moves with the slices' own observers: dr/dt = -beta, d tau = alpha dt
        const double ahead = s.steps ? 1.5 : 1, behind = s.steps ? 0.5 : 0;
        if (!closed) {
            r += s.dt() * (ahead * back - behind * speed);
            tau += s.dt() * (ahead * alpha - behind * rate);
        }
        speed = back; rate = alpha;
        s.step();
    }
}

// Two equal black holes that circle each other less than once and merge ("QC-0", a well-known test run).
// Others found: one hole of about 0.965 of the start's mass, spinning at about 0.69 of the most a hole can spin.
#include "../simulation.h"
#include "../horizon.h"
#include <chrono>
int main(int argc, char** argv) {
    const int root = argc > 1 ? atoi(argv[1]) : 4, levels = argc > 2 ? atoi(argv[2]) : 8;
    const double end = argc > 3 ? atof(argv[3]) : 100;
    World w;
    w.holes.push_back({ 0.453, { 1.168642873, 0, 0 }, { 0, 0.3331917498, 0 }, {} });
    w.holes.push_back({ 0.453, { -1.168642873, 0, 0 }, { 0, -0.3331917498, 0 }, {} });
    w.grid.rootBlocks = root;
    w.grid.maxLevel = levels;
    w.detail = argc > 4 ? atof(argv[4]) : 1.5;
    w.maxBlocks = 3000;
    Simulation s(w);
    const auto t1 = std::chrono::steady_clock::now();
    Horizon one[2], both;
    double next = 0;
    while (true) {
        if (s.time() >= next - 1e-9) {
            const ConstraintError e = constraintError(*s.grid, s.world.physics, 0.3, 30);
            const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
            const auto &a = s.tracks[0].at, &b = s.tracks[1].at;
            const double d = sqrt(sq(a[0] - b[0]) + sq(a[1] - b[1]) + sq(a[2] - b[2]));
            printf("t %7.3f apart %.4f at %+.3f %+.3f %+.1e  errors %.2e %.2e  cubes %d  %.0f s\n", s.time(), d, a[0], a[1], a[2], e.energy, e.momentum, s.grid->blockCount(), sec);
            if (!e.finite) return 1;
            if (!both.found) for (int n = 0; n < 2; n++) {
                one[n] = findHorizon(*s.grid, s.tracks[n].at, 0.5, one[n].found ? &one[n] : nullptr);
                printf("   hole %d: %s mass %.6f (irreducible %.6f) spin %+.5f radius %.4f, %d steps, left over %.1e\n", n, one[n].found ? "found" : "lost ", one[n].mass, one[n].irreducibleMass, one[n].spin[2], one[n].meanRadius, one[n].steps, one[n].error);
            }
            if (d < 1.5) {
                const double mid[3] = { 0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]), 0.5 * (a[2] + b[2]) };
                both = findHorizon(*s.grid, both.found ? both.centre : mid, 1.6, both.found ? &both : nullptr);
                if (both.found) printf("   ONE HOLE: mass %.6f (irreducible %.6f) spin %+.5f = %.4f of mass^2, radius %.4f, %d steps, left over %.1e\n", both.mass, both.irreducibleMass, both.spin[2], both.spin[2] / sq(both.mass), both.meanRadius, both.steps, both.error);
            }
            fflush(stdout);
            next += 1;
        }
        if (s.time() >= end) break;
        s.step();
    }
    return 0;
}

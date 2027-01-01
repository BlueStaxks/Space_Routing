// One black hole at rest for a long time: its mass must not change. Prints the mass at every 10 M.
//   hole_test [levels 7] [end 100] [detail 1.5] [spin 0]
#include "../horizon.h"
#include "../simulation.h"
#include <chrono>
int main(int argc, char** argv) {
    World w;
    const double spin = argc > 4 ? atof(argv[4]) : 0;
    w.holes = { { spin > 0 ? 0.64 : 1.0, {}, {}, { 0, 0, spin } } };
    w.grid.maxLevel = argc > 1 ? atoi(argv[1]) : 7;
    w.detail = argc > 3 ? atof(argv[3]) : 1.5;
    w.maxBlocks = 2500;
    Simulation s(w);
    const auto t0 = std::chrono::steady_clock::now();
    Horizon h;
    const double end = argc > 2 ? atof(argv[2]) : 100;
    for (double next = 0;;) {
        if (s.time() >= next - 1e-9) {
            const ConstraintError e = constraintError(*s.grid, s.world.physics, 0.3, 50);
            h = findHorizon(*s.grid, s.tracks[0].at, h.found ? h.meanRadius : 0.6, h.found ? &h : nullptr);
            printf("t %6.1f mass %.6f irreducible %.6f spin %.5f radius %.4f lapse %.5f  errors %.2e %.2e  %s  %.0f s\n", s.time(), h.mass, h.irreducibleMass, h.spin[2], h.meanRadius, h.lapse,
                   e.energy, e.momentum, h.found ? "" : "LOST", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
            fflush(stdout);
            next += 10;
            if (!e.finite || s.time() >= end) break;
        }
        s.step();
    }
    return 0;
}

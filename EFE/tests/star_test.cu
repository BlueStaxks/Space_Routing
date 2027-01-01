// Stars made of gas, in units of the Sun's mass (1 = 1.477 km = 4.93 microseconds).
//   star_test rest|swing|moving|collapse [points from the middle to the surface 24] [length]
//   rest      a neutron star of 1.4 Suns must stay as it is (1 minute)
//   swing     the same star with 1% too little pressure swings in and out. How fast, and around which density, is known from the
//             equation for small swings of round stars (it gives 1442 Hz for the star with all of its pressure, as Font et al. 2002)
//             (5 minutes)
//   moving    the same star thrown at 0.2 of the speed of light must arrive in one piece (2 minutes). It starts a little out of
//             balance, because the start leaves out that a moving star is flatter: so it swings too
//   collapse  a star at the edge of what can hold, with 2% too little pressure: it falls together to a black hole. Compared
//             with a separate program for round stars (15 minutes)
#include "../horizon.h"
#include "../simulation.h"
#include <chrono>

struct State { double t, densest, lapse, matter; };

static State now(const Simulation& s) {
    s.grid->fillGhosts();
    State a{ s.time(), 0, 1, gasMass(*s.grid) };
    const auto all = cubeStates(*s.grid);
    for (int slot : s.grid->active) { a.densest = std::max(a.densest, (double)all[slot].densest); a.lapse = std::min(a.lapse, (double)all[slot].slowest); }
    return a;
}

static World starWorld(double mass, double radius, double points) {
    World w;
    Star s;
    s.mass = mass;
    s.radius = radius;
    w.stars = { s };
    w.starPoints = points;
    w.physics.gasG = 2;
    w.physics.eta = 2 / mass;
    w.grid.halfWidth = 128;
    w.grid.maxLevel = 6;
    return w;
}

static int bad = 0;
static void check(const char* what, double got, double want, double allowed) {
    const bool ok = fabs(got - want) <= allowed;
    printf("%-46s %.6g  expected %.6g  %s\n", what, got, want, ok ? "ok" : "WRONG");
    if (!ok) bad++;
}

int main(int argc, char** argv) {
    const std::string what = argc > 1 ? argv[1] : "rest";
    const double points = argc > 2 ? atof(argv[2]) : 24, length = argc > 3 ? atof(argv[3]) : what == "collapse" ? 112 : what == "swing" ? 280 : 60;
    World w = what == "collapse" ? starWorld(1.637253, 7.654826, points) : starWorld(1.400160, 9.585624, points);
    if (what == "collapse") { w.stars[0].pressure = 0.98; w.grid.halfWidth = 96; }
    if (what == "swing") w.stars[0].pressure = 0.99;
    if (what == "moving") { w.stars[0].velocity = { 0.2, 0, 0 }; w.stars[0].at = { -6, 0, 0 }; }
    Simulation s(w);
    const State first = now(s);
    printf("matter on the grid %.5f, by the star's own equations %.5f\n", first.matter, s.stars[0].model.matter);
    printf("at the start: densest %.5e, slowest lapse %.5f\n", first.densest, first.lapse);
    const auto t0 = std::chrono::steady_clock::now();
    static const double known[][3] = { { 20, 3.2409e-3, 0.45955 }, { 40, 3.5298e-3, 0.43981 }, { 60, 4.1091e-3, 0.40310 }, { 80, 5.5491e-3, 0.32763 },
                                       { 90, 7.3331e-3, 0.25344 }, { 100, 1.12046e-2, 0.13448 }, { 104, 1.33547e-2, 0.08286 } };
    std::vector<State> all;
    const double every = what == "collapse" ? 5 : 2.5;
    double horizonAt = 0, holeMass = 0;
    for (double t = every; t < length + 1e-6; t += what == "collapse" && t > 98 ? 1 : every) {
        try { s.advance(t); } catch (const std::exception& e) { printf("%s\n", e.what()); return 1; }
        const State a = now(s);
        all.push_back(a);
        const ConstraintError e = constraintError(*s.grid, s.world.physics, 0.3, 50);
        printf("t %6.1f  densest %.4e  lapse %.5f  matter %+.1e  error %.1e  at %.3f  %d cubes, step %.3f, %.0f s", t, a.densest, a.lapse, a.matter / first.matter - 1, e.energy,
               s.tracks[0].at[0], s.grid->blockCount(), s.dt(), std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        for (const auto& k : known) if (what == "collapse" && fabs(k[0] - t) < 1e-6) printf("   known: %.4e %.5f", k[1], k[2]);
        if (what == "collapse" && a.lapse < 0.12) {
            const Horizon h = findHorizon(*s.grid, s.tracks[0].at, 1.5);
            if (h.found) { printf("   horizon: mass %.4f, lapse %.3f", h.mass, h.lapse); holeMass = h.mass; if (!horizonAt) horizonAt = t; }
        }
        printf("\n");
        fflush(stdout);
        if (!e.finite) { printf("the numbers broke down\n"); bad++; break; }
    }
    if (what == "swing") {                    // the sine that fits best
        double least = 1e30, period = 0, middle = 0;
        for (double p = 100; p < 200; p += 0.1) {
            double A[6] = {}, inverse[6], b[3] = {}, c[3], left = 0;
            const auto f = [&](double t, double v[3]) { v[0] = 1; v[1] = cos(2 * kPi * t / p); v[2] = sin(2 * kPi * t / p); };
            double v[3];
            for (const State& x : all) { f(x.t, v); for (int i = 0; i < 3; i++) { b[i] += v[i] * x.densest; for (int j = i; j < 3; j++) A[sym(i, j)] += v[i] * v[j]; } }
            inverse3(A, inverse);
            mul(inverse, b, c);
            for (const State& x : all) { f(x.t, v); left += sq(x.densest - dot3(c, v)); }
            if (left < least) { least = left; period = p; middle = c[0]; }
        }
        check("it swings once in", period, 140.2, 3);
        check("around this density in the middle", middle, 1.310e-3, 5e-6);
    } else if (what == "collapse") {
        check("a horizon is first seen at", horizonAt, 107.4, 3);
        check("the black hole's mass", holeMass, 1.637, 0.008);
    } else {
        double far = 0;
        for (const State& x : all) far = std::max(far, fabs(x.densest / first.densest - 1));
        check("the density in the middle changes by at most", far, 0, what == "rest" ? 0.01 : 0.08);
        if (what == "moving") check("it has gone", s.tracks[0].at[0] + 6, 0.1 * s.time(), 0.04 * s.time());       // 0.2 up close is about 0.1 for the grid's clocks and rulers
    }
    double lost = 0;
    for (const State& x : all) {
        if (x.lapse < 0.02) break;                      // from here on the gas deep inside the new black hole is taken away: see flow.cu
        lost = std::max(lost, fabs(x.matter / first.matter - 1));
    }
    check("the matter changes by at most", lost, 0, what == "collapse" ? 1e-3 : 1e-6);          // not kept exactly where the mesh changes
    printf(bad ? "%d WRONG\n" : "all good\n", bad);
    return bad != 0;
}

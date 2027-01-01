// Lamps, moving cameras, and the film: compared with what theory says.
//   1. flat space: a lamp and a camera that move (Doppler, aberration, light delay)
//   2. Schwarzschild's hole: a lamp on a round orbit, its colour shift from above and from the side
//   3. a real run with one hole and a lamp: the film read back from disk against the grid, and the lamp's orbit
#include "../camera.h"
#include "../ccz4.h"
#include "../gpu.h"
#include "../simulation.h"
#include <algorithm>

static int bad = 0;
static void check(const char* what, double got, double want, double allowed) {
    const bool ok = fabs(got - want) <= allowed;
    if (!ok) bad++;
    printf("%-64s %12.6f  expected %12.6f  %s\n", what, got, want, ok ? "ok" : "WRONG");
}

// Fills the grid with a hole of mass M at rest (isotropic coordinates); M = 0: flat space.
static void fill(Grid& grid, double M) {
    GPU(cudaMemset(grid.U, 0, grid.stride() * grid.variables * sizeof(real)));
    std::vector<real> W(grid.stride()), A(grid.stride());
    for (int slot : grid.active) {
        const BlockInfo& b = grid.infos[slot];
        for (int k = -NG; k < BN + NG; k++) for (int j = -NG; j < BN + NG; j++) for (int i = -NG; i < BN + NG; i++) {
            const double r = sqrt(sq(b.x0[0] + i * b.dx) + sq(b.x0[1] + j * b.dx) + sq(b.x0[2] + k * b.dx)), ps = 1 + 0.5 * M / r;
            W[slot * (size_t)BP3 + at(i, j, k)] = (real)(1 / (ps * ps) - 1);
            A[slot * (size_t)BP3 + at(i, j, k)] = (real)(std::max((1 - 0.5 * M / r) / ps, 0.0) - 1);
        }
    }
    gpuPut(grid.U + vW * grid.stride(), W);
    gpuPut(grid.U + vAlpha * grid.stride(), A);
}

static FilmHeader headerWith(const Grid& grid, double interval, int lamps) { FilmHeader h = filmHeader(grid, interval); h.bodies = lamps; return h; }

int main() {
    World w;
    w.holes.push_back({ 1.0, {}, {}, {} });
    w.grid.maxLevel = 6;
    {
        Grid grid(w.grid, NV_GRAVITY, 600);
        grid.arrange(detailRule(detailCentres(w)));
        // 1. A lamp of radius 1 passes at half the speed of light along x; the camera stands at y = -10.
        fill(grid, 0);
        std::vector<Frame> frames;
        for (int n = 0; n <= 80; n++) {
            Frame f = capture(grid, n - 40);
            const float v = 0.5f, G = 1 / sqrtf(1 - v * v);
            f.bodies.push_back({ { v * (n - 40), 0, 0 }, { v, 0, 0 }, { G * v, 0, 0 }, 1, 6000 });
            frames.push_back(f);
        }
        LightTracer light(sourceOf(headerWith(grid, 1, 1), frames), makeStars({}), {});
        light.prepare(20, 60);
        // seen at time 20 at the place it had when the light left: t' with 20 - t' = sqrt(100 + t'^2 / 4)
        double tp = 0;
        for (int n = 0; n < 200; n++) tp = 20 - sqrt(100 + 0.25 * tp * tp);
        const double lx = 0.5 * tp, d = sqrt(100 + lx * lx);
        auto e = light.follow({ 0, -10, 0 }, 20, { { lx, 10, 0 }, { 10, 10, 0 } });
        const double nx = -lx / d;                                  // from lamp to camera, along its motion
        // it meets the ball, which is shortened along its motion, where (dx / sqrt(1 - v^2))^2 + dy^2 = 1
        double s0 = 0, s1 = d;
        for (int n = 0; n < 60; n++) { const double m = 0.5 * (s0 + s1), dx = lx / d * m - 0.5 * (20 - m), dy = 10 / d * m - 10; (dx * dx / 0.75 + dy * dy > 1 ? s0 : s1) = m; }
        check("flat: light delay to a passing lamp's surface", e[0].status == 4 ? e[0].time : -1, s0, 0.01);
        check("flat: its colour shift", e[0].shift, sqrt(1 - 0.25) / (1 - 0.5 * nx), 2e-4);
        check("flat: a ray beside it reaches the sky", e[1].status, 1, 0);
        // width along its motion: a moving ball still looks round (Penrose, Terrell). Seen here from right ahead of the camera.
        Camera c;
        c.at = { 0, -10, 0 };
        c.look = { lx, 0, 0 };
        c.field = 30; c.width = c.height = 600;
        const Picture p = light.take(c, 20, true);
        int x0 = 1000, x1 = -1, y0 = 1000, y1 = -1;
        for (int y = 0; y < 600; y++) for (int x = 0; x < 600; x++) if (p.light[3 * (y * 600 + x)] > 0.05f) { x0 = std::min(x0, x); x1 = std::max(x1, x); y0 = std::min(y0, y); y1 = std::max(y1, y); }
        check("flat: a passing ball looks round (width / height)", (x1 - x0 + 1.0) / (y1 - y0 + 1), 1, 0.04);
        // a camera that flies at 0.6 c towards the sky it looks at
        c.at = { 0, 0, 30 }; c.look = { 0, 0, 60 }; c.up = { 0, 1, 0 }; c.velocity = { 0, 0, 0.6 }; c.exposure = 1e-6;
        const Picture q = light.take(c, 20, true);
        c.velocity = {};
        const Picture r = light.take(c, 20, true);
        double sq0 = 0, sr0 = 0;
        for (float l : q.light) sq0 += l; for (float l : r.light) sr0 += l;
        printf("flat: starlight in the picture, flying at 0.6 c towards it / at rest: %.1f times\n", sq0 / sr0);
        savePicture("out/tests/lamp_flat.png", p);
    }
    {
        // 2. R = 6 M, seen from above and from the side, by an observer at rest at z = 60 or x = 60.
        w.grid.maxLevel = 7;
        Grid grid(w.grid, NV_GRAVITY, 1500);
        grid.arrange(detailRule(detailCentres(w)));
        fill(grid, 1);
        const double R = 6, r = 0.5 * (R - 1 + sqrt(R * R - 2 * R)), ps2 = sq(1 + 0.5 / r), om = sqrt(1 / (R * R * R)), ut = 1 / sqrt(1 - 3 / R);
        std::vector<Frame> frames;
        for (int n = 0; n <= 400; n++) {
            Frame f = capture(grid, 0.5 * n);
            const double a = om * 0.5 * n, v = om * r, u = ut * v * ps2 * ps2;
            f.bodies.push_back({ { (float)(r * cos(a)), (float)(r * sin(a)), 0 }, { (float)(-v * sin(a)), (float)(v * cos(a)), 0 }, { (float)(-u * sin(a)), (float)(u * cos(a)), 0 }, 0.05f, 6000 });
            frames.push_back(f);
        }
        LightTracer light(sourceOf(headerWith(grid, 0.5, 1), frames), {}, {});
        light.prepare(150, 110);
        const auto shifts = [&](const Vec& at, const Vec& right, const Vec& up) {
            // a picture that is only looked at for where the lamp is: rays in a square around the hole
            std::vector<Vec> look;
            const int N = 1000;
            const double l = sqrt(at.x * at.x + at.y * at.y + at.z * at.z), half = 0.16;
            for (int y = 0; y < N; y++) for (int x = 0; x < N; x++) {
                const double a = half * (2.0 * x / N - 1), b = half * (2.0 * y / N - 1);
                look.push_back({ -at.x / l + a * right.x + b * up.x, -at.y / l + a * right.y + b * up.y, -at.z / l + a * right.z + b * up.z });
            }
            return light.follow(at, 150, look);
        };
        const double cam = 60, Rc = cam * sq(1 + 0.5 / cam), g0 = 1 / sqrt(1 - 2 / Rc);
        double mean = 0;
        int hits = 0;
        for (const auto& e : shifts({ 0, 0, cam }, { 1, 0, 0 }, { 0, 1, 0 })) if (e.status == 4) { mean += e.shift; hits++; }
        printf("orbit: %d rays hit the lamp from above\n", hits);
        check("orbit at 6 M: colour shift seen from above", hits ? mean / hits : 0, sqrt(0.5) * g0, 2e-3);
        // from the side: any place on the orbit, the shift must obey  sqrt(1 - 3M/R) / (1 - Omega L / E)
        double lo = 10, hi = 0;
        for (const auto& e : shifts({ cam, 0, 0 }, { 0, 1, 0 }, { 0, 0, 1 })) if (e.status == 4) { lo = std::min(lo, (double)e.shift); hi = std::max(hi, (double)e.shift); }
        printf("orbit: shifts from the side between %.4f and %.4f; theory allows %.4f to %.4f\n", lo, hi, 0.47140452 * g0, 1.41421356 * g0);
        if (!(lo <= hi) || lo < 0.471 * g0 || hi > 1.4143 * g0) bad++;
    }
    {
        // 3. A real run: hole of mass 1, lamp at 10 M.
        World v;
        v.holes.push_back({ 1.0, {}, {}, {} });
        v.lamps.push_back(orbitingLamp(10, 1, { 0, 0, 1 }, 0, 0.5, 3000));
        v.grid.maxLevel = 6;
        v.maxBlocks = 900;
        Simulation s(v);
        {
            FilmWriter out("out/tests/lamp_test.film", s.header(1.0));
            double next = 0;
            while (s.time() < 40) {
                if (s.time() >= next - 0.5 * s.dt()) { out.add(s.frame()); next += 1; }
                s.step();
            }
            out.add(s.frame());
            printf("film: %.3f GB\n", out.gigabytes);
        }
        // the orbit
        const LampTrack& l = s.lamps[0];
        const double r = sqrt(sq(l.at[0]) + sq(l.at[1])), turn = atan2(l.at[1], l.at[0]), R = 10 * sq(1.05), L0 = R * R * sqrt(1 / (R * R * R)) / sqrt(1 - 3 / R);
        printf("lamp at %.4f from the hole after %.2f M, turned by %.4f rad (Kepler's law in the far observer's time: %.4f)\n", r, s.time(), turn, s.time() * sqrt(1 / (R * R * R)));
        check("run: the lamp keeps its angular momentum", l.at[0] * l.u[1] - l.at[1] * l.u[0], L0, 2e-3 * L0);
        check("run: the lamp's angle", turn, s.time() * sqrt(1 / (R * R * R)), 0.02);
        const FilmReader in("out/tests/lamp_test.film");
        printf("film read back: %d frames, %g to %g\n", in.count(), in.timeOf(0), in.timeOf(in.count() - 1));
        // the last picture against the grid, which has not moved since: 16 bits keep every value to half a step of theirs
        const Frame f = in.read(in.count() - 1);
        const int vars[] = { vAlpha, vBeta, vBeta + 1, vBeta + 2, vW, vH, vH + 1, vH + 2, vH + 3, vH + 4, vH + 5 };
        double off = 0;
        std::vector<real> u(s.grid->stride());
        for (int q = 0; q < 11; q++) {
            gpuGet(u.data(), s.grid->U + vars[q] * s.grid->stride(), u.size());
            for (size_t n = 0; n < f.cubes.size(); n++) for (int m = 0; m < FP3; m++) {
                const FilmCube& c = f.cubes[n];
                const double there = u[s.grid->active[n] * (size_t)BP3 + at(2 * (m % FP) - 2, 2 * (m / FP % FP) - 2, 2 * (m / (FP * FP)) - 2)];
                off = std::max(off, fabs(c.lo[q] + (double)c.step[q] * f.samples[(n * FP3 + m) * kFilmFields + q] - there) / (c.step[q] + 1e-6 * fabs(there) + 1e-30));
            }
        }
        check("run: the film on disk against the grid, in steps of 16 bits", off, 0, 0.75);
        LightTracer light(sourceOf(in), makeStars({}), {});
        const double t = in.timeOf(in.count() - 1);
        printf("light goes back %.1f M\n", light.prepare(t, 100));
        Camera c;
        c.at = { 0, -25, 8 };
        c.field = 60;
        const Picture p = light.take(c, t);
        printf("picture: %lld sky, %lld lamp, %lld swallowed, %lld lost, white at %.2e\n", p.toSky, p.toLamp, p.swallowed, p.lost, p.whiteAt);
        if (p.lost || p.toLamp < 1000) bad++;
        savePicture("out/tests/lamp_run.png", p);
    }
    remove("out/tests/lamp_test.film");
    printf(bad ? "%d WRONG\n" : "all good\n", bad);
    return bad;
}

// Light around a black hole that does not change: the film is made from the exact solution (Schwarzschild in isotropic
// coordinates), and the paths are compared with the same paths worked out in double precision from the formula itself.
#include "../camera.h"
#include "../ccz4.h"
#include "../gpu.h"
#include "../world.h"
#include <algorithm>
#include <chrono>

// M = 1. psi = 1 + 1 / 2r, lapse = (1 - 1 / 2r) / psi. Path in the x-z plane from (r0, 0) at angle a from the direction to the hole.
struct Exact { bool swallowed; double angle, time, shift; };
static Exact exact(double r0, double a, double edge) {
    double x[2] = { r0, 0 }, t = 0;
    const auto metric = [](double r, double& al, double& dal, double& ps, double& dps) { ps = 1 + 0.5 / r; dps = -0.5 / (r * r); al = (1 - 0.5 / r) / ps; dal = (0.5 / (r * r) - al * dps) / ps; };
    double al, dal, ps, dps;
    metric(r0, al, dal, ps, dps);
    double p[2] = { cos(a) * ps * ps, -sin(a) * ps * ps };      // the light moves against the direction we look in, so p = -look
    const auto rhs = [&](const double x[2], const double p[2], double v[2], double f[2]) {
        const double r = hypot(x[0], x[1]);
        metric(r, al, dal, ps, dps);
        const double pp = hypot(p[0], p[1]), P = pp / (ps * ps);
        for (int i = 0; i < 2; i++) { v[i] = al * p[i] / pp / (ps * ps); f[i] = (-P * dal + 2 * al * P * dps / ps) * x[i] / r; }
        return P;
    };
    for (long n = 0; n < 100000000; n++) {
        const double r = hypot(x[0], x[1]);
        if (r > edge) break;
        double k[4][4], y[4] = { x[0], x[1], p[0], p[1] };
        const double P = rhs(x, p, k[0], k[0] + 2);
        if (P > 1e3) return { true, 0, t, 1 / P };
        double h = -0.002 * std::min(r, hypot(p[0], p[1]) / hypot(k[0][2], k[0][3]));
        const double out = -(x[0] * k[0][0] + x[1] * k[0][1]) / r;           // outward speed, going back in time
        if (out > 0 && r - out * h > edge) h = -(edge - r) / out - 1e-12;     // the last step ends at the edge
        for (int s = 1; s < 4; s++) { double q[4]; const double c = s == 3 ? 1 : 0.5; for (int i = 0; i < 4; i++) q[i] = y[i] + c * h * k[s - 1][i]; rhs(q, q + 2, k[s], k[s] + 2); }
        for (int i = 0; i < 4; i++) y[i] += h / 6 * (k[0][i] + 2 * (k[1][i] + k[2][i]) + k[3][i]);
        x[0] = y[0]; x[1] = y[1]; p[0] = y[2]; p[1] = y[3];
        t -= h;
    }
    metric(hypot(x[0], x[1]), al, dal, ps, dps);
    return { false, atan2(-p[1], -p[0]), t, 1 / (al * hypot(p[0], p[1]) / (ps * ps)) };
}

int main() {
    World w;
    w.holes.push_back({ 1.0, {}, {}, {} });
    w.grid.maxLevel = 7;
    Grid grid(w.grid, NV_GRAVITY, 600);
    grid.arrange(detailRule(detailCentres(w)));
    std::vector<real> W(grid.stride()), A(grid.stride());
    for (int slot : grid.active) {
        const BlockInfo& b = grid.infos[slot];
        for (int k = -NG; k < BN + NG; k++) for (int j = -NG; j < BN + NG; j++) for (int i = -NG; i < BN + NG; i++) {
            const double r = sqrt(sq(b.x0[0] + i * b.dx) + sq(b.x0[1] + j * b.dx) + sq(b.x0[2] + k * b.dx)), ps = 1 + 0.5 / r;
            W[slot * (size_t)BP3 + at(i, j, k)] = (real)(1 / (ps * ps) - 1);
            A[slot * (size_t)BP3 + at(i, j, k)] = (real)(std::max((1 - 0.5 / r) / ps, 0.0) - 1);
        }
    }
    gpuPut(grid.U + vW * grid.stride(), W);
    gpuPut(grid.U + vAlpha * grid.stride(), A);
    const std::vector<Frame> frames{ capture(grid, 0) };
    LightTracer light(sourceOf(filmHeader(grid, 1), frames), makeStars({}), {});
    light.prepare(0, 0);

    const double r0 = 20, R0 = r0 * sq(1 + 0.5 / r0), f0 = sqrt(1 - 2 / R0);
    const double edge = 0.45 * 512;
    std::vector<double> impact = { 3, 5, 5.1, 5.19, 5.2, 5.25, 5.4, 6, 8, 10, 15, 19 };
    std::vector<Vec> look;
    std::vector<double> angles;
    for (double b : impact) { const double a = asin(b * f0 / R0); angles.push_back(a); look.push_back({ -cos(a), 0, sin(a) }); }
    const auto ends = light.follow({ r0, 0, 0 }, 0, look);
    int bad = 0;
    printf("impact   ends            direction (degrees)          time (M)              shift\n");
    for (size_t n = 0; n < impact.size(); n++) {
        const auto& e = ends[n];
        const double rEnd = sqrt(sq(e.at[0]) + sq(e.at[1]) + sq(e.at[2]));
        const Exact x = exact(r0, angles[n], e.status == 1 ? rEnd : edge);
        const double angle = atan2(e.direction[2], e.direction[0]) * 57.29577951308232;
        double exactAngle = remainder(x.angle * 57.29577951308232, 360.0);
        const double miss = fabs(remainder(angle - exactAngle, 360.0));
        const bool same = (e.status == 3) == x.swallowed;
        // allowed: what a change of the impact parameter by 0.001 M would do (very much near the shadow), plus 0.005 degrees
        const Exact y = exact(r0, asin((impact[n] + 1e-4) * f0 / R0), e.status == 1 ? rEnd : edge);
        const double allowed = 0.005 + fabs(remainder(y.angle - x.angle, 6.283185307179586)) * 57.3 * 10, allowedTime = 0.01 + fabs(y.time - x.time) * 10;
        const bool ok = same && (x.swallowed || (miss < allowed && fabs(e.time - x.time) < allowedTime && fabs(e.shift / x.shift - 1) < 2e-4));
        if (!ok) bad++;
        if (e.status == 3) printf("%6.2f   swallowed (exact: %s)   %d steps  %s\n", impact[n], x.swallowed ? "swallowed" : "sky", e.steps, ok ? "ok" : "WRONG");
        else printf("%6.2f   sky   %11.5f exact %11.5f   %9.4f exact %9.4f   %.6f exact %.6f  %d steps  %s\n", impact[n], angle, exactAngle, e.time, x.time, e.shift, x.shift, e.steps, ok ? "ok" : "WRONG");
    }
    // the edge of the shadow: exact at impact parameter sqrt(27)
    double lo = 4.8, hi = 5.6;
    for (int round = 0; round < 3; round++) {
        std::vector<Vec> d;
        for (int n = 0; n <= 256; n++) { const double a = asin((lo + (hi - lo) * n / 256) * f0 / R0); d.push_back({ -cos(a), 0, sin(a) }); }
        const auto e = light.follow({ r0, 0, 0 }, 0, d);
        int last = 0;
        for (int n = 0; n <= 256; n++) if (e[n].status == 3) last = n;
        const double step = (hi - lo) / 256, at = lo + step * last;
        lo = at - 2 * step; hi = at + 3 * step;
    }
    const double edgeAt = 0.5 * (lo + hi);
    if (fabs(edgeAt - sqrt(27.0)) > 0.003) bad++;
    printf("edge of the shadow at impact parameter %.5f, exact %.5f\n", edgeAt, sqrt(27.0));

    Camera c;
    c.at = { 20, 0, 0 };
    c.field = 60;
    const auto t0 = std::chrono::steady_clock::now();
    const Picture p = light.take(c, 0);
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("picture %dx%d in %.2f s: %lld sky, %lld swallowed, %lld lost\n", c.width, c.height, sec, p.toSky, p.swallowed, p.lost);
    savePicture("out/tests/light_test.png", p);

    // A picture as the sky: each pixel must show the place on it where its light came from. Three pictures, as bright as the direction's x, y or z
    // says, and one that is the same all over: how the colours shift cancels out
    c.width = 200; c.height = 120;
    std::vector<float> seen[4];
    for (int q = 0; q < 4; q++) {
        SkyPicture sky;
        sky.width = 2048; sky.height = 1024; sky.turn = 70;
        for (int y = 0; y < sky.height; y++) for (int x = 0; x < sky.width; x++) {
            const double up = kPi * (0.5 - (y + 0.5) / sky.height), round = 2 * kPi * (0.5 - (x + 0.5) / sky.width) + sky.turn * kPi / 180;     // to the right in the picture is clockwise seen from above
            const double d[4] = { cos(up) * cos(round), cos(up) * sin(round), sin(up), 0 };
            for (int k = 0; k < 3; k++) sky.light.push_back((float)(0.5 + 0.5 * d[q]));
        }
        LightTracer other(sourceOf(filmHeader(grid, 1), frames), {}, makeStars({}), sky);
        seen[q] = other.take(c, 0, true).sky;
    }
    std::vector<Vec> through;
    for (int n = 0; n < c.width * c.height; n++) {
        const double half = tan(c.field * kPi / 360), a = ((n % c.width + 0.5) * 2 / c.width - 1) * half, b = (1 - (n / c.width + 0.5) * 2 / c.height) * half * c.height / c.width;
        through.push_back({ -1, a, b });
    }
    const auto from = light.follow({ 20, 0, 0 }, 0, through);
    int compared = 0;
    double most = 0;
    for (size_t n = 0; n < from.size(); n++) {
        const double a = through[n].y, b = through[n].z, impact = R0 / f0 * sin(atan(hypot(a, b)));
        if (impact < 7) continue;                             // closer to the shadow a single pixel sees much of the sky
        compared++;
        for (int q = 0; q < 3; q++) most = std::max<double>(most, fabs(seen[q][3 * n] / seen[3][3 * n] - 1 - from[n].direction[q]));
    }
    printf("a picture as the sky: %d pixels show the right place on it, off by at most %.4f\n", compared, most);
    if (!(most < 0.01) || compared < 10000) bad++;
    printf(bad ? "%d WRONG\n" : "all good\n", bad);
    return bad ? 1 : 0;
}

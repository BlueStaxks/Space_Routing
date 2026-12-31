#include "star.h"
#include "tensor.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace {

constexpr int kSteps = 4096;     // from the middle to the surface

struct Here { double r, m, q, M0; };         // radius by area, mass inside, log(the grid's distance / r), matter inside
struct Law { double K, G; };

void matterAt(const Law& law, double H, double& rho, double& p, double& e) {
    rho = pow(std::max(expm1(H), 0.0) * (law.G - 1) / (law.G * law.K), 1 / (law.G - 1));
    p = law.K * pow(rho, law.G);
    e = rho + p / (law.G - 1);
}

// Slopes along H. The enthalpy falls outward, so H is a good ruler: 0 is exactly the surface.
Here slopes(const Law& law, double H, const Here& y) {
    double rho, p, e;
    matterAt(law, H, rho, p, e);
    const double dr = -y.r * (y.r - 2 * y.m) / (y.m + 4 * kPi * y.r * y.r * y.r * p), root = sqrt(1 - 2 * y.m / y.r);
    return { dr, 4 * kPi * y.r * y.r * e * dr, (1 / root - 1) / y.r * dr, 4 * kPi * y.r * y.r * rho / root * dr };
}

// From the middle out, in even steps of x = sqrt(1 - H / Hc), which goes like the radius.
std::vector<Here> integrate(const Law& law, double Hc) {
    double rho, p, e;
    matterAt(law, Hc, rho, p, e);
    std::vector<Here> y(kSteps + 1);
    const double dx = 1.0 / kSteps;
    const auto H = [&](double x) { return Hc * (1 - x * x); };
    const double r1 = sqrt(Hc * dx * dx * 3 / (2 * kPi * (e + 3 * p)));      // very near the middle everything is even
    y[0] = { 0, 0, 0, 0 };
    y[1] = { r1, 4 * kPi / 3 * e * r1 * r1 * r1, 2 * kPi / 3 * e * r1 * r1, 4 * kPi / 3 * rho * r1 * r1 * r1 };
    for (int n = 1; n < kSteps; n++) {
        const auto rate = [&](double x, const Here& a) { const Here d = slopes(law, H(x), a); const double k = -2 * Hc * x; return Here{ k * d.r, k * d.m, k * d.q, k * d.M0 }; };
        const auto go = [&](const Here& a, const Here& d, double h) { return Here{ a.r + h * d.r, a.m + h * d.m, a.q + h * d.q, a.M0 + h * d.M0 }; };
        const double x = n * dx;
        const Here a = rate(x, y[n]), b = rate(x + 0.5 * dx, go(y[n], a, 0.5 * dx)), c = rate(x + 0.5 * dx, go(y[n], b, 0.5 * dx)), d = rate(x + dx, go(y[n], c, dx));
        y[n + 1] = go(y[n], { a.r + 2 * (b.r + c.r) + d.r, a.m + 2 * (b.m + c.m) + d.m, a.q + 2 * (b.q + c.q) + d.q, a.M0 + 2 * (b.M0 + c.M0) + d.M0 }, dx / 6);
    }
    return y;
}

} // namespace

StarModel makeStar(double mass, double radius, double G) {
    if (!(mass > 0 && radius > 0)) { fprintf(stderr, "A star needs a mass and a radius above 0.\n"); exit(1); }
    // With density 1 in the middle everything depends on x = pressure / density there. Smaller stars of the same mass have a
    // larger x. Go up until the star is as small as asked for.
    const auto ends = [&](double x) { const std::vector<Here> y = integrate({ x, G }, log1p(G / (G - 1) * x)); return y.back(); };
    const auto massFor = [&](double x) { return ends(x).m * pow(x, -1 / (2 * (G - 1))); };       // if K were fixed: its peak is where stars stop being stable
    double x = std::min(1e-6, 0.1 * mass / radius), last = 0;
    for (;; x *= 1.1) {
        const Here y = ends(x);
        const double compact = y.m / y.r;
        if (compact >= mass / radius) break;
        if (compact < last || x > 100) {
            fprintf(stderr, "There is no star of mass %g and radius %g: the smallest possible radius is about %.2f times the mass.\n", mass, radius, 1 / last);
            exit(1);
        }
        last = compact;
    }
    double lo = x / 1.1, hi = x;
    for (int n = 0; n < 60; n++) { x = 0.5 * (lo + hi); const Here y = ends(x); (y.m / y.r < mass / radius ? lo : hi) = x; }
    const bool stable = massFor(x * 1.001) >= massFor(x);

    const double Hc = log1p(G / (G - 1) * x);
    std::vector<Here> y = integrate({ x, G }, Hc);
    const double unit = mass / y.back().m;                       // lengths and masses grow by this
    const Law law{ x * pow(unit, 2 * (G - 1)), G };
    StarModel s;
    s.mass = mass;
    s.radius = y.back().r * unit;
    s.K = law.K;
    s.G = G;
    s.densest = 1 / (unit * unit);
    s.matter = y.back().M0 * unit;
    s.lapse = sqrt(1 - 2 * mass / s.radius);
    s.stable = stable;
    s.size = 0.5 * (s.radius - mass + sqrt(s.radius * (s.radius - 2 * mass)));
    const double shift = s.size / (y.back().r * unit * exp(y.back().q));      // so that the grid's distance fits the empty space outside
    std::vector<double> at(kSteps + 1);
    for (int n = 0; n <= kSteps; n++) { y[n].r *= unit; y[n].m *= unit; at[n] = y[n].r * exp(y[n].q) * shift; }

    // even steps of the grid's distance; between two points a curve that has the right slopes at both ends
    const int count = 2048;
    s.step = s.size / count;
    s.points.resize(count + 1);
    const double psi0 = 1 / sqrt(shift);                         // in the middle: psi^2 = r / distance
    for (int n = 0, j = 1; n <= count; n++) {
        StarPoint& p = s.points[n];
        const double d = n * s.step;
        double r, m, H;
        if (d <= at[1]) { const double q = d / at[1]; H = Hc * (1 - q * q / kSteps / kSteps); r = d * psi0 * psi0; m = y[1].m * q * q * q; }
        else {
            while (j < kSteps - 1 && at[j + 1] < d) j++;
            const auto slope = [&](int k, double& dr, double& dm, double& dH) {
                double rho, pr, e;
                const double hh = Hc * (1 - sq((double)k / kSteps));
                matterAt(law, hh, rho, pr, e);
                dr = y[k].r * sqrt(1 - 2 * y[k].m / y[k].r) / at[k];
                dm = 4 * kPi * y[k].r * y[k].r * e * dr;
                dH = -(y[k].m + 4 * kPi * y[k].r * y[k].r * y[k].r * pr) / (y[k].r * (y[k].r - 2 * y[k].m)) * dr;
            };
            double r0, m0, H0, r1, m1, H1;
            slope(j, r0, m0, H0);
            slope(j + 1, r1, m1, H1);
            const double w = at[j + 1] - at[j], t = (d - at[j]) / w, t2 = t * t, t3 = t2 * t;
            const auto curve = [&](double a, double da, double b, double db) { return (2 * t3 - 3 * t2 + 1) * a + (t3 - 2 * t2 + t) * w * da + (3 * t2 - 2 * t3) * b + (t3 - t2) * w * db; };
            r = curve(y[j].r, r0, y[j + 1].r, r1);
            m = curve(y[j].m, m0, y[j + 1].m, m1);
            H = curve(Hc * (1 - sq((double)j / kSteps)), H0, Hc * (1 - sq((double)(j + 1) / kSteps)), H1);
        }
        double rho, pr, e;
        matterAt(law, H, rho, pr, e);
        p.H = std::max(H, 0.0);
        if (n == 0) { p.psi = psi0; p.dPsi = p.dH = 0; continue; }
        const double root = sqrt(1 - 2 * m / r);
        p.psi = sqrt(r / d);
        p.dPsi = 0.5 * p.psi * (root - 1) / d;
        p.dH = -(m + 4 * kPi * r * r * r * pr) / (r * (r - 2 * m)) * r * root / d;
    }
    // A star that moves as one piece, exact to first order in its velocity V: its own clocks are ahead or behind by V.x F there, and
    // F = g / (lapse psi) with (s^4 g')' = 2 pi s^4 psi^4 (e + 6 p) g, g = 1 + B / s^3 outside. (Then K = 0, and space is still flat
    // times psi^4.) The gas has the momentum (e + p) * lapse * gradient of V.x F, and space bends as in Bowen's solution, with these Q, C.
    // The spin: Bowen's solution for gas that turns with the same speed everywhere.
    std::vector<double> g(count + 1), dg(count + 1);
    double J = 0, N = 0;                                         // s^4 g'; the spin's sum
    const auto both = [&](int n, double& pull, double& w) {
        double rho, pr, e;
        matterAt(law, s.points[n].H, rho, pr, e);
        pull = 2 * kPi * pow(s.points[n].psi, 4) * (e + 6 * pr);
        w = pow(s.points[n].psi, 10) * (e + pr) * exp(s.points[n].H);
    };
    g[0] = 1;
    dg[0] = s.points[0].N = 0;
    for (int n = 1; n <= count; n++) {
        const double h = s.step, a = (n - 1) * h, b = n * h, c = 0.5 * (a + b), a4 = pow(a, 4), b4 = pow(b, 4), c4 = pow(c, 4);
        double pa, pb, wa, wb;
        both(n - 1, pa, wa);
        both(n, pb, wb);
        const double pc = 0.5 * (pa + pb), wc = 0.5 * (wa + wb), y = g[n - 1];
        const double g1 = dg[n - 1], J1 = a4 * pa * y, g2 = (J + 0.5 * h * J1) / c4, J2 = c4 * pc * (y + 0.5 * h * g1);
        const double g3 = (J + 0.5 * h * J2) / c4, J3 = c4 * pc * (y + 0.5 * h * g2), g4 = (J + h * J3) / b4, J4 = b4 * pb * (y + h * g3);
        g[n] = y + h / 6 * (g1 + 2 * (g2 + g3) + g4);
        J += h / 6 * (J1 + 2 * (J2 + J3) + J4);
        dg[n] = J / b4;
        s.points[n].N = N += h / 6 * 8 * kPi / 3 * (a4 * wa + 4 * c4 * wc + b4 * wb);
    }
    const double one = g[count] + s.size * dg[count] / 3;        // g's value far away
    for (int n = 0; n <= count; n++) {
        StarPoint& p = s.points[n];
        const double d = n * s.step, lapse = s.lapse * exp(-p.H), q = lapse * p.psi, dq = lapse * (p.dPsi - p.psi * p.dH);
        const double F = g[n] / one / q, dF = (dg[n] / one - F * dq) / q, c = lapse * lapse / pow(p.psi, 4), dc = -c * (2 * p.dH + 4 * p.dPsi / p.psi);
        const double bend = 0.5 * pow(p.psi, 6) / lapse / mass, X = bend * (dc * F + 2 * c * dF), Z = bend * (2 * c * dF + 4 * p.dPsi / p.psi * c * (F + d * dF));
        p.along = lapse * F / mass;
        p.out = lapse * d * dF / mass;
        p.Q = d * d * (X - Z) / 3;
        p.C = pow(d, 4) * (X + Z) / 6;
        p.N /= N;
    }
    s.turn = 1 / N;
    return s;
}

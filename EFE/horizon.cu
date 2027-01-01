#include "horizon.h"
#include "ccz4.h"
#include "probe.h"
#include <algorithm>

namespace {

constexpr int kL = 8, kTerms = (kL + 1) * (kL + 1), kTheta = 12, kPhi = 24;

// Real spherical harmonics, orthonormal, for the direction of x (any length).
void harmonics(const double x[3], double y[kTerms]) {
    const double r = sqrt(dot3(x, x)), z = x[2] / r, X = x[0] / r, Y = x[1] / r;
    // P[l][m] holds the Legendre function divided by sin(theta)^m, so that nothing is singular at the poles
    double P[kL + 1][kL + 1], c = 1, s = 0;
    for (int m = 0; m <= kL; m++) {
        P[m][m] = m ? P[m - 1][m - 1] * -sqrt((2 * m + 1) / (2.0 * m)) : sqrt(1 / (4 * kPi));
        if (m < kL) P[m + 1][m] = sqrt(2.0 * m + 3) * z * P[m][m];
        for (int l = m + 2; l <= kL; l++)
            P[l][m] = sqrt((4.0 * l * l - 1) / (l * l - m * m)) * (z * P[l - 1][m] - sqrt((sq(l - 1.0) - m * m) / (4 * sq(l - 1.0) - 1)) * P[l - 2][m]);
        for (int l = m; l <= kL; l++) {
            const double q = P[l][m] * (m ? sqrt(2.0) : 1);
            y[l * l + l + m] = q * c;
            if (m) y[l * l + l - m] = q * s;
        }
        const double cn = c * X - s * Y;                 // (X + iY)^(m+1)
        s = c * Y + s * X;
        c = cn;
    }
}

struct Directions {
    double n[kTheta * kPhi][3], weight[kTheta * kPhi], y[kTheta * kPhi][kTerms];
    Directions() {
        for (int t = 0; t < kTheta; t++) {               // Gauss-Legendre points in cos(theta)
            double z = cos(kPi * (t + 0.75) / (kTheta + 0.5)), dp = 1;
            for (int it = 0; it < 50; it++) {
                double p0 = 1, p1 = z;
                for (int l = 2; l <= kTheta; l++) { const double p2 = ((2 * l - 1) * z * p1 - (l - 1) * p0) / l; p0 = p1; p1 = p2; }
                dp = kTheta * (z * p1 - p0) / (z * z - 1);
                z -= p1 / dp;
            }
            for (int f = 0; f < kPhi; f++) {
                const int q = t * kPhi + f;
                const double s = sqrt(1 - z * z), a = 2 * kPi * (f + 0.5) / kPhi;
                n[q][0] = s * cos(a); n[q][1] = s * sin(a); n[q][2] = z;
                weight[q] = 2 / ((1 - z * z) * dp * dp) * 2 * kPi / kPhi;
                harmonics(n[q], y[q]);
            }
        }
    }
};
const Directions& directions() { static const Directions d; return d; }

double radius(const std::vector<double>& a, const double x[3]) {
    double y[kTerms], r = 0;
    harmonics(x, y);
    for (int n = 0; n < kTerms; n++) r += a[n] * y[n];
    return r;
}

} // namespace

double Horizon::radiusAt(const double d[3]) const { return radius(shape, d); }

Horizon findHorizon(const Grid& grid, const double centre[3], double startRadius, const Horizon* guess) {
    const Directions& D = directions();
    constexpr int N = kTheta * kPhi;
    Horizon h;
    std::copy(centre, centre + 3, h.centre);
    if (guess && !guess->shape.empty()) h.shape = guess->shape;
    else { h.shape.assign(kTerms, 0.0); h.shape[0] = startRadius * sqrt(4 * kPi); }
    std::vector<std::vector<double>> places(N, std::vector<double>(3));
    const double alphaF = 1, betaF = 0.5, A = alphaF / (kL * (kL + 1)) + betaF, B = betaF / alphaF;
    for (h.steps = 0; h.steps < 200; h.steps++) {
        std::vector<double> r(N, 0.0);
        for (int q = 0; q < N; q++) {
            for (int n = 0; n < kTerms; n++) r[q] += h.shape[n] * D.y[q][n];
            if (!(r[q] > 2 * grid.finestSpacing())) return h;            // shrank to nothing: no horizon here
            for (int a = 0; a < 3; a++) places[q][a] = centre[a] + r[q] * D.n[q][a];
        }
        const auto f = probe(grid, places);
        std::vector<double> push(kTerms, 0.0);
        h.area = h.meanRadius = h.lapse = h.error = 0;
        double J[3] = { 0, 0, 0 };
        for (int q = 0; q < N; q++) {
            const auto v = [&](int var) { return f[q][4 * var]; };
            const auto d = [&](int var, int axis) { return f[q][4 * var + 1 + axis]; };
            const double W = 1 + v(vW), W2 = W * W, K = v(vK);
            double m[6], dm[3][6], Kij[6];
            for (int s = 0; s < 6; s++) {
                m[s] = v(vH + s) + ((s == 0 || s == 3 || s == 5) ? 1 : 0);
                Kij[s] = (v(vA + s) + m[s] * K / 3) / W2;
                for (int a = 0; a < 3; a++) dm[a][s] = d(vH + s, a) / W2 - 2 * m[s] * d(vW, a) / (W2 * W);
                m[s] /= W2;
            }
            Geometry<double> g;                          // of the full metric
            christoffel(m, dm, g);
            // F = |x - centre| - r(direction): its slopes, by differences of the harmonics
            const double e = 2e-3 * r[q], x[3] = { r[q] * D.n[q][0], r[q] * D.n[q][1], r[q] * D.n[q][2] };
            const auto F = [&](double a, double b, double c) { const double p[3] = { x[0] + a * e, x[1] + b * e, x[2] + c * e }; return sqrt(dot3(p, p)) - radius(h.shape, p); };
            double d1[3], d2[6];
            const double F0 = F(0, 0, 0);
            for (int a = 0; a < 3; a++) {
                const double p = F(a == 0, a == 1, a == 2), n = F(-(a == 0), -(a == 1), -(a == 2));
                d1[a] = (p - n) / (2 * e);
                d2[sym(a, a)] = (p + n - 2 * F0) / (e * e);
            }
            for (int a = 0; a < 3; a++) for (int b = a + 1; b < 3; b++) {
                const auto G = [&](int s, int t) { double p[3] = { 0, 0, 0 }; p[a] = s; p[b] = t; return F(p[0], p[1], p[2]); };
                d2[sym(a, b)] = (G(1, 1) - G(1, -1) - G(-1, 1) + G(-1, -1)) / (4 * e * e);
            }
            const double lam = sqrt(quad(g.hu, d1, d1));
            double s[3], cov[6];
            mul(g.hu, d1, s);
            for (double& c : s) c /= lam;
            for (int n = 0; n < 6; n++) cov[n] = d2[n] - g.cu[0][n] * d1[0] - g.cu[1][n] * d1[1] - g.cu[2][n] * d1[2];
            const double expansion = (contract(g.hu, cov) - quad(cov, s, s)) / lam + quad(Kij, s, s) - K;
            const double dA = sqrt(det3(m)) * lam * r[q] * r[q] * D.weight[q];
            h.area += dA;
            h.lapse += (1 + v(vAlpha)) * dA;
            h.meanRadius += r[q] * D.weight[q] / (4 * kPi);
            h.error = std::max(h.error, fabs(expansion) * r[q]);
            double Ks[3];
            mul(Kij, s, Ks);
            J[0] += (x[1] * Ks[2] - x[2] * Ks[1]) * dA / (8 * kPi);
            J[1] += (x[2] * Ks[0] - x[0] * Ks[2]) * dA / (8 * kPi);
            J[2] += (x[0] * Ks[1] - x[1] * Ks[0]) * dA / (8 * kPi);
            // the usual weight of a fast flow makes the step independent of the size of the metric
            const double rho = r[q] * r[q] * lam / W2;
            for (int n = 0; n < kTerms; n++) push[n] += D.weight[q] * D.y[q][n] * expansion * rho;
        }
        h.lapse /= h.area;
        std::copy(J, J + 3, h.spin);
        if (!std::isfinite(h.error) || h.meanRadius > 100 * startRadius) return h;
        double moved = 0;
        for (int l = 0, n = 0; l <= kL; l++) for (int m = -l; m <= l; m++, n++) {
            const double by = A / (1 + B * l * (l + 1)) * push[n];
            h.shape[n] -= by;
            moved += by * by;
        }
        // The surface rests. What expansion is left has ripples too fine for these harmonics.
        if (sqrt(moved / (4 * kPi)) < 2e-6 * h.meanRadius) { h.found = h.error < 0.02; break; }
    }
    h.irreducibleMass = sqrt(h.area / (16 * kPi));
    const double J2 = dot3(h.spin, h.spin);
    h.mass = sqrt(sq(h.irreducibleMass) + J2 / (4 * sq(h.irreducibleMass)));
    return h;
}

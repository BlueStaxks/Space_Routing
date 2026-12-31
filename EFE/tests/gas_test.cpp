// Checks gas.h against the same physics written a different way: the four-dimensional energy tensor
//   T^mn = (rho + p G / (G - 1)) u^m u^n + p g^mn     and     d_m (sqrt(-g) T^m_n) = sqrt(-g) T^mk d_n g_mk / 2
// with random spaces, velocities, slopes and rates.
#include "../gas.h"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <random>

static std::mt19937_64 dice(11);
static double any(double a, double b) { return std::uniform_real_distribution<double>(a, b)(dice); }
static double worst[8];
static void compare(int what, double a, double b, double size) { worst[what] = std::max(worst[what], fabs(a - b) / size); }

static double det4(double m[4][4]) {
    double a[4][4], d = 1;
    memcpy(a, m, sizeof a);
    for (int c = 0; c < 4; c++) {
        int p = c;
        for (int r = c + 1; r < 4; r++) if (fabs(a[r][c]) > fabs(a[p][c])) p = r;
        if (p != c) { for (int k = 0; k < 4; k++) std::swap(a[c][k], a[p][k]); d = -d; }
        d *= a[c][c];
        for (int r = c + 1; r < 4; r++) { const double f = a[r][c] / a[c][c]; for (int k = c; k < 4; k++) a[r][k] -= f * a[c][k]; }
    }
    return d;
}
static void inverse4(double m[4][4], double out[4][4]) {
    double a[4][8];
    for (int r = 0; r < 4; r++) for (int c = 0; c < 8; c++) a[r][c] = c < 4 ? m[r][c] : (c - 4 == r);
    for (int c = 0; c < 4; c++) {
        int p = c;
        for (int r = c + 1; r < 4; r++) if (fabs(a[r][c]) > fabs(a[p][c])) p = r;
        for (int k = 0; k < 8; k++) std::swap(a[c][k], a[p][k]);
        const double f = 1 / a[c][c];
        for (int k = 0; k < 8; k++) a[c][k] *= f;
        for (int r = 0; r < 4; r++) if (r != c) { const double q = a[r][c]; for (int k = 0; k < 8; k++) a[r][k] -= q * a[c][k]; }
    }
    for (int r = 0; r < 4; r++) for (int c = 0; c < 4; c++) out[r][c] = a[r][c + 4];
}

int main() {
    for (int trial = 0; trial < 20000; trial++) {
        const double G = any(1.1, 2);
        Point<double> p;
        // a random space with det h = 1 and its slopes
        double raw[6];
        for (int s = 0; s < 6; s++) raw[s] = any(-0.3, 0.3) + ((s == 0 || s == 3 || s == 5) ? 1 : 0);
        const double k = pow(det3(raw), -1.0 / 3);
        for (int s = 0; s < 6; s++) p.h[s] = k * raw[s];
        double hu[6];
        inverse3(p.h, hu);
        p.W = any(0.2, 1.2); p.alpha = any(0.1, 1.2); p.K = any(-0.5, 0.5);
        for (int a = 0; a < 3; a++) { p.beta[a] = any(-0.4, 0.4); p.dW[a] = any(-0.3, 0.3); p.dAlpha[a] = any(-0.3, 0.3); for (int b = 0; b < 3; b++) p.dBeta[a][b] = any(-0.3, 0.3); }
        for (int a = 0; a < 3; a++) { for (int s = 0; s < 6; s++) p.dh[a][s] = any(-0.3, 0.3); const double t = contract(hu, p.dh[a]) / 3; for (int s = 0; s < 6; s++) p.dh[a][s] -= t * p.h[s]; }
        for (int s = 0; s < 6; s++) p.A[s] = any(-0.3, 0.3);
        { const double t = contract(hu, p.A) / 3; for (int s = 0; s < 6; s++) p.A[s] -= t * p.h[s]; }
        Gas<double> g{};
        g.rho = pow(10, any(-6, 0));
        g.p = g.rho * pow(10, any(-5, 1));
        const double fast = pow(10, any(-3, 0.7));
        for (double& a : g.u) a = any(-1, 1) * fast;
        g.s = any(0, 5);

        // the same in four dimensions: metric g4, its slopes and rate d4[m][a][b] = d_m g_ab
        double g4[4][4], i4[4][4], d4[4][4][4];
        const double iW2 = 1 / (p.W * p.W);
        const auto metric = [&](const double gam[3][3], const double beta[3], double alpha, double out[4][4]) {
            double low[3], b2 = 0;
            for (int a = 0; a < 3; a++) { low[a] = 0; for (int b = 0; b < 3; b++) low[a] += gam[a][b] * beta[b]; }
            for (int a = 0; a < 3; a++) b2 += low[a] * beta[a];
            out[0][0] = b2 - alpha * alpha;
            for (int a = 0; a < 3; a++) { out[0][1 + a] = out[1 + a][0] = low[a]; for (int b = 0; b < 3; b++) out[1 + a][1 + b] = gam[a][b]; }
        };
        double gam[3][3], dgam[4][3][3], dal[4], dbe[4][3];
        dal[0] = any(-0.5, 0.5);                         // these two must drop out
        for (double& a : dbe[0]) a = any(-0.5, 0.5);
        for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) gam[a][b] = p.h[sym(a, b)] * iW2;
        for (int m = 0; m < 3; m++) {
            dal[1 + m] = p.dAlpha[m];
            for (int a = 0; a < 3; a++) { dbe[1 + m][a] = p.dBeta[m][a]; for (int b = 0; b < 3; b++) dgam[1 + m][a][b] = (p.dh[m][sym(a, b)] - 2 * p.h[sym(a, b)] * p.dW[m] / p.W) * iW2; }
        }
        for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) {
            double r = -2 * p.alpha * (p.A[sym(a, b)] + p.h[sym(a, b)] * p.K / 3) * iW2;
            for (int m = 0; m < 3; m++) r += p.beta[m] * dgam[1 + m][a][b] + gam[m][b] * p.dBeta[a][m] + gam[a][m] * p.dBeta[b][m];
            dgam[0][a][b] = r;
        }
        metric(gam, p.beta, p.alpha, g4);
        inverse4(g4, i4);
        for (int m = 0; m < 4; m++) {                    // slopes of the 4-metric by the product rule, taken as a difference
            const double e = 1e-4;
            double up[4][4], down[4][4], ga[3][3], be[3];
            for (int side = 0; side < 2; side++) {
                const double s = side ? -e : e;
                for (int a = 0; a < 3; a++) { be[a] = p.beta[a] + s * dbe[m][a]; for (int b = 0; b < 3; b++) ga[a][b] = gam[a][b] + s * dgam[m][a][b]; }
                metric(ga, be, p.alpha + s * dal[m], side ? down : up);
            }
            for (int a = 0; a < 4; a++) for (int b = 0; b < 4; b++) d4[m][a][b] = (up[a][b] - down[a][b]) / (2 * e);
        }
        const double root = sqrt(-det4(g4)), w = g.rho + G / (G - 1) * g.p;
        double low[3];
        mul(p.h, g.u, low);
        const double L = sqrt(1 + dot3(g.u, low));
        double u[4] = { L / p.alpha }, T[4][4], Tm[4][4];
        for (int a = 0; a < 3; a++) u[1 + a] = p.W * g.u[a] - p.beta[a] * u[0];
        for (int a = 0; a < 4; a++) for (int b = 0; b < 4; b++) T[a][b] = w * u[a] * u[b] + g.p * i4[a][b];
        for (int a = 0; a < 4; a++) for (int b = 0; b < 4; b++) { Tm[a][b] = 0; for (int c = 0; c < 4; c++) Tm[a][b] += T[a][c] * g4[c][b]; }     // T^a_b
        const double size = root * w * L * L * (1 + 1 / p.alpha) / p.W, size4 = size * 3;

        // 0: what is conserved, 1: what flows, 2: the speeds
        double c[kGas], c2[kGas], f[kGas], slow, fastest;
        conserved(g, p.W, p.h, G, c);
        compare(0, c[0], root * g.rho * u[0], size);
        for (int a = 0; a < 3; a++) compare(0, c[1 + a], root * Tm[0][1 + a], size);
        compare(0, c[4], root * (p.alpha * T[0][0] - g.rho * u[0]), size);
        for (int d = 0; d < 3; d++) {
            flow(g, p.W, p.h, hu[sym(d, d)], p.alpha, p.beta[d], d, G, c2, f, slow, fastest);
            for (int n = 0; n < kGas; n++) compare(0, c2[n], c[n], size);
            compare(1, f[0], root * g.rho * u[1 + d], size);
            for (int a = 0; a < 3; a++) compare(1, f[1 + a], root * Tm[1 + d][1 + a], size);
            compare(1, f[4], root * (p.alpha * T[0][1 + d] - g.rho * u[1 + d]), size);
            compare(1, f[5], root * g.rho * u[1 + d] * exp(g.s / G), size * exp(g.s / G));        // the entropy comes along with the matter
            // a sound wave's front x^d = speed * t is a null surface of g^mn + (1 - 1 / sound^2) u^m u^n
            const double s2 = G * g.p / w, q = 1 - 1 / s2;
            for (const double v : { slow, fastest }) {
                const double tt = i4[0][0] + q * u[0] * u[0], tx = i4[0][1 + d] + q * u[0] * u[1 + d], xx = i4[1 + d][1 + d] + q * u[1 + d] * u[1 + d];
                compare(2, v * v * tt + xx, 2 * v * tx, fabs(tt) + fabs(tx) + fabs(xx));
            }
            if (!(slow <= u[1 + d] / u[0] && u[1 + d] / u[0] <= fastest)) worst[2] = 1;
        }

        // 3: matter in Einstein's equations, 4: what gravity does to the gas
        Matter<double> m;
        double source[kGas];
        m.clear();
        gasMatter(p, g, G, m, source);
        const double E = p.alpha * p.alpha * T[0][0], here = w * L * L * (1 + iW2);
        compare(3, m.rho, E, here);
        double S = 0;
        for (int a = 0; a < 3; a++) {
            compare(3, m.Si[a], p.alpha * Tm[0][1 + a], here);
            for (int b = 0; b < 3; b++) {
                double low2 = 0;                         // T_ab, both indices down
                for (int e = 0; e < 4; e++) low2 += g4[1 + a][e] * Tm[e][1 + b];
                compare(3, m.W2Sij[sym(a, b)], low2 / iW2, here);
                S += hu[sym(a, b)] / iW2 * low2;
            }
        }
        compare(3, m.S, S, here);
        for (int a = 0; a < 3; a++) {
            double r = 0;
            for (int e = 0; e < 4; e++) for (int b = 0; b < 4; b++) r += 0.5 * root * T[e][b] * d4[1 + a][e][b];
            compare(4, source[1 + a], r, size4);
        }
        // d_m (sqrt(-g) alpha T^m0) = sqrt(-g) (T^m0 d_m alpha - alpha Gamma^0_mn T^mn)
        double r = 0;
        for (int a = 0; a < 4; a++) {
            r += root * T[a][0] * dal[a];
            for (int b = 0; b < 4; b++) {
                double gamma = 0;
                for (int e = 0; e < 4; e++) gamma += 0.5 * i4[0][e] * (d4[a][e][b] + d4[b][e][a] - d4[e][a][b]);
                r -= root * p.alpha * gamma * T[a][b];
            }
        }
        compare(4, source[4], r, size4 * (1 + 1 / p.alpha));
    }
    printf("largest difference to the four-dimensional form: conserved %.1e, flow %.1e, sound speeds %.1e, matter %.1e, sources %.1e\n", worst[0], worst[1], worst[2], worst[3], worst[4]);
    bool good = std::max({ worst[0], worst[1], worst[3] }) < 1e-12 && worst[2] < 1e-7 && worst[4] < 1e-7;

    // Back from the conserved numbers: once from the energy (the entropy is too low), once from the entropy (the energy is wrong). They are
    // kept as a float and a rest, so nearly nothing is lost.
    const GasRules rules{ 5.0 / 3, 1e-20, 1e-6, 1000 };
    printf("  Lorentz factor  heat p/rho     exact numbers     float with rest     float alone     (largest relative error of rho, u, p)\n");
    for (const double top : { 1e-3, 0.3, 3.0, 30.0 }) for (const double heat : { 1e-4, 1e-2, 1.0 }) {
        double bad[3] = { 0, 0, 0 };
        for (int trial = 0; trial < 20000; trial++) {
            const double G = rules.G, W = any(0.3, 1);
            double h[6], hu[6];
            for (int s = 0; s < 6; s++) h[s] = any(-0.2, 0.2) + ((s == 0 || s == 3 || s == 5) ? 1 : 0);
            const double k = pow(det3(h), -1.0 / 3);
            for (double& a : h) a *= k;
            inverse3(h, hu);
            Gas<double> g, b;
            g.rho = pow(10, any(-9, -1));
            g.p = g.rho * heat * any(0.5, 1);
            g.s = log(g.p / (rules.coldest * pow(g.rho, G)));
            for (double& a : g.u) a = any(-1, 1) * top;
            double c[kGas], length = sqrt(quad(h, g.u, g.u));
            conserved(g, W, h, G, c);
            for (int kind = 0; kind < 3; kind++) for (const bool fromEnergy : { true, false }) {
                double d[kGas];
                for (int n = 0; n < kGas; n++) { const float a = (float)c[n], rest = (float)(c[n] - a); d[n] = kind == 0 ? c[n] : kind == 1 ? (double)a + rest : a; }
                d[fromEnergy ? 5 : 4] *= any(0, 0.9);
                if (!recover(d, W, h, rules, rules.fastest, 1e30, fromEnergy ? (trial & 1 ? kTrust : 1000) : 0, b)) { bad[kind] = 1; continue; }
                bad[kind] = std::max({ bad[kind], fabs(b.rho / g.rho - 1), fabs(b.p / g.p - 1) });
                for (int n = 0; n < 3; n++) bad[kind] = std::max(bad[kind], fabs(b.u[n] - g.u[n]) / length);
            }
        }
        printf("  up to %-8.3g  %-8.0e       %.1e           %.1e             %.1e\n", sqrt(1 + top * top), heat, bad[0], bad[1], bad[2]);
        good = good && bad[0] < 1e-6 && bad[1] < 1e-6;
    }

    // Numbers that no gas can have must not break it.
    int broken = 0;
    for (int trial = 0; trial < 200000; trial++) {
        const double h[6] = { 1, 0, 0, 1, 0, 1 };
        double c[kGas] = { pow(10, any(-22, 3)) * (any(0, 1) < 0.1 ? -1 : 1), 0, 0, 0, pow(10, any(-30, 5)) * (any(0, 1) < 0.2 ? -1 : 1), any(-1, 1) * pow(10, any(-22, 5)) };
        for (int n = 1; n < 4; n++) c[n] = any(-1, 1) * pow(10, any(-30, 6));
        if (trial % 1000 == 0) c[trial / 1000 % kGas] = NAN;
        const double W = pow(10, any(-4, 0)), shock = any(0, 1) < 0.3 ? 0 : any(0, 1) < 0.5 ? kTrust : any(-30, 30);
        Gas<double> g, b;
        const bool some = recover(c, W, h, rules, 10.0, 30.0, shock, g);
        const double L = sqrt(1 + dot3(g.u, g.u));
        if (!std::isfinite(g.rho + g.p + L) || L > 10.0001 || (some && !(g.p > 0))) broken++;
        for (double a : c) if (!std::isfinite(a)) broken++;
        if (some) { recover(c, W, h, rules, 10.0, 1e30, 0.0, b); if (fabs(b.rho / g.rho - 1) > 1e-6) broken++; }
    }
    printf("impossible numbers: %d of 200000 were not put right\n", broken);

    // A collision may only add so much entropy. Matter and momentum stay whatever happens to the energy.
    double off = 0;
    for (int trial = 0; trial < 20000; trial++) {
        const double h[6] = { 1, 0, 0, 1, 0, 1 }, W = any(0.3, 1), G = rules.G;
        Gas<double> g{ pow(10, any(-9, -1)), { any(-1, 1), any(-1, 1), any(-1, 1) }, 0, any(0, 5) }, b;
        const double shock = g.s + any(0, 5);
        g.p = rules.coldest * exp(shock + any(0.1, 3)) * pow(g.rho, G);            // as much energy as there is: too much
        double c[kGas], d[kGas], e[kGas];
        conserved(g, W, h, G, c);
        std::copy(c, c + kGas, d);
        recover(d, W, h, rules, rules.fastest, 1e30, shock, b);
        conserved(b, W, h, G, e);
        const double size = fabs(c[1]) + fabs(c[2]) + fabs(c[3]), allowed = rules.coldest * exp(shock);
        off = std::max({ off, fabs(b.p / pow(b.rho, G) / allowed - 1), fabs(e[0] / c[0] - 1), fabs(e[1] - c[1]) / size, fabs(e[2] - c[2]) / size, fabs(e[3] - c[3]) / size, d[4] < c[4] ? 0.0 : 1.0 });
    }
    printf("more heat than a collision can make: matter, momentum and heat right to %.1e\n", off);
    good = good && off < 1e-9;

    // In a collision the energy says how hot the gas is, up to a limit. It can also say that the gas is colder than its entropy, but not where it
    // may only add heat (the limit is negative).
    const GasRules warm{ 5.0 / 3, 1e-20, 1, 1000 };
    double said = 0;
    for (int trial = 0; trial < 20000; trial++) {
        const double h[6] = { 1, 0, 0, 1, 0, 1 }, W = any(0.3, 1), G = warm.G, carried = any(1, 4), limit = carried + 1, real = carried + any(-0.9, 2);
        Gas<double> g{ pow(10, any(-3, -1)), { any(-1, 1), any(-1, 1), any(-1, 1) }, 0, carried }, b;
        g.p = warm.coldest * exp(real) * pow(g.rho, G);
        for (const bool onlyUp : { false, true }) {
            double c[kGas];
            conserved(g, W, h, G, c);
            recover(c, W, h, warm, warm.fastest, 1e30, onlyUp ? -limit : limit, b);
            said = std::max(said, fabs(b.s - std::min(limit, onlyUp ? std::max(carried, real) : real)));
        }
    }
    printf("how hot the energy of a collision makes the gas: right to %.1e\n", said);
    good = good && said < 1e-9;

    // Halfway values: exact order on a smooth curve, and no overshoot at a jump.
    double last = 0;
    for (const double s : { 0.2, 0.1, 0.05 }) {
        double e = 0;
        // values that stand for the average over a cell: of sin(x) it is sin(x) * sin(s/2) / (s/2)
        const double av = sin(s / 2) / (s / 2);
        for (double x = 0; x < 6; x += 0.01) e = std::max(e, fabs(halfway(av * sin(x - 2 * s), av * sin(x - s), av * sin(x), av * sin(x + s), av * sin(x + 2 * s)) - sin(x + s / 2)));
        printf("halfway, spacing %.2f: error %.1e%s", s, e, last ? "" : "\n");
        if (last) printf("  order %.1f\n", log2(last / e));
        last = e;
    }
    const float jump = halfway(1.0f, 1.0f, 1.0f, 1e-6f, 1e-6f), back = halfway(1e-6f, 1e-6f, 1e-6f, 1.0f, 1.0f);
    printf("beside a jump from 1 to 0: %.4f and %.1e\n", jump, back);
    good = good && broken == 0 && fabs(jump - 1) < 0.01 && fabs(back) < 0.01;
    printf(good ? "all good\n" : "SOMETHING IS WRONG\n");
    return !good;
}

#pragma once
// Gas in curved, moving space, at any speed up to that of light: stars, disks and clouds. It bends space itself.
// An ideal gas: pressure p = (G - 1) * density * heat per mass. Between the stars there is nothing at all: density 0.
//   What the grid shows     rho, u[3], p, s   rho: density of the matter for someone who moves along with it;
//                                             u^i = Lorentz factor * velocity^i / W, so that u^2 = h_ij u^i u^j;
//                                             s = log(p / (coldest * rho^G)): the entropy. Only collisions add to it
//   What nothing destroys   D, S_i, tau, D exp(s / G)   matter, momentum, energy (without the matter's rest energy), entropy, times 1 / W^3
// The change of the second set is what flows through the faces around each point, plus what gravity does to it (the form
// of the Valencia group, Banyuls et al. 1997). The entropy flows in this form because then thick cold gas and thin hot gas of the same
// pressure keep that pressure where the grid mixes them.
#include "ccz4.h"

constexpr int kGas = 6;                    // numbers per point, in both sets

template <class T> struct Gas { T rho, u[3], p, s; };

// Matter, momentum, energy and entropy of a gas. No small number is lost in a difference of large ones.
template <class T> HD void conserved(const Gas<T>& g, T W, const T h[6], T G, T c[kGas]) {
    T low[3];
    mul(h, g.u, low);
    const T u2 = dot3(g.u, low), L = sqrt(T(1) + u2), V = T(1) / (W * W * W), w = g.rho + G / (G - T(1)) * g.p;
    c[0] = V * g.rho * L;
    for (int i = 0; i < 3; i++) c[1 + i] = V * w * L * low[i] / W;
    c[4] = V * (g.rho * L * u2 / (T(1) + L) + g.p / (G - T(1)) * L * L + g.p * u2);
    c[5] = c[0] * exp(g.s / G);
}

// What flows along axis d through a face, with what is there (c), and the speeds of the slowest and the fastest sound wave.
// hdd: h^dd.
template <class T> HD void flow(const Gas<T>& g, T W, const T h[6], T hdd, T alpha, T beta, int d, T G, T c[kGas], T f[kGas], T& slow, T& fast) {
    if (!(g.rho > 0)) {
        for (int n = 0; n < kGas; n++) c[n] = f[n] = 0;
        slow = fast = -beta;
        return;
    }
    conserved(g, W, h, G, c);
    const T u2 = quad(h, g.u, g.u), L = sqrt(T(1) + u2), V = T(1) / (W * W * W), w = g.rho + G / (G - T(1)) * g.p;
    const T v = alpha * W * g.u[d] / L;
    for (int n = 0; n < kGas; n++) f[n] = c[n] * (v - beta);
    f[1 + d] += alpha * V * g.p;
    f[4] += V * g.p * v;
    const T sound2 = G * g.p / w, k = T(1) - sound2, q = T(1) + u2 * k, r = sound2 * (hdd * q - g.u[d] * g.u[d] * k);
    const T root = sqrt(r > 0 ? r : T(0)), a = alpha * W / q;
    slow = a * (L * g.u[d] * k - root) - beta;
    fast = a * (L * g.u[d] * k + root) - beta;
}

// The value halfway from c to d, out of five points in a row a b c d e. Beside a jump it leans on the smooth side, so no
// ripples grow there (WENO-Z, Borges et al. 2008).
template <class T> HD T halfway(T a, T b, T c, T d, T e) {
    a -= c; b -= c; d -= c; e -= c;
    const T b0 = T(13.0 / 12) * sq(a - T(2) * b) + T(0.25) * sq(a - T(4) * b);
    const T b1 = T(13.0 / 12) * sq(b + d) + T(0.25) * sq(b - d);
    const T b2 = T(13.0 / 12) * sq(e - T(2) * d) + T(0.25) * sq(e - T(4) * d);
    const T t = fabs(b0 - b2), tiny = T(1e-8) * (b0 + b1 + b2) + T(1e-36);       // the first part keeps a float from overflowing
    const T w0 = T(0.1) * (T(1) + sq(t / (b0 + tiny))), w1 = T(0.6) * (T(1) + sq(t / (b1 + tiny))), w2 = T(0.3) * (T(1) + sq(t / (b2 + tiny)));
    return c + (w0 * (T(2) * a - T(7) * b) + w1 * (T(2) * d - b) + w2 * (T(5) * d - e)) / (T(6) * (w0 + w1 + w2));
}

// What the gas puts into Einstein's equations, and what gravity does to the gas (source).
template <class T> HD void gasMatter(const Point<T>& p, const Gas<T>& g, T G, Matter<T>& m, T* source) {
    if (!(g.rho > 0)) {
        if (source) for (int n = 0; n < kGas; n++) source[n] = 0;
        return;
    }
    T low[3];
    mul(p.h, g.u, low);
    const T u2 = dot3(g.u, low), L2 = T(1) + u2, L = sqrt(L2), w = g.rho + G / (G - T(1)) * g.p, iW = T(1) / p.W;
    const T E = w * L2 - g.p, S = w * u2 + T(3) * g.p;
    T Si[3];
    for (int i = 0; i < 3; i++) Si[i] = w * L * low[i] * iW;
    m.rho += E;
    m.S += S;
    for (int i = 0; i < 3; i++) {
        m.Si[i] += Si[i];
        for (int j = i; j < 3; j++) m.W2Sij[sym(i, j)] += w * low[i] * low[j] + g.p * p.h[sym(i, j)];
    }
    if (!source) return;
    const T V = iW * iW * iW;
    source[0] = source[5] = 0;
    for (int i = 0; i < 3; i++)
        source[1 + i] = V * (p.alpha * (T(0.5) * w * quad(p.dh[i], g.u, g.u) - S * p.dW[i] * iW) + dot3(Si, p.dBeta[i]) - E * p.dAlpha[i]);
    source[4] = V * (p.alpha * (w * quad(p.A, g.u, g.u) + p.K * S * T(1.0 / 3)) - w * L * p.W * dot3(g.u, p.dAlpha));
}

struct GasRules {
    double G;               // of the pressure law
    double thinnest;        // matter thinner than this is taken away: there is nothing
    double coldest;         // the pressure is at least coldest * rho^G
    double fastest;         // the largest Lorentz factor
};

template <class T> HD T power(T x, T n) { return n == T(1) ? x : pow(x, n); }

// Density, velocity, pressure and heat from the conserved numbers. Returns false if there is nothing.
// The pressure follows from the energy, as usual, if `shock` is kTrust. Where that goes wrong, at the thin edge of a cold star or in cold gas
// that moves fast (the errors would make them glow), the entropy says how hot the gas is: it comes along with the gas (c[5]), and the energy is
// put right to fit. Only where gas runs into gas the energy has a say, up to an entropy of `shock`; below 0: up to -shock, and it may only add
// to the entropy. hottest: no gas nearby has more entropy than this. Numbers that no gas can have (rounding, or the last bit of gas at an edge)
// are put right, in c too.
constexpr double kTrust = 1e30;
template <class T> HD bool recover(T c[kGas], T W, const T h[6], const GasRules& r, T fastest, T hottest, T shock, Gas<T>& g) {
    const T V = W * W * W, D = c[0] * V, G = T(r.G), n1 = G - T(1), cold = T(r.coldest);
    if (!(D > T(r.thinnest)) || !(D < T(1e30))) {
        for (int n = 0; n < kGas; n++) c[n] = 0;
        g.rho = g.p = g.s = g.u[0] = g.u[1] = g.u[2] = 0;
        return false;
    }
    T low[3], up[3], hu[6];                                   // momentum per matter
    for (int i = 0; i < 3; i++) low[i] = c[1 + i] * V * W / D;
    inverse3(h, hu);
    mul(hu, low, up);
    T s2 = dot3(low, up);
    bool changed = !(s2 >= 0 && s2 < T(1e30));
    if (changed) { for (T& a : up) a = 0; s2 = 0; }
    g.s = c[5] > 0 ? G * log(c[5] / c[0]) : T(0);
    if (!(g.s <= hottest)) g.s = hottest;
    if (!(g.s >= 0)) g.s = 0;
    // z = Lorentz factor * speed solves z * (1 + e) = size, where e, the heat, is the enthalpy per matter - 1
    const T size = sqrt(s2), q = c[4] * V / D;                // energy per matter
    T z = 0, L = 1, e = 0;
    const bool onlyUp = shock < 0;
    bool known = false;
    shock = fabs(shock);
    if (shock > g.s && s2 < q * (T(2) + q) * T(1 - 1e-12)) {  // from the energy, between two bounds (Galeazzi et al. 2013)
        const T k = size / (T(1) + q);
        T lo = T(0.5) * k / sqrt((T(1) - T(0.5) * k) * (T(1) + T(0.5) * k)), hi = k / sqrt((T(1) - k) * (T(1) + k));
        if (!(hi < size)) hi = size;
        if (lo > hi) lo = hi;
        z = sqrt(lo * hi);
        for (int n = 0; n < 30; n++) {
            L = sqrt(T(1) + z * z);
            const T kin = z * z / (T(1) + L), d = T(1) / (z * z + T(1) / G);
            e = L * (q - kin) * d;
            T de = ((z / L) * (q - kin) - z - T(2) * z * e) * d;
            if (!(e > 0)) e = de = 0;
            T next = z - (z - size / (T(1) + e)) / (T(1) + size * de / sq(T(1) + e));
            if (!(next >= lo)) next = lo;
            if (!(next <= hi)) next = hi;
            const T step = fabs(next - z);
            z = next;
            if (step <= T(1e-13) * z) break;
        }
        L = sqrt(T(1) + z * z);
        e = L * (q - z * z / (T(1) + L)) / (z * z + T(1) / G);
        const T s = log(fmax(e / G * n1 / (cold * power(D / L, n1)), T(1e-30)));
        known = s >= (onlyUp ? g.s : T(0)) && s <= shock;
        if (known) g.s = s;
        else if (s > shock) g.s = shock;
        else if (shock >= T(kTrust)) g.s = 0;
    }
    if (!known) {                                             // from the heat
        const T k = G / n1 * cold * exp(g.s) * power(D, n1), least = size / (T(1) + k);
        z = least;
        for (int n = 0; n < 30; n++) {
            L = sqrt(T(1) + z * z);
            e = k / power(L, n1);
            T next = z - (z * (T(1) + e) - size) / (T(1) + e * (T(1) - n1 * z * z / (L * L)));
            if (!(next >= least)) next = least;
            if (!(next <= size)) next = size;
            const T step = fabs(next - z);
            z = next;
            if (step <= T(1e-13) * z) break;
        }
        L = sqrt(T(1) + z * z);
    }
    T turn = size > 0 ? z / size : T(0);
    if (L > fastest) { turn *= sqrt(fastest * fastest - T(1)) / z; L = fastest; changed = true; }
    for (int i = 0; i < 3; i++) g.u[i] = turn * up[i];
    g.rho = D / L;
    g.p = cold * exp(g.s) * g.rho * power(g.rho, n1);
    T now[kGas];
    conserved(g, W, h, G, now);
    for (int n = changed ? 1 : 4; n < kGas; n++) c[n] = now[n];
    return true;
}

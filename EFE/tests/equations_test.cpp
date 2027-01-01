// Checks ccz4.h and scalar_field.h on the CPU against a second calculation that shares no code with them:
// the covariant Z4 equations for the plain metric gamma_ij and K_ij (Bona et al. 2003, Gundlach et al. 2005), with
// every derivative taken numerically. The fields are made-up smooth waves, so nothing cancels by luck.
#include "../scalar_field.h"
#include <cstdio>
#include <cmath>
#include <functional>
#include <random>
#include <algorithm>
typedef double D;
struct V3 { D x[3]; };
typedef std::function<D(const V3&)> Field;

static const D kStep = 0.02;
static D d1(const Field& f, V3 p, int a) {      // 8th order
    static const D c[4] = { 4.0 / 5, -1.0 / 5, 4.0 / 105, -1.0 / 280 };
    D s = 0;
    for (int n = 1; n <= 4; n++) { V3 u = p, v = p; u.x[a] += n * kStep; v.x[a] -= n * kStep; s += c[n - 1] * (f(u) - f(v)); }
    return s / kStep;
}
static D d2(const Field& f, V3 p, int a, int b) { return d1([&, b](const V3& q) { return d1(f, q, b); }, p, a); }

struct Wave { D c0, amp[3], k[3][3], ph[3];
    D operator()(const V3& p) const { D s = c0; for (int n = 0; n < 3; n++) s += amp[n] * sin(k[n][0] * p.x[0] + k[n][1] * p.x[1] + k[n][2] * p.x[2] + ph[n]); return s; } };
static std::mt19937 rng(12345);
static Wave wave(D c0, D amp) {
    std::uniform_real_distribution<D> u(-1, 1);
    Wave w; w.c0 = c0;
    for (int n = 0; n < 3; n++) { w.amp[n] = amp * u(rng); w.ph[n] = 3 * u(rng); for (int a = 0; a < 3; a++) w.k[n][a] = u(rng); }
    return w;
}

// The made-up world
static Wave wW, wh[6], wK, wA[6], wTh, wZ[3], wAl, wB[3], wRho, wS[3], wSij[6], wPhi, wPi;
static Physics ph;

static D hRaw(int s, const V3& p) { return wh[s](p); }
static D h(int s, const V3& p) { D m[6]; for (int i = 0; i < 6; i++) m[i] = hRaw(i, p); return m[s] / cbrt(det3(m)); }
static void hInv(const V3& p, D inv[6]) { D m[6]; for (int i = 0; i < 6; i++) m[i] = h(i, p); inverse3(m, inv); }
static D A(int s, const V3& p) { D a[6], u[6]; for (int i = 0; i < 6; i++) a[i] = wA[i](p); hInv(p, u); return a[s] - h(s, p) * contract(u, a) / 3; }
static D W(const V3& p) { return wW(p); }
static D gam(int s, const V3& p) { return h(s, p) / sq(W(p)); }
static void gamInv(const V3& p, D inv[6]) { D m[6]; for (int i = 0; i < 6; i++) m[i] = gam(i, p); inverse3(m, inv); }
static D Kij(int s, const V3& p) { return (A(s, p) + h(s, p) * wK(p) / 3) / sq(W(p)); }
static D Zlow(int i, const V3& p) { return wZ[i](p); }
// contracted Christoffel symbol of a given conformal metric field
static D contracted(const std::function<D(int, const V3&)>& m, int i, const V3& p) {
    D v[6], u[6], dm[3][6];
    for (int s = 0; s < 6; s++) v[s] = m(s, p);
    inverse3(v, u);
    for (int a = 0; a < 3; a++) for (int s = 0; s < 6; s++) dm[a][s] = d1([&, s](const V3& q) { return m(s, q); }, p, a);
    D r = 0;
    for (int j = 0; j < 3; j++) for (int k = 0; k < 3; k++) for (int l = 0; l < 3; l++)
        r += u[sym(j, k)] * u[sym(i, l)] * 0.5 * (dm[j][sym(l, k)] + dm[k][sym(l, j)] - dm[l][sym(j, k)]);
    return r;
}
static D Gam(int i, const V3& p) {
    D u[6]; hInv(p, u);
    D r = contracted(h, i, p);
    for (int j = 0; j < 3; j++) r += 2 * u[sym(i, j)] * Zlow(j, p);
    return r;
}

// Plain geometry of gamma_ij
static D chr(int i, int j, int k, const V3& p) {
    D u[6]; gamInv(p, u);
    D r = 0;
    for (int l = 0; l < 3; l++) {
        auto g = [](int s) { return Field([s](const V3& q) { return gam(s, q); }); };
        r += 0.5 * u[sym(i, l)] * (d1(g(sym(l, k)), p, j) + d1(g(sym(l, j)), p, k) - d1(g(sym(j, k)), p, l));
    }
    return r;
}
struct Plain { D g[6], u[6], c[3][3][3], ric[6], DZ[3][3], K[6], Kmix[3][3], trK; };
static Plain plain(const V3& p) {
    Plain q;
    for (int s = 0; s < 6; s++) { q.g[s] = gam(s, p); q.K[s] = Kij(s, p); }
    inverse3(q.g, q.u);
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) for (int k = 0; k < 3; k++) q.c[i][j][k] = chr(i, j, k, p);
    for (int i = 0; i < 3; i++) for (int j = i; j < 3; j++) {
        D r = 0;
        for (int k = 0; k < 3; k++) {
            r += d1([=](const V3& x) { return chr(k, i, j, x); }, p, k) - d1([=](const V3& x) { return chr(k, i, k, x); }, p, j);
            for (int l = 0; l < 3; l++) r += q.c[k][k][l] * q.c[l][i][j] - q.c[k][j][l] * q.c[l][i][k];
        }
        q.ric[sym(i, j)] = r;
    }
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) {
        q.DZ[i][j] = d1([=](const V3& x) { return Zlow(j, x); }, p, i);
        for (int k = 0; k < 3; k++) q.DZ[i][j] -= q.c[k][i][j] * Zlow(k, p);
        q.Kmix[i][j] = 0;
        for (int k = 0; k < 3; k++) q.Kmix[i][j] += q.u[sym(i, k)] * q.K[sym(k, j)];
    }
    q.trK = q.Kmix[0][0] + q.Kmix[1][1] + q.Kmix[2][2];
    return q;
}

static int bad = 0;
static void check(const char* name, D a, D b, D tol = 2e-7) {
    const bool ok = fabs(a - b) <= tol * std::max(1.0, fabs(b));
    if (!ok) bad++;
    printf("  %-10s %18.11g %18.11g  %s\n", name, a, b, ok ? "ok" : "WRONG");
}

int main() {
    const D pi = 3.14159265358979323846;
    ph.kappa1 = 0.13; ph.kappa2 = 0.21; ph.kappa3 = 1.0; ph.eta = 1.7; ph.lambda = 0.037; ph.scalarMass = 0.4;
    wW = wave(0.7, 0.1); wK = wave(0.1, 0.2); wTh = wave(0.05, 0.1); wAl = wave(0.8, 0.1); wRho = wave(0.02, 0.02);
    for (int s = 0; s < 6; s++) { wh[s] = wave((s == 0 || s == 3 || s == 5) ? 1.0 : 0.05, 0.1); wA[s] = wave(0.02, 0.1); wSij[s] = wave(0.01, 0.02); }
    for (int i = 0; i < 3; i++) { wZ[i] = wave(0.03, 0.05); wB[i] = wave(0.1, 0.1); wS[i] = wave(0.01, 0.02); }
    wPhi = wave(0.1, 0.3); wPi = wave(0.05, 0.2);
    const V3 p = { { 0.31, -0.42, 0.17 } };

    // ---- the engine's equations
    Point<D> q;
    q.W = W(p); q.K = wK(p); q.Theta = wTh(p); q.alpha = wAl(p);
    for (int s = 0; s < 6; s++) { q.h[s] = h(s, p); q.A[s] = A(s, p); }
    D hu[6]; hInv(p, hu);
    for (int i = 0; i < 3; i++) { q.Gam[i] = Gam(i, p); q.beta[i] = wB[i](p); }
    for (int a = 0; a < 3; a++) {
        q.dW[a] = d1(W, p, a); q.dK[a] = d1(wK, p, a); q.dTheta[a] = d1(wTh, p, a); q.dAlpha[a] = d1(wAl, p, a);
        for (int s = 0; s < 6; s++) q.dh[a][s] = d1([s](const V3& x) { return h(s, x); }, p, a);
        for (int i = 0; i < 3; i++) { q.dGam[a][i] = d1([i](const V3& x) { return Gam(i, x); }, p, a); q.dBeta[a][i] = d1(wB[i], p, a); }
        q.dDivBeta[a] = 0;
        for (int k = 0; k < 3; k++) q.dDivBeta[a] += d2(wB[k], p, a, k);
        for (int b = a; b < 3; b++) { q.ddW[sym(a, b)] = d2(W, p, a, b); q.ddAlpha[sym(a, b)] = d2(wAl, p, a, b); }
    }
    for (int s = 0; s < 6; s++) { q.lapH[s] = 0; for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) q.lapH[s] += hu[sym(a, b)] * d2([s](const V3& x) { return h(s, x); }, p, a, b); }
    for (int i = 0; i < 3; i++) { q.lapBeta[i] = 0; for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) q.lapBeta[i] += hu[sym(a, b)] * d2(wB[i], p, a, b); }
    Geometry<D> geo;
    curvature(q, geo);
    Matter<D> m; m.clear();
    m.rho = wRho(p);
    D Sij[6];
    for (int s = 0; s < 6; s++) { Sij[s] = wSij[s](p); m.W2Sij[s] = sq(q.W) * Sij[s]; }
    for (int i = 0; i < 3; i++) m.Si[i] = wS[i](p);
    D gu[6]; gamInv(p, gu);
    m.S = contract(gu, Sij);
    D rhs[NV_GRAVITY];
    einstein(q, geo, m, ph, rhs);

    // ---- the plain Z4 equations. Lie derivatives along the shift are written out; the engine leaves beta^k d_k f out,
    // so it is taken off again at the end.
    const Plain c = plain(p);
    const D al = q.alpha, Th = q.Theta, rho = m.rho, S = m.S;
    const D k1 = ph.kappa1 / al;    // the engine's kappa1 already has the lapse in it
    D gdot[6], Kdot[6];
    auto lie = [&](const std::function<D(int, const V3&)>& f, int i, int j) {
        D r = 0;
        for (int k = 0; k < 3; k++)
            r += wB[k](p) * d1([&](const V3& x) { return f(sym(i, j), x); }, p, k) + f(sym(k, j), p) * d1(wB[k], p, i) + f(sym(i, k), p) * d1(wB[k], p, j);
        return r;
    };
    D trDZ = 0;
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) trDZ += c.u[sym(i, j)] * c.DZ[i][j];
    const D R = contract(c.u, c.ric);
    D KK = 0;
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) KK += c.Kmix[i][j] * c.Kmix[j][i];
    for (int i = 0; i < 3; i++) for (int j = i; j < 3; j++) {
        const int s = sym(i, j);
        gdot[s] = lie(gam, i, j) - 2 * al * c.K[s];
        D DDa = d2(wAl, p, i, j), K2 = 0;
        for (int k = 0; k < 3; k++) { DDa -= c.c[k][i][j] * d1(wAl, p, k); K2 += c.K[sym(i, k)] * c.Kmix[k][j]; }
        Kdot[s] = lie(Kij, i, j) - DDa + al * (c.ric[s] + c.DZ[i][j] + c.DZ[j][i] - 2 * K2 + (c.trK - 2 * Th) * c.K[s] - k1 * (1 + ph.kappa2) * Th * c.g[s])
                - 8 * pi * al * (Sij[s] - 0.5 * c.g[s] * (S - rho)) - al * ph.lambda * c.g[s];
    }
    D Zup[3];
    for (int i = 0; i < 3; i++) { Zup[i] = 0; for (int j = 0; j < 3; j++) Zup[i] += c.u[sym(i, j)] * Zlow(j, p); }
    D Zda = 0, bdTh = 0;
    for (int i = 0; i < 3; i++) { Zda += Zup[i] * d1(wAl, p, i); bdTh += wB[i](p) * d1(wTh, p, i); }
    const D Thdot = bdTh + 0.5 * al * (R + 2 * trDZ + (c.trK - 2 * Th) * c.trK - KK - 2 * k1 * (2 + ph.kappa2) * Th - 16 * pi * rho - 2 * ph.lambda) - Zda;
    D Zdot[3];
    for (int i = 0; i < 3; i++) {
        D divK = 0;      // D_j K^j_i
        for (int j = 0; j < 3; j++) for (int k = 0; k < 3; k++) {
            D t = d1([=](const V3& x) { return Kij(sym(k, i), x); }, p, j);
            for (int l = 0; l < 3; l++) t -= c.c[l][j][k] * c.K[sym(l, i)] + c.c[l][j][i] * c.K[sym(k, l)];
            divK += c.u[sym(j, k)] * t;
        }
        D r = divK - d1(wK, p, i) + d1(wTh, p, i) - Th * d1(wAl, p, i) / al - k1 * Zlow(i, p) - 8 * pi * m.Si[i];
        for (int j = 0; j < 3; j++) r -= 2 * c.Kmix[j][i] * Zlow(j, p);
        r *= al;
        for (int k = 0; k < 3; k++) r += wB[k](p) * d1([=](const V3& x) { return Zlow(i, x); }, p, k) + Zlow(k, p) * d1(wB[k], p, i);
        Zdot[i] = r;
    }
    // turn them into the engine's variables
    const D trg = contract(c.u, gdot);
    const D Wdot = -q.W * trg / 6;                             // W = det(gamma)^(-1/6)
    D hdot[6], Adot[6];
    D Ku[6];
    for (int i = 0; i < 3; i++) for (int j = i; j < 3; j++) { Ku[sym(i, j)] = 0; for (int k = 0; k < 3; k++) Ku[sym(i, j)] += c.Kmix[i][k] * c.u[sym(k, j)]; }
    const D trKdot = contract(c.u, Kdot) - contract(Ku, gdot);
    for (int s = 0; s < 6; s++) {
        hdot[s] = sq(q.W) * gdot[s] + 2 * q.W * Wdot * c.g[s];
        Adot[s] = 2 * q.W * Wdot * (c.K[s] - c.g[s] * c.trK / 3) + sq(q.W) * (Kdot[s] - gdot[s] * c.trK / 3 - c.g[s] * trKdot / 3);
    }
    auto adv = [&](const Field& f) { D r = 0; for (int k = 0; k < 3; k++) r += wB[k](p) * d1(f, p, k); return r; };
    printf("              engine             second calculation\n");
    check("W", rhs[vW] + adv(W), Wdot);
    const char* sn[6] = { "xx", "xy", "xz", "yy", "yz", "zz" };
    char nm[16];
    for (int s = 0; s < 6; s++) { snprintf(nm, 16, "h_%s", sn[s]); check(nm, rhs[vH + s] + adv([s](const V3& x) { return h(s, x); }), hdot[s]); }
    check("K", rhs[vK] + adv(wK), trKdot);
    for (int s = 0; s < 6; s++) { snprintf(nm, 16, "A_%s", sn[s]); check(nm, rhs[vA + s] + adv([s](const V3& x) { return A(s, x); }), Adot[s]); }
    check("Theta", rhs[vTheta] + adv(wTh), Thdot);

    // Gam: d_t of h^jk Gamma^i_jk needs d_t h as a field. d_t h does not depend on the curvature, so it is simple to write down.
    const D eps = 1e-3;
    auto hAt = [&](D t) { return [t](int s, const V3& x) {
        // h(t) = h + t * d_t h, normalised
        const int I[6] = { 0, 0, 0, 1, 1, 2 }, J[6] = { 0, 1, 2, 1, 2, 2 };
        D m6[6];
        for (int n = 0; n < 6; n++) {
            D r = -2 * wAl(x) * Kij(n, x);
            for (int k = 0; k < 3; k++)
                r += wB[k](x) * d1([n](const V3& y) { return gam(n, y); }, x, k) + gam(sym(k, J[n]), x) * d1(wB[k], x, I[n]) + gam(sym(I[n], k), x) * d1(wB[k], x, J[n]);
            m6[n] = gam(n, x) + t * r;
        }
        return m6[s] / cbrt(det3(m6)); }; };
    for (int i = 0; i < 3; i++) {
        D Gdot = (8 * (contracted(hAt(eps), i, p) - contracted(hAt(-eps), i, p)) - (contracted(hAt(2 * eps), i, p) - contracted(hAt(-2 * eps), i, p))) / (12 * eps);
        for (int j = 0; j < 3; j++) {
            D hudot = 0;     // d_t h^ij
            for (int k = 0; k < 3; k++) for (int l = 0; l < 3; l++) hudot -= hu[sym(i, k)] * hu[sym(j, l)] * hdot[sym(k, l)];
            Gdot += 2 * hudot * Zlow(j, p) + 2 * hu[sym(i, j)] * Zdot[j];
        }
        snprintf(nm, 16, "Gam_%c", "xyz"[i]);
        check(nm, rhs[vGam + i] + adv([i](const V3& x) { return Gam(i, x); }), Gdot, 1e-6);
    }

    // ---- constraints
    Point<D> qc = q;
    D ddh[6][6];
    for (int s = 0; s < 6; s++) for (int a = 0; a < 3; a++) for (int b = a; b < 3; b++) ddh[s][sym(a, b)] = d2([s](const V3& x) { return h(s, x); }, p, a, b);
    Geometry<D> gc;
    constraintGeometry(qc, ddh, gc);
    for (int a = 0; a < 3; a++) for (int i = 0; i < 3; i++) check("slope of Gam", qc.dGam[a][i], d1([i](const V3& x) { return contracted(h, i, x); }, p, a), 1e-6);
    D dA[3][6], ham, mom[3];
    for (int a = 0; a < 3; a++) for (int s = 0; s < 6; s++) dA[a][s] = d1([s](const V3& x) { return A(s, x); }, p, a);
    constraints(qc, gc, m, ph, dA, ham, mom);
    check("energy", ham, R + sq(c.trK) - KK - 16 * pi * rho - 2 * ph.lambda);
    for (int i = 0; i < 3; i++) {
        D r = 0;
        for (int n = 0; n < 3; n++) {
            D low = -d1(wK, p, n) - 8 * pi * m.Si[n];
            for (int j = 0; j < 3; j++) for (int k = 0; k < 3; k++) {
                D t = d1([=](const V3& x) { return Kij(sym(k, n), x); }, p, j);
                for (int l = 0; l < 3; l++) t -= c.c[l][j][k] * c.K[sym(l, n)] + c.c[l][j][n] * c.K[sym(k, l)];
                low += c.u[sym(j, k)] * t;
            }
            r += c.u[sym(i, n)] * low;
        }
        snprintf(nm, 16, "momentum_%c", "xyz"[i]);
        check(nm, mom[i], r);
    }

    // ---- the scalar field: the wave equation as a divergence, and its stress as T_ab
    ScalarPoint<D> f;
    f.phi = wPhi(p); f.Pi = wPi(p);
    for (int a = 0; a < 3; a++) { f.dphi[a] = d1(wPhi, p, a); for (int b = a; b < 3; b++) f.ddphi[sym(a, b)] = d2(wPhi, p, a, b); }
    D dphi, dPi;
    scalarRhs(q, geo, f, ph, dphi, dPi);
    D div = 0;
    auto rootg = [](const V3& x) { D g6[6]; for (int s = 0; s < 6; s++) g6[s] = gam(s, x); return sqrt(det3(g6)); };
    for (int i = 0; i < 3; i++)
        div += d1([&, i](const V3& x) { D u[6], r = 0; gamInv(x, u); for (int j = 0; j < 3; j++) r += u[sym(i, j)] * d1(wPhi, x, j); return rootg(x) * wAl(x) * r; }, p, i);
    check("d_t phi", dphi, al * f.Pi);
    check("d_t Pi", dPi, div / rootg(p) + al * (c.trK * f.Pi - sq(ph.scalarMass) * f.phi));
    Matter<D> ms; ms.clear();
    scalarMatter(q, geo, f, ph, ms);
    const D g2 = quad(c.u, f.dphi, f.dphi), lag = g2 - sq(f.Pi) + sq(ph.scalarMass * f.phi), sg = ph.scalarSign;
    check("rho", ms.rho, sg * (sq(f.Pi) + 0.5 * lag));          // T_ab n^a n^b, with (n.dphi) = Pi and n.n = -1
    D trS = 0;
    for (int i = 0; i < 3; i++) for (int j = i; j < 3; j++) {
        const D t = sg * (f.dphi[i] * f.dphi[j] - 0.5 * c.g[sym(i, j)] * lag);
        trS += c.u[sym(i, j)] * t * (i == j ? 1 : 2);
        snprintf(nm, 16, "S_%s", sn[sym(i, j)]);
        check(nm, ms.W2Sij[sym(i, j)] / sq(q.W), t);
    }
    check("S", ms.S, trS);
    printf(bad ? "%d WRONG\n" : "all the same\n", bad);
    return bad ? 1 : 0;
}

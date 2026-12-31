#pragma once
// Einstein's full equations at one point of space, as the change per unit of time of 22 numbers.
//
// The form is CCZ4 (Alic et al. 2012) with the conformal factor W:
//   space        gamma_ij = h_ij / W^2            det h = 1
//   its change   K_ij = (A_ij + h_ij K / 3) / W^2  trace A = 0
//   Theta, Z^i   how far the numbers are from obeying the constraints; the equations damp both to zero
//   Gam^i        = h^jk Gamma^i_jk(h) + 2 Z^i / W^2
//   alpha, beta  how the time and space coordinates run (moving punctures: 1+log lapse, Gamma-driver shift)
// W is used because it goes to zero smoothly inside a black hole, where other choices blow up.
// Units: G = c = 1.
#include "tensor.h"

enum Var {
    vW = 0, vH = 1, vK = 7, vA = 8, vTheta = 14, vGam = 15, vAlpha = 18, vBeta = 19,
    NV_GRAVITY = 22,
    vPhi = 22, vPi = 23,          // the scalar field, if the world has one
    NV_SCALAR = 24
};                                // after these come the 6 numbers of the gas (gas.h), if the world has any
// Stored on the grid: W - 1, h_ij - delta_ij and alpha - 1. Far from everything these are tiny, so a float keeps
// 7 digits of the field itself instead of 7 digits of "1 + field".

template <class T> struct PhysicsOf {
    T kappa1 = T(0.1), kappa2 = 0, kappa3 = 1;   // constraint damping: kappa1 is per unit of time
    T eta = 2;                                   // shift damping, per unit of time (about 2 / total mass)
    T shiftGam = T(0.75);
    T lambda = 0;                                // cosmological constant
    T dissipation = T(0.4);                      // Kreiss-Oliger: removes ripples too short for the grid
    T scalarSign = -1;                           // -1: negative-energy (phantom) field, +1: ordinary field
    T scalarMass = 0;                            // of the field (0: its waves run at the speed of light)
    T gasG = T(5.0 / 3);                         // the gas: pressure = (gasG - 1) * its heat. 5/3: plain gas, 4/3: full of light, 2: neutron stars
    T still = 0;                                 // 1: space does not change, only what is in it moves (for tests)
    template <class U> PhysicsOf<U> as() const {
        PhysicsOf<U> o;
        o.kappa1 = U(kappa1); o.kappa2 = U(kappa2); o.kappa3 = U(kappa3); o.eta = U(eta); o.shiftGam = U(shiftGam);
        o.lambda = U(lambda); o.dissipation = U(dissipation); o.scalarSign = U(scalarSign); o.scalarMass = U(scalarMass);
        o.gasG = U(gasG); o.still = U(still);
        return o;
    }
};
using Physics = PhysicsOf<double>;

// Everything the equations need at one point.
template <class T> struct Point {
    T W, K, Theta, alpha, h[6], A[6], Gam[3], beta[3];
    T dW[3], dK[3], dTheta[3], dAlpha[3];
    T dh[3][6];        // dh[k][ij] = d_k h_ij
    T dGam[3][3];      // dGam[k][i] = d_k Gam^i
    T dBeta[3][3];     // dBeta[k][i] = d_k beta^i
    T ddW[6], ddAlpha[6];
    T lapH[6];         // h^kl d_k d_l h_ij
    T lapBeta[3];      // h^kl d_k d_l beta^i
    T dDivBeta[3];     // d_i d_k beta^k
};

// What matter puts into the equations: energy density, momentum density (index down), stress times W^2, its trace.
template <class T> struct Matter {
    T rho, S, Si[3], W2Sij[6];
    HD void clear() { rho = S = 0; for (int i = 0; i < 3; i++) Si[i] = 0; for (int i = 0; i < 6; i++) W2Sij[i] = 0; }
};

// Pieces of the geometry that the equations, the constraints and the matter share.
template <class T> struct Geometry {
    T hu[6];           // h^ij
    T cl[3][6];        // Gamma_i,jk of h
    T cu[3][6];        // Gamma^i_jk of h
    T cg[3];           // h^jk Gamma^i_jk
    T Zc[3];           // Z^i / W^2
    T W2Ricci[6];      // W^2 (R_ij + D_i Z_j + D_j Z_i)
    T ricci;           // its trace: R + 2 D_i Z^i
};

template <class T> HD void christoffel(const T h[6], const T dh[3][6], Geometry<T>& g) {
    inverse3(h, g.hu);
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            for (int k = j; k < 3; k++)
                g.cl[i][sym(j, k)] = T(0.5) * (dh[j][sym(i, k)] + dh[k][sym(i, j)] - dh[i][sym(j, k)]);
    for (int s = 0; s < 6; s++) {
        const T v[3] = { g.cl[0][s], g.cl[1][s], g.cl[2][s] };
        T u[3];
        mul(g.hu, v, u);
        g.cu[0][s] = u[0]; g.cu[1][s] = u[1]; g.cu[2][s] = u[2];
    }
    for (int i = 0; i < 3; i++) g.cg[i] = contract(g.hu, g.cu[i]);
}

template <class T> HD void curvature(const Point<T>& p, Geometry<T>& g) {
    christoffel(p.h, p.dh, g);
    for (int i = 0; i < 3; i++) g.Zc[i] = T(0.5) * (p.Gam[i] - g.cg[i]);

    // e[i][k][l] = Gamma_i,km h^ml
    T e[3][3][3];
    for (int i = 0; i < 3; i++)
        for (int k = 0; k < 3; k++) {
            const T row[3] = { g.cl[i][sym(k, 0)], g.cl[i][sym(k, 1)], g.cl[i][sym(k, 2)] };
            mul(g.hu, row, e[i][k]);
        }

    T cW[6];           // second derivative of W, covariant with respect to h
    for (int s = 0; s < 6; s++) cW[s] = p.ddW[s] - g.cu[0][s] * p.dW[0] - g.cu[1][s] * p.dW[1] - g.cu[2][s] * p.dW[2];
    const T lapW = contract(g.hu, cW);
    const T dW2 = quad(g.hu, p.dW, p.dW);
    const T ZdW = dot3(g.Zc, p.dW);
    T Zl[3];
    mul(p.h, g.Zc, Zl);

    const T W2 = p.W * p.W;
    for (int i = 0; i < 3; i++)
        for (int j = i; j < 3; j++) {
            const int s = sym(i, j);
            T r = T(-0.5) * p.lapH[s];
            for (int k = 0; k < 3; k++) {
                r += T(0.5) * (p.h[sym(k, i)] * p.dGam[j][k] + p.h[sym(k, j)] * p.dGam[i][k] + p.Gam[k] * p.dh[k][s]);
                for (int l = 0; l < 3; l++)
                    r += g.cu[k][sym(l, i)] * (e[j][k][l] + e[k][j][l]) + g.cu[k][sym(l, j)] * e[i][k][l];
            }
            g.W2Ricci[s] = W2 * r + p.W * cW[s] + p.h[s] * (p.W * lapW - T(2) * dW2)
                         + T(2) * p.W * (Zl[i] * p.dW[j] + Zl[j] * p.dW[i] - p.h[s] * ZdW);
        }
    g.ricci = contract(g.hu, g.W2Ricci);
}

// The same with Z = 0, for the constraints: space's own curvature, not the evolved one. ddh[ij]: all second derivatives of h_ij.
template <class T> HD void constraintGeometry(Point<T>& p, const T ddh[6][6], Geometry<T>& g) {
    christoffel(p.h, p.dh, g);
    for (int i = 0; i < 3; i++) p.Gam[i] = g.cg[i];
    // its slopes: d_l (h^im h^jk d_j h_km), which is d_l (h^jk Gamma^i_jk) because det h = 1
    for (int l = 0; l < 3; l++) {
        T up[3][3];                                                // d_l h^ab = -h^ac h^bd d_l h_cd
        for (int a = 0; a < 3; a++) {
            const T row[3] = { g.hu[sym(a, 0)], g.hu[sym(a, 1)], g.hu[sym(a, 2)] };
            T x[3];
            mul(p.dh[l], row, x);
            mul(g.hu, x, up[a]);
            for (T& v : up[a]) v = -v;
        }
        for (int i = 0; i < 3; i++) {
            T sum = 0;
            for (int m = 0; m < 3; m++) for (int j = 0; j < 3; j++) for (int k = 0; k < 3; k++)
                sum += (up[i][m] * g.hu[sym(j, k)] + g.hu[sym(i, m)] * up[j][k]) * p.dh[j][sym(k, m)] + g.hu[sym(i, m)] * g.hu[sym(j, k)] * ddh[sym(k, m)][sym(l, j)];
            p.dGam[l][i] = sum;
        }
    }
    curvature(p, g);
}

// A^i_j
template <class T> HD void mixed(const T hu[6], const T A[6], T Am[3][3]) {
    for (int j = 0; j < 3; j++) {
        const T col[3] = { A[sym(0, j)], A[sym(1, j)], A[sym(2, j)] };
        T u[3];
        mul(hu, col, u);
        Am[0][j] = u[0]; Am[1][j] = u[1]; Am[2][j] = u[2];
    }
}

// The change per unit of time, without the shift's advection term beta^k d_k f (the grid code adds it upwinded).
template <class T> HD void einstein(const Point<T>& p, const Geometry<T>& g, const Matter<T>& m, const PhysicsOf<T>& ph, T rhs[NV_GRAVITY]) {
    const T third = T(1) / T(3), pi8 = T(25.132741228718345907701147);
    const T W = p.W, W2 = W * W, a = p.alpha;
    const T k1 = ph.kappa1, k2 = ph.kappa2, k3 = ph.kappa3, lam = ph.lambda;
    const T divB = p.dBeta[0][0] + p.dBeta[1][1] + p.dBeta[2][2];

    // second covariant derivative of the lapse, times W^2
    const T dAdW = quad(g.hu, p.dAlpha, p.dW);
    T L[6];
    for (int i = 0; i < 3; i++)
        for (int j = i; j < 3; j++) {
            const int s = sym(i, j);
            L[s] = W2 * (p.ddAlpha[s] - g.cu[0][s] * p.dAlpha[0] - g.cu[1][s] * p.dAlpha[1] - g.cu[2][s] * p.dAlpha[2])
                 + W * (p.dAlpha[i] * p.dW[j] + p.dAlpha[j] * p.dW[i] - p.h[s] * dAdW);
        }
    const T lapA = contract(g.hu, L);

    T Am[3][3];
    mixed(g.hu, p.A, Am);
    T Au[6];           // A^ij
    for (int i = 0; i < 3; i++) {
        T u[3];
        mul(g.hu, Am[i], u);
        for (int j = i; j < 3; j++) Au[sym(i, j)] = u[j];
    }
    const T A2 = contract(Au, p.A);

    rhs[vW] = third * W * (a * p.K - divB);

    T X[6];
    for (int s = 0; s < 6; s++) X[s] = a * (g.W2Ricci[s] - pi8 * m.W2Sij[s]) - L[s];
    const T trX = third * contract(g.hu, X);

    for (int i = 0; i < 3; i++)
        for (int j = i; j < 3; j++) {
            const int s = sym(i, j);
            T hh = T(-2) * a * p.A[s] - T(2) * third * p.h[s] * divB;
            T aa = X[s] - p.h[s] * trX + p.A[s] * (a * (p.K - T(2) * p.Theta) - T(2) * third * divB);
            for (int k = 0; k < 3; k++) {
                hh += p.h[sym(k, i)] * p.dBeta[j][k] + p.h[sym(k, j)] * p.dBeta[i][k];
                aa += p.A[sym(k, i)] * p.dBeta[j][k] + p.A[sym(k, j)] * p.dBeta[i][k] - T(2) * a * p.A[sym(i, k)] * Am[k][j];
            }
            rhs[vH + s] = hh;
            rhs[vA + s] = aa;
        }

    const T Zda = W2 * dot3(g.Zc, p.dAlpha);
    rhs[vTheta] = T(0.5) * a * (g.ricci - A2 + T(2) * third * p.K * p.K - T(2) * p.Theta * p.K)
                - p.Theta * k1 * (T(2) + k2) - Zda - pi8 * a * m.rho - a * lam;
    rhs[vK] = -lapA + a * (g.ricci + p.K * (p.K - T(2) * p.Theta)) - T(3) * k1 * (T(1) + k2) * p.Theta
            + T(0.5) * pi8 * a * (m.S - T(3) * m.rho) - T(3) * a * lam;

    T down[3];         // terms of Gam that carry a lower index: h^ij down_j
    for (int j = 0; j < 3; j++)
        down[j] = T(2) * (a * p.dTheta[j] - p.Theta * p.dAlpha[j]) - T(4) * third * a * p.dK[j]
                + third * p.dDivBeta[j] - T(2) * pi8 * a * m.Si[j];
    T up[3];
    mul(g.hu, down, up);
    const T Wsafe = W > T(1e-4) ? W : T(1e-4);
    T dn[3];           // terms that multiply A^ij
    for (int j = 0; j < 3; j++) dn[j] = T(-2) * p.dAlpha[j] - T(6) * a * p.dW[j] / Wsafe;
    T ad[3];
    mul(Au, dn, ad);
    for (int i = 0; i < 3; i++) {
        T r = up[i] + ad[i] + T(2) * a * contract(Au, g.cu[i]) + p.lapBeta[i]
            + T(2) * third * divB * (g.cg[i] + T(2) * k3 * g.Zc[i]) - (T(4) * third * a * p.K + T(2) * k1) * g.Zc[i];
        for (int j = 0; j < 3; j++) r -= (g.cg[j] + T(2) * k3 * g.Zc[j]) * p.dBeta[j][i];
        rhs[vGam + i] = r;
    }

    rhs[vAlpha] = T(-2) * a * (p.K - T(2) * p.Theta);
    for (int i = 0; i < 3; i++) rhs[vBeta + i] = ph.shiftGam * p.Gam[i] - ph.eta * p.beta[i];
}

// How badly the numbers break Einstein's constraints: the energy one and the three momentum ones (index up).
// Both are zero in a perfect solution. The geometry must be made with Z = 0 (see constraintGeometry).
template <class T> HD void constraints(const Point<T>& p, const Geometry<T>& g, const Matter<T>& m, const PhysicsOf<T>& ph,
                                       const T dA[3][6], T& ham, T mom[3]) {
    const T pi8 = T(25.132741228718345907701147);
    T Am[3][3];
    mixed(g.hu, p.A, Am);
    T A2 = 0;
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) A2 += Am[i][j] * Am[j][i];
    ham = g.ricci - A2 + T(2) / T(3) * p.K * p.K - T(2) * pi8 * m.rho - T(2) * ph.lambda;

    // D_j A^j_i of h, with the conformal factor's term
    const T Wsafe = p.W > T(1e-4) ? p.W : T(1e-4);
    T low[3];
    for (int i = 0; i < 3; i++) {
        T r = -T(2) / T(3) * p.dK[i] - pi8 * m.Si[i];
        for (int j = 0; j < 3; j++) {
            r -= T(3) * Am[j][i] * p.dW[j] / Wsafe;
            for (int k = 0; k < 3; k++) {
                r += g.hu[sym(j, k)] * dA[j][sym(k, i)];
                for (int l = 0; l < 3; l++)
                    r -= g.hu[sym(j, k)] * (g.cu[l][sym(j, k)] * p.A[sym(l, i)] + g.cu[l][sym(j, i)] * p.A[sym(k, l)]);
            }
        }
        low[i] = r;
    }
    mul(g.hu, low, mom);
    for (int i = 0; i < 3; i++) mom[i] *= p.W * p.W;
}

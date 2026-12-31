#pragma once
// Slopes and curvatures of the fields on a cube, 4th order. Everything is worked out from differences to the
// middle point, which keeps a float's rounding small.
#include "grid.h"
#include "scalar_field.h"

// c += y without loss: what rounding cuts off waits in k for the next time. The steps are so small that a float would lose a
// part of every change, and over a long run the losses would add up.
__device__ __forceinline__ void addTo(real& c, real& k, real y) {
    y += k;
    const real t = c + y, z = t - c;
    k = (c - (t - z)) + (y - z);
    c = t;
}

template <class T> struct Slopes { T d1[3], d2[3], moving; };    // moving: beta^k d_k f, upwinded, plus the ripple filter

template <class T> __device__ __forceinline__ T line(const real* c, int s, T f0, T idx, T beta, T filter, T& d1, T& d2) {
    const T p1 = c[s] - f0, m1 = c[-s] - f0, p2 = c[2 * s] - f0, m2 = c[-2 * s] - f0, p3 = c[3 * s] - f0, m3 = c[-3 * s] - f0;
    const T i12 = idx * T(1.0 / 12);
    d1 = i12 * (T(8) * (p1 - m1) - (p2 - m2));
    d2 = idx * i12 * (T(16) * (p1 + m1) - (p2 + m2));
    const T up = beta > 0 ? p3 - T(5) * p2 + T(10) * p1 + T(5) * m1 - m2 : m3 - T(5) * m2 + T(10) * m1 + T(5) * p1 - p2;
    const T d6 = (p3 + m3) - T(6) * (p2 + m2) + T(15) * (p1 + m1);
    return beta * d1 + fabs(beta) * i12 * up + filter * idx * d6;
}

template <class T> __device__ __forceinline__ Slopes<T> slopes(const real* c, T idx, const T beta[3], T filter) {
    Slopes<T> s;
    const T f0 = c[0];
    s.moving = line<T>(c, SX, f0, idx, beta[0], filter, s.d1[0], s.d2[0])
             + line<T>(c, SY, f0, idx, beta[1], filter, s.d1[1], s.d2[1])
             + line<T>(c, SZ, f0, idx, beta[2], filter, s.d1[2], s.d2[2]);
    return s;
}

template <class T> __device__ __forceinline__ T cross2(const real* c, int a, int b, T idx) {
    const T n1 = (c[a + b] - c[a - b]) - (c[-a + b] - c[-a - b]);
    const T n2 = ((c[a + 2 * b] - c[a - 2 * b]) - (c[-a + 2 * b] - c[-a - 2 * b])) + ((c[2 * a + b] - c[2 * a - b]) - (c[-2 * a + b] - c[-2 * a - b]));
    const T n4 = (c[2 * a + 2 * b] - c[2 * a - 2 * b]) - (c[-2 * a + 2 * b] - c[-2 * a - 2 * b]);
    return idx * idx * T(1.0 / 144) * (T(64) * n1 - T(8) * n2 + n4);
}

// The full second derivative as a symmetric tensor.
template <class T> __device__ __forceinline__ void hessian(const real* c, const Slopes<T>& s, T idx, T out[6]) {
    out[0] = s.d2[0]; out[3] = s.d2[1]; out[5] = s.d2[2];
    out[1] = cross2<T>(c, SX, SY, idx);
    out[2] = cross2<T>(c, SX, SZ, idx);
    out[4] = cross2<T>(c, SY, SZ, idx);
}

// Reads everything the equations need at one point. c: variable 0 at that point; vs: from one variable to the next.
// moving[v]: the advection and filter terms of every variable.
template <class T, bool SCALAR>
__device__ __forceinline__ void readPoint(const real* c, size_t vs, T idx, T filter, Point<T>& p, ScalarPoint<T>& f, T* moving) {
    p.W = T(1) + c[vW * vs];
    p.K = c[vK * vs];
    p.Theta = c[vTheta * vs];
    p.alpha = T(1) + c[vAlpha * vs];
    for (int s = 0; s < 6; s++) { p.h[s] = c[(vH + s) * vs] + ((s == 0 || s == 3 || s == 5) ? T(1) : T(0)); p.A[s] = c[(vA + s) * vs]; }
    for (int i = 0; i < 3; i++) { p.Gam[i] = c[(vGam + i) * vs]; p.beta[i] = c[(vBeta + i) * vs]; }
    T hu[6], hh[6];
    inverse3(p.h, hu);

    Slopes<T> s = slopes<T>(c + vW * vs, idx, p.beta, filter);
    hessian<T>(c + vW * vs, s, idx, p.ddW);
    for (int a = 0; a < 3; a++) p.dW[a] = s.d1[a];
    moving[vW] = s.moving;
    s = slopes<T>(c + vAlpha * vs, idx, p.beta, filter);
    hessian<T>(c + vAlpha * vs, s, idx, p.ddAlpha);
    for (int a = 0; a < 3; a++) p.dAlpha[a] = s.d1[a];
    moving[vAlpha] = s.moving;
    s = slopes<T>(c + vK * vs, idx, p.beta, filter);
    for (int a = 0; a < 3; a++) p.dK[a] = s.d1[a];
    moving[vK] = s.moving;
    s = slopes<T>(c + vTheta * vs, idx, p.beta, filter);
    for (int a = 0; a < 3; a++) p.dTheta[a] = s.d1[a];
    moving[vTheta] = s.moving;
    for (int n = 0; n < 6; n++) {
        const real* h = c + (vH + n) * vs;
        s = slopes<T>(h, idx, p.beta, filter);
        hessian<T>(h, s, idx, hh);
        p.lapH[n] = contract(hu, hh);
        for (int a = 0; a < 3; a++) p.dh[a][n] = s.d1[a];
        moving[vH + n] = s.moving;
        moving[vA + n] = slopes<T>(c + (vA + n) * vs, idx, p.beta, filter).moving;
    }
    for (int a = 0; a < 3; a++) p.dDivBeta[a] = 0;
    for (int i = 0; i < 3; i++) {
        s = slopes<T>(c + (vGam + i) * vs, idx, p.beta, filter);
        for (int a = 0; a < 3; a++) p.dGam[a][i] = s.d1[a];
        moving[vGam + i] = s.moving;
        s = slopes<T>(c + (vBeta + i) * vs, idx, p.beta, filter);
        hessian<T>(c + (vBeta + i) * vs, s, idx, hh);
        p.lapBeta[i] = contract(hu, hh);
        for (int a = 0; a < 3; a++) { p.dBeta[a][i] = s.d1[a]; p.dDivBeta[a] += hh[sym(a, i)]; }
        moving[vBeta + i] = s.moving;
    }
    if (SCALAR) {
        f.phi = c[vPhi * vs];
        f.Pi = c[vPi * vs];
        s = slopes<T>(c + vPhi * vs, idx, p.beta, filter);
        hessian<T>(c + vPhi * vs, s, idx, f.ddphi);
        for (int a = 0; a < 3; a++) f.dphi[a] = s.d1[a];
        moving[vPhi] = s.moving;
        moving[vPi] = slopes<T>(c + vPi * vs, idx, p.beta, filter).moving;
    }
}

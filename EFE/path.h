#pragma once
// The path of light, or of a small body that falls freely, through curved and moving space:
//   dx^i/dt = alpha gamma^ij p_j / P - beta^i          P = sqrt(gamma^ij p_i p_j + m^2)
//   dp_i/dt = -P d_i alpha + p_j d_i beta^j - alpha / (2P) p_j p_k d_i gamma^jk
// Light: m = 0, and P is the frequency that an observer at rest on the grid measures. A body: m = 1, and p is its
// four-velocity (index down).
#include "tensor.h"

template <class T> struct SpaceOf {                     // the shape of space and time at one place, with its slopes
    T alpha, beta[3], W, h[6];
    T dAlpha[3], dBeta[3][3], dW[3], dh[3][6];          // [axis][component]
};

// Returns P.
template <class T> HD T pathRhs(const SpaceOf<T>& s, const T p[3], T m2, T dx[3], T dp[3]) {
    T hu[6], q[3];
    inverse3(s.h, hu);
    mul(hu, p, q);                                       // h^ij p_j
    const T W2 = s.W * s.W, k2 = W2 * dot3(p, q), P = sqrt(k2 + m2), aP = s.alpha / P;
    for (int i = 0; i < 3; i++) {
        dx[i] = aP * W2 * q[i] - s.beta[i];
        dp[i] = -P * s.dAlpha[i] + dot3(p, s.dBeta[i]) - aP * k2 * s.dW[i] / s.W + T(0.5) * aP * W2 * quad(s.dh[i], q, q);
    }
    return P;
}

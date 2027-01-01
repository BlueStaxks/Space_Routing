#pragma once
// A scalar field on the curved space: the matter that can hold a wormhole open (negative energy, sign -1)
// or ordinary matter waves (sign +1).
//   Pi = (d_t phi - beta^k d_k phi) / alpha
#include "ccz4.h"

template <class T> struct ScalarPoint { T phi, Pi, dphi[3], ddphi[6]; };

template <class T> HD void scalarMatter(const Point<T>& p, const Geometry<T>& g, const ScalarPoint<T>& f, const PhysicsOf<T>& ph, Matter<T>& m) {
    const T s = ph.scalarSign, W2 = p.W * p.W;
    const T V2 = sq(ph.scalarMass * f.phi);                       // twice the potential
    const T grad2 = W2 * quad(g.hu, f.dphi, f.dphi);
    const T lag = grad2 - f.Pi * f.Pi + V2;
    m.rho += s * T(0.5) * (f.Pi * f.Pi + grad2 + V2);
    m.S += s * (grad2 - T(1.5) * lag);
    for (int i = 0; i < 3; i++) {
        m.Si[i] -= s * f.Pi * f.dphi[i];
        for (int j = i; j < 3; j++) m.W2Sij[sym(i, j)] += s * (W2 * f.dphi[i] * f.dphi[j] - T(0.5) * p.h[sym(i, j)] * lag);
    }
}

// The wave equation, without the shift's advection term.
template <class T> HD void scalarRhs(const Point<T>& p, const Geometry<T>& g, const ScalarPoint<T>& f, const PhysicsOf<T>& ph, T& dphi, T& dPi) {
    const T W2 = p.W * p.W;
    const T lap = W2 * (contract(g.hu, f.ddphi) - dot3(g.cg, f.dphi)) - p.W * quad(g.hu, p.dW, f.dphi);
    dphi = p.alpha * f.Pi;
    dPi = p.alpha * (p.K * f.Pi + lap - sq(ph.scalarMass) * f.phi) + W2 * quad(g.hu, p.dAlpha, f.dphi);
}

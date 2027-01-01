#pragma once
// Values between the points of a coarser cube, halfway along an axis, from 6 points in a row (error ~ spacing^6).
#include "gas.h"
#include "grid.h"

// middle: bit 0, 1, 2 set if the wanted place is half a step beyond the point `from` along x, y, z.
template <class T> HD T betweenPoints(const T* from, int middle) {
    const T w[6] = { T(3.0 / 256), T(-25.0 / 256), T(150.0 / 256), T(150.0 / 256), T(-25.0 / 256), T(3.0 / 256) };
    const int y0 = (middle & 2) ? -2 : 0, y1 = (middle & 2) ? 3 : 0;
    const int z0 = (middle & 4) ? -2 : 0, z1 = (middle & 4) ? 3 : 0;
    T sz = 0;
    for (int k = z0; k <= z1; k++) {
        T sy = 0;
        for (int j = y0; j <= y1; j++) {
            const T* row = from + j * SY + k * SZ;
            T sx = 0;
            if (middle & 1) for (int i = 0; i < 6; i++) sx += w[i] * row[i - 2];
            else sx = row[0];
            sy += (middle & 2) ? w[j + 2] * sx : sx;
        }
        sz += (middle & 4) ? w[k + 2] * sy : sy;
    }
    return sz;
}

HD constexpr int corner(int n) { return ((n & 1) ? SX : 0) + ((n & 2) ? SY : 0) + ((n & 4) ? SZ : 0); }

// The smallest and largest of the points right beside that place.
template <class T> HD void besidePoints(const T* from, int middle, T& low, T& high) {
    low = high = from[0];
    for (int n = 1; n < 8; n++) if ((n & middle) == n) {
        const T v = from[corner(n)];
        if (v < low) low = v;
        if (v > high) high = v;
    }
}

// The same for the gas: density, three velocities, pressure, entropy; G is that of its pressure law. The pressure follows from density and
// entropy: worked out by itself, it would make the edge of a cold star thousands of times too hot. The entropy never lies outside that of
// the points beside it. Where the density jumps, it does not either (and is not above their average: on the steep edge of a star a border point
// would get a copy of its own gas from outside, again and again), and speed and exp(entropy / G) are the average over the matter there. The pressure
// is then at least what lies between the pressures beside it, as far as there is the heat for it: so thick cold gas and thin hot gas keep the pressure
// that they share, and a shock (there the thick gas is the hot gas) keeps its own.
// own (one bit for each of x, y, z): the points on the far side are those of finer cubes. Where the density jumps they count only as far as the coarser
// cube's own density already changes towards them, and in a shock not at all. With half of each a shock would get stuck at the border, and a finer cube
// that thick gas leaves would take more out of the coarser cube than there is.
template <class T> HD void betweenGas(const T* from, size_t vs, int middle, T G, int own, T* out, size_t outStep) {
    const int step[3] = { SX, SY, SZ };
    T low, high, f, least, most, far[3] = { T(0.5), T(0.5), T(0.5) };        // least, most: of the entropy; far: how much the far side counts, along each axis
    const T* thick;
    bool jump, shock;
    for (int without = 0;; middle &= ~without, without = 0) {
        besidePoints(from, middle, low, high);
        if (!(high > 0)) { for (int v = 0; v < kGas; v++) out[v * outStep] = 0; return; }
        f = betweenPoints(from, middle);
        jump = !(low > T(0.7) * high && f > T(0.7) * low && f < T(1.4) * high);
        least = T(1e30);
        most = 0;
        thick = from;
        for (int n = 0; n < 8; n++) if ((n & middle) == n) {
            const T* q = from + corner(n);
            if (!(q[0] > 0)) continue;
            least = fmin(least, q[5 * vs]);
            most = fmax(most, q[5 * vs]);
            if (q[0] > thick[0]) thick = q;
        }
        shock = most - least > T(0.1) && thick[5 * vs] - least > T(0.5) * (most - least);      // (rounding must not decide this)
        if (jump) for (int d = 0; d < 3; d++) if (middle & own & 1 << d) {
            T a = 0, b = 0;                                  // the change of density up to here, and from here to the far side
            for (int n = 0; n < 8; n++) if ((n & middle) == n && !(n >> d & 1)) {
                const T* q = from + corner(n);
                a += q[0] - q[-step[d]];
                b += q[step[d]] - q[0];
            }
            const bool skip = shock || !(a * b > 0);
            if (skip) without |= 1 << d;
            far[d] = skip ? T(0.5) : fmin(T(0.5), T(0.5) * a / b);
        }
        if (!without) break;
    }
    T all = 0, sum[4] = { 0, 0, 0, 0 };                      // of three velocities and exp(entropy / G)
    if (jump) for (int n = 0; n < 8; n++) if ((n & middle) == n) {
        const T* q = from + corner(n);
        T w = q[0];
        for (int d = 0; d < 3; d++) if (middle >> d & 1) w *= (n >> d & 1) ? far[d] : T(1) - far[d];
        if (!(w > 0)) continue;
        all += w;
        for (int v = 0; v < 4; v++) sum[v] += w * (v < 3 ? q[(1 + v) * vs] : exp(q[5 * vs] / G));
    }
    if (jump) f = far[0] + far[1] + far[2] < T(1.5) ? all : fmax(low, fmin(f, all));
    out[0] = f;
    for (int v = 0; v < 3; v++) out[(1 + v) * outStep] = jump ? sum[v] / all : betweenPoints(from + (1 + v) * vs, middle);
    const auto pressure = [&](T s) { return thick[4 * vs] * pow(f / thick[0], G) * exp(s - thick[5 * vs]); };
    T s = fmax(least, fmin(most, jump ? G * log(sum[3] / all) : betweenPoints(from + 5 * vs, middle))), p = pressure(s);
    if (jump && least < most) {
        besidePoints(from + 4 * vs, middle, low, high);
        const T halfUp = fmin(fmin(high, fmax(low, betweenPoints(from + 4 * vs, middle))), pressure(shock ? most : fmin(most, G * log(sum[3] / f))));
        if (halfUp > p && p > 0) { s += log(halfUp / p); p = halfUp; }
    }
    out[4 * outStep] = p;
    out[5 * outStep] = s;
}

#pragma once
// Two-body arcs around one centre for the route planner (route_plan.cpp), fast enough for hundreds of thousands a
// second.
#include "vec3.cuh"
#include <cmath>

// Where a body at (r, v) is after dt (either sign). Universal variables, Laguerre steps. False if it does not converge.
inline bool keplerStep(double3 r, double3 v, double dt, double mu, double3& r2, double3& v2) {
    const double R = norm(r), rv = dot(r, v), sm = sqrt(mu), alpha = 2 / R - dot(v, v) / mu;   // 1 / semi-major axis
    if (alpha > 0) dt = remainder(dt, 2 * kPi / (sm * alpha * sqrt(alpha)));                   // whole turns change nothing
    double s = alpha > 0 ? sm * dt * alpha : 0;                                                // the universal anomaly
    if (!(alpha > 0)) {
        const double a = 1 / alpha, sign = dt < 0 ? -1 : 1;
        const double q = -2 * mu * alpha * dt / (rv + sign * sqrt(-mu * a) * (1 - R * alpha));
        s = q > 0 ? sign * sqrt(-a) * log(q) : sm * dt / R;
    }
    for (int it = 0; it < 40; it++) {
        const double z = alpha * s * s;
        double C, S;
        if (z > 1e-6) { const double q = sqrt(z); C = (1 - cos(q)) / z; S = (q - sin(q)) / (z * q); }
        else if (z < -1e-6) { const double q = sqrt(-z), e = exp(q), ch = 0.5 * (e + 1 / e), sh = 0.5 * (e - 1 / e); C = (1 - ch) / z; S = (sh - q) / (-z * q); }
        else { C = 0.5 - z / 24; S = 1.0 / 6 - z / 120; }
        const double b = rv / sm, s2 = s * s, s3 = s2 * s;
        const double F = b * s2 * C + (1 - alpha * R) * s3 * S + R * s - sm * dt;
        const double d1 = b * s * (1 - z * S) + (1 - alpha * R) * s2 * C + R;                  // = the distance there
        const double d2 = b * (1 - z * C) + (1 - alpha * R) * s * (1 - z * S);
        const double root = sqrt(fabs(16 * d1 * d1 - 20 * F * d2)), ds = 5 * F / (d1 + (d1 < 0 ? -root : root));
        s -= ds;
        if (fabs(ds) <= 1e-12 * (fabs(s) + 1e-3) || fabs(F) < 1e-13 * sm * fabs(dt)) {
            const double z1 = alpha * s * s;
            if (z1 > 1e-6) { const double q = sqrt(z1); C = (1 - cos(q)) / z1; S = (q - sin(q)) / (z1 * q); }
            else if (z1 < -1e-6) { const double q = sqrt(-z1), e = exp(q), ch = 0.5 * (e + 1 / e), sh = 0.5 * (e - 1 / e); C = (1 - ch) / z1; S = (sh - q) / (-z1 * q); }
            else { C = 0.5 - z1 / 24; S = 1.0 / 6 - z1 / 120; }
            const double f = 1 - s * s / R * C, g = dt - s * s * s / sm * S;
            r2 = f * r + g * v;
            const double R2 = norm(r2);
            const double fd = sm / (R2 * R) * s * (z1 * S - 1), gd = 1 - s * s / R2 * C;
            v2 = fd * r + gd * v;
            return R2 > 0;
        }
    }
    return false;
}

// The speed far from a body that a flight at (r, v) from it goes to (after) or came from. Zero if it is bound.
inline double3 farSpeed(double3 r, double3 v, double mu, bool after) {
    const double w2 = dot(v, v) - 2 * mu / norm(r);
    if (!(w2 > 0)) return { 0, 0, 0 };
    const double3 h = cross(r, v), ev = (1 / mu) * cross(v, h) - unit(r);
    const double e = norm(ev);
    const double3 p = (1 / e) * ev, q = cross(unit(h), p);
    return sqrt(w2) * ((after ? -1 / e : 1 / e) * p + sqrt(fmax(0.0, 1 - 1 / (e * e))) * q);
}

// Lambert's problem after Izzo (2015), moving with the reference normal `up` (the way the planets go round): the
// velocities v1 and v2 at the ends of the arc from r1 to r2 that takes dt. False without a solution.
// kind: 0 for less than one turn. With n whole turns before that there are two such flights, 2 n and 2 n + 1, or none if dt is
// too short for it.
class LambertArc {
public:
    static bool solve(double3 r1, double3 r2, double dt, double mu, double3 up, double3& v1, double3& v2, int kind = 0) {
        const int turns = kind / 2; const bool second = kind % 2;
        const double3 chord = r2 - r1;
        const double c = norm(chord), R1 = norm(r1), R2 = norm(r2), s = 0.5 * (c + R1 + R2);
        if (!(dt > 0) || !(c > 0)) return false;
        const double3 i1 = (1 / R1) * r1, i2 = (1 / R2) * r2;
        double3 h = cross(i1, i2);
        const double hn = norm(h);
        if (!(hn > 1e-9)) return false;                      // opposite or the same direction: the plane is not defined
        h = (1 / hn) * h;
        const double L2 = 1 - c / s;
        double L = sqrt(fmax(L2, 0.0));
        double3 t1 = cross(h, i1), t2 = cross(h, i2);
        if (dot(h, up) < 0) { L = -L; t1 = -t1; t2 = -t2; }  // more than half a turn
        const double T = sqrt(2 * mu / (s * s * s)) * dt;
        const double T0 = acos(L) + L * sqrt(1 - L2), T1 = 2.0 / 3 * (1 - L2 * L);   // at x = 0 and on the parabola
        double x;
        if (turns > 0) {
            const double q = cbrt(second ? 8 * T / (turns * kPi) : (turns + 1) * kPi / (8 * T)), a = q * q;
            x = (a - 1) / (a + 1);
        } else x = T >= T0 ? -(T - T0) / (T - T0 + 4) : T <= T1 ? T1 * (T1 - T) / (0.4 * (1 - L2 * L2 * L) * T) + 1
                 : pow(T / T0, 0.69314718055994529 / log(T1 / T0)) - 1;
        for (int it = 0; it < 20; it++) {                    // Householder steps
            if (turns > 0 && !(fabs(x) < 1)) return false;
            const double t = timeOf(x, L, L2, turns), u = 1 - x * x, y = sqrt(1 - L2 * u);
            const double d1 = (3 * t * x - 2 + 2 * L2 * L * x / y) / u;
            const double d2 = (3 * t + 5 * x * d1 + 2 * (1 - L2) * L2 * L / (y * y * y)) / u;
            const double d3 = (7 * x * d2 + 8 * d1 - 6 * (1 - L2) * L2 * L2 * L * x / (y * y * y * y * y)) / u;
            const double e = t - T, dx = e * (d1 * d1 - 0.5 * e * d2) / (d1 * (d1 * d1 - e * d2) + d3 * e * e / 6);
            x -= dx;
            if (!(x > -1)) return false;
            if (fabs(dx) < 1e-9) {
                if (turns > 0 && (!(fabs(x) < 1) || ((3 * t * x - 2 + 2 * L2 * L * x / y) / u > 0) != second)) return false;   // (the other flight)
                const double g = sqrt(0.5 * mu * s), rho = (R1 - R2) / c, sig = sqrt(fmax(0.0, 1 - rho * rho));
                const double yy = sqrt(1 - L2 + L2 * x * x);
                const double a = L * yy - x, b = rho * (L * yy + x), vt = g * sig * (yy + L * x);
                v1 = (g * (a - b) / R1) * i1 + (vt / R1) * t1;
                v2 = (-g * (a + b) / R2) * i2 + (vt / R2) * t2;
                return true;
            }
        }
        return false;
    }

private:
    // Flight time (scaled) for the free parameter x.
    static double timeOf(double x, double L, double L2, int turns) {
        const double off = fabs(x - 1);
        if (off < 0.01 && turns == 0) {                                    // near the parabola: Battin's series
            const double z = sqrt(1 + L2 * (x * x - 1)), eta = z - L * x, S = 0.5 * (1 - L - x * eta);
            double sum = 1, term = 1;                        // hypergeometric function F(3, 1, 5/2, S)
            for (int j = 0; j < 60; j++) { term *= (3.0 + j) * (1.0 + j) / (2.5 + j) * S / (j + 1); sum += term; if (fabs(term) < 1e-14) break; }
            return 0.5 * (eta * eta * eta * 4.0 / 3 * sum + 4 * L * eta);
        }
        const double E = x * x - 1, z = sqrt(1 + L2 * E), y = sqrt(fabs(E)), g = x * z - L * E;
        const double d = E < 0 ? acos(fmax(-1.0, fmin(1.0, g))) + turns * kPi : log(y * (z - L * x) + g);
        return (x - L * z - d / y) / E;
    }
};

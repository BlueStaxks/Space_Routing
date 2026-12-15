// Lambert's problem (universal variables, short way, zero revolutions): the conic between two
// positions in a given time. Used only as an independent cross-check printed beside a route; the
// route search does not aim with it.
#pragma once
#include "vec3.cuh"
#include <cmath>

inline void lambertStumpff(double z, double& C, double& S) {
    if (z > 1e-8) { double q = sqrt(z); C = (1 - cos(q)) / z; S = (q - sin(q)) / (q * q * q); }
    else if (z < -1e-8) { double q = sqrt(-z); C = (cosh(q) - 1) / -z; S = (sinh(q) - q) / (q * q * q); }
    else { C = 0.5 - z / 24; S = 1.0 / 6 - z / 120; }
}

// r1, r2 relative to the central body, dt > 0, mu its gravitational parameter. prograde: the transfer
// turns the same way as the reference normal nRef (h . nRef > 0). Returns false when it does not converge.
inline bool lambert(double3 r1, double3 r2, double dt, double mu, bool prograde, double3 nRef, double3& v1, double3& v2) {
    double R1 = norm(r1), R2 = norm(r2);
    double c = fmax(-1.0, fmin(1.0, dot(r1, r2) / (R1 * R2)));
    double dth = acos(c);
    double cz = dot(cross(r1, r2), nRef);
    if ((prograde && cz < 0) || (!prograde && cz >= 0)) dth = 2 * 3.14159265358979323846 - dth;
    double A = sin(dth) * sqrt(R1 * R2 / (1 - cos(dth)));
    auto y = [&](double z) { double C, S; lambertStumpff(z, C, S); return R1 + R2 + A * (z * S - 1) / sqrt(C); };
    auto F = [&](double z) {
        double C, S; lambertStumpff(z, C, S);
        double yz = y(z);
        return pow(yz / C, 1.5) * S + A * sqrt(yz) - sqrt(mu) * dt;
    };
    // Bracket on z (y must stay positive), then bisect-safeguarded Newton by secant.
    double lo = -4 * 3.14159265358979323846 * 3.14159265358979323846, hi = 4 * 3.14159265358979323846 * 3.14159265358979323846 - 1e-6;
    while (y(lo) < 0 && lo < hi) lo += 0.1;
    if (F(lo) > 0 || F(hi) < 0) return false;
    double z = 0;
    for (int it = 0; it < 200; it++) {
        z = 0.5 * (lo + hi);
        double f = F(z);
        if (f > 0) hi = z; else lo = z;
        if (hi - lo < 1e-12) break;
    }
    double yz = y(z);
    double f = 1 - yz / R1, g = A * sqrt(yz / mu), gd = 1 - yz / R2;
    v1 = (1.0 / g) * (r2 - f * r1);
    v2 = (1.0 / g) * (gd * r2 - r1);
    return true;
}

#include "long_flight.h"
#include "dop853.h"
#include "route_trip.h"

// A pull g that changes in the time T leaves an error of about g h (h / T)^8 in the ship's speed after a step h. T is the
// time in which the ship, falling and flying, gets as far as the body is away.
double LongFlight::ruleStep(double thrust) const {
    double most = 0;
    for (int j = 0; j < F.numBodies; j++) {
        const double gm = F.c.gm[j];
        if (!(gm > 0)) continue;
        const double3 d = s.r - bodies.pos(j), w = s.v - bodies.vel(j);
        const double r2 = dot(d, d), fast = (dot(w, w) + gm / sqrt(r2)) / r2, fast2 = fast * fast;   // 1 / T^2
        most = fmax(most, (gm / r2 + thrust) * fast2 * fast2);
    }
    double h = pow(tolerance / most, 1.0 / 9);
    // A moon goes round its planet while the ship flies far outside: what is left of the pair's turning pull there.
    for (int j = kLastPlanet + 1; j < F.numBodies; j++) {
        const double gm = F.c.gm[j];
        if (!(gm > 0)) continue;
        const int p = parentOf(j);
        const double3 a = bodies.pos(j) - bodies.pos(p), va = bodies.vel(j) - bodies.vel(p), d = s.r - bodies.pos(p);
        const double a2 = dot(a, a), r2 = dot(d, d);
        if (r2 < 4 * a2) continue;                         // near: the ship's own way sets the step
        const double turning = 3 * gm * a2 / (r2 * r2), nothing = 1e-6 * tolerance;
        if (turning * h <= nothing) continue;
        const double fast = dot(va, va) / a2, fast2 = fast * fast;
        h = fmin(h, fmax(nothing / turning, pow(tolerance / (turning * fast2 * fast2), 1.0 / 9)));
    }
    return h;
}

void LongFlight::step(double h, const Engine* e) {
    double3 dr[kStages], dv[kStages];
    for (int k = 0; k < kStages; k++) {
        double3 r{ 0, 0, 0 }, v{ 0, 0, 0 };
        for (int i = 0; i < k; i++) if (kA[k][i] != 0) { r += kA[k][i] * dr[i]; v += kA[k][i] * dv[i]; }
        r = s.r + h * r; v = s.v + h * v;
        if (k > 0) F.sample(s.t + kC[k] * h, bodies);
        dr[k] = v; dv[k] = F.accel(bodies, r, v);
        if (e) dv[k] += e->sgn * e->acc * (e->body >= 0 ? unit(v - bodies.vel(e->body)) : e->dir);
    }
    double3 r{ 0, 0, 0 }, v{ 0, 0, 0 };
    for (int k = 0; k < kStages; k++) if (kB[k] != 0) { r += kB[k] * dr[k]; v += kB[k] * dv[k]; }
    s.r += h * r; s.v += h * v; s.t += h;                  // (the last stage left the bodies at the new time)
    steps++;
}

void LongFlight::burn(const Engine& e, double dur) {
    if (dur == 0) return;
    const double end = s.t + dur;
    const int n = std::max(4, (int)ceil(fabs(dur) / ruleStep(e.acc)));   // (4: so that the step count hardly shows)
    for (int i = 0; i < n; i++) step(dur / n, &e);
    if (s.t != end) { s.t = end; F.sample(end, bodies); }
}

bool LongFlight::coast(double tEnd, int maxSteps) {
    for (int n = 0; s.t != tEnd; n++) {
        if (n == maxSteps) return false;
        const double left = tEnd - s.t, h = ruleStep(0);
        const bool last = !(fabs(left) > h);
        step(last ? left : copysign(h, left), nullptr);
        if (last && s.t != tEnd) { s.t = tEnd; F.sample(tEnd, bodies); }
    }
    return true;
}

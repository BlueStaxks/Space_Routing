#include "long_flight.h"
#include "dop853.h"
#include "route_trip.h"

// A pull g that changes in the time T leaves an error of about g h (h / T)^8 in the ship's speed after a step h. T is the
// time in which the ship, falling and flying, gets as far as the body is away.
double LongFlight::ruleStep(double thrust, double growth) const {
    double most = thrust * pow(growth, 8);                 // (the thrust changes in the time 1 / growth)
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
        if (e) dv[k] += e->sgn * e->accAt(bodies.t) * (e->body >= 0 ? unit(v - bodies.vel(e->body)) : e->dir);
    }
    double3 r{ 0, 0, 0 }, v{ 0, 0, 0 };
    for (int k = 0; k < kStages; k++) if (kB[k] != 0) { r += kB[k] * dr[k]; v += kB[k] * dv[k]; }
    s.r += h * r; s.v += h * v; s.t += h;                  // (the last stage left the bodies at the new time)
}

void LongFlight::arriveAt(double t) {
    if (s.t == t) return;
    s.t = t;
    F.sample(t, bodies);
}

double LongFlight::burnStep(const Engine& e, double left) {
    const double acc = e.accAt(s.t), growth = s.t < e.tMost ? e.growth * acc / e.acc : 0;
    double h = fmin(fabs(left), ruleStep(acc, growth));
    if (e.body < 0) return h;
    // The thrust turns with the flight around the body: by its pull, and in the time that the engine takes for the speed the
    // ship has there. On an orbit around a small moon that is a few seconds.
    const double3 d = s.r - bodies.pos(e.body), w = s.v - bodies.vel(e.body);
    const double fast = norm(w), time = fast / acc, part = pow(tolerance * dot(d, d) / (F.c.gm[e.body] * time), 1.0 / 9);
    if (!(time > 0)) return h;
    const bool faster = (e.sgn > 0) == (left > 0);
    h = fmin(h, time * (faster ? part : part / (1 + part)));
    if (!faster) return h;
    const double3 now = s.v;                               // the rule with the speed at the end of the step
    s.v += (acc * h / fast) * w;
    h = fmin(h, ruleStep(acc, growth));
    s.v = now;
    return h;
}

void LongFlight::burn(const Engine& e, double dur, Steps& taken) {
    double part[2];
    e.parts(s.t, dur, part);
    const double end = s.t + dur;
    for (int k = 0; k < 2; k++) {
        taken.burn[k].clear();
        if (part[k] == 0) { taken.burn[k].push_back(1); continue; }       // (one that is 0 here may not be in a flight close by)
        const double to = k == 0 && part[1] != 0 ? s.t + part[0] : end;
        for (bool last = false; !last;) {
            const double left = to - s.t, h = fmax(burnStep(e, left), 1e-3 * fabs(part[k]));   // (a try may slow down to nothing)
            last = !(fabs(left) > h);
            const double now = last ? left : copysign(h, left);
            taken.burn[k].push_back(now / part[k]);
            step(now, &e);
        }
        arriveAt(to);
    }
}

void LongFlight::burnAs(const Engine& e, double dur, const Steps& same) {
    double part[2];
    e.parts(s.t, dur, part);
    const double end = s.t + dur;
    for (int k = 0; k < 2; k++) {
        if (part[k] == 0) continue;
        const double to = k == 0 && part[1] != 0 ? s.t + part[0] : end;
        for (double a : same.burn[k]) step(a * part[k], &e);
        arriveAt(to);
    }
}

void LongFlight::burn(const Engine& e, double dur) {
    Steps taken;
    burn(e, dur, taken);
}

bool LongFlight::coast(double tEnd, int maxSteps) {
    Steps taken;
    return burnAndCoast(Engine{}, 0, tEnd, maxSteps, taken);
}

bool LongFlight::burnAndCoast(const Engine& e, double dur, double tEnd, int maxSteps, Steps& taken) {
    burn(e, dur, taken);
    taken.coast.clear();
    const double whole = tEnd - s.t;
    while (s.t != tEnd) {
        if ((int)taken.coast.size() == maxSteps) return false;
        const double left = tEnd - s.t, h = ruleStep(0, 0);
        const bool last = !(fabs(left) > h);
        const double now = last ? left : copysign(h, left);
        taken.coast.push_back(now / whole);
        step(now, nullptr);
        if (last) arriveAt(tEnd);
    }
    return true;
}

void LongFlight::burnAndCoast(const Engine& e, double dur, double tEnd, const Steps& same) {
    burnAs(e, dur, same);
    const double whole = tEnd - s.t;
    for (double part : same.coast) step(part * whole, nullptr);
    arriveAt(tEnd);
}

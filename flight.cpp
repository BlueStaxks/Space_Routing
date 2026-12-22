#include "flight.h"

static double3 withThrust(double3 a, const Engine* e, const BodiesAt& b, double3 v) {
    if (!e) return a;
    double3 d = e->dir;
    if (e->body >= 0) d = unit(v - b.vel(e->body));
    if (e->tilt != 0.0) {
        const double3 across = e->normal - dot(e->normal, d) * d;
        d = cos(e->tilt) * d + sin(e->tilt) * unit(across);
    }
    return a + (e->sgn * e->acc) * d;
}

// a += d, and low: what the sum rounded off (to be added next time).
static void addCarried(double& a, double& low, double d) {
    d += low;
    const double sum = a + d, dIn = sum - a;
    low = (a - (sum - dIn)) + (d - dIn);
    a = sum;
}
static void addCarried(double3& a, double3& low, double3 d) {
    addCarried(a.x, low.x, d.x); addCarried(a.y, low.y, d.y); addCarried(a.z, low.z, d.z);
}

void ShipFlight::step(double h, const Engine* e) {
    findPull();
    const double hh = 0.5 * h;
    const double3 a1 = withThrust(pull, e, at[cur], s.v);
    F->sample(s.t + hh, mid);
    const double3 r2 = s.r + hh * s.v, v2 = s.v + hh * a1, a2 = withThrust(F->accel(mid, r2, v2), e, mid, v2);
    const double3 r3 = s.r + hh * v2, v3 = s.v + hh * a2, a3 = withThrust(F->accel(mid, r3, v3), e, mid, v3);
    BodiesAt& end = at[1 - cur];
    F->sample(s.t + (h + low.t), end);                     // the time the clock will have
    const double3 r4 = s.r + h * v3, v4 = s.v + h * a3, a4 = withThrust(F->accel(end, r4, v4), e, end, v4);
    const double3 dr = (h / 6.0) * (s.v + 2.0 * v2 + 2.0 * v3 + v4), dv = (h / 6.0) * (a1 + 2.0 * a2 + 2.0 * a3 + a4);
    if (carry) { addCarried(s.r, low.r, dr); addCarried(s.v, low.v, dv); addCarried(s.t, low.t, h); }
    else { s.r = s.r + dr; s.v = s.v + dv; s.t = s.t + h; }
    cur = 1 - cur;
    havePull = false;
    steps++;
}

#include "route_base.h"
#include "bodies_cpu.h"
#include "text.h"
#include <cmath>
#include <cstdarg>
#include <cstdio>

namespace route {

std::unique_ptr<const World> loadWorld(const std::string& ephPath, const BodySet& bodies) {
    auto w = std::make_unique<World>();
    if (!w->eph.load(ephPath, bodies.mass, bodies.spin, 30)) return nullptr;
    simulateBefore(bodies, w->eph);
    w->force = std::make_unique<BodySum>(w->eph.view(), SATURN_ID, unit(bodies.spin[SATURN_ID]));
    w->jd0 = bodies.epochJD + bodies.frame0OffsetSec / 86400.0;
    return w;
}

void Log::operator()(const char* f, ...) {
    va_list ap;
    va_start(ap, f);
    if (keep) text += vfmt(f, ap);
    else {
        vprintf(f, ap);
        fflush(stdout);
    }
    va_end(ap);
}

// ---------------------------------------------------------------------------------------------
// Flights
// ---------------------------------------------------------------------------------------------
bool Flight::stepToward(double tEnd) {
    const double t = state().t;
    const int dir = tEnd >= t ? 1 : -1;
    if (!(dir * (tEnd - t) > 1e-9)) return false;
    double h = ruleStep();
    if (dir * (t + dir * h - tEnd) >= 0) h = dir * ((tEnd - t) - leftOver().t);
    step(dir * h);
    return true;
}

void Flight::coast(double tEnd, Track* track, double trackEvery) {
    double lastTrack = state().t;
    if (track) track->push_back(state());
    while (stepToward(tEnd)) {
        if (track && fabs(state().t - lastTrack) >= trackEvery) { track->push_back(state()); lastTrack = state().t; }
    }
    setTime(tEnd);
    if (track) track->push_back(state());
}

void Flight::burn(const Engine& e, double dur, double stepMax, Track* track) {
    double part[2];
    const double end = state().t + dur;
    e.parts(state().t, dur, part);
    for (int k = 0; k < 2; k++) {
        if (part[k] == 0) continue;
        equalSteps(&e, part[k], stepMax, [&](int i, bool last) { if (track && (i % 10 == 9 || last)) track->push_back(state()); });
        if (k == 1 || part[1] == 0) setTime(end);
        if (track) track->back().t = state().t;            // the exact end, not the sum of the steps
    }
}

ShipState fly(const BodySum& F, const ShipState& s, double tEnd, double eta, double hMax, Track* track, double trackEvery) {
    Flight f(F, s, eta, hMax);
    f.coast(tEnd, track, trackEvery);
    return f.state();
}

// ---------------------------------------------------------------------------------------------
// Burns from a circular orbit
// ---------------------------------------------------------------------------------------------
double instantPush(double mu, double r, double dv, const ShipEngine& ship, double given, bool brake) {
    struct P { double x, y, u, v; };                       // in the orbit's plane
    // By what the engine has given since the orbit (now), not by time.
    auto rate = [&](const P& p, double now) {
        const double d2 = p.x * p.x + p.y * p.y, dt = 1 / ship.accAt(brake ? given - now : given + now), g = -mu / (d2 * sqrt(d2)) * dt, a = 1 / sqrt(p.u * p.u + p.v * p.v);
        return P{ dt * p.u, dt * p.v, g * p.x + a * p.u, g * p.y + a * p.v };
    };
    auto plus = [](const P& p, double h, const P& k) { return P{ p.x + h * k.x, p.y + h * k.y, p.u + h * k.u, p.v + h * k.v }; };
    const double vc = sqrt(mu / r);
    P p{ r, 0, 0, vc };
    const int n = (int)ceil(dv / ship.accAt(brake ? given - dv : given) / 5.0);   // RK4, steps of at most 5 s
    const double h = dv / n;
    for (int i = 0; i < n; i++) {
        const double x = i * h;
        const P a = rate(p, x), b = rate(plus(p, h / 2, a), x + h / 2), c = rate(plus(p, h / 2, b), x + h / 2), d = rate(plus(p, h, c), x + h);
        p = plus(plus(plus(plus(p, h / 6, a), h / 3, b), h / 3, c), h / 6, d);
    }
    const double energy = 0.5 * (p.u * p.u + p.v * p.v) - mu / sqrt(p.x * p.x + p.y * p.y);
    return sqrt(fmax(0.0, 2 * (energy + mu / r))) - vc;
}
double timedPush(double mu, double r, double dv, const ShipEngine& ship, double given, bool brake) {
    double t = dv;
    for (int i = 0; i < 50; i++) t += dv - instantPush(mu, r, t, ship, given, brake);
    return t;
}

// ---------------------------------------------------------------------------------------------
// Directions
// ---------------------------------------------------------------------------------------------
void perp(double3 u, double3& e1, double3& e2) {
    e1 = cross(u, make_double3(0, 1, 0));
    if (norm(e1) < 1e-9) e1 = cross(u, make_double3(1, 0, 0));
    e1 = unit(e1); e2 = cross(u, e1);
}
double3 rotateAbout(double3 v, double3 k, double a) {
    return cos(a) * v + sin(a) * cross(k, v) + (dot(k, v) * (1 - cos(a))) * k;
}

}  // namespace route

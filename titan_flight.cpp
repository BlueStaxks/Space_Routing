#include "titan_flight.h"
#include "text.h"
#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdio>

namespace titan {

DrawnPath drawnPath(int kind, const Track& track) {
    DrawnPath p;
    p.kind = kind;
    for (const St& s : track) { p.t.push_back(s.t); p.pos.push_back(s.r); }
    return p;
}

std::shared_ptr<const World> loadWorld(const std::string& ephPath, const BodySet& bodies) {
    // Kept as long as somebody uses it: the runs of one SIM share it, the viewer gets the memory back.
    static std::weak_ptr<const World> last;
    static std::string lastPath;
    if (auto w = last.lock()) if (lastPath == ephPath) return w;
    auto w = std::make_shared<World>();
    if (!w->eph.loadPositions(ephPath, bodies.mass, bodies.spin)) return nullptr;
    w->force = std::make_unique<BodySum>(w->eph.hostFull(), kSaturn, unit(bodies.spin[kSaturn]));
    w->jd0 = bodies.epochJD + bodies.frame0OffsetSec / 86400.0;
    last = w; lastPath = ephPath;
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
    equalSteps(&e, dur, stepMax, [&](int i, bool last) { if (track && (i % 10 == 9 || last)) track->push_back(state()); });
    if (track && dur != 0) track->back().t = state().t;    // the exact end, not the sum of the steps
}

St fly(const BodySum& F, const St& s, double tEnd, double eta, double hMax, Track* track, double trackEvery) {
    Flight f(F, s, eta, hMax);
    f.coast(tEnd, track, trackEvery);
    return f.state();
}

bool flyGuarded(const BodySum& F, St& s, double tEnd, double eta, double hMax, const double* radius, long long maxSteps) {
    Flight f(F, s, eta, hMax);
    const int dir = tEnd >= s.t ? 1 : -1;
    bool ok = true;
    while (ok && dir * (tEnd - f.state().t) > 1e-9) {
        if (f.ruleStep() < 1.5)   // only near a surface: check
            for (int j : { kEarth, kSaturn, kTitan, kMoon }) if (norm(f.state().r - f.bodyPos(j)) < radius[j]) ok = false;
        if (!ok) break;
        f.stepToward(tEnd);
        if (f.steps > maxSteps) ok = false;
    }
    s = f.state();
    if (ok) s.t = tEnd;
    return ok;
}

static const long long kMaxArcSteps = 200000;              // the arcs of a route take under 30,000

Arc flyArc(const BodySum& F, const St& from, double tEnd, double eta, double hMax, const Arc* known, bool keepSteps) {
    const bool same = known && known->flown && sameBits(known->from, from) && known->eta == eta && known->hMax == hMax;
    if (same && sameBits(known->tEnd, tEnd) && (known->stepStarts || !keepSteps)) return *known;
    Arc a;
    a.from = from; a.tEnd = tEnd; a.eta = eta; a.hMax = hMax; a.flown = true;
    auto starts = std::make_shared<std::vector<Arc::Step>>();
    Arc::Step s{ from, St{} };
    long long stepsBefore = 0;
    const int dir = tEnd >= from.t ? 1 : -1, dirKnown = same && known->tEnd >= from.t ? 1 : -1;
    if (same && known->stepStarts && !known->stepStarts->empty() && dir == dirKnown) {
        // Every stored step start but the first was reached by a whole step of the rule, so a flight to the
        // new end time passes through all of those that lie before it.
        const std::vector<Arc::Step>& k = *known->stepStarts;
        size_t n = std::partition_point(k.begin(), k.end(), [&](const Arc::Step& q) { return dir * (q.s.t - tEnd) < 0; }) - k.begin();
        if (n > 0) {
            s = k[n - 1]; stepsBefore = (long long)n - 1;
            if (keepSteps) starts->assign(k.begin(), k.begin() + (n - 1));
        }
    }
    Flight f(F, s.s, eta, hMax, s.low);
    f.steps = stepsBefore;
    for (; f.steps <= kMaxArcSteps && f.stepToward(tEnd); s = { f.state(), f.leftOver() })
        if (keepSteps) starts->push_back(s);
    f.setTime(tEnd);
    a.to = f.state();
    if (f.steps > kMaxArcSteps) a.to.r.x = NAN;
    if (keepSteps) a.stepStarts = starts;
    return a;
}

// ---------------------------------------------------------------------------------------------
// Burns from a circular orbit
// ---------------------------------------------------------------------------------------------
double instantPush(double mu, double r, double dv, double acc) {
    struct P { double x, y, u, v; };                       // in the orbit's plane
    auto rate = [&](const P& p) {
        const double d2 = p.x * p.x + p.y * p.y, g = -mu / (d2 * sqrt(d2)), a = acc / sqrt(p.u * p.u + p.v * p.v);
        return P{ p.u, p.v, g * p.x + a * p.u, g * p.y + a * p.v };
    };
    auto plus = [](const P& p, double h, const P& k) { return P{ p.x + h * k.x, p.y + h * k.y, p.u + h * k.u, p.v + h * k.v }; };
    const double vc = sqrt(mu / r);
    P p{ r, 0, 0, vc };
    const int n = (int)ceil(dv / acc / 5.0);               // RK4, steps of at most 5 s
    const double h = dv / acc / n;
    for (int i = 0; i < n; i++) {
        const P a = rate(p), b = rate(plus(p, h / 2, a)), c = rate(plus(p, h / 2, b)), d = rate(plus(p, h, c));
        p = plus(plus(plus(plus(p, h / 6, a), h / 3, b), h / 3, c), h / 6, d);
    }
    const double energy = 0.5 * (p.u * p.u + p.v * p.v) - mu / sqrt(p.x * p.x + p.y * p.y);
    return sqrt(fmax(0.0, 2 * (energy + mu / r))) - vc;
}
double timedPush(double mu, double r, double dv, double acc) {
    double t = dv;
    for (int i = 0; i < 50; i++) t += dv - instantPush(mu, r, t, acc);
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
double3 dirOf(double lon, double lat) { return make_double3(cos(lat) * cos(lon), sin(lat), cos(lat) * sin(lon)); }
void anglesOf(double3 p, double& lon, double& lat) { lat = asin(fmax(-1.0, fmin(1.0, p.y))); lon = atan2(p.z, p.x); }
double3 rotateAbout(double3 v, double3 k, double a) {
    return cos(a) * v + sin(a) * cross(k, v) + (dot(k, v) * (1 - cos(a))) * k;
}

}  // namespace titan

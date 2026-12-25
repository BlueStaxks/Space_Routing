#include "route_flight.h"
#include "parallel.h"
#include "solve.h"
#include <algorithm>
#include <cmath>

using route::Flight;
using route::Log;
using route::Track;

namespace {

// The low and high point of the orbit that (r, v) belongs to (radii; the high one below 0: not bound).
void lowHigh(double3 r, double3 v, double mu, double& low, double& high) {
    const double3 h = cross(r, v), e = (1 / mu) * cross(v, h) - unit(r);
    const double p = dot(h, h) / mu, ecc = norm(e);
    low = p / (1 + ecc); high = ecc < 1 ? p / (1 - ecc) : -1;
}

// From where the ship coasts after one body to the next: the push on the way, then on. The push is burned around its middle
// (ShipEngine::middleOf): the ship then comes to the same place as by an instant push there.
struct Leg {
    const RouteChain& C;
    FlightStep step;
    ShipState from;                            // coasting, some minutes before the push
    double centre;                             // the middle of the push
    double given;                              // by the burns before it
    double begin(double size) const { return centre - C.trip.ship.middleOf(given, size); }
    ShipState fly(double3 push, double until, Track* track = nullptr) const {
        const double size = norm(push), at = begin(size);
        Flight f(*C.force, from, step.eta, step.hMax);
        f.coast(at, track);
        if (size > 0) { Engine e = C.trip.ship.burnFrom(given, at); e.dir = (1 / size) * push; f.burn(e, C.trip.ship.timeFor(given, size), step.burn, track); }
        f.coast(until, track);
        return f.state();
    }
};

// Newton on conditions of a flight that depends on n values: central differences h, least change in units of `scale`,
// shorter steps where a full one does not help. shoot(x, r): the misses at x (m of them), false if the flight fails.
template <class Shoot>
double solveFor(std::vector<double>& x, int m, const std::vector<double>& h, const std::vector<double>& scale, double enough, int maxIt, const Shoot& shoot) {
    const int n = (int)x.size();
    struct Try { std::vector<double> x, r; double miss = 1e300; };
    auto fly = [&](std::vector<double> at) {
        Try t; t.x = std::move(at); t.r.assign(m, 0.0);
        if (shoot(t.x, t.r.data())) { double s = 0; for (double a : t.r) s += a * a; t.miss = sqrt(s); }
        if (!std::isfinite(t.miss)) t.miss = 1e300;
        return t;
    };
    Try now = fly(x);
    for (int it = 0; it < maxIt && now.miss > enough; it++) {
        std::vector<Try> side(2 * n);
        parallelFor(2 * n, [&](int k) { std::vector<double> y = now.x; y[k / 2] += k % 2 ? -h[k / 2] : h[k / 2]; side[k] = fly(y); });
        std::vector<double> J((size_t)m * n), g(n);
        for (int j = 0; j < n; j++) for (int i = 0; i < m; i++) J[i * n + j] = (side[2 * j].r[i] - side[2 * j + 1].r[i]) / (2 * h[j]);
        if (!leastChange(J.data(), m, n, now.r.data(), [&](double a, int j) { return a * scale[j] * scale[j]; }, [](std::vector<double>&) {}, g.data())) break;
        std::vector<Try> tries(12);
        const int k = firstThatPasses((int)tries.size(), 4, [&](int k) {
            std::vector<double> y = now.x;
            for (int j = 0; j < n; j++) y[j] += ldexp(1.0, -k) * g[j] * scale[j] * scale[j];
            tries[k] = fly(y);
            return tries[k].miss < now.miss;
        });
        if (k < 0) break;
        const double before = now.miss;
        now = std::move(tries[k]);
        if (now.miss > 0.9 * before && it > 3) break;      // as far as the steps allow
    }
    x = now.x;
    return now.miss;
}

}  // namespace

FlownRoute flyRoute(const RouteChain& C, FlightStep step, bool keepTrack, const FlownRoute* near, Log& log) {
    const Trip& trip = C.trip;
    const ShipEngine& ship = trip.ship;
    const std::vector<double>& y = C.now.y;
    const int n = C.legs();
    FlownRoute o;
    Track* track = keepTrack ? &o.track : nullptr;

    // The push out of the start orbit, as the chain has it.
    const double* own = &y[C.at(0)];
    const RouteChain::Burn first = C.burnAt(0, own);
    o.start = C.shipAt(0, own);
    if (track) track->push_back(o.start);
    Flight f(*C.force, o.start, step.eta, step.hMax);
    f.burn(first.e, first.after, step.burn, track);
    o.push = y[RouteChain::kPush];
    o.burns.push_back({ C.body[0], o.start.t, o.start.t + first.after, o.push, {}, first.e.sgn });
    ShipState s = f.state();
    double given = o.push;                                 // by the burns so far: the ship's mass is that of this flight

    o.ok = true;
    // The orbit that the brake has to end on: the chain's (its low and high point as an ellipse around the target alone).
    const double muT = trip.gm(trip.to);
    const bool round = trip.isRound(true);
    double rl, rh, vEnd, vUp;                              // a round one: its height, the speed there, and upwards
    {
        const ShipState planned = C.shipAt(n, &y[C.at(n)]), B = C.force->body(trip.to, planned.t);
        lowHigh(planned.r - B.r, planned.v - B.v, muT, rl, rh);
        vEnd = norm(planned.v - B.v);
        if (round) rl = rh = norm(planned.r - B.r);
        vUp = dot(planned.r - B.r, planned.v - B.v) / norm(planned.r - B.r);
    }
    for (int k = 0; k < n; k++) {
        const bool last = k == n - 1;
        const double* next = &y[C.at(k + 1)];
        const double3 planned = near ? near->pushes[k] : C.middlePush(C.now, k);
        // The leg starts from a point shortly before its push.
        Leg leg{ C, step, s, C.pushTime(y, k), given };
        const double ahead = leg.begin(norm(planned)) - s.t;
        leg.from = route::fly(*C.force, s, s.t + ahead - fmin(600.0, 0.1 * ahead), step.eta, step.hMax, track);
        // It ends where the next body's burn begins (a slingshot without one: at the closest point).
        const RouteChain::Burn there = C.burnAt(k + 1, next);
        const double burn = there.time(), begin = next[0] - there.before;
        auto engineAt = [&](double before, double t) { Engine e = ship.burnFrom(before, t); e.body = there.e.body; e.sgn = there.e.sgn; return e; };
        const ShipState goal = C.arc(k + 1, next, false, begin);
        std::vector<double> x{ planned.x, planned.y, planned.z };
        const double reach = begin - leg.centre, size = last ? rl : next[RouteChain::kLow];
        const double h = 1e-4 * size / reach;              // moves the ship there by 1e-4 of its distance to the body
        const double off = solveFor(x, 3, { h, h, h }, { 1, 1, 1 }, last ? 1e-4 : 1e-6, 30, [&](const std::vector<double>& p, double* r) {
            const ShipState q = leg.fly({ p[0], p[1], p[2] }, begin);
            r[0] = q.r.x - goal.r.x; r[1] = q.r.y - goal.r.y; r[2] = q.r.z - goal.r.z;
            return true;
        });
        if (off > 0.01) { o.ok = false; log("  leg %d: the push on the way misses its goal by %.3g km\n", k + 1, 1e3 * off); }
        double at = begin, time = burn;
        if (last) {
            // The last push and the brake together, until the orbit is the one asked for.
            x.push_back(begin); x.push_back(burn);
            const double w = 0.01 / reach, t = near ? 1 : 100, ht = 1e-4 * size / norm(goal.v - C.force->body(trip.to, begin).v);
            const double miss = solveFor(x, round ? 3 : 2, { h, h, h, ht, ht }, { w, w, w, t, t }, 1e-6, 40, [&](const std::vector<double>& p, double* r) {
                if (!(p[4] > 0 && p[4] < 3 * burn && fabs(p[3] - begin) < 0.1 * reach)) return false;     // (flying on for years would take minutes)
                const double3 push{ p[0], p[1], p[2] };
                Flight g(*C.force, leg.fly(push, p[3]), step.eta, step.hMax);
                g.burn(engineAt(given + norm(push), p[3]), p[4], step.burn);
                const ShipState B = C.force->body(trip.to, g.state().t);
                const double3 d = g.state().r - B.r, v = g.state().v - B.v;
                if (round) { r[0] = norm(d) - rl; r[1] = 1e3 * (dot(d, v) / norm(d) - vUp); r[2] = 1e3 * (norm(v) - vEnd); return true; }
                double lo, hi;
                lowHigh(d, v, muT, lo, hi);
                r[0] = lo - rl; r[1] = (hi - rh) * rl / rh;
                return hi > 0;
            });
            if (miss > 1e-3) { o.ok = false; log("  the brake misses the orbit by %.3g km\n", 1e3 * miss); }
            at = x[3]; time = x[4];
            o.brakeAt = at; o.brakeTime = time;
        }
        // The leg again, as part of the one flight.
        const double3 push{ x[0], x[1], x[2] };
        o.pushes.push_back(push); o.middle += norm(push);
        const double pushAt = leg.begin(norm(push)), pushTo = pushAt + ship.timeFor(given, norm(push));
        o.inOrder = o.inOrder && pushAt >= s.t && pushTo <= at;
        o.burns.push_back({ -1, pushAt, pushTo, norm(push), unit(push), 1, given });
        s = leg.fly(push, at, track);
        given += norm(push);
        const int b = C.body[k + 1];
        const Engine engine = engineAt(given, at);
        const double dv = last ? ship.givenIn(given, time) : fabs(next[RouteChain::kExtra]);
        if (!last) time = ship.timeFor(given, dv);         // (the push on the way may differ by a mm/s from the chain's)
        if (!last) {                                       // the closest point, in the middle of a burn there
            Flight g(*C.force, s, step.eta, step.hMax);
            if (time > 0) g.burn(engine, ship.timeFor(given, 0.5 * dv), step.burn);
            const ShipState c = g.state(), B = C.force->body(b, c.t);
            const double3 d = c.r - B.r, v = c.v - B.v;
            double lo, hi;
            lowHigh(d, v, trip.gm(b), lo, hi);
            o.passes.push_back({ b, next[0], lo - trip.radius(b), sqrt(dot(v, v) + 2 * trip.gm(b) * (1 / lo - 1 / norm(d))), C.lowest(k + 1) - trip.radius(b) });
        }
        if (time > 0) {
            Flight g(*C.force, s, step.eta, step.hMax);
            g.burn(engine, time, step.burn, track);
            s = g.state();
            o.burns.push_back({ b, at, at + time, dv, {}, engine.sgn, given });
            (last ? o.brake : o.middle) += dv;
            given += dv;
        }
    }
    o.cut = s;

    // Orbits around the target.
    const double a = 0.5 * (trip.toLow + trip.toHigh), end = C.w.end();
    o.period = 2 * kPi * sqrt(a * a * a / muT);
    const double until = fmin(end, s.t + fmax(1.5 * o.period, fmin(10 * o.period, 30 * 86400.0)));
    o.orbits = (until - s.t) / o.period;
    o.lo1 = o.lo = 1e300; o.hi1 = o.hi = 0;
    Flight g(*C.force, s, step.eta, step.hMax);
    // The first orbit: a round one for one period; of a stretched one the first high point and the low point after it, which are
    // what the chain shaped it by (RouteChain::fitOrbits). A planet close by can move the low point by 100 km a round.
    double last = 1e300;
    int points = 0;                                        // so many of the two are behind it
    bool up = false;
    while (g.stepToward(until)) {
        const double height = norm(g.state().r - g.bodyPos(trip.to)) - trip.radius(trip.to);
        o.lo = fmin(o.lo, height); o.hi = fmax(o.hi, height);
        if (round) { if (g.state().t <= s.t + o.period) { o.lo1 = fmin(o.lo1, height); o.hi1 = fmax(o.hi1, height); } }
        else if (points < 2) {
            if (points == 0 && up && height < last) { o.hi1 = last; points = 1; }
            else if (points == 1 && height > last) { o.lo1 = last; points = 2; }
            up = height > last; last = height;
        }
        if (track) track->push_back(g.state());
        if (height < 0) break;                             // on the ground
    }
    if (!round && points < 2) { o.lo1 = o.lo; o.hi1 = o.hi; }
    if (track) {
        // The lowest flight over anything that is not part of the trip.
        std::vector<double> low(NUM_BODIES, 1e300);
        const int blocks = 64, steps = (int)track->size();
        std::vector<std::vector<double>> part(blocks, low);
        parallelFor(blocks, [&](int q) {
            BodiesAt at;
            for (int i = (int)((long long)steps * q / blocks); i < (int)((long long)steps * (q + 1) / blocks); i++) {
                const ShipState& p = (*track)[i];
                C.w.force->sample(p.t, at);
                for (int b = 0; b < NUM_BODIES; b++) part[q][b] = fmin(part[q][b], norm(p.r - at.pos(b)) - trip.radius(b));
            }
        });
        for (int b = 0; b < NUM_BODIES; b++) for (auto& p : part) low[b] = fmin(low[b], p[b]);
        o.nearestAlt = 1e300;
        for (int b = 0; b < NUM_BODIES; b++) {
            if (std::find(C.body.begin(), C.body.end(), b) != C.body.end() || low[b] >= o.nearestAlt) continue;
            o.nearestAlt = low[b]; o.nearest = b;
        }
    }
    return o;
}

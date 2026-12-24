#include "route_plan.h"
#include "parallel.h"
#include "text.h"
#include "two_body.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <random>

using route::World;

namespace {

constexpr double kDay = 86400, kYear = 365.25 * kDay, kKms = 1e3;   // Mm/s times kKms: km/s
const double3 kNorth = { 0, 1, 0 };                                  // of the ecliptic

// The planets around the Sun, one state a day; or the moons of the trip around their planet, 48 states or more a month.
// backward: time runs the other way, t is minus the true one.
class PlanetTable {
public:
    PlanetTable(const World& w, const Trip& trip, bool backward) : h(kDay), backward(backward), place(NUM_BODIES, -1) {
        std::vector<int> bodies;
        if (!trip.aroundPlanet()) for (int p = kFirstPlanet; p <= kLastPlanet; p++) bodies.push_back(p);
        else {
            for (int b : { trip.from, trip.to }) if (b != trip.centre) bodies.push_back(b);
            for (int p : trip.passBodies) if (std::find(bodies.begin(), bodies.end(), p) == bodies.end()) bodies.push_back(p);
            for (int b : bodies) {
                const ShipState C = w.force->body(trip.centre, 0), B = w.force->body(b, 0);
                h = fmin(h, 2 * kPi * norm(B.r - C.r) / norm(B.v - C.v) / 48);
            }
        }
        const double end = (w.eph.numFrames - 1) * w.eph.dt;
        n = std::max(2, (int)floor(end / h) + 1);
        rows.resize(bodies.size() * n);
        for (size_t k = 0; k < bodies.size(); k++) place[bodies[k]] = (int)k;
        parallelFor(n, [&](int i) {
            const ShipState S = w.force->body(trip.centre, i * h);
            for (size_t k = 0; k < bodies.size(); k++) {
                const ShipState B = w.force->body(bodies[k], i * h);
                rows[k * n + i] = { B.r - S.r, B.v - S.v };
            }
        });
    }
    void at(int planet, double t, double3& r, double3& v) const {
        const double x = (backward ? -t : t) / h;
        const int i = std::min(std::max((int)x, 0), n - 2);
        const Row &a = rows[(size_t)place[planet] * n + i], &b = rows[(size_t)place[planet] * n + i + 1];
        const double u = x - i, u2 = u * u, u3 = u2 * u;
        r = (2 * u3 - 3 * u2 + 1) * a.r + ((u3 - 2 * u2 + u) * h) * a.v + (3 * u2 - 2 * u3) * b.r + ((u3 - u2) * h) * b.v;
        v = ((6 * u2 - 6 * u) / h) * (a.r - b.r) + (3 * u2 - 4 * u + 1) * a.v + (3 * u2 - 2 * u) * b.v;
        if (backward) v = -v;
    }
private:
    struct Row { double3 r, v; };
    double h;
    bool backward;
    int n;
    std::vector<int> place;                // of a body's rows
    std::vector<Row> rows;
};

// The trip flown backwards in time: from the target to the start.
Trip backwards(Trip t) {
    std::swap(t.from, t.to); std::swap(t.fromLow, t.toLow); std::swap(t.fromHigh, t.toHigh);
    const double first = t.leaveFrom, last = t.leaveTo;
    t.leaveFrom = -fmin(last + t.maxFlight, t.latest); t.leaveTo = t.latest = -first;
    return t;
}

// The start or the target, seen from its planet. Both are worked out as a departure; an arrival is one flown
// backwards. The push from the orbit is along the flight at the orbit's low point.
struct TripEnd {
    int body, planet;
    bool moon;
    double mu, low, orbitSpeed;            // the orbit's body, its low point and the speed there
    double muP = 0, lowP = 0;              // a moon's planet and the lowest pass of it
    double R = 0, V = 0;                   // the moon's distance and speed around the planet
    static constexpr int kSpeeds = 100, kTilts = 25;
    static constexpr double kMaxSpeed = 25e-3;
    std::vector<double> table;             // a moon: least v-inf from the moon, by v-inf from the planet and |sin(tilt)|

    double push(double vinf) const { return sqrt(vinf * vinf + 2 * mu / low) - orbitSpeed; }
    // The v-inf a push from the orbit gives.
    double speedFor(double p) const { const double v = orbitSpeed + p; return sqrt(fmax(0.0, v * v - 2 * mu / low)); }

    // The velocity at `place` (from the planet) from which a body leaves the planet for good with v-inf w, straight out
    // (Battin); false if that conic goes through the planet.
    bool straightOut(double3 place, double3 w, double3& v) const {
        const double wn = norm(w), far = norm(place); const double3 s = (1 / wn) * w, m = (1 / far) * place;
        const double c = dot(m, s);
        if (1 + c < 1e-6) return false;
        const double D = sqrt(muP / (far * (1 + c)) + 0.25 * wn * wn);
        v = (D + 0.5 * wn) * s + (D - 0.5 * wn) * m;
        if (dot(v, m) < 0) {
            const double3 h = cross(place, v);
            const double h2 = dot(h, h), e = sqrt(1 + wn * wn * h2 / (muP * muP));
            if (h2 / muP / (1 + e) < lowP) return false;
        }
        return true;
    }
    void makeTable() {
        table.assign((size_t)kSpeeds * kTilts, 0);
        parallelFor(kSpeeds * kTilts, [&](int k) {
            const double w = fmax(1e-6, kMaxSpeed * (k / kTilts) / (kSpeeds - 1)), st = (double)(k % kTilts) / (kTilts - 1);
            const double3 out = w * make_double3(sqrt(1 - st * st), 0, st);
            auto at = [&](double a) {
                const double3 m = make_double3(cos(a), sin(a), 0);
                double3 v;
                return straightOut(R * m, out, v) ? norm(v - V * make_double3(-m.y, m.x, 0)) : 1.0;
            };
            double best = 1, ab = 0;
            for (int i = 0; i < 180; i++) { const double a = i * kPi / 90, f = at(a); if (f < best) { best = f; ab = a; } }
            for (double d = kPi / 180; d > 1e-5; d *= 0.5) for (double a : { ab - d, ab + d }) { const double f = at(a); if (f < best) { best = f; ab = a; } }
            table[k] = best;
        });
    }
    // Least v-inf from the moon, over the moon's places on its orbit, that leaves the planet with v-inf w; st: sine
    // of the angle between w and the moon's orbit plane.
    double straight(double w, double st) const {
        const double x = fmin(w / kMaxSpeed * (kSpeeds - 1), kSpeeds - 1.001), y = fmin(fabs(st), 1.0) * (kTilts - 1);
        const int i = (int)x, j = std::min((int)y, kTilts - 2);
        const double u = x - i, z = y - j;
        const double *a = &table[(size_t)i * kTilts + j], *b = a + kTilts;
        return (1 - u) * ((1 - z) * a[0] + z * a[1]) + u * ((1 - z) * b[0] + z * b[1]);
    }
    // The same for a flight that first falls to the planet's lowest pass and pushes there by `extra`. bad: how far
    // the geometry is from possible (0: possible).
    double viaPlanet(double w, double st, double extra, double& bad) const {
        const double out = sqrt(w * w + 2 * muP / lowP), in = out - extra;          // speeds at the pass
        const double vt = lowP * in / R, v2 = in * in - 2 * muP / lowP + 2 * muP / R;
        bad = 0;
        if (!(in > 0) || v2 <= vt * vt) { bad = 1 + kKms * extra; return 1; }        // the orbit does not reach the moon
        const double ei = lowP * in * in / muP - 1, eo = lowP * out * out / muP - 1;
        const double turn = acos(fmax(-1.0, fmin(1.0, (lowP * (1 + ei) / R - 1) / ei))) + acos(-1 / eo);
        const double ct = fabs(cos(turn)), sn = fabs(sin(turn)), cd = sqrt(fmax(0.0, 1 - st * st));
        if (ct > cd) bad = ct - cd;
        const double cp = cd > 0 ? fmin(1.0, ct / cd) : 1, ci = sn > 1e-9 ? fmin(1.0, sqrt(1 - cp * cp) * cd / sn) : 1;
        return sqrt(fmax(0.0, v2 + V * V - 2 * V * vt * ci));
    }
};

// The timed burn that an instant push from an orbit takes, and back (route::timedPush, from a table). From the low point of
// an elliptic orbit the loss is a little smaller than from a circular one: taken as the same. A brake ends with empty tanks
// (Trip::timed).
class BurnTable {
public:
    BurnTable(double mu, double low, double most, const Trip& t, bool brake) : h(most / kSize), inst(kSize + 1, 0.0) {
        for (int i = 1; i <= kSize; i++) inst[i] = fmax(inst[i - 1] + 1e-3 * h, route::instantPush(mu, low, i * h, t.ship, brake ? t.maxTotal : 0, brake));
    }
    double timed(double push) const {
        if (!(push < inst[kSize])) return kSize * h + (push - inst[kSize]);
        int i = std::max(0, (int)(push / h));              // (the burn is never the smaller one)
        while (inst[i + 1] < push) i++;
        return h * (i + (push - inst[i]) / (inst[i + 1] - inst[i]));
    }
    double instant(double burn) const {
        const int i = std::min(kSize - 1, std::max(0, (int)(burn / h)));
        return inst[i] + (burn / h - i) * (inst[i + 1] - inst[i]);
    }
private:
    static constexpr int kSize = 400;
    double h;
    std::vector<double> inst;                              // the instant push of a burn of i h
};

// The start or the target in one plan, with a moon where it really is. Worked out as a departure; an arrival is one flown
// backwards.
struct EndPoint {
    double push = 1, bad = 1;              // from the orbit; how far the geometry is from possible (0: possible)
    double3 leave{};                       // v-inf from the body itself
    // On the way over the moon's own planet: the pass, and the time between the moon and it.
    double fall = 0, in = 0, out = 0;      // speeds at the pass, before and after the push there
    double3 place{}, flight{};
};

double3 turned(double3 v, double3 axis, double a) { return route::rotateAbout(v, axis, a); }
// The part of `up` square to v, as a direction (any one if they are parallel).
double3 squareTo(double3 v, double3 up) {
    const double3 s = unit(v), a = up - dot(up, s) * s;
    if (norm(a) > 1e-6) return unit(a);
    double3 e1, e2; route::perp(s, e1, e2);
    return e1;
}

}  // namespace

double totalOf(const Trip& t, const Plan& p) {
    return t.timed(false, p.push) + p.middleSum + t.timed(true, p.brake);
}

std::string Plan::name() const {
    std::string s;
    for (const PlanNode& n : nodes) s += (s.empty() ? "" : ", ") + std::string(kBodyNames[n.body]);
    return s;
}

// A plan that was worked out backwards in time, as it is flown.
void turnRound(Plan& p) {
    std::reverse(p.nodes.begin(), p.nodes.end()); std::reverse(p.middleT.begin(), p.middleT.end()); std::reverse(p.middle.begin(), p.middle.end());
    for (PlanNode& n : p.nodes) { n.t = -n.t; n.flight = -n.flight; std::swap(n.before, n.after); }
    for (double& t : p.middleT) t = -t;
    std::swap(p.push, p.brake); std::swap(p.beside[0], p.beside[1]);
}

struct RoutePlanner::Impl {
    const World& w;
    // Around a planet, a trip that ends in an orbit of the planet itself is worked out backwards: all here then runs from
    // that orbit to the moon.
    const bool backward;
    const Trip trip;
    const bool fromCentre;                 // the trip starts in an orbit around the centre itself
    double mustEnd = -1e300;               // not earlier than this (backward: the end of the departure window)
    double lateUnit = kYear;               // a flight that is this much too long is as bad as 1 km/s too much
    double longest = 0, shortest = 1e300;  // around a planet: the months of the trip's moons
    double3 pole = kNorth;                 // the bodies go round about this
    PlanetTable planets;
    double weight;                         // of what is over the fuel limit: little if that may be broken
    double mostPush = 0, mostMiddle = 0;   // how large the push from the start and those on the way are tried (instant)
    BurnTable burns[2];                    // at the start, at the target
    double muSun;
    TripEnd ends[2];                       // start, target

    Impl(const World& w, const Trip& t, bool leastFuel)
        : w(w), backward(t.aroundPlanet() && t.to == t.centre), trip(backward ? backwards(t) : t), fromCentre(trip.from == trip.centre), planets(w, trip, backward),
          weight(leastFuel ? 0.1 : 1),
          burns{ { trip.gm(trip.from), trip.fromLow, trip.maxTotal + kOpenRoom, trip, backward }, { trip.gm(trip.to), trip.toLow, trip.maxTotal + kOpenRoom, trip, !backward } },
          muSun(trip.gm(trip.centre)) {
        if (backward) mustEnd = -t.leaveTo;
        if (trip.aroundPlanet()) {
            for (int b : { trip.from, trip.to }) if (b != trip.centre) { longest = fmax(longest, periodOf(b)); shortest = fmin(shortest, periodOf(b)); }
            for (int p : trip.passBodies) { longest = fmax(longest, periodOf(p)); shortest = fmin(shortest, periodOf(p)); }
            lateUnit = 0.5 * longest;
            double3 r, v; planets.at(trip.to, trip.leaveFrom, r, v);
            pole = unit(cross(r, v));
        }
        for (int k = 0; k < 2; k++) {
            TripEnd& e = ends[k];
            e.body = k ? trip.to : trip.from; e.planet = trip.carrier(e.body); e.moon = e.planet != e.body;
            e.mu = trip.gm(e.body); e.low = k ? trip.toLow : trip.fromLow; e.orbitSpeed = k ? trip.targetSpeed() : trip.startSpeed();
            if (!e.moon) continue;
            e.muP = t.gm(e.planet); e.lowP = t.lowestPass(e.planet);
            const ShipState m = w.force->body(e.body, t.leaveFrom), p = w.force->body(e.planet, t.leaveFrom);
            const double r = norm(m.r - p.r), v2 = dot(m.v - p.v, m.v - p.v);
            e.R = 1 / (2 / r - v2 / (e.muP + e.mu)); e.V = sqrt((e.muP + e.mu) / e.R);   // as if on a circle
            e.makeTable();
        }
        // What the other burns leave of the fuel at most: every end takes at least what brings the ship free of it.
        const double all = trip.maxTotal + (leastFuel ? kOpenRoom : 0);
        double least[2] = { 0, 0 };
        for (int k = 0; k < 2; k++) if (ends[k].body != trip.centre) least[k] = burns[k].timed(ends[k].push(0));
        mostPush = burns[0].instant(fmax(0.2 * all, all - least[1]));
        mostMiddle = fmax(0.2 * all, all - least[0] - least[1]);
    }

    double periodOf(int planet) const {
        if (planet == trip.centre) return 2 * kPi * sqrt(trip.fromLow * trip.fromLow * trip.fromLow / muSun);   // of the orbit there
        double3 r, v; planets.at(planet, trip.leaveFrom, r, v);
        const double a = 1 / (2 / norm(r) - dot(v, v) / muSun);
        return 2 * kPi * sqrt(a * a * a / muSun);
    }
    double moonPeriod(int k) const { return ends[k].moon ? 2 * kPi * ends[k].R / ends[k].V : 0; }
    // Sine of the angle between w and the orbit plane of the moon of end k at time t.
    double tilt(int k, double t, double3 w) const {
        const ShipState m = this->w.force->body(ends[k].body, t), p = this->w.force->body(ends[k].planet, t);
        return dot(w, unit(cross(m.r - p.r, m.v - p.v))) / fmax(norm(w), 1e-12);
    }

    // ---- One order of slingshots
    struct Order {
        std::vector<int> planets;
        bool viaStart = false, viaEnd = false;   // a moon's trip that first (last) swings by its own planet and pushes there
        int legs() const { return (int)planets.size() - 1; }
    };
    // Unknowns: departure time, v-inf (size, two angles), the push at the start's own planet (viaStart), then per leg its
    // time and when its push comes (part of the leg), per slingshot the closest point and the plane, and the push at the
    // target's own planet (viaEnd).
    // From an orbit around the centre itself: departure time, push, where the orbit's low point is (two angles, the first
    // one from the place of the next body then), and the turn of the flight out of the bodies' plane there; the legs as before.
    struct Range { double lo, hi; bool turns = false; };   // turns: an angle
    // part (0 to 1): which part of the departure window. Around a planet everything comes again within weeks, so every try
    // looks at a few months of the moons. within: for flights no longer than this.
    std::vector<Range> ranges(const Order& o, double part, double within = 1e300) const {
        std::vector<Range> r;
        r.push_back({ trip.leaveFrom, trip.leaveTo });
        if (trip.aroundPlanet()) {
            const double whole = trip.leaveTo - trip.leaveFrom, some = fmin(whole, 2 * longest);
            r[0].lo += part * (whole - some); r[0].hi = r[0].lo + some;
        }
        if (fromCentre) {
            double3 at, v; planets.at(o.planets[1], trip.leaveFrom, at, v);
            const double low = trip.fromLow, least = sqrt(2 * muSun * (1 / low - 1 / (low + 0.9 * norm(at)))) - ends[0].orbitSpeed;
            r.push_back({ fmax(0.0, fmin(least, 0.9 * mostPush)), mostPush });
            r.push_back({ -kPi, kPi, true });
            r.push_back({ -0.5, 0.5 });
            r.push_back({ -0.5, 0.5 });
            addLegs(r, o, within);
            return r;
        }
        const double most = ends[0].moon ? 1.5 * ends[0].speedFor(mostPush) + 3e-3 : ends[0].speedFor(mostPush);
        r.push_back({ 0.02 * most, most });
        r.push_back({ -kPi, kPi, true });
        r.push_back({ -0.6, 0.6 });
        if (o.viaStart) r.push_back({ 0, mostMiddle });
        addLegs(r, o, within);
        return r;
    }
    void addLegs(std::vector<Range>& r, const Order& o, double within) const {
        for (int k = 0; k < o.legs(); k++) {
            const double a = periodOf(o.planets[k]), b = periodOf(o.planets[k + 1]);
            const double half = 0.5 * pow(0.5 * (pow(a, 2.0 / 3) + pow(b, 2.0 / 3)), 1.5);   // the half ellipse between both orbits
            if (o.planets[k] == o.planets[k + 1]) r.push_back({ 0.3 * a, 3.3 * a });
            else if (trip.aroundPlanet()) r.push_back({ 0.08 * half, 3 * half + fmax(a, b) });
            else r.push_back({ fmax(20 * kDay, 0.12 * half), fmin(3 * half, half + 2.5 * kYear) });
            r.back().hi = fmin(r.back().hi, fmax(1.5 * r.back().lo, within));
            r.push_back({ 0.02, 0.98 });
        }
        for (int k = 1; k < o.legs(); k++) {
            const double low = trip.lowestPass(o.planets[k]);
            double high = (o.planets[k] >= 5 ? 60 : 30) * low;
            if (trip.aroundPlanet()) {                     // inside the moon's own field
                double3 at, v; planets.at(o.planets[k], trip.leaveFrom, at, v);
                high = fmax(1.5 * low, fmin(high, 0.4 * norm(at) * cbrt(trip.gm(o.planets[k]) / (3 * muSun))));
            }
            r.push_back({ log(low), log(high) });
            r.push_back({ -kPi, kPi, true });
        }
        if (o.viaEnd) r.push_back({ 0, mostMiddle });
    }
    // The same around one set of unknowns: wide enough to bring a moon to any place on its orbit.
    std::vector<Range> rangesAround(const Order& o, const std::vector<double>& x) const {
        std::vector<Range> r = ranges(o, 0);
        r[0] = { trip.leaveFrom, trip.leaveTo };
        size_t j = 0;
        auto near = [&](double half, bool keepEnds = true) {
            Range& a = r[j]; const double c = x[j++];
            a = { keepEnds ? fmax(a.lo, c - half) : c - half, keepEnds ? fmin(a.hi, c + half) : c + half, false };
        };
        const bool local = trip.aroundPlanet();
        near(local ? 0.1 * shortest : fmax(10 * kDay, 0.55 * moonPeriod(0)));
        near(0.15 * x[1]); near(0.3, false); near(0.15);
        if (fromCentre) near(0.15);
        if (o.viaStart) j++;
        for (int k = 0; k < o.legs(); k++) {
            near(local ? 0.1 * x[j] : fmax(fmax(10 * kDay, 0.03 * x[j]), k == o.legs() - 1 ? 0.55 * moonPeriod(1) : 0));
            near(0.15);
        }
        for (int k = 1; k < o.legs(); k++) { near(0.7); near(0.6, false); }
        return r;
    }

    struct Value { double over = 0, flight = 0; bool operator<(const Value& b) const { return over != b.over ? over < b.over : flight < b.flight; } };

    // Flies one set of unknowns. real: the moons where they are (otherwise at the best place of their orbits).
    // plan (optional, with real): everything about it.
    Value fly(const Order& o, const double* x, bool real, Plan* plan = nullptr) const {
        const int legs = o.legs();
        const double* g = x;
        double t = *g++, wn = *g++, lon = *g++, sl = *g++;
        const double turn0 = fromCentre ? *g++ : 0;
        const double extra0 = o.viaStart ? *g++ : 0;
        const double *leg = g, *pass = g + 2 * legs;
        const double extraN = o.viaEnd ? pass[2 * (legs - 1)] : 0;
        double3 r, v;
        double middle = extra0 + extraN, total = 0;        // total: of the timed burns at both ends, then of all
        Value val;
        auto count = [&](int k, double3 w) {
            const EndPoint e = endPoint(k, fmin(t, trip.latest), w, k ? o.viaEnd : o.viaStart, k ? extraN : extra0, real);
            total += burns[k].timed(e.push);
            val.over += e.bad;
            if (plan) plan->beside[k] = e.bad;
            if (plan) addEnd(*plan, k, t, e, k ? o.viaEnd : o.viaStart);
        };
        if (plan) *plan = Plan{};
        const double cl = sqrt(1 - sl * sl);
        if (fromCentre) {
            double3 next, V;
            planets.at(o.planets[1], fmin(t, trip.latest), next, V);
            const double3 f1 = unit(next - dot(next, pole) * pole), f2 = cross(pole, f1), place = (cl * cos(lon)) * f1 + (cl * sin(lon)) * f2 + sl * pole;
            const double3 east = unit(cross(pole, place)), way = cos(turn0) * east + sin(turn0) * cross(place, east);
            const double low = trip.fromLow, orbitSpeed = ends[0].orbitSpeed;
            r = low * place; v = (orbitSpeed + wn) * way;
            total += burns[0].timed(wn);
            if (plan) { plan->push = wn; plan->nodes.push_back({ trip.from, t, low, place, way, orbitSpeed, orbitSpeed + wn }); }
        } else {
            double3 V;
            planets.at(o.planets[0], t, r, V);
            const double3 f1 = unit(V), f3 = unit(cross(r, V)), f2 = cross(f3, f1);
            const double3 w0 = wn * ((cl * cos(lon)) * f1 + (cl * sin(lon)) * f2 + sl * f3);
            count(0, w0);
            v = V + w0;
        }
        const double t0 = t;
        auto noFlight = [&](double over) {                 // the plan ends here
            val.over += over; val.flight = 1e12;
            if (plan) plan->over = val.over;
            return val;
        };
        for (int k = 0; k < legs; k++) {
            const double T = leg[2 * k], part = leg[2 * k + 1];
            double3 r1, v1, r2, V2, u1, u2;
            if (t + T > trip.latest + 400 * kDay) return noFlight(100 + (t + T - trip.latest) / kYear);
            planets.at(o.planets[k + 1], fmin(t + T, trip.latest), r2, V2);
            if (!keplerStep(r, v, part * T, muSun, r1, v1) || !LambertArc::solve(r1, r2, (1 - part) * T, muSun, pole, u1, u2)) {
                return noFlight(100);
            }
            const double3 dv = u1 - v1, in = u2 - V2;
            middle += norm(dv);
            const double low = !trip.aroundPlanet() ? 0 : (k == 0 && fromCentre ? 0 : tooLow(r, v, r1, v1, part * T)) + tooLow(r1, u1, r2, u2, (1 - part) * T);
            val.over += low;
            if (plan) plan->tooLow += low;
            if (plan) { plan->middleT.push_back(t + part * T); plan->middle.push_back(dv); }
            t += T; r = r2;
            if (k == legs - 1) { count(1, -in); break; }
            const double close = exp(pass[2 * k]), beta = pass[2 * k + 1], mu = trip.gm(o.planets[k + 1]);
            const double w2 = dot(in, in), turn = 2 * asin(1 / (1 + close * w2 / mu));
            const double3 i = (1 / sqrt(w2)) * in, j = unit(cross(i, V2)), c = cross(i, j);
            const double3 out = sqrt(w2) * (cos(turn) * i + sin(turn) * (cos(beta) * j + sin(beta) * c));
            if (plan) {
                const double speed = sqrt(w2 + 2 * mu / close);
                plan->nodes.push_back({ o.planets[k + 1], t, close, unit(in - out), unit(in + out), speed, speed });
            }
            v = V2 + out;
        }
        total += middle;
        val.over += weight * kKms * fmax(0.0, total - trip.maxTotal);
        val.flight = t - t0;
        if (val.flight > trip.maxFlight) val.over += (val.flight - trip.maxFlight) / lateUnit;
        if (t > trip.latest) val.over += (t - trip.latest) / lateUnit;
        if (t < mustEnd) val.over += (mustEnd - t) / lateUnit;
        if (plan) { plan->middleSum = middle; plan->flight = plan->nodes.back().t - plan->nodes.front().t; plan->over = val.over; }
        return val;
    }

    // How far an arc of time T from (r, v) to (r2, v2) goes below the lowest pass of the centre, in parts of that (0: it does not).
    double tooLow(double3 r, double3 v, double3 r2, double3 v2, double T) const {
        const double inverse = 2 / norm(r) - dot(v, v) / muSun;   // 1 / half the long axis
        const bool passes = (dot(r, v) < 0 && dot(r2, v2) > 0) || (inverse > 0 && T * sqrt(muSun * inverse * inverse * inverse) > 2 * kPi);
        if (!passes) return 0;
        const double3 h = cross(r, v);
        const double p = dot(h, h) / muSun, low = p / (1 + sqrt(fmax(0.0, 1 - p * inverse))), least = trip.lowestPass(trip.centre);
        return low < least ? 0.1 + (least - low) / least : 0;
    }

    // The start (k 0) or the target (1), left with v-inf w from its planet at time t (an arrival: the reversed one).
    EndPoint endPoint(int k, double t, double3 w, bool via, double extra, bool real) const {
        const TripEnd& e = ends[k];
        EndPoint o;
        o.bad = 0;
        if (!e.moon) { o.leave = w; o.push = e.push(norm(w)); return o; }
        if (!real) {
            const double wn = norm(w), st = tilt(k, t, w);
            o.push = e.push(via ? e.viaPlanet(wn, st, extra, o.bad) : e.straight(wn, st));
            return o;
        }
        const double back = k ? -1 : 1;                    // flown backwards, a moon goes round the other way
        double3 m, vm;
        auto moonAt = [&](double s) {
            const ShipState M = this->w.force->body(e.body, s), P = this->w.force->body(e.planet, s);
            m = M.r - P.r; vm = back * (M.v - P.v);
        };
        moonAt(t);
        if (!via) {
            double3 v;
            if (!e.straightOut(m, w, v)) { o.bad = 1; o.push = 1; return o; }
            o.leave = v - vm;
        } else {
            const double wn = norm(w); const double3 s = (1 / wn) * w;
            o.out = sqrt(wn * wn + 2 * e.muP / e.lowP); o.in = o.out - extra;
            const double eo = e.lowP * o.out * o.out / e.muP - 1, ei = e.lowP * o.in * o.in / e.muP - 1;
            double nu = 0, vt = 0, vr = 0;
            for (int pass = 0; pass < 3; pass++) {         // the moon's distance depends a little on the time of the fall
                const double R = norm(m), c = (e.lowP * (1 + ei) / R - 1) / ei;
                const double v2 = o.in * o.in - 2 * e.muP / e.lowP + 2 * e.muP / R;
                vt = e.lowP * o.in / R;
                if (!(o.in > 0) || !(ei > 0) || c < -1 || v2 <= vt * vt) { o.bad = 1 + kKms * extra; o.push = 1; return o; }
                nu = acos(fmin(1.0, c)); vr = sqrt(v2 - vt * vt);
                o.fall = fallTime(e.muP, e.lowP, ei, nu);
                moonAt(t - back * o.fall);
            }
            const double3 mu = unit(m);
            const double turn = nu + acos(-1 / eo), apart = acos(fmax(-1.0, fmin(1.0, dot(mu, s))));
            o.bad = fmax(0.0, fabs(apart - (turn > kPi ? 2 * kPi - turn : turn)) - 0.05);   // the solver bends the rest
            double3 n = cross(mu, s);
            n = norm(n) > 1e-4 ? (turn > kPi ? -1.0 : 1.0) * unit(n) : squareTo(s, cross(m, vm));
            o.place = turned(s, n, -acos(-1 / eo)); o.flight = cross(n, o.place);
            const double3 from = turned(o.place, n, -nu);
            o.leave = (-vr) * from + vt * cross(n, from) - vm;
        }
        o.push = e.push(norm(o.leave));
        return o;
    }
    // Time from anomaly nu to the closest point (at distance low) of a conic.
    static double fallTime(double mu, double low, double e, double nu) {
        if (fabs(1 - e) < 1e-7) e = 1 - 1e-7;
        const double a = low / (1 - e), k = tan(0.5 * nu) * sqrt(fabs(1 - e) / (1 + e));
        if (e < 1) { const double E = 2 * atan(k); return sqrt(a * a * a / mu) * (E - e * sin(E)); }
        const double F = 2 * atanh(fmin(k, 1 - 1e-15));
        return sqrt(-a * a * a / mu) * (e * sinh(F) - F);
    }
    // Adds the start or the target to a plan: a node, and with a pass of its own planet that one and the leg between them.
    void addEnd(Plan& p, int k, double t, const EndPoint& e, bool via) const {
        const TripEnd& E = ends[k];
        // The low point of an orbit that is left along the flight with v-inf `leave`: the orbit closest to the plane the
        // planets move in.
        const double wn = norm(e.leave), ecc = 1 + E.low * wn * wn / E.mu;
        const double3 n = squareTo(e.leave, k ? -pole : pole), place = turned(unit(e.leave), n, -acos(-1 / ecc));
        const double3 q = cross(n, place);
        const double fast = E.orbitSpeed + e.push;
        PlanNode own = k ? PlanNode{ E.body, t, E.low, place, -q, fast, E.orbitSpeed } : PlanNode{ E.body, t, E.low, place, q, E.orbitSpeed, fast };
        (k ? p.brake : p.push) = e.push;
        if (!via) { p.nodes.push_back(own); return; }
        own.t += k ? e.fall : -e.fall;
        const PlanNode pass = k ? PlanNode{ E.planet, t, E.lowP, e.place, -e.flight, e.out, e.in } : PlanNode{ E.planet, t, E.lowP, e.place, e.flight, e.in, e.out };
        p.nodes.push_back(k ? pass : own); p.nodes.push_back(k ? own : pass);
        p.middleT.push_back(0.5 * (own.t + t)); p.middle.push_back({ 0, 0, 0 });
    }

    // ---- Search: differential evolution that learns its own step sizes (after Tanabe and Fukunaga's L-SHADE).
    struct Found { Value value{ 1e9, 1e12 }; std::vector<double> x; };
    // within: a flight that takes longer than this counts as too long (it may be less than Trip::maxFlight).
    Found evolve(const Order& o, const std::vector<Range>& R, bool real, int tries, unsigned long long seed, const std::vector<std::vector<double>>& start = {}, double within = 1e300) const {
        auto value = [&](const std::vector<double>& x) {
            Value v = fly(o, x.data(), real);
            if (v.flight > within) v.over += (fmin(v.flight, trip.maxFlight) - within) / lateUnit;
            return v;
        };
        const int D = (int)R.size();
        std::mt19937_64 rng(seed);
        auto uniform = [&] { return (rng() >> 11) * ldexp(1.0, -53); };
        auto normal = [&] { return sqrt(-2 * log(1 - uniform())) * cos(2 * kPi * uniform()); };
        struct One { std::vector<double> x; Value v; };
        const int first = std::min(std::max(12 * D, 40), std::max(40, tries / 25)), last = 6;
        std::vector<One> pop(first), archive;
        for (int i = 0; i < first; i++) {
            pop[i].x.resize(D);
            if (i < (int)start.size()) pop[i].x = start[i];
            else for (int j = 0; j < D; j++) pop[i].x[j] = R[j].lo + uniform() * (R[j].hi - R[j].lo);
            pop[i].v = value(pop[i].x);
        }
        constexpr int H = 6;
        double memF[H], memC[H];
        std::fill(memF, memF + H, 0.5); std::fill(memC, memC + H, 0.6);
        int used = first, slot = 0;
        auto byValue = [](const One& a, const One& b) { return a.v < b.v; };
        std::sort(pop.begin(), pop.end(), byValue);
        std::vector<One> next;
        while (used < tries) {
            const int n = (int)pop.size(), top = std::max(2, (int)(0.11 * n));
            double sF = 0, sF2 = 0, sC = 0, sC2 = 0; int won = 0;
            next = pop;
            for (int i = 0; i < n && used < tries; i++, used++) {
                const int m = (int)(uniform() * H);
                double F; do F = memF[m] + 0.1 * tan(kPi * (uniform() - 0.5)); while (F <= 0);
                F = fmin(F, 1.0);
                const double CR = fmin(1.0, fmax(0.0, memC[m] + 0.1 * normal()));
                const One& best = pop[(int)(uniform() * top)];
                int a; do a = (int)(uniform() * n); while (a == i);
                int b; do b = (int)(uniform() * (n + archive.size())); while (b == i || b == a);
                const std::vector<double> &xa = pop[a].x, &xb = b < n ? pop[b].x : archive[b - n].x, &xi = pop[i].x;
                One c; c.x = xi;
                const int sure = (int)(uniform() * D);
                for (int j = 0; j < D; j++) {
                    if (j != sure && uniform() >= CR) continue;
                    const double span = R[j].hi - R[j].lo;
                    auto diff = [&](double p, double q) { double d = p - q; if (R[j].turns) d -= span * round(d / span); return d; };
                    double y = xi[j] + F * diff(best.x[j], xi[j]) + F * diff(xa[j], xb[j]);
                    if (R[j].turns) { if (y < R[j].lo) y += span; if (y > R[j].hi) y -= span; }
                    if (y < R[j].lo) y = 0.5 * (R[j].lo + xi[j]);
                    if (y > R[j].hi) y = 0.5 * (R[j].hi + xi[j]);
                    c.x[j] = y;
                }
                c.v = value(c.x);
                if (pop[i].v < c.v) continue;
                if (c.v < pop[i].v) {
                    archive.push_back(pop[i]);
                    sF += F; sF2 += F * F; sC += CR; sC2 += CR * CR; won++;
                }
                next[i] = std::move(c);
            }
            pop.swap(next);
            if (won) { memF[slot] = sF2 / sF; memC[slot] = sC > 0 ? sC2 / sC : 0; slot = (slot + 1) % H; }
            std::sort(pop.begin(), pop.end(), byValue);
            const int size = std::max(last, (int)lround(first + (double)(last - first) * used / tries));
            if ((int)pop.size() > size) pop.resize(size);
            while ((int)archive.size() > 2 * size) { const int k = (int)(uniform() * archive.size()); std::swap(archive[k], archive.back()); archive.pop_back(); }
        }
        return { pop[0].v, pop[0].x };
    }

    // ---- Every order of slingshots that could make sense: outwards first any planets inside the asteroid belt, then outer
    // ones on the way, each farther out than the last; inwards the same from its end.
    std::vector<Order> orders() const {
        std::vector<Order> out;
        const int a = ends[0].planet, b = ends[1].planet, nearer = std::min(a, b), farther = std::max(a, b);
        const int kLastInner = trip.aroundPlanet() ? NUM_BODIES : 4;   // (moons come in any order, like the planets inside the asteroid belt)
        std::vector<int> seq;
        auto allowed = [&](int p) { return std::find(trip.passBodies.begin(), trip.passBodies.end(), p) != trip.passBodies.end(); };
        const int viaStart = ends[0].moon && allowed(a), viaEnd = ends[1].moon && allowed(b);
        auto close = [&] {
            for (int s = 0; s <= viaStart; s++) for (int e = 0; e <= viaEnd; e++) {
                const int passes = (int)seq.size() + s + e;
                if (passes < trip.minPasses || passes > trip.maxPasses) continue;
                Order o; o.planets = seq; o.viaStart = s == 1; o.viaEnd = e == 1;
                if (a > b) std::reverse(o.planets.begin(), o.planets.end());
                o.planets.insert(o.planets.begin(), a); o.planets.push_back(b);
                out.push_back(o);
            }
        };
        auto grow = [&](auto&& self, int left) -> void {
            close();
            if (left == 0) return;
            const int last = seq.empty() ? nearer : seq.back();
            for (int p : trip.passBodies) {
                if (p <= kLastInner ? last > kLastInner : p <= last || p >= farther) continue;
                seq.push_back(p); self(self, left - 1); seq.pop_back();
            }
        };
        grow(grow, trip.maxPasses);
        return out;
    }
};

RoutePlanner::RoutePlanner(const World& w, const Trip& trip, bool leastFuel) : impl(new Impl(w, trip, leastFuel)) {}
RoutePlanner::~RoutePlanner() {}

std::vector<Plan> RoutePlanner::search(int keep, double effort, route::Log& log) const {
    const Impl& P = *impl;
    const auto clock = [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    const double start = clock();
    using Found = Impl::Found;
    struct Entry { Impl::Order order; std::vector<Found> best; };   // the best first, each at another time
    std::vector<Entry> all;
    for (auto& o : P.orders()) all.push_back({ o, { Found{} } });
    if (all.empty()) return {};
    auto better = [](const Entry& a, const Entry& b) { return a.best[0].value < b.best[0].value; };
    constexpr int kEach = 3;
    const double other = P.trip.aroundPlanet() ? 0.4 * P.shortest : 20 * kDay;   // plans this far apart are two
    auto add = [&](Entry& e, const Found& f) {
        if (f.x.empty()) return;
        for (Found& g : e.best) if (!g.x.empty() && fabs(g.x[0] - f.x[0]) < other && fabs(g.value.flight - f.value.flight) < other) {
            if (f.value < g.value) g = f;
            std::sort(e.best.begin(), e.best.end(), [](const Found& a, const Found& b) { return a.value < b.value; });
            return;
        }
        e.best.push_back(f);
        std::sort(e.best.begin(), e.best.end(), [](const Found& a, const Found& b) { return a.value < b.value; });
        if ((int)e.best.size() > kEach) e.best.resize(kEach);
    };
    // One round: so many runs for each of the first n orders. Left to itself, a run settles on whatever route is easy to
    // find within the limits, mostly a long one. So once there is a route, every second run (or every one) looks only for
    // shorter flights: from 0.3 times the best one's up to as long.
    unsigned long long seed = 1;
    auto round = [&](int most, int perOrder, int tries, bool onlyShorter) {
        const int n = std::min(most, (int)all.size()), runs = std::max(1, (int)lround(perOrder * effort));
        const Impl::Value best = all[0].best[0].value;
        std::vector<Found> got((size_t)n * runs);
        const unsigned long long base = seed; seed += got.size();
        parallelFor((int)got.size(), [&](int k) {
            const Impl::Order& o = all[k / runs].order;
            const int i = k % runs;
            const double part = (i + 0.5) / runs, spread = 0.618034 * (i + 1) - floor(0.618034 * (i + 1));   // (spread: 0 to 1, evenly, not in step with part)
            const bool shorter = best.over <= 0 && (onlyShorter || i % 2);
            const double within = shorter ? (0.3 + 0.7 * spread) * best.flight : 1e300;
            got[k] = P.evolve(o, P.ranges(o, part, within), false, tries, base + k, {}, within);
            if (shorter) got[k].value = P.fly(o, got[k].x.data(), false);
        });
        for (size_t k = 0; k < got.size(); k++) add(all[k / runs], got[k]);
        std::sort(all.begin(), all.end(), better);
        log("  %d orders of slingshots, %d x %d tries each: %.1f s\n", n, runs, tries, clock() - start);
    };
    // Every order gets a short search, the better part of them longer ones. Then only for shorter flights, as long as that helps.
    round(1 << 30, 4, 12000, false);
    round(40, 8, 40000, false);
    round(16, 32, 40000, false);
    for (int again = 0; again < 3 && all[0].best[0].value.over <= 0; again++) {
        const double was = all[0].best[0].value.flight;
        round(16, 8, 40000, true);
        if (all[0].best[0].value.flight > 0.99 * was) break;
    }
    // The best of them again, with the moons where they really are.
    const int n = std::min((int)all.size(), 2 * keep), runs = std::max(2, (int)lround(4 * effort));
    std::vector<Found> got((size_t)n * kEach * runs);
    parallelFor((int)got.size(), [&](int k) {
        const Entry& e = all[k / (kEach * runs)];
        const int i = k / runs % kEach;
        if (i < (int)e.best.size() && !e.best[i].x.empty())
            got[k] = P.evolve(e.order, P.rangesAround(e.order, e.best[i].x), true, 30000, seed + k, { e.best[i].x });
    });
    for (int k = 0; k < n; k++) all[k].best.clear();
    for (size_t k = 0; k < got.size(); k++) add(all[k / (kEach * runs)], got[k]);
    std::vector<std::pair<Impl::Value, Plan>> plans;
    for (int k = 0; k < n; k++) for (const Found& f : all[k].best) {
        Plan p;
        P.fly(all[k].order, f.x.data(), true, &p);
        plans.push_back({ f.value, std::move(p) });
    }
    std::stable_sort(plans.begin(), plans.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    log("  the best %d orders with the moons where they are: %.1f s\n", n, clock() - start);
    std::vector<Plan> out;
    for (auto& p : plans) { if (P.backward) turnRound(p.second); out.push_back(std::move(p.second)); }
    return out;
}

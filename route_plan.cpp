#include "route_plan.h"
#include "parallel.h"
#include "text.h"
#include "two_body.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <random>

using titan::World;

namespace {

constexpr double kDay = 86400, kYear = 365.25 * kDay, kKms = 1e3;   // Mm/s times kKms: km/s
const double3 kNorth = { 0, 1, 0 };                                  // of the ecliptic

// The planets around the Sun, one state a day.
class PlanetTable {
public:
    explicit PlanetTable(const World& w) {
        const double end = (w.eph.numFrames - 1) * w.eph.dt;
        n = std::max(2, (int)floor(end / kDay) + 1);
        rows.resize((size_t)(kLastPlanet + 1) * n);
        parallelFor(n, [&](int i) {
            const ShipState S = w.force->body(kSunId, i * kDay);
            for (int p = kFirstPlanet; p <= kLastPlanet; p++) {
                const ShipState B = w.force->body(p, i * kDay);
                rows[(size_t)p * n + i] = { B.r - S.r, B.v - S.v };
            }
        });
    }
    void at(int planet, double t, double3& r, double3& v) const {
        const double x = t / kDay;
        const int i = std::min(std::max((int)x, 0), n - 2);
        const Row &a = rows[(size_t)planet * n + i], &b = rows[(size_t)planet * n + i + 1];
        const double u = x - i, u2 = u * u, u3 = u2 * u, h = kDay;
        r = (2 * u3 - 3 * u2 + 1) * a.r + ((u3 - 2 * u2 + u) * h) * a.v + (3 * u2 - 2 * u3) * b.r + ((u3 - u2) * h) * b.v;
        v = ((6 * u2 - 6 * u) / h) * (a.r - b.r) + (3 * u2 - 4 * u + 1) * a.v + (3 * u2 - 2 * u) * b.v;
    }
private:
    struct Row { double3 r, v; };
    int n;
    std::vector<Row> rows;
};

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

// The start or the target in one plan, with a moon where it really is. Worked out as a departure; an arrival is one flown
// backwards.
struct EndPoint {
    double push = 1, bad = 1;              // from the orbit; how far the geometry is from possible (0: possible)
    double3 leave{};                       // v-inf from the body itself
    // On the way over the moon's own planet: the pass, and the time between the moon and it.
    double fall = 0, in = 0, out = 0;      // speeds at the pass, before and after the push there
    double3 place{}, flight{};
};

double3 turned(double3 v, double3 axis, double a) { return titan::rotateAbout(v, axis, a); }
// The part of `up` square to v, as a direction (any one if they are parallel).
double3 squareTo(double3 v, double3 up) {
    const double3 s = unit(v), a = up - dot(up, s) * s;
    if (norm(a) > 1e-6) return unit(a);
    double3 e1, e2; titan::perp(s, e1, e2);
    return e1;
}

}  // namespace

InstantLimits instantLimits(const Trip& t) {
    // From the low point of an elliptic orbit the loss is a little smaller than from a circular one: taken as the same.
    return { titan::instantPush(t.gm(t.from), t.fromLow, t.maxPush, t.acc), t.maxMiddle, titan::instantPush(t.gm(t.to), t.toLow, t.maxBrake, t.acc) };
}

std::string Plan::name() const {
    std::string s;
    for (const PlanNode& n : nodes) s += (s.empty() ? "" : ", ") + std::string(kBodyNames[n.body]);
    return s;
}

struct RoutePlanner::Impl {
    const World& w;
    const Trip& trip;
    PlanetTable planets;
    InstantLimits lim, reach;              // reach: how large a push is tried
    InstantLimits weight{ 1, 1, 1 };       // of what is over each limit: little for the one that may be broken
    double muSun;
    TripEnd ends[2];                       // start, target

    Impl(const World& w, const Trip& t, Spare spare) : w(w), trip(t), planets(w), lim(instantLimits(t)), reach(lim), muSun(t.gm(kSunId)) {
        if (spare != Spare::NONE) {
            double InstantLimits::*one = spare == Spare::PUSH ? &InstantLimits::push : spare == Spare::MIDDLE ? &InstantLimits::middle : &InstantLimits::brake;
            weight.*one = 0.1; reach.*one += kSpareRoom;
        }
        for (int k = 0; k < 2; k++) {
            TripEnd& e = ends[k];
            e.body = k ? t.to : t.from; e.planet = planetOf(e.body); e.moon = isMoon(e.body);
            e.mu = t.gm(e.body); e.low = k ? t.toLow : t.fromLow; e.orbitSpeed = k ? t.targetSpeed() : t.startSpeed();
            if (!e.moon) continue;
            e.muP = t.gm(e.planet); e.lowP = t.lowestPass(e.planet);
            const ShipState m = w.force->body(e.body, t.leaveFrom), p = w.force->body(e.planet, t.leaveFrom);
            const double r = norm(m.r - p.r), v2 = dot(m.v - p.v, m.v - p.v);
            e.R = 1 / (2 / r - v2 / (e.muP + e.mu)); e.V = sqrt((e.muP + e.mu) / e.R);   // as if on a circle
            e.makeTable();
        }
    }

    double periodOf(int planet) const {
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
    struct Range { double lo, hi; bool turns = false; };   // turns: an angle
    std::vector<Range> ranges(const Order& o) const {
        std::vector<Range> r;
        r.push_back({ trip.leaveFrom, trip.leaveTo });
        const double most = ends[0].moon ? 1.5 * ends[0].speedFor(reach.push) + 3e-3 : ends[0].speedFor(reach.push);
        r.push_back({ 0.02 * most, most });
        r.push_back({ -kPi, kPi, true });
        r.push_back({ -0.6, 0.6 });
        if (o.viaStart) r.push_back({ 0, reach.middle });
        for (int k = 0; k < o.legs(); k++) {
            const double a = periodOf(o.planets[k]), b = periodOf(o.planets[k + 1]);
            const double half = 0.5 * pow(0.5 * (pow(a, 2.0 / 3) + pow(b, 2.0 / 3)), 1.5);   // the half ellipse between both orbits
            if (o.planets[k] == o.planets[k + 1]) r.push_back({ 0.3 * a, 3.3 * a });
            else r.push_back({ fmax(20 * kDay, 0.12 * half), fmin(3 * half, half + 2.5 * kYear) });
            r.push_back({ 0.02, 0.98 });
        }
        for (int k = 1; k < o.legs(); k++) {
            const double low = trip.lowestPass(o.planets[k]);
            r.push_back({ log(low), log((o.planets[k] >= 5 ? 60 : 30) * low) });
            r.push_back({ -kPi, kPi, true });
        }
        if (o.viaEnd) r.push_back({ 0, reach.middle });
        return r;
    }
    // The same around one set of unknowns: wide enough to bring a moon to any place on its orbit.
    std::vector<Range> rangesAround(const Order& o, const std::vector<double>& x) const {
        std::vector<Range> r = ranges(o);
        size_t j = 0;
        auto near = [&](double half, bool keepEnds = true) {
            Range& a = r[j]; const double c = x[j++];
            a = { keepEnds ? fmax(a.lo, c - half) : c - half, keepEnds ? fmin(a.hi, c + half) : c + half, false };
        };
        near(fmax(10 * kDay, 0.55 * moonPeriod(0)));
        near(0.15 * x[1]); near(0.3, false); near(0.15);
        if (o.viaStart) j++;
        for (int k = 0; k < o.legs(); k++) {
            near(fmax(fmax(10 * kDay, 0.03 * x[j]), k == o.legs() - 1 ? 0.55 * moonPeriod(1) : 0));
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
        const double extra0 = o.viaStart ? *g++ : 0;
        const double *leg = g, *pass = g + 2 * legs;
        const double extraN = o.viaEnd ? pass[2 * (legs - 1)] : 0;
        double3 r, V;
        planets.at(o.planets[0], t, r, V);
        const double3 f1 = unit(V), f3 = unit(cross(r, V)), f2 = cross(f3, f1);
        const double cl = sqrt(1 - sl * sl);
        const double3 w0 = wn * ((cl * cos(lon)) * f1 + (cl * sin(lon)) * f2 + sl * f3);
        double middle = extra0 + extraN;
        Value val;
        auto count = [&](int k, double3 w) {
            const EndPoint e = endPoint(k, fmin(t, trip.latest), w, k ? o.viaEnd : o.viaStart, k ? extraN : extra0, real);
            val.over += (k ? weight.brake : weight.push) * kKms * fmax(0.0, e.push - (k ? lim.brake : lim.push)) + e.bad;
            if (plan) addEnd(*plan, k, t, e, k ? o.viaEnd : o.viaStart);
        };
        if (plan) *plan = Plan{};
        count(0, w0);
        const double t0 = t;
        double3 v = V + w0;
        for (int k = 0; k < legs; k++) {
            const double T = leg[2 * k], part = leg[2 * k + 1];
            double3 r1, v1, r2, V2, u1, u2;
            if (t + T > trip.latest + 400 * kDay) { val.over += 100 + (t + T - trip.latest) / kYear; val.flight = 1e12; return val; }
            planets.at(o.planets[k + 1], fmin(t + T, trip.latest), r2, V2);
            if (!keplerStep(r, v, part * T, muSun, r1, v1) || !LambertArc::solve(r1, r2, (1 - part) * T, muSun, kNorth, u1, u2)) {
                val.over += 100; val.flight = 1e12; return val;
            }
            const double3 dv = u1 - v1, in = u2 - V2;
            middle += norm(dv);
            if (plan) { plan->middleT.push_back(t + part * T); plan->middle.push_back(dv); }
            t += T; r = r2;
            if (k == legs - 1) { count(1, -in); break; }
            const double low = exp(pass[2 * k]), beta = pass[2 * k + 1], mu = trip.gm(o.planets[k + 1]);
            const double w2 = dot(in, in), turn = 2 * asin(1 / (1 + low * w2 / mu));
            const double3 i = (1 / sqrt(w2)) * in, j = unit(cross(i, V2)), c = cross(i, j);
            const double3 out = sqrt(w2) * (cos(turn) * i + sin(turn) * (cos(beta) * j + sin(beta) * c));
            if (plan) {
                const double speed = sqrt(w2 + 2 * mu / low);
                plan->nodes.push_back({ o.planets[k + 1], t, low, unit(in - out), unit(in + out), speed, speed });
            }
            v = V2 + out;
        }
        val.over += weight.middle * kKms * fmax(0.0, middle - lim.middle);
        val.flight = t - t0;
        if (val.flight > trip.maxFlight) val.over += (val.flight - trip.maxFlight) / kYear;
        if (t > trip.latest) val.over += (t - trip.latest) / kYear;
        if (plan) { plan->middleSum = middle; plan->flight = plan->nodes.back().t - plan->nodes.front().t; plan->over = val.over; }
        return val;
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
        const double3 n = squareTo(e.leave, k ? -kNorth : kNorth), place = turned(unit(e.leave), n, -acos(-1 / ecc));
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
    Found evolve(const Order& o, const std::vector<Range>& R, bool real, int tries, unsigned long long seed, const std::vector<std::vector<double>>& start = {}) const {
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
            pop[i].v = fly(o, pop[i].x.data(), real);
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
                c.v = fly(o, c.x.data(), real);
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
        constexpr int kLastInner = 4;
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

RoutePlanner::RoutePlanner(const World& w, const Trip& trip, Spare spare) : impl(new Impl(w, trip, spare)) {}
RoutePlanner::~RoutePlanner() {}

std::vector<Plan> RoutePlanner::search(int keep, double effort, titan::Log& log) const {
    const Impl& P = *impl;
    const auto clock = [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    const double start = clock();
    using Found = Impl::Found;
    struct Entry { Impl::Order order; std::vector<Found> best; };   // the best first, each at another time
    std::vector<Entry> all;
    for (auto& o : P.orders()) all.push_back({ o, { Found{} } });
    auto better = [](const Entry& a, const Entry& b) { return a.best[0].value < b.best[0].value; };
    constexpr int kEach = 3;
    auto add = [&](Entry& e, const Found& f) {
        if (f.x.empty()) return;
        for (Found& g : e.best) if (!g.x.empty() && fabs(g.x[0] - f.x[0]) < 20 * kDay && fabs(g.value.flight - f.value.flight) < 20 * kDay) {
            if (f.value < g.value) g = f;
            std::sort(e.best.begin(), e.best.end(), [](const Found& a, const Found& b) { return a.value < b.value; });
            return;
        }
        e.best.push_back(f);
        std::sort(e.best.begin(), e.best.end(), [](const Found& a, const Found& b) { return a.value < b.value; });
        if ((int)e.best.size() > kEach) e.best.resize(kEach);
    };
    // Rounds: every order gets a short search, the better part of them longer ones.
    struct Round { int orders, runs, tries; };
    const Round rounds[] = { { 1 << 30, 4, 12000 }, { 40, 8, 40000 }, { 16, 24, 80000 } };
    unsigned long long seed = 1;
    for (const Round& r : rounds) {
        const int n = std::min(r.orders, (int)all.size()), runs = std::max(1, (int)lround(r.runs * effort));
        std::vector<Found> got((size_t)n * runs);
        const unsigned long long base = seed; seed += got.size();
        parallelFor((int)got.size(), [&](int k) {
            const Entry& e = all[k / runs];
            got[k] = P.evolve(e.order, P.ranges(e.order), false, r.tries, base + k);
        });
        for (size_t k = 0; k < got.size(); k++) add(all[k / runs], got[k]);
        std::sort(all.begin(), all.end(), better);
        log("  %d orders of slingshots, %d x %d tries each: %.1f s\n", n, runs, r.tries, clock() - start);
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
    for (auto& p : plans) out.push_back(std::move(p.second));
    return out;
}

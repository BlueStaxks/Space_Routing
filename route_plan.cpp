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

    // The velocity at distance R in direction m (unit) from which a body leaves the planet for good with v-inf w,
    // straight out (Battin); false if that conic goes through the planet.
    bool straightOut(double3 m, double3 w, double3& v) const {
        const double wn = norm(w); const double3 s = (1 / wn) * w;
        const double c = dot(m, s);
        if (1 + c < 1e-6) return false;
        const double D = sqrt(muP / (R * (1 + c)) + 0.25 * wn * wn);
        v = (D + 0.5 * wn) * s + (D - 0.5 * wn) * m;
        if (dot(v, m) < 0) {
            const double3 h = cross(R * m, v);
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
                return straightOut(m, out, v) ? norm(v - V * make_double3(-m.y, m.x, 0)) : 1.0;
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

}  // namespace

InstantLimits instantLimits(const Trip& t) {
    // From the low point of an elliptic orbit the loss is a little smaller than from a circular one: taken as the same.
    return { titan::instantPush(t.gm(t.from), t.fromLow, t.maxPush, t.acc), t.maxMiddle, titan::instantPush(t.gm(t.to), t.toLow, t.maxBrake, t.acc) };
}

std::string Plan::name() const {
    std::string s;
    for (const PlanNode& n : nodes) s += (s.empty() ? "" : ", ") + std::string(kBodyNames[n.planet]);
    return s;
}

struct RoutePlanner::Impl {
    const World& w;
    const Trip& trip;
    PlanetTable planets;
    InstantLimits lim;
    double muSun;
    TripEnd ends[2];                       // start, target

    Impl(const World& w, const Trip& t) : w(w), trip(t), planets(w), lim(instantLimits(t)), muSun(t.gm(kSunId)) {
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
    // Sine of the angle between w and the orbit plane of the moon of end k at time t.
    double tilt(int k, double t, double3 w) const {
        const ShipState m = this->w.force->body(ends[k].body, t), p = this->w.force->body(ends[k].planet, t);
        return dot(w, unit(cross(m.r - p.r, m.v - p.v))) / fmax(norm(w), 1e-12);
    }

    // ---- One order of slingshots
    struct Order { std::vector<int> planets; bool viaStart = false, viaEnd = false; int legs() const { return (int)planets.size() - 1; } };
    // Unknowns: departure time, v-inf (size, two angles), the push at the start's own planet (viaStart), then per leg its
    // time and when its push comes (part of the leg), per slingshot the closest point and the plane, and the push at the
    // target's own planet (viaEnd).
    struct Range { double lo, hi; bool turns = false; };   // turns: an angle
    std::vector<Range> ranges(const Order& o) const {
        std::vector<Range> r;
        r.push_back({ trip.leaveFrom, trip.leaveTo });
        const double most = ends[0].moon ? 1.5 * ends[0].speedFor(lim.push) + 3e-3 : ends[0].speedFor(lim.push);
        r.push_back({ 0.02 * most, most });
        r.push_back({ -kPi, kPi, true });
        r.push_back({ -0.6, 0.6 });
        if (o.viaStart) r.push_back({ 0, lim.middle });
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
        if (o.viaEnd) r.push_back({ 0, lim.middle });
        return r;
    }

    struct Value { double over = 0, flight = 0; bool operator<(const Value& b) const { return over != b.over ? over < b.over : flight < b.flight; } };

    // Flies one set of unknowns. plan (optional): everything about it.
    Value fly(const Order& o, const double* x, Plan* plan = nullptr) const {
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
        double bad = 0, push = endPush(0, t, w0, o.viaStart, extra0, bad), middle = extra0 + extraN;
        Value val;
        val.over = kKms * fmax(0.0, push - lim.push) + bad;
        if (plan) {
            *plan = Plan{}; plan->viaStart = o.viaStart; plan->viaEnd = o.viaEnd; plan->push = push;
            plan->nodes.resize(legs + 1); plan->nodes[0] = { o.planets[0], t, {}, w0, o.viaStart ? ends[0].lowP : 0, extra0 };
        }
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
            if (k == legs - 1) {
                const double brake = endPush(1, t, -in, o.viaEnd, extraN, bad);
                val.over += kKms * fmax(0.0, brake - lim.brake) + bad;
                if (plan) { plan->brake = brake; plan->nodes[k + 1] = { o.planets[k + 1], t, in, {}, o.viaEnd ? ends[1].lowP : 0, extraN }; }
                break;
            }
            const double low = exp(pass[2 * k]), beta = pass[2 * k + 1], mu = trip.gm(o.planets[k + 1]);
            const double w2 = dot(in, in), turn = 2 * asin(1 / (1 + low * w2 / mu));
            const double3 i = (1 / sqrt(w2)) * in, j = unit(cross(i, V2)), c = cross(i, j);
            const double3 out = sqrt(w2) * (cos(turn) * i + sin(turn) * (cos(beta) * j + sin(beta) * c));
            if (plan) plan->nodes[k + 1] = { o.planets[k + 1], t, in, out, low, 0 };
            v = V2 + out;
        }
        val.over += kKms * fmax(0.0, middle - lim.middle);
        val.flight = t - t0;
        if (val.flight > trip.maxFlight) val.over += (val.flight - trip.maxFlight) / kYear;
        if (t > trip.latest) val.over += (t - trip.latest) / kYear;
        if (plan) { plan->middleSum = middle; plan->flight = val.flight; plan->over = val.over; }
        return val;
    }
    // Instant push at an end for v-inf w from its planet (an arrival: the reversed one). bad is set, not added.
    double endPush(int k, double t, double3 w3, bool via, double extra, double& bad) const {
        const TripEnd& e = ends[k];
        bad = 0;
        if (!e.moon) return e.push(norm(w3));
        const double wn = norm(w3), st = tilt(k, fmin(t, trip.latest), w3);
        return e.push(via ? e.viaPlanet(wn, st, extra, bad) : e.straight(wn, st));
    }

    // ---- Search: differential evolution that learns its own step sizes (after Tanabe and Fukunaga's L-SHADE).
    struct Found { Value value; std::vector<double> x; };
    Found evolve(const Order& o, int tries, unsigned long long seed, const std::vector<std::vector<double>>& start = {}) const {
        const std::vector<Range> R = ranges(o);
        const int D = (int)R.size();
        std::mt19937_64 rng(seed);
        auto uniform = [&] { return (rng() >> 11) * 0x1.0p-53; };
        auto normal = [&] { return sqrt(-2 * log(1 - uniform())) * cos(2 * kPi * uniform()); };
        struct One { std::vector<double> x; Value v; };
        const int first = std::min(std::max(12 * D, 40), std::max(40, tries / 25)), last = 6;
        std::vector<One> pop(first), archive;
        for (int i = 0; i < first; i++) {
            pop[i].x.resize(D);
            if (i < (int)start.size()) pop[i].x = start[i];
            else for (int j = 0; j < D; j++) pop[i].x[j] = R[j].lo + uniform() * (R[j].hi - R[j].lo);
            pop[i].v = fly(o, pop[i].x.data());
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
                c.v = fly(o, c.x.data());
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

    // ---- Every order of slingshots that could make sense
    std::vector<Order> orders() const {
        std::vector<Order> out;
        std::vector<int> seq{ ends[0].planet };
        auto close = [&] {
            for (int s = 0; s <= (ends[0].moon ? 1 : 0); s++) for (int e = 0; e <= (ends[1].moon ? 1 : 0); e++) {
                Order o; o.planets = seq; o.planets.push_back(ends[1].planet); o.viaStart = s == 1; o.viaEnd = e == 1;
                out.push_back(o);
            }
        };
        auto grow = [&](auto&& self, int left) -> void {
            close();
            if (left == 0) return;
            for (int p : trip.passBodies) { seq.push_back(p); self(self, left - 1); seq.pop_back(); }
        };
        grow(grow, trip.maxPasses);
        return out;
    }
};

RoutePlanner::RoutePlanner(const World& w, const Trip& trip) : impl(new Impl(w, trip)) {}
RoutePlanner::~RoutePlanner() {}

std::vector<Plan> RoutePlanner::search(int keep, double effort, titan::Log& log) const {
    const Impl& P = *impl;
    const auto clock = [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    const double start = clock();
    struct Entry { Impl::Order order; Impl::Found best; };
    std::vector<Entry> all;
    for (auto& o : P.orders()) all.push_back({ o, { { 1e9, 1e12 }, {} } });
    // Rounds: every order gets a short search, the better part of them longer ones.
    struct Round { int orders, runs, tries; };
    const Round rounds[] = { { 1 << 30, 2, 15000 }, { 60, 4, 40000 }, { 24, 8, 80000 }, { 8, 12, 200000 } };
    auto better = [](const Entry& a, const Entry& b) { return a.best.value < b.best.value; };
    unsigned long long seed = 1;
    for (const Round& r : rounds) {
        const int n = std::min(r.orders, (int)all.size()), runs = std::max(1, (int)lround(r.runs * effort));
        std::vector<Impl::Found> got((size_t)n * runs);
        const unsigned long long base = seed; seed += got.size();
        parallelFor((int)got.size(), [&](int k) {
            const Entry& e = all[k / runs];
            got[k] = P.evolve(e.order, r.tries, base + k);
        });
        for (size_t k = 0; k < got.size(); k++) if (got[k].value < all[k / runs].best.value) all[k / runs].best = got[k];
        std::sort(all.begin(), all.end(), better);
        log("  %d orders of slingshots, %d x %d tries each, %.1f s\n", n, runs, r.tries, clock() - start);
    }
    std::vector<Plan> plans;
    for (const Entry& e : all) {
        if ((int)plans.size() >= keep) break;
        Plan p;
        P.fly(e.order, e.best.x.data(), &p);
        p.genes = e.best.x;
        plans.push_back(std::move(p));
    }
    return plans;
}

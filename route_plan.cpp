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
constexpr double kSpare = 30e-6;                                     // Mm/s (Plan::instead)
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

// The least of 1/2 x'Mx + g'x (M positive definite) where lo <= x <= hi and every row a'x <= b holds, after Goldfarb and
// Idnani: from the least without limits, the limits that are broken are taken in one after another. Rows can be added after a
// solution, which then goes on from there.
class LimitedLeast {
    // Four sums side by side: the processor adds them at the same time.
    static double inner(const double* a, const double* b, int n) {
        double s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        int j = 0;
        for (; j + 4 <= n; j += 4) { s0 += a[j] * b[j]; s1 += a[j + 1] * b[j + 1]; s2 += a[j + 2] * b[j + 2]; s3 += a[j + 3] * b[j + 3]; }
        for (; j < n; j++) s0 += a[j] * b[j];
        return (s0 + s1) + (s2 + s3);
    }
public:
    std::vector<double> x;
    std::vector<double> rows, limit;                       // n numbers a row
    bool start(int size, const std::vector<double>& M, const std::vector<double>& g, const std::vector<double>& low, const std::vector<double>& high) {
        n = size; lo = low; hi = high; rows.clear(); limit.clear(); held.clear(); u.clear();
        std::vector<double> L = M;
        for (int i = 0; i < n; i++) {
            double* Li = &L[(size_t)i * n];
            for (int j = 0; j <= i; j++) {
                const double* Lj = &L[(size_t)j * n];
                double s = Li[j]; for (int k = 0; k < j; k++) s -= Li[k] * Lj[k];
                if (j < i) Li[j] = s / Lj[j]; else { if (!(s > 0)) return false; Li[i] = sqrt(s); }
            }
        }
        // J = L^-T, by columns: column c is row c of L^-1.
        J.assign((size_t)n * n, 0.0);
        for (int c = 0; c < n; c++) {                      // column c of L^-1
            for (int i = c; i < n; i++) {
                double s = i == c; for (int k = c; k < i; k++) s -= L[(size_t)i * n + k] * J[(size_t)k * n + c];
                J[(size_t)i * n + c] = s / L[(size_t)i * n + i];
            }
        }
        x.assign(n, 0.0);
        for (int c = 0; c < n; c++) { double s = 0; for (int i = 0; i <= c; i++) s += J[(size_t)c * n + i] * g[i]; for (int i = 0; i <= c; i++) x[i] -= s * J[(size_t)c * n + i]; }
        R.assign((size_t)n * n, 0.0);
        d.resize(n); z.resize(n); r.resize(n);
        return true;
    }
    double* row(double b) { rows.resize(rows.size() + n, 0.0); limit.push_back(b); return &rows[rows.size() - n]; }
    // Limits are numbered: the rows, then for every x its upper and its lower end.
    bool solve() {
        for (int tries = 0; tries < 40 * n; tries++) {
            const int m = (int)limit.size();
            int p = -1; double worst = 0;
            auto look = [&](int i, double over, double size) {
                if (over <= 1e-10 * (1 + size) || over <= worst) return;
                for (int h : held) if (h == i) return;
                worst = over; p = i;
            };
            for (int i = 0; i < m; i++) { look(i, inner(&rows[(size_t)i * n], x.data(), n) - limit[i], fabs(limit[i])); }
            for (int j = 0; j < n; j++) { look(m + 2 * j, x[j] - hi[j], fabs(hi[j])); look(m + 2 * j + 1, lo[j] - x[j], fabs(lo[j])); }
            if (p < 0) return true;
            double up = 0, over = worst;
            for (;;) {
                // The limit's direction n = -a, so that n'x may not fall below -b.
                const int k = (int)held.size();
                double left = 0, all = 0;
                for (int c = 0; c < n; c++) {
                    const double* Jc = &J[(size_t)c * n];
                    double s = 0;
                    if (p < m) s = -inner(&rows[(size_t)p * n], Jc, n);
                    else s = (p - m) % 2 ? Jc[(p - m) / 2] : -Jc[(p - m) / 2];
                    d[c] = s; all += s * s; if (c >= k) left += s * s;
                }
                for (int i = k - 1; i >= 0; i--) { double s = d[i]; for (int c = i + 1; c < k; c++) s -= R[(size_t)c * n + i] * r[c]; r[i] = s / R[(size_t)i * n + i]; }
                double t1 = 1e300; int out = -1;
                for (int i = 0; i < k; i++) if (r[i] > 1e-14 && u[i] / r[i] < t1) { t1 = u[i] / r[i]; out = i; }
                const bool free = k < n && left > 1e-20 * all && left > 0;
                const double t2 = free ? over / left : 1e300, t = fmin(t1, t2);
                if (t >= 1e300) return false;
                if (free) {
                    std::fill(z.begin(), z.end(), 0.0);
                    for (int c = k; c < n; c++) { const double* Jc = &J[(size_t)c * n]; for (int j = 0; j < n; j++) z[j] += d[c] * Jc[j]; }
                    for (int j = 0; j < n; j++) x[j] += t * z[j];
                    over -= t * left;
                }
                for (int i = 0; i < k; i++) u[i] = fmax(0.0, u[i] - t * r[i]);
                up += t;
                if (t2 <= t1) { take(p, up); break; }
                drop(out);
            }
        }
        return false;
    }
    // How much limit i holds it back.
    double hold(int i) const { for (size_t k = 0; k < held.size(); k++) if (held[k] == i) return u[k]; return 0; }
    // After the solution, before rows are added: the numbers of the ends move with them.
    void makeRoom(int more) { const int m = (int)limit.size(); for (int& h : held) if (h >= m) h += more; }
private:
    int n = 0;
    std::vector<double> lo, hi, J, R, u, d, z, r;          // J, R by columns
    std::vector<int> held;
    void turn(int a, int b, double c, double s) {          // columns a and b of J
        double *A = &J[(size_t)a * n], *B = &J[(size_t)b * n];
        for (int j = 0; j < n; j++) { const double p = A[j], q = B[j]; A[j] = c * p + s * q; B[j] = c * q - s * p; }
    }
    void take(int p, double up) {
        const int k = (int)held.size();
        // One reflection of J's free columns puts all of d's rest into d[k].
        double rest = 0;
        for (int c = k + 1; c < n; c++) rest += d[c] * d[c];
        if (rest > 0) {
            const double size = sqrt(d[k] * d[k] + rest), top = d[k] >= 0 ? -size : size, h = d[k] - top, scale = 2 / (h * h + rest);
            auto part = [&](int c) { return c == k ? h : d[c]; };
            std::fill(z.begin(), z.end(), 0.0);
            for (int c = k; c < n; c++) { const double *Jc = &J[(size_t)c * n], f = part(c); for (int j = 0; j < n; j++) z[j] += f * Jc[j]; }
            for (int c = k; c < n; c++) { double* Jc = &J[(size_t)c * n]; const double f = scale * part(c); for (int j = 0; j < n; j++) Jc[j] -= f * z[j]; }
            d[k] = top;
        }
        for (int i = 0; i <= k; i++) R[(size_t)k * n + i] = d[i];
        held.push_back(p); u.push_back(up);
    }
    void drop(int out) {
        const int k = (int)held.size();
        for (int c = out + 1; c < k; c++) {
            for (int i = 0; i <= c; i++) R[(size_t)(c - 1) * n + i] = R[(size_t)c * n + i];
        }
        for (int i = out; i < k - 1; i++) {                // R has one number too many below the diagonal
            const double p = R[(size_t)i * n + i], q = R[(size_t)i * n + i + 1], h = hypot(p, q);
            if (q == 0) continue;
            const double c = p / h, s = q / h;
            for (int e = i; e < k - 1; e++) { double &A = R[(size_t)e * n + i], &B = R[(size_t)e * n + i + 1]; const double a = A, b = B; A = c * a + s * b; B = c * b - s * a; }
            turn(i, i + 1, c, s);
        }
        held.erase(held.begin() + out); u.erase(u.begin() + out);
    }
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
    double fuel = trip.maxTotal;           // the limit, Mm/s
    double lateUnit = kYear;               // a flight that is this much too long is as bad as 1 km/s too much
    double longest = 0, shortest = 1e300;  // around a planet: the months of the trip's moons
    double3 pole = kNorth;                 // the bodies go round about this
    PlanetTable planets;
    double weight;                         // of what is over the fuel limit: little if that may be broken
    double mostPush = 0, mostMiddle = 0;   // how large the push from the start and those on the way are tried (instant)
    BurnTable burns[2];                    // at the start, at the target
    double muSun;
    TripEnd ends[2];                       // start, target
    std::vector<double> bestExtra[2];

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
        for (int k = 0; k < 2; k++) if (ends[k].moon) makePassTable(k);
    }

    // The push at a moon's own planet that costs the least fuel together with the one at the moon, by v-inf from the planet
    // and |sin(tilt)| like TripEnd::table.
    double viaCost(int k, double w, double st, double extra) const {
        double bad = 0;
        const double v = ends[k].viaPlanet(w, st, extra, bad);
        return burns[k].timed(ends[k].push(v)) + extra + 0.1 * bad;
    }
    void makePassTable(int k) {
        constexpr int S = TripEnd::kSpeeds, T = TripEnd::kTilts;
        bestExtra[k].assign((size_t)S * T, 0);
        parallelFor(S * T, [&](int i) {
            const double w = fmax(1e-6, TripEnd::kMaxSpeed * (i / T) / (S - 1)), st = (double)(i % T) / (T - 1);
            constexpr int n = 60;
            const double h = mostMiddle / n;
            double best = 1e300, at = 0;
            for (int j = 0; j <= n; j++) { const double c = viaCost(k, w, st, j * h); if (c < best) { best = c; at = j * h; } }
            for (double d = 0.5 * h; d > 1e-7; d *= 0.5) for (double e : { at - d, at + d }) if (e >= 0) { const double c = viaCost(k, w, st, e); if (c < best) { best = c; at = e; } }
            bestExtra[k][i] = at;
        });
    }
    double extraFor(int k, double w, double st) const {
        constexpr int S = TripEnd::kSpeeds, T = TripEnd::kTilts;
        const double x = fmin(w / TripEnd::kMaxSpeed * (S - 1), S - 1.001), y = fmin(fabs(st), 1.0) * (T - 1);
        const int i = (int)x, j = std::min((int)y, T - 2);
        const double u = x - i, z = y - j, *a = &bestExtra[k][(size_t)i * T + j], *b = a + T;
        const double smooth = (1 - u) * ((1 - z) * a[0] + z * a[1]) + u * ((1 - z) * b[0] + z * b[1]);
        const double most = fmax(fmax(a[0], a[1]), fmax(b[0], b[1]));
        return viaCost(k, w, st, smooth) <= viaCost(k, w, st, most) ? smooth : most;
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
        bool same(const Order& o) const { return planets == o.planets && viaStart == o.viaStart && viaEnd == o.viaEnd; }
    };
    std::string nameOf(const Order& o) const {
        std::vector<int> b{ trip.from };
        if (o.viaStart) b.push_back(o.planets.front());
        b.insert(b.end(), o.planets.begin() + 1, o.planets.end() - 1);
        if (o.viaEnd) b.push_back(o.planets.back());
        b.push_back(trip.to);
        if (backward) std::reverse(b.begin(), b.end());
        std::string s;
        for (int k : b) s += (s.empty() ? "" : ", ") + std::string(kBodyNames[k]);
        return s;
    }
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
            r.push_back({ -1, 1 });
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
        for (int k = 1; k < o.legs(); k++) { near(0.7); near(0.6, false); near(0.3); }
        return r;
    }

    // The push at a slingshot's closest point, and back: a third of the unknown's range stands for none at all.
    double passPush(double x) const { return x == 0 ? 0 : copysign(fmax(0.0, fabs(x) - kNone) / (1 - kNone) * mostMiddle, x); }
    double fromPush(double push) const { return push == 0 ? 0 : copysign(fmin(1.0, kNone + fabs(push) / mostMiddle * (1 - kNone)), push); }
    static constexpr double kNone = 0.33;

    struct Value { double over = 0, flight = 0; bool operator<(const Value& b) const { return over != b.over ? over < b.over : flight < b.flight; } };

    // Flies one set of unknowns. real: the moons where they are (otherwise at the best place of their orbits).
    // plan (optional, with real): everything about it. sums (optional): what a local search needs.
    struct Sums {
        double fuel = 0, other = 0;                        // km/s over the limit (or under it), and what else is over a limit
        double3 deep[kMostPasses + 1];                     // the pushes in deep space
        double3 far[2];                                    // v-inf from the planet at the start and (reversed) at the target
    };
    Value fly(const Order& o, const double* x, bool real, Plan* plan = nullptr, bool raw = false, Sums* sums = nullptr) const {
        const int legs = o.legs();
        const double* g = x;
        double t = *g++, wn = *g++, lon = *g++, sl = *g++;
        const double turn0 = fromCentre ? *g++ : 0;
        const double extra0 = o.viaStart ? *g++ : 0;
        const double *leg = g, *pass = g + 2 * legs;
        const double extraN = o.viaEnd ? pass[3 * (legs - 1)] : 0;
        double3 r, v, V{};
        double middle = fabs(extra0) + fabs(extraN), total = 0;   // total: of the timed burns at both ends, then of all
        double fall = 0;                                   // the time between a moon and its own planet
        Value val;
        auto count = [&](int k, double3 w) {
            const EndPoint e = endPoint(k, fmin(t, trip.latest), w, k ? o.viaEnd : o.viaStart, k ? extraN : extra0, real);
            total += burns[k].timed(e.push);
            fall += e.fall;
            if (sums) sums->far[k] = w;
            val.over += e.bad;
            if (plan) plan->beside[k] = e.bad;
            if (plan) addEnd(*plan, k, t, e, k ? o.viaEnd : o.viaStart);
        };
        if (plan) *plan = Plan{};
        const double cl = sqrt(1 - sl * sl);
        if (fromCentre) {
            double3 next;
            planets.at(o.planets[1], fmin(t, trip.latest), next, V);
            const double3 f1 = unit(next - dot(next, pole) * pole), f2 = cross(pole, f1), place = (cl * cos(lon)) * f1 + (cl * sin(lon)) * f2 + sl * pole;
            const double3 east = unit(cross(pole, place)), way = cos(turn0) * east + sin(turn0) * cross(place, east);
            const double low = trip.fromLow, orbitSpeed = ends[0].orbitSpeed;
            r = low * place; v = (orbitSpeed + wn) * way;
            total += burns[0].timed(wn);
            if (plan) { plan->push = wn; plan->nodes.push_back({ trip.from, t, low, place, way, orbitSpeed, orbitSpeed + wn }); }
        } else {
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
            if (sums) sums->deep[k] = dv;
            const double low = !trip.aroundPlanet() ? 0 : (k == 0 && fromCentre ? 0 : tooLow(r, v, r1, v1, part * T)) + tooLow(r1, u1, r2, u2, (1 - part) * T);
            val.over += low;
            if (o.planets[k] == o.planets[k + 1]) val.over += tooSlow(o.planets[k], r, norm(v - V)) + tooSlow(o.planets[k], r2, norm(in));
            if (plan) plan->tooLow += low;
            if (plan) { plan->middleT.push_back(t + part * T); plan->middle.push_back(dv); }
            t += T; r = r2; V = V2;
            if (k == legs - 1) { count(1, -in); break; }
            // The slingshot, with a push along the flight at its closest point.
            const double close = exp(pass[3 * k]), beta = pass[3 * k + 1], extra = raw ? pass[3 * k + 2] : passPush(pass[3 * k + 2]), mu = trip.gm(o.planets[k + 1]);
            const double w2 = dot(in, in), before = sqrt(w2 + 2 * mu / close), after = before + extra, w2out = after * after - 2 * mu / close;
            if (!(after > 0) || !(w2out > 1e-12)) return noFlight(100);
            middle += fabs(extra);
            const double half = asin(1 / (1 + close * w2 / mu)), turn = half + asin(1 / (1 + close * w2out / mu));
            const double3 i = (1 / sqrt(w2)) * in, j = unit(cross(i, V2)), c = cross(i, j), side = cos(beta) * j + sin(beta) * c;
            const double3 out = sqrt(w2out) * (cos(turn) * i + sin(turn) * side);
            if (plan) plan->nodes.push_back({ o.planets[k + 1], t, close, sin(half) * i - cos(half) * side, cos(half) * i + sin(half) * side, before, after });
            v = V2 + out;
        }
        total += middle;
        const double geometry = val.over;
        judge(val, t0, t, total);
        val.flight += fall;
        if (sums) { sums->fuel = kKms * (total - fuel); sums->other = geometry + (val.over - geometry - weight * fmax(0.0, sums->fuel)); }
        if (plan) { plan->middleSum = middle; plan->flight = plan->nodes.back().t - plan->nodes.front().t; plan->over = val.over; }
        return val;
    }

    // ---- The same order without pushes in deep space: every leg is one arc, and every slingshot pushes at its closest point
    // so much that it joins the arcs before and after it. Only times are unknown (the departure and every leg), so the whole
    // range can be searched well.
    std::vector<Range> glideRanges(const Order& o, double part, double within = 1e300, unsigned loops = 0) const {
        const std::vector<Range> all = ranges(o, part, within);
        std::vector<Range> r{ all[0] };
        for (int k = 0; k < o.legs(); k++) r.push_back(all[4 + (o.viaStart ? 1 : 0) + 2 * k]);
        for (int k = 1; k < o.legs(); k++) if (loops >> k & 1) r.push_back({ -kPi, kPi, true });
        return r;
    }
    // A slingshot from `in` to `out` (both from the body): its closest point and push, and what is left to push after it.
    struct Swing { double low, extra, missing; };
    Swing swing(int planet, double3 in, double3 out) const {
        const double mu = trip.gm(planet), u2 = dot(in, in), w2 = dot(out, out), least = trip.lowestPass(planet);
        const double angle = acos(fmax(-1.0, fmin(1.0, dot(in, out) / sqrt(u2 * w2))));
        auto turn = [&](double low) { return asin(1 / (1 + low * u2 / mu)) + asin(1 / (1 + low * w2 / mu)); };
        auto push = [&](double low) { return sqrt(w2 + 2 * mu / low) - sqrt(u2 + 2 * mu / low); };
        if (turn(least) >= angle) {
            double lo = 0, hi = log(60.0);                 // the closest point's distance, in parts of the least
            if (turn(least * exp(hi)) >= angle) lo = hi;
            for (int i = 0; i < 14 && lo < hi; i++) { const double m = 0.5 * (lo + hi); (turn(least * exp(m)) >= angle ? lo : hi) = m; }
            const double low = least * exp(lo);
            return { low, push(low), 2 * sqrt(w2) * sin(0.5 * fmax(0.0, turn(low) - angle)) };
        }
        // It cannot turn that far. The rest is pushed far out: with the speed changed at the closest point, or there too.
        const double both = push(least), missA = 2 * sqrt(w2) * sin(0.5 * (angle - turn(least)));
        const double half = asin(1 / (1 + least * u2 / mu)), missB = sqrt(fmax(0.0, u2 + w2 - 2 * sqrt(u2 * w2) * cos(angle - 2 * half)));
        return fabs(both) + missA < missB ? Swing{ least, both, missA } : Swing{ least, 0, missB };
    }
    // A leg back to the same body is better flown another way: out into an orbit that takes a whole number of the body's
    // years, with a small push at its far end that changes the speed at which the ship meets the body again. Which legs are
    // flown so: `loops`, a bit for each. After a slingshot there is a circle of such ways out: where on it is one more unknown.
    // full (optional): the unknowns of fly() for the same flight.
    Value glide(const Order& o, const double* x, unsigned loops = 0, std::vector<double>* full = nullptr) const {
        const int legs = o.legs();
        const double* g = x + 1;
        double t = x[0], extra0 = 0, extraN = 0, middle = 0, total = 0;
        const double t0 = t, *way = g + legs;
        Value val;
        double3 r, V, in{};
        planets.at(o.planets[0], t, r, V);
        std::vector<double> passes;
        for (int k = 0; k < legs; k++) {
            const double T = g[k];
            double3 r2, V2, u1, u2;
            if (t + T > trip.latest + 400 * kDay) { val.over += 100 + (t + T - trip.latest) / kYear; val.flight = 1e12; return val; }
            planets.at(o.planets[k + 1], fmin(t + T, trip.latest), r2, V2);
            double part = 0.5;
            double3 out;
            if (loops >> k & 1) {
                const double P = periodOf(o.planets[k]), a = cbrt(muSun * pow(fmax(1.0, ::round(T / P)) * P / (2 * kPi), 2)), Vn = norm(V);
                const double v = sqrt(muSun * (2 / norm(r) - 1 / a)), least = fmax(fabs(v - Vn), 1.001 * leastToReturn(o.planets[k], r)), w = k == 0 ? least : fmax(least, norm(in));
                const double c = w > 0 ? fmax(-1.0, fmin(1.0, (v * v - Vn * Vn - w * w) / (2 * Vn * w))) : 1;
                const double3 ahead = unit(V);
                double3 side = squareTo(V, k == 0 ? r : in);
                if (k > 0) side = turned(side, ahead, *way++);
                out = w * (c * ahead + sqrt(1 - c * c) * side);
                double3 r1, v1, u;
                if (!keplerStep(r, V + out, part * T, muSun, r1, v1) || !LambertArc::solve(r1, r2, (1 - part) * T, muSun, pole, u, u2)) { val.over += 100; val.flight = 1e12; return val; }
                middle += norm(u - v1);
                if (trip.aroundPlanet()) val.over += tooLow(r, V + out, r1, v1, part * T) + tooLow(r1, u, r2, u2, (1 - part) * T);
            } else {
                if (!LambertArc::solve(r, r2, T, muSun, pole, u1, u2)) { val.over += 100; val.flight = 1e12; return val; }
                if (trip.aroundPlanet()) val.over += tooLow(r, u1, r2, u2, T);
                out = u1 - V;
            }
            if (k == 0) {
                if (o.viaStart) middle += extra0 = extraFor(0, norm(out), tilt(0, t, out));
                const EndPoint e = endPoint(0, t, out, o.viaStart, extra0, false);
                total += burns[0].timed(e.push); val.over += e.bad;
                if (full) {
                    const double3 f1 = unit(V), f3 = unit(cross(r, V)), f2 = cross(f3, f1), w = unit(out);
                    *full = { t, norm(out), atan2(dot(w, f2), dot(w, f1)), dot(w, f3) };
                    if (o.viaStart) full->push_back(extra0);
                }
            } else {
                const Swing s = swing(o.planets[k], in, out);
                middle += fabs(s.extra) + s.missing;
                if (s.missing > 0 && !(loops >> k & 1)) part = 0.03;
                if (full) {
                    const double3 i = unit(in), j = unit(cross(i, V)), c = cross(i, j), q = out - dot(out, i) * i;
                    passes.insert(passes.end(), { log(s.low), atan2(dot(q, c), dot(q, j)), fromPush(s.extra) });
                }
            }
            if (full) { full->push_back(T); full->push_back(part); }
            in = u2 - V2;
            if (o.planets[k] == o.planets[k + 1]) val.over += tooSlow(o.planets[k], r, norm(out)) + tooSlow(o.planets[k], r2, norm(in));
            t += T; r = r2; V = V2;
        }
        if (o.viaEnd) middle += extraN = extraFor(1, norm(in), tilt(1, fmin(t, trip.latest), in));
        const EndPoint e = endPoint(1, fmin(t, trip.latest), -in, o.viaEnd, extraN, false);
        total += burns[1].timed(e.push) + middle; val.over += e.bad;
        if (full) { full->insert(full->end(), passes.begin(), passes.end()); if (o.viaEnd) full->push_back(extraN); }
        judge(val, t0, t, total);
        return val;
    }
    // Some of the legs back to the same body, at random (all of them half the time).
    unsigned loopsOf(const Order& o, unsigned long long seed) const {
        std::mt19937_64 rng(seed);
        const unsigned some = rng() % 2 ? ~0u : (unsigned)(rng() >> 20);
        unsigned m = 0;
        for (int k = 0; k < o.legs(); k++) if (o.planets[k] == o.planets[k + 1] && some >> k & 1) m |= 1u << k;
        return m;
    }
    // The limits that a flight from t0 to t with so many pushes breaks.
    void judge(Value& val, double t0, double t, double total) const {
        val.over += weight * kKms * fmax(0.0, total - fuel);
        val.flight = t - t0;
        if (val.flight > trip.maxFlight) val.over += (val.flight - trip.maxFlight) / lateUnit;
        if (t > trip.latest) val.over += (t - trip.latest) / lateUnit;
        if (t < mustEnd) val.over += (mustEnd - t) / lateUnit;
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

    // A leg from a body (at r) back to itself needs so much v-inf, there and back, to get out of the body's gravity, which the
    // arcs leave out. And how much too slow w is for that, km/s.
    double leastToReturn(int body, double3 r) const {
        const double mu = trip.gm(body), edge = norm(r) * cbrt(mu / (3 * muSun));
        return sqrt(mu / edge);
    }
    double tooSlow(int body, double3 r, double w) const { return kKms * fmax(0.0, leastToReturn(body, r) - w); }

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
    template <class Fly> Found evolve(const Fly& flight, const std::vector<Range>& R, int tries, unsigned long long seed, const std::vector<std::vector<double>>& start = {}, double within = 1e300) const {
        auto value = [&](const std::vector<double>& x) {
            Value v = flight(x.data());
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

    // ---- Local search: from one set of unknowns to the shortest flight nearby within the limits, by sequential quadratic
    // programming: each step is the least of a model of the flight. In the model the flight time is quadratic, everything else
    // is linear, but the size of a push is taken as it is: it has a sharp bend at 0, and most pushes on the way are best at 0.
    // beat: the flight time of a route within the limits; if this one is far from it after a few steps, it is given up.
    Found polish(const Order& o, const std::vector<double>& start, int most, bool real = false, double beat = 1e300) const {
        const std::vector<Range> R = ranges(o, 0);
        const int legs = o.legs(), passes = legs - 1;
        const int D = (int)R.size(), firstLeg = 4 + (fromCentre ? 1 : 0) + (o.viaStart ? 1 : 0), firstPass = firstLeg + 2 * legs;
        std::vector<double> x = start, lo(D), hi(D), unit(D);
        for (int j = 0; j < D; j++) {
            lo[j] = R[j].lo; hi[j] = R[j].hi;
            unit[j] = 0.02 * (hi[j] - lo[j]);
            if (R[j].turns) { lo[j] = -1e9; hi[j] = 1e9; unit[j] = 0.05; }
        }
        lo[0] = trip.leaveFrom; hi[0] = trip.leaveTo; unit[0] = trip.aroundPlanet() ? 0.02 * shortest : 5 * kDay;
        unit[1] = 2e-4; unit[2] = unit[3] = 0.03;
        if (o.viaStart) unit[firstLeg - 1] = 2e-4;
        if (o.viaEnd) unit[D - 1] = 2e-4;
        for (int k = 0; k < legs; k++) {
            const int j = firstLeg + 2 * k;
            // A leg back to the same body needs time to get out of its gravity.
            const bool same = o.planets[k] == o.planets[k + 1];
            if (same) x[j] = fmax(x[j], R[j].lo);
            unit[j] = 0.01 * x[j]; lo[j] = same ? R[j].lo : 0.05 * x[j]; hi[j] = 20 * x[j];
            unit[j + 1] = 0.03; lo[j + 1] = 0.01; hi[j + 1] = 0.99;
        }
        auto passAt = [&](int k) { return firstPass + 3 * k + 2; };   // the push at slingshot k
        for (int k = 0; k < passes; k++) {
            unit[passAt(k) - 2] = 0.1; unit[passAt(k) - 1] = 0.05;
            const int j = passAt(k);
            x[j] = passPush(x[j]); lo[j] = -mostMiddle; hi[j] = mostMiddle; unit[j] = 2e-4;
        }
        const double hour = trip.aroundPlanet() ? 0.01 * shortest : 10 * kDay;   // the unit of flight time
        // The flight time, km/s over the fuel limit without the pushes in deep space and at slingshots, what else is over a
        // limit, and the pushes in deep space (km/s).
        struct At { double f, rest, other; double3 deep[kMostPasses + 1]; };
        auto at = [&](const std::vector<double>& y) {
            Sums q;
            const Value v = fly(o, y.data(), real, nullptr, true, &q);
            if (v.flight > 1e11) return At{ 1e9, 1e6, 1e6 };
            At a{ v.flight / hour, q.fuel, q.other };
            for (int k = 0; k < legs; k++) { a.deep[k] = kKms * q.deep[k]; a.rest -= norm(a.deep[k]); }
            for (int k = 0; k < passes; k++) a.rest -= kKms * fabs(y[passAt(k)]);
            return a;
        };
        auto fuelOf = [&](const At& a, const std::vector<double>& y) {
            double s = a.rest;
            for (int k = 0; k < legs; k++) s += norm(a.deep[k]);
            for (int k = 0; k < passes; k++) s += kKms * fabs(y[passAt(k)]);
            return s;
        };
        struct Slopes { std::vector<double> f, rest, other; std::vector<double3> deep; };
        auto slopesAt = [&](const std::vector<double>& c, const At& here, Slopes& s) {
            constexpr double h = 1e-4;
            s.f.resize(D); s.rest.resize(D); s.other.resize(D); s.deep.resize((size_t)legs * D);
            std::vector<double> z = c;
            for (int j = 0; j < D; j++) {
                const double way = c[j] + h * unit[j] > hi[j] ? -h : h;
                z[j] = c[j] + way * unit[j];
                const At p = at(z);
                z[j] = c[j];
                s.f[j] = (p.f - here.f) / way; s.rest[j] = (p.rest - here.rest) / way; s.other[j] = (p.other - here.other) / way;
                for (int k = 0; k < legs; k++) s.deep[(size_t)k * D + j] = (1 / way) * (p.deep[k] - here.deep[k]);
            }
        };
        // The model's unknowns: the step (D, in units), the size of every push in deep space and at a slingshot, and what is
        // over the fuel limit and the others. A push is at least as large as its part in any direction: directions are added
        // until that is its size.
        const int N = D + legs + passes + 2, overFuel = N - 2, overOther = N - 1;
        std::vector<double3> dirs[kMostPasses + 1];
        std::vector<double> B((size_t)D * D), M((size_t)N * N), g(N), low(N), high(N);
        LimitedLeast least;
        double worth = 1, price = 1;
        struct Step { std::vector<double> d; double fuel, other, gain, longest; double mFuel, mOther; double3 pull[kMostPasses + 1]; };
        auto solve = [&](const std::vector<double>& c, const At& now, const Slopes& s, double reach, double shiftFuel, double shiftOther, Step& out) {
            std::fill(M.begin(), M.end(), 0.0);
            for (int i = 0; i < D; i++) for (int j = 0; j < D; j++) M[(size_t)i * N + j] = B[(size_t)i * D + j];
            for (int j = D; j < N; j++) M[(size_t)j * N + j] = 1e-3 * (j < overFuel ? worth : price);
            for (int j = 0; j < N; j++) g[j] = j < D ? s.f[j] : j < overFuel ? 0 : price;
            for (int j = 0; j < N; j++) {
                low[j] = j < D ? -fmin(reach, fmax(0.0, (c[j] - lo[j]) / unit[j])) : 0;
                high[j] = j < D ? fmin(reach, fmax(0.0, (hi[j] - c[j]) / unit[j])) : 1e30;
            }
            if (!least.start(N, M, g, low, high)) return false;
            double* a = least.row(-(now.rest + shiftFuel + 3e-5));
            for (int j = 0; j < D; j++) a[j] = s.rest[j];
            for (int j = D; j < overFuel; j++) a[j] = 1;
            a[overFuel] = -1;
            a = least.row(-(now.other + shiftOther));
            for (int j = 0; j < D; j++) a[j] = s.other[j];
            a[overOther] = -1;
            for (int k = 0; k < passes; k++) for (double side : { 1.0, -1.0 }) {
                const int j = passAt(k);
                a = least.row(-side * kKms * c[j]);
                a[j] = side * kKms * unit[j]; a[D + legs + k] = -1;
            }
            std::vector<std::pair<int, double3>> used;     // the directions in the model: of which push, and which way
            const int first = (int)least.limit.size();
            auto addDirection = [&](int k, double3 u) {
                double* a = least.row(-dot(u, now.deep[k]));
                for (int j = 0; j < D; j++) a[j] = dot(u, s.deep[(size_t)k * D + j]);
                a[D + k] = -1;
                used.push_back({ k, u });
            };
            for (int k = 0; k < legs; k++) for (const double3& u : dirs[k]) addDirection(k, u);
            const std::vector<double>& w = least.x;
            for (int turn = 0; ; turn++) {
                if (!least.solve()) return false;
                out.fuel = now.rest; out.other = now.other;
                for (int j = 0; j < D; j++) { out.fuel += s.rest[j] * w[j]; out.other += s.other[j] * w[j]; }
                for (int k = 0; k < passes; k++) { const int j = passAt(k); out.fuel += kKms * fabs(c[j] + unit[j] * w[j]); }
                std::pair<int, double3> more[kMostPasses + 1]; int count = 0;
                for (int k = 0; k < legs; k++) {
                    double3 q = now.deep[k];
                    for (int j = 0; j < D; j++) q = q + w[j] * s.deep[(size_t)k * D + j];
                    const double size = norm(q);
                    out.fuel += size;
                    if (size > w[D + k] + 1e-5) more[count++] = { k, (1 / size) * q };
                }
                if (!count || turn >= 25) break;
                least.makeRoom(count);
                for (int i = 0; i < count; i++) addDirection(more[i].first, more[i].second);
            }
            out.mFuel = least.hold(0); out.mOther = least.hold(1);
            for (int k = 0; k < legs; k++) { out.pull[k] = { 0, 0, 0 }; dirs[k].clear(); }
            for (size_t i = 0; i < used.size(); i++) {     // only the directions that count are kept for the next step
                const double m = least.hold(first + (int)i); const int k = used[i].first;
                if (m > 0) { out.pull[k] = out.pull[k] + m * used[i].second; dirs[k].push_back(used[i].second); }
            }
            out.d.assign(w.begin(), w.begin() + D);
            double model = 0; out.longest = 0;
            for (int j = 0; j < D; j++) {
                model += s.f[j] * w[j]; out.longest = fmax(out.longest, fabs(w[j]));
                for (int i = 0; i < D; i++) model += 0.5 * w[j] * B[(size_t)j * D + i] * w[i];
            }
            out.gain = -model;
            return true;
        };
        At now = at(x);
        if (now.f >= 1e9) return { fly(o, start.data(), real), start };
        double nowFuel = fuelOf(now, x);
        Slopes here, there;
        slopesAt(x, now, here);
        worth = 0.05 * now.f; price = now.f;
        auto fresh = [&] { std::fill(B.begin(), B.end(), 0.0); for (int j = 0; j < D; j++) B[(size_t)j * D + j] = 0.05; };
        fresh();
        for (int k = 0; k < legs; k++) if (norm(now.deep[k]) > 1e-9) dirs[k].push_back((1 / norm(now.deep[k])) * now.deep[k]);
        double reach = 5, lastF = 1e300, lastOver = 1e300;
        bool stuck = false;
        Step step, again;
        std::vector<double> y(D), z(D), d(D), Bs(D);
        for (int it = 0; it < most; it++) {
            const double over = fmax(0.0, nowFuel) + now.other;
            if (it == 8 && beat < 1e300 && (over > 0.1 || now.f * hour > 1.05 * beat)) return {};
            if (stuck) {                                   // once more with a new matrix, as long as that helps
                if (!(now.f < lastF * (1 - 2e-4)) && !(over < 0.9 * lastOver)) break;
                lastF = now.f; lastOver = over; stuck = false; reach = 2;
                fresh();
            }
            if (!solve(x, now, here, reach, 0, 0, step)) { stuck = true; continue; }
            if (step.mFuel > 0) worth = step.mFuel;
            if (fmax(step.fuel, step.other) > 1e-4 && fmax(step.mFuel, step.mOther) > 0.5 * price) price *= 2;
            const double was = now.f + price * over, hoped = step.gain + price * (over - fmax(0.0, step.fuel) - fmax(0.0, step.other));
            if (hoped < 0 && step.gain > 1e-4 * now.f) { reach = 0.3 * fmin(reach, step.longest); if (reach < 1e-5) stuck = true; continue; }
            if (hoped < 1e-6 * now.f) { stuck = true; continue; }
            auto worse = [&](const At& a, const std::vector<double>& c) { return a.f + price * (fmax(0.0, fuelOf(a, c)) + a.other); };
            for (int j = 0; j < D; j++) y[j] = x[j] + unit[j] * step.d[j];
            At next = at(y);
            double gain = was - worse(next, y);
            // The limits are bent, so the step ends beside them: once more, moved back by as much.
            if (!(gain > 0.7 * hoped) && next.f < 1e9 && solve(x, now, here, reach, fuelOf(next, y) - step.fuel, next.other - step.other, again)) {
                for (int j = 0; j < D; j++) z[j] = x[j] + unit[j] * again.d[j];
                const At other = at(z);
                const double g2 = was - worse(other, z);
                if (g2 > gain) { gain = g2; next = other; y = z; again.mFuel = step.mFuel; std::swap(step, again); }
            }
            if (!(gain > 0.05 * hoped)) {
                reach = 0.3 * fmin(reach, step.longest);
                if (reach < 1e-5) stuck = true;
                continue;
            }
            if (gain > 0.7 * hoped) { if (step.longest > 0.9 * reach) reach = fmin(20.0, 2 * reach); }
            else if (gain < 0.3 * hoped) reach *= 0.5;
            x = y; now = next; nowFuel = fuelOf(now, x);
            slopesAt(x, now, there);
            // Damped BFGS on what the model did not know of the slope of "time + multipliers x limits".
            double sBs = 0, sy = 0;
            for (int j = 0; j < D; j++) {
                d[j] = there.f[j] - here.f[j] + step.mFuel * (there.rest[j] - here.rest[j]) + step.mOther * (there.other[j] - here.other[j]);
                for (int k = 0; k < legs; k++) d[j] += dot(step.pull[k], there.deep[(size_t)k * D + j] - here.deep[(size_t)k * D + j]);
                Bs[j] = 0; for (int i = 0; i < D; i++) Bs[j] += B[(size_t)j * D + i] * step.d[i];
            }
            std::swap(here, there);
            for (int j = 0; j < D; j++) { sBs += step.d[j] * Bs[j]; sy += step.d[j] * d[j]; }
            if (!(sBs > 0)) { fresh(); continue; }
            if (sy < 0.2 * sBs) { const double th = 0.8 * sBs / (sBs - sy); for (int j = 0; j < D; j++) d[j] = th * d[j] + (1 - th) * Bs[j]; sy = 0.2 * sBs; }
            for (int j = 0; j < D; j++) for (int i = 0; i < D; i++) B[(size_t)j * D + i] += d[j] * d[i] / sy - Bs[j] * Bs[i] / sBs;
        }
        for (int j = 0; j < D; j++) if (R[j].turns) x[j] -= 2 * kPi * ::round(x[j] / (2 * kPi));
        for (int k = 0; k < passes; k++) x[passAt(k)] = fromPush(fabs(x[passAt(k)]) < 1e-8 ? 0 : x[passAt(k)]);
        return { fly(o, x.data(), real), x };
    }

    // From a route to others nearby, and from each down to the shortest flight there; the better one is kept every time.
    // real: the moons where they are.
    Found hop(const Order& o, const Found& start, int hops, int steps, unsigned long long seed, bool real = false) const {
        std::mt19937_64 rng(seed);
        auto uniform = [&] { return (rng() >> 11) * ldexp(1.0, -53); };
        const std::vector<Range> R = ranges(o, 0);
        const int D = (int)R.size(), firstLeg = 4 + (fromCentre ? 1 : 0) + (o.viaStart ? 1 : 0);
        Found best = start;
        for (int i = 0; i < hops; i++) {
            std::vector<double> x = best.x;
            if (real && uniform() < 0.6) {                 // up to two months of the moons sooner or later, when one is at a good place
                Sums q;
                fly(o, x.data(), true, nullptr, false, &q);
                double t[2] = { x[0], x[0] };
                for (int k = 0; k < o.legs(); k++) t[1] += x[firstLeg + 2 * k];
                for (int k = 0; k < 2; k++) {
                    const double P = moonPeriod(k), extra = k ? (o.viaEnd ? x.back() : 0) : o.viaStart ? x[4] : 0;
                    if (P == 0) continue;
                    constexpr int n = 30;                  // places in one turn
                    double cost[n];
                    for (int i = 0; i < n; i++) {
                        const EndPoint e = endPoint(k, fmin(t[k] + P * i / n, trip.latest), q.far[k], k ? o.viaEnd : o.viaStart, extra, true);
                        cost[i] = burns[k].timed(e.push) + 0.02 * e.bad;
                    }
                    std::vector<int> good;
                    for (int i = 0; i < n; i++) if (cost[i] <= cost[(i + 1) % n] && cost[i] <= cost[(i + n - 1) % n]) good.push_back(i);
                    if (!good.empty() && uniform() < 0.7) {
                        const int a = good[(size_t)(uniform() * good.size())], b = good[(size_t)(uniform() * good.size())];
                        t[k] += P * ((double)(cost[a] < cost[b] ? a : b) / n + floor(4 * uniform()) - 2);
                    }
                    t[k] += 0.05 * P * pow(2 * uniform() - 1, 3);
                }
                x[0] = fmin(trip.leaveTo, fmax(trip.leaveFrom, t[0]));
                x[firstLeg] += best.x[0] - x[0];
                double sum = x[0]; for (int k = 0; k < o.legs(); k++) sum += x[firstLeg + 2 * k];
                x[firstLeg + 2 * (o.legs() - 1)] += t[1] - sum;
                for (int j : { firstLeg, firstLeg + 2 * (o.legs() - 1) }) x[j] = fmax(x[j], 0.3 * best.x[j]);
            } else {                                       // one unknown, or some of them, a little or a lot
                const double far = pow(10, -3 + 2.5 * uniform()), share = uniform();
                const int only = uniform() < 0.5 ? (int)(uniform() * D) : -1;
                for (int j = 0; j < D; j++) {
                    if (only >= 0 ? j != only : uniform() > share) continue;
                    const double lo = R[j].lo, hi = R[j].hi, span = hi - lo;
                    double y = x[j] + far * span * tan(1.4 * (2 * uniform() - 1));
                    if (R[j].turns) y -= span * ::round((y - 0.5 * (lo + hi)) / span);
                    x[j] = fmin(hi, fmax(lo, y));
                }
            }
            // A leg back to the same body can take a year more or less.
            for (int k = 0; k < o.legs(); k++) if (o.planets[k] == o.planets[k + 1] && uniform() < 0.15) {
                double& T = x[firstLeg + 2 * k];
                const double P = periodOf(o.planets[k]), y = T + (uniform() < 0.5 ? -P : P);
                if (y > R[firstLeg + 2 * k].lo && y < 3.3 * P) T = y;
            }
            const Found f = polish(o, x, steps, real, real || best.value.over > 0 ? 1e300 : best.value.flight);
            if (f.value < best.value) best = f;
        }
        return best;
    }

    static int bodiesApart(const Order& a, const Order& b) {
        const int n = (int)a.planets.size(), m = (int)b.planets.size();
        int same = 0; while (same < n && same < m && a.planets[same] == b.planets[same]) same++;
        int end = 0; while (end < n - same && end < m - same && a.planets[n - 1 - end] == b.planets[m - 1 - end]) end++;
        return std::max(n, m) - same - end;
    }
    // One slingshot apart, or a push at the own planet, or both.
    static bool related(const Order& a, const Order& b) { return bodiesApart(a, b) <= 1 && (a.viaStart != b.viaStart) + (a.viaEnd != b.viaEnd) <= 1; }
    // A route for one order, taken over to the same order with a push at the start's or the target's own planet more or less:
    // all unknowns of fly(), or none if the orders differ otherwise.
    std::vector<double> withOwnPush(const Order& from, const std::vector<double>& x, const Order& to) const {
        if (from.planets != to.planets || (from.viaStart != to.viaStart) + (from.viaEnd != to.viaEnd) != 1) return {};
        std::vector<double> y = x;
        if (from.viaStart && !to.viaStart) y.erase(y.begin() + 4);
        if (from.viaEnd && !to.viaEnd) y.pop_back();
        const bool more = (to.viaStart && !from.viaStart) || (to.viaEnd && !from.viaEnd);
        if (!more) return y;
        const size_t at = to.viaEnd && !from.viaEnd ? y.size() : 4;
        y.insert(y.begin() + at, 0.0);
        Value best{ 1e9, 1e12 };
        double push = 0;
        for (int i = 0; i <= 40; i++) {
            y[at] = mostMiddle * i / 40;
            const Value v = fly(to, y.data(), false);
            if (v < best) { best = v; push = y[at]; }
        }
        y[at] = push;
        return y;
    }
    // A route for one order, taken over to another that has one slingshot more, one less or one at another body (and maybe a push
    // at the own planet more or less): unknowns of glide() near it, `count` of them. None if the orders differ by more.
    std::vector<std::vector<double>> takenOver(const Order& from, const std::vector<double>& x, const Order& to, unsigned loops, int count, unsigned long long seed) const {
        const std::vector<int> &a = from.planets, &b = to.planets;
        const int n = (int)a.size(), m = (int)b.size();
        if ((from.viaStart != to.viaStart) + (from.viaEnd != to.viaEnd) > 1) return {};
        int same = 0; while (same < n && same < m && a[same] == b[same]) same++;
        auto rest = [&](int i, int j) { return n - i == m - j && std::equal(a.begin() + i, a.end(), b.begin() + j); };
        enum { kMore, kLess, kOther } how;
        if (m == n + 1 && rest(same, same + 1)) how = kMore;
        else if (m == n - 1 && rest(same + 1, same)) how = kLess;
        else if (m == n && same < n && rest(same + 1, same + 1)) how = kOther;
        else return {};
        std::vector<double> t{ x[0] };                     // when it is at each body
        const int firstLeg = 4 + (from.viaStart ? 1 : 0);
        for (int k = 0; k + 1 < n; k++) t.push_back(t.back() + x[firstLeg + 2 * k]);
        std::mt19937_64 rng(seed);
        auto uniform = [&] { return (rng() >> 11) * ldexp(1.0, -53); };
        const std::vector<Range> R = glideRanges(to, 0, 1e300, loops);
        std::vector<std::vector<double>> out;
        for (int i = 0; i < count; i++) {
            std::vector<double> s = t;
            if (how == kLess) s.erase(s.begin() + same);
            if (how == kMore) {
                const int k = same;                        // the new one comes before body k of the old order
                const bool again = b[k] == b[k - 1];
                if (again && uniform() < 0.7) {            // once more round to the same body: all before that is earlier, or all after it later
                    const double P = periodOf(b[k]) * (uniform() < 0.6 ? 1 : 0.6 + 2 * uniform());
                    s.insert(s.begin() + k, t[k - 1]);
                    if (uniform() < 0.5) for (int j = 0; j < k; j++) s[j] -= P;
                    else for (int j = k; j <= n; j++) s[j] += P;
                } else s.insert(s.begin() + k, t[k - 1] + (0.1 + 0.8 * uniform()) * (t[k] - t[k - 1]));
            }
            std::vector<double> y{ s[0] + 30 * kDay * (uniform() - 0.5) };
            const double wide = pow(10, -2 + 1.3 * uniform());
            for (int k = 0; k + 1 < m; k++) y.push_back(fmax(kDay, (s[k + 1] - s[k]) * (1 + wide * (2 * uniform() - 1))));
            while (y.size() < R.size()) y.push_back(kPi * (2 * uniform() - 1));
            y[0] = fmin(trip.leaveTo, fmax(trip.leaveFrom, y[0]));
            for (size_t j = 1; j < y.size(); j++) y[j] = fmin(R[j].hi, fmax(R[j].lo, y[j]));
            out.push_back(y);
        }
        return out;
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
    Impl& P = *impl;
    const auto clock = [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    const double start = clock();
    using Found = Impl::Found;
    using Order = Impl::Order;
    using Unknowns = std::vector<double>;
    struct Entry {
        Order order;
        std::vector<Found> best;                           // the best first, each at another time
        double handedOn = 1e300;                           // the promise when it was handed on
        int idle = 0;                                      // runs of hop() since it became better
    };
    std::vector<Entry> all;
    for (auto& o : P.orders()) all.push_back({ o, { Found{} } });
    if (all.empty()) return {};
    unsigned long long seed = 1;
    const double few = fmin(6.0, fmax(1.0, 150.0 / all.size()));   // with only some orders there is time for more runs
    auto many = [&](int runs) { return std::max(1, (int)lround(runs * effort * few)); };

    // How far an order is from the best: a route a little over the fuel limit often leads to a good one within it.
    auto promise = [&](const Entry& e) {
        const Impl::Value& v = e.best[0].value;
        return P.weight < 1 ? 1e12 * v.over + v.flight : v.flight * (1 + 0.3 * v.over);
    };
    auto fastest = [](const std::vector<Entry>& of) -> const Entry& {
        return *std::min_element(of.begin(), of.end(), [](const Entry& a, const Entry& b) { return a.best[0].value < b.best[0].value; });
    };
    constexpr int kEach = 3;
    const double other = P.trip.aroundPlanet() ? 0.4 * P.shortest : 20 * kDay;   // plans this far apart are two
    auto add = [&](Entry& e, const Found& f) {
        if (f.x.empty()) return;
        if (e.best[0].x.empty()) e.best.clear();
        const auto same = std::find_if(e.best.begin(), e.best.end(), [&](const Found& g) {
            return fabs(g.x[0] - f.x[0]) < other && fabs(g.value.flight - f.value.flight) < other; });
        if (same == e.best.end()) e.best.push_back(f); else if (f.value < same->value) *same = f;
        std::sort(e.best.begin(), e.best.end(), [](const Found& a, const Found& b) { return a.value < b.value; });
        if ((int)e.best.size() > kEach) e.best.resize(kEach);
    };
    std::string said;
    auto say = [&](const char* what, int orders, const std::vector<Entry>& of, bool onlyNews = false) {
        const Entry& e = fastest(of);
        const Impl::Value& v = e.best[0].value;
        std::string now = "nothing yet";
        if (!e.best[0].x.empty()) {
            now = fmt(P.trip.aroundPlanet() ? "%s, %.3f days" : "%s, %.1f days", P.nameOf(e.order).c_str(), v.flight / kDay);
            if (v.over > 0) now += fmt(", %.2f over the limits", v.over / P.weight);
        }
        if (onlyNews && now == said) return;
        said = now;
        log("  %6.1f s, %4d orders of slingshots, %s: %s\n", clock() - start, orders, what, now.c_str());
    };
    auto sortByPromise = [&](std::vector<Entry>& of) { std::sort(of.begin(), of.end(), [&](const Entry& a, const Entry& b) { return promise(a) < promise(b); }); };
    // So many runs for each of the first n orders. What they find is kept, and the most promising orders come first.
    auto each = [&](std::vector<Entry>& of, int n, int runs, auto&& one) {
        std::vector<Found> got((size_t)n * runs);
        const unsigned long long base = seed; seed += got.size();
        parallelFor((int)got.size(), [&](int k) { got[k] = one(of[k / runs], k % runs, base + k); });
        for (size_t k = 0; k < got.size(); k++) add(of[k / runs], got[k]);
        sortByPromise(of);
    };
    auto better = [](Found a, Found b) { return b.value < a.value ? b : a; };

    // Left to itself, a run settles on whatever route is easy to find within the limits, mostly a long one. So once there is a
    // route, every second run looks only for shorter flights: from 0.3 times the best one's up to as long.
    struct Aim { double part, within; };
    auto aim = [&](int i, int runs) {
        const Impl::Value& best = fastest(all).best[0].value;
        const double spread = 0.618034 * (i + 1) - floor(0.618034 * (i + 1));   // (0 to 1, evenly, not in step with part)
        return Aim{ (i + 0.5) / runs, best.over <= 0 && i % 2 ? (0.3 + 0.7 * spread) * best.flight : 1e300 };
    };
    // First without pushes in deep space, then with them near what that found, then down to the shortest flight there.
    auto fromGlide = [&](const Order& o, const std::vector<Impl::Range>& R, unsigned loops, int tries, int steps, unsigned long long seed, const std::vector<Unknowns>& starts, double within) {
        const Found f = P.evolve([&](const double* x) { return P.glide(o, x, loops); }, R, tries, seed, starts, within);
        if (f.value.over > 20 || f.value.flight > 1e11) return Found{};
        Unknowns x;
        P.glide(o, f.x.data(), loops, &x);
        Found g = P.evolve([&](const double* x) { return P.fly(o, x, false); }, P.rangesAround(o, x), tries / 4, seed, { x }, within);
        g.value = P.fly(o, g.x.data(), false);             // (without `within`)
        return steps > 0 ? better(g, P.polish(o, g.x, steps)) : g;
    };
    auto glide = [&](int orders, int runs, int tries, int steps) {
        const int n = std::min(orders, (int)all.size());
        std::vector<Aim> a; for (int i = 0; i < runs; i++) a.push_back(aim(i, runs));
        each(all, n, runs, [&](const Entry& e, int i, unsigned long long seed) {
            const unsigned loops = i % 2 ? P.loopsOf(e.order, seed) : 0;
            return fromGlide(e.order, P.glideRanges(e.order, a[i].part, a[i].within, loops), loops, tries, steps, seed, {}, a[i].within);
        });
        say("pushes only near bodies", n, all);
    };
    // With all unknowns from the start. Every second pair of runs also starts from the best so far.
    auto whole = [&](int orders, int runs, int tries, int steps) {
        const int n = std::min(orders, (int)all.size());
        std::vector<Aim> a; for (int i = 0; i < runs; i++) a.push_back(aim(i, runs));
        each(all, n, runs, [&](const Entry& e, int i, unsigned long long seed) {
            std::vector<Unknowns> from;
            if (i % 4 >= 2) for (const Found& f : e.best) if (!f.x.empty()) from.push_back(f.x);
            Found g = P.evolve([&](const double* x) { return P.fly(e.order, x, false); }, P.ranges(e.order, a[i].part, a[i].within), tries, seed, from, a[i].within);
            g.value = P.fly(e.order, g.x.data(), false);
            return better(g, P.polish(e.order, g.x, steps));
        });
        say("pushes anywhere", n, all);
    };
    // From the best routes to others nearby. An order that has not become better for long is left alone, the sooner the worse it
    // is. False if there is none left to try.
    auto hop = [&](std::vector<Entry>& of, int orders, int runs, bool real) {
        const double best = promise(of[0]);
        std::vector<int> which;
        for (int k = 0; k < (int)of.size() && (int)which.size() < orders; k++) {
            const double worse = promise(of[k]) / best - 1;
            if (worse > 0.8 || of[k].best[0].x.empty()) break;
            if (real || of[k].idle < many(100) / (1 + 10 * worse)) which.push_back(k);
        }
        if (which.empty()) return false;
        std::vector<Found> got(which.size() * runs);
        const unsigned long long base = seed; seed += got.size();
        parallelFor((int)got.size(), [&](int k) {
            const Entry& e = of[which[k / runs]];
            got[k] = P.hop(e.order, e.best[k % runs % e.best.size()], 6, 25, base + k, real);
        });
        for (size_t i = 0; i < which.size(); i++) {
            Entry& e = of[which[i]];
            const double was = promise(e);
            for (int k = 0; k < runs; k++) add(e, got[i * runs + k]);
            e.idle = promise(e) < was * (1 - 1e-3) ? 0 : e.idle + runs;
        }
        sortByPromise(of);
        say(real ? "moons where they are" : "from the best to others nearby", (int)which.size(), of, !real);
        return true;
    };
    // The best orders hand their routes on to those that are one slingshot away.
    auto handOn = [&](int orders, int runs) {
        struct Job { int from, to; };
        std::vector<Job> jobs;
        for (int i = 0; i < std::min(orders, (int)all.size()); i++) {
            Entry& e = all[i];
            if (e.best[0].x.empty() || !(promise(e) < 0.98 * e.handedOn)) continue;   // (it was no better the last time)
            e.handedOn = promise(e);
            for (int k = 0; k < (int)all.size(); k++) if (k != i && P.related(e.order, all[k].order)) jobs.insert(jobs.end(), runs, Job{ i, k });
        }
        std::vector<Found> got(jobs.size());
        const unsigned long long base = seed; seed += got.size();
        parallelFor((int)jobs.size(), [&](int k) {
            const Entry& e = all[jobs[k].from];
            const Order& o = all[jobs[k].to].order;
            const Unknowns own = P.withOwnPush(e.order, e.best[0].x, o);
            if (!own.empty()) { got[k] = P.hop(o, P.polish(o, own, 40), 6, 25, base + k); return; }
            const unsigned loops = k % 2 ? P.loopsOf(o, base + k) : 0;
            got[k] = fromGlide(o, P.glideRanges(o, 0, 1e300, loops), loops, 2500, 40, base + k, P.takenOver(e.order, e.best[0].x, o, loops, 150, base + k), 1e300);
        });
        for (size_t k = 0; k < jobs.size(); k++) add(all[jobs[k].to], got[k]);
        sortByPromise(all);
    };

    const int everyOrder = (int)all.size();
    const bool glides = !P.fromCentre;
    if (glides) {
        glide(everyOrder, many(2), 3000, 0);
        glide(800, many(2), 3000, 25);
        handOn(24, 2);
        glide(160, many(6), 5000, 40);
    } else whole(everyOrder, many(3), 12000, 25);
    whole(40, many(4), 8000, 40);
    hop(all, 80, many(6), false);
    double was = promise(all[0]);
    for (int same = 0; same < 6; same++) {                 // until nothing better has come for six rounds
        if (glides) handOn(12, 2);
        if (!hop(all, 20, many(12), false)) break;
        if (promise(all[0]) < 0.999 * was) { was = promise(all[0]); same = -1; }
    }

    // The best of them again, with the moons where they really are: a moon is at the right place only once in its month, so
    // the times are searched again around each route.
    std::sort(all.begin(), all.end(), [](const Entry& a, const Entry& b) { return a.best[0].value < b.best[0].value; });
    all.resize(std::min((int)all.size(), 2 * keep));
    std::vector<Entry> placed;
    for (const Entry& e : all) placed.push_back({ e.order, { Found{} } });
    std::vector<Entry> ideal;                              // the routes as they were with every moon at its best place, in the order of `placed`
    auto place = [&](int orders, int runs, int tries) {
        ideal.clear();
        for (const Entry& e : placed) ideal.push_back(*std::find_if(all.begin(), all.end(), [&](const Entry& a) { return a.order.same(e.order); }));
        each(placed, std::min(orders, (int)placed.size()), kEach * runs, [&](const Entry& e, int i, unsigned long long seed) {
            const std::vector<Found>& routes = ideal[&e - placed.data()].best;
            if (i % kEach >= (int)routes.size() || routes[i % kEach].x.empty()) return Found{};
            const Unknowns& x = routes[i % kEach].x;
            const Found g = P.evolve([&](const double* x) { return P.fly(e.order, x, true); }, P.rangesAround(e.order, x), tries, seed, { x });
            return better(g, P.polish(e.order, g.x, 60, true));
        });
    };
    const bool moons = P.ends[0].moon || P.ends[1].moon;
    if (moons) {
        auto runs = [&](int n) { return std::max(1, (int)lround(n * effort)); };
        place(2 * keep, runs(4), 12000);
        place(4, runs(16), 25000);
        hop(placed, 2 * keep, runs(12), true);
        hop(placed, 4, runs(40), true);
    } else placed = std::move(all);

    // Full physics can take some m/s more than a plan, and a route at the very tip of what the fuel allows does not hold then.
    // So the best orders get a second route with that much to spare.
    std::sort(placed.begin(), placed.end(), [](const Entry& a, const Entry& b) { return a.best[0].value < b.best[0].value; });
    std::vector<Entry> spared;
    for (const Entry& e : placed) if (P.weight == 1 && (int)spared.size() < std::min(keep, 4) && !e.best[0].x.empty() && e.best[0].value.over <= 0) spared.push_back(e);
    P.fuel = P.trip.maxTotal - kSpare;
    for (Entry& e : spared) {
        for (Found& f : e.best) f.value = P.fly(e.order, f.x.data(), moons);
        std::sort(e.best.begin(), e.best.end(), [](const Found& a, const Found& b) { return a.value < b.value; });
    }
    for (int round = 0, same = 0; round < 8 && same < 2 && !spared.empty(); round++) {
        const int runs = std::max(3, (int)lround(8 * effort));
        std::vector<Found> got(spared.size() * runs);
        parallelFor((int)got.size(), [&](int k) {
            const Entry& e = spared[k / runs];
            got[k] = P.hop(e.order, e.best[k % runs % e.best.size()], 6, 40, seed + k, moons);
        });
        seed += got.size();
        same++;
        for (size_t i = 0; i < spared.size(); i++) {
            const Impl::Value was = spared[i].best[0].value;
            for (int k = 0; k < runs; k++) add(spared[i], got[i * runs + k]);
            const Impl::Value& now = spared[i].best[0].value;
            if (was.over > 0 ? now.over < was.over : now.flight < was.flight * (1 - 1e-4)) same = 0;
        }
    }
    P.fuel = P.trip.maxTotal;

    std::vector<std::pair<Impl::Value, Plan>> plans;
    auto planOf = [&](const Entry& e, const Found& f) { Plan p; P.fly(e.order, f.x.data(), true, &p); if (P.backward) turnRound(p); return p; };
    for (const Entry& e : placed) for (const Found& f : e.best) if (!f.x.empty()) {
        plans.push_back({ f.value, planOf(e, f) });
        if (&f != &e.best[0]) continue;
        for (const Entry& s : spared) if (s.order.same(e.order) && s.best[0].value.over <= 0) plans.back().second.instead.push_back(planOf(s, s.best[0]));
    }
    std::stable_sort(plans.begin(), plans.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    std::vector<Plan> out;
    for (auto& p : plans) out.push_back(std::move(p.second));
    return out;
}

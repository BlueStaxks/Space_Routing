#include "route_plan.h"
#include "parallel.h"
#include "route_timetable.h"
#include "text.h"
#include "two_body.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <limits>
#include <random>

using route::World;

namespace {

constexpr double kDay = 86400, kYear = 365.25 * kDay, kKms = 1e3;   // Mm/s times kKms: km/s
constexpr double kSpare = 30e-6;                                     // Mm/s (Plan::instead)
constexpr double kAnyTime = std::numeric_limits<double>::infinity(); // no limit for an arrival
constexpr double kLongestLoop = 120 * kDay;                          // of a wide loop around a moon's planet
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
        n = std::max(2, (int)floor(w.end() / h) + 1);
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
        if (place[planet] < 0) { r = v = {}; return; }     // (the planet that the moons go around)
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

// How a moon's trip gets from the moon to its planet's far field: straight; first down to the planet's lowest pass, for a push
// there; or the same by a wide loop: out from the moon to several times its distance, there a push that lets the ship fall
// to that pass in the plane it needs, which takes weeks, but far less fuel. (An arrival is a departure flown backwards: the
// push at the pass only catches the ship into a long ellipse, the one at its far end lifts and turns it onto the moon's orbit.)
enum Way : unsigned char { kStraight, kVia, kWide };

// The start or the target, seen from its planet. Both are worked out as a departure; an arrival is one flown
// backwards. The push from the orbit is along the flight at the orbit's low point.
struct TripEnd {
    int body, planet;
    bool moon;
    double mu, low, orbitSpeed;            // the orbit's body, its low point and the speed there
    double muP = 0, lowP = 0;              // a moon's planet and the lowest pass of it
    double R = 0, V = 0;                   // the moon's distance and speed around the planet
    double nearest = 0, farthest = 0;      // how far a wide loop goes (0: there is no room for one)
    static constexpr int kSpeeds = 100, kTilts = 25;
    static constexpr double kMaxSpeed = 25e-3;
    std::vector<double> table;             // a moon: least v-inf from the moon, by v-inf from the planet and |sin(tilt)|

    double push(double vinf) const { return sqrt(vinf * vinf + 2 * mu / low) - orbitSpeed; }
    // The v-inf a push from the orbit gives.
    double speedFor(double p) const { const double v = orbitSpeed + p; return sqrt(fmax(0.0, v * v - 2 * mu / low)); }

    // The velocity at `place` (from the planet) from which a body leaves the planet for good with v-inf w, straight out
    // (Battin); false if there is none. lacks: by how much that conic passes the planet too low, in parts of the lowest pass
    // (0 or below: it does not).
    bool straightOut(double3 place, double3 w, double3& v, double& lacks) const {
        const double wn = norm(w), far = norm(place); const double3 s = (1 / wn) * w, m = (1 / far) * place;
        const double c = dot(m, s);
        if (1 + c < 1e-6) return false;
        const double D = sqrt(muP / (far * (1 + c)) + 0.25 * wn * wn);
        v = (D + 0.5 * wn) * s + (D - 0.5 * wn) * m;
        double low = far;
        if (dot(v, m) < 0) {
            const double3 h = cross(place, v);
            const double h2 = dot(h, h), e = sqrt(1 + wn * wn * h2 / (muP * muP));
            low = h2 / muP / (1 + e);
        }
        lacks = 1 - low / lowP;
        return true;
    }
    void makeTable() {
        table.assign((size_t)kSpeeds * kTilts, 0);
        parallelFor(kSpeeds * kTilts, [&](int k) {
            const double w = fmax(1e-6, kMaxSpeed * (k / kTilts) / (kSpeeds - 1)), st = (double)(k % kTilts) / (kTilts - 1);
            const double3 out = w * make_double3(sqrt(1 - st * st), 0, st);
            auto at = [&](double a) {
                const double3 m = make_double3(cos(a), sin(a), 0);
                double3 v; double lacks;
                return straightOut(R * m, out, v, lacks) && lacks <= 0 ? norm(v - V * make_double3(-m.y, m.x, 0)) : 1.0;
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
    // The least speed at the planet's lowest pass that gets as far as r.
    double toReach(double r) const { return sqrt(2 * muP / (lowP * (1 + lowP / r))); }
    // The same for a flight that first falls to the planet's lowest pass and pushes there by `extra`. lacks: how far
    // the geometry is from possible (0 or below: possible).
    double viaPlanet(double w, double st, double extra, double& lacks) const {
        const double out = sqrt(w * w + 2 * muP / lowP), least = toReach(R), in = fmax(least, out - extra);   // speeds at the pass
        const double vt = lowP * in / R, v2 = fmax(vt * vt, in * in - 2 * muP / lowP + 2 * muP / R);
        const double ei = lowP * in * in / muP - 1, eo = lowP * out * out / muP - 1;
        const double turn = acos(fmax(-1.0, fmin(1.0, (lowP * (1 + ei) / R - 1) / ei))) + acos(-1 / eo);
        const double ct = fabs(cos(turn)), sn = fabs(sin(turn)), cd = sqrt(fmax(0.0, 1 - st * st));
        lacks = fmax(ct - cd, kKms * (least - (out - extra)));
        const double cp = cd > 0 ? fmin(1.0, ct / cd) : 1, ci = sn > 1e-9 ? fmin(1.0, sqrt(1 - cp * cp) * cd / sn) : 1;
        return sqrt(fmax(0.0, v2 + V * V - 2 * V * vt * ci));
    }

    // How a wide loop lies.
    enum LoopNumber {
        kHigher,                           // how much higher than the lowest pass it passes the planet (the logarithm)
        kFar,                              // how far the ellipse to that pass goes (the logarithm, seen from the moon's distance)
        kBeyond,                           // where on it the far push comes: 0 where it crosses the moon's orbit plane, 1 at its far end
        kTilted,                           // how much the flight between there and the moon goes up from that plane at the push (the sine)
        kAside,                            // the angle from the moon to the low point of that flight
        kShape
    };
    using LoopShape = std::array<double, kShape>;
    // The moon's orbit: its distance is size / (1 + dot(e, d)) in the direction d from the planet (e points at its lowest place), its
    // velocity speed * up x (e + d).
    struct Track {
        double size = 0, speed = 0;
        double3 e{};
        Track(double r, double v) : size(r), speed(v) {}           // a circle
        Track(double3 r, double3 v, double mu) {
            const double3 h = cross(r, v);
            size = dot(h, h) / mu; speed = mu / norm(h); e = (1 / mu) * cross(v, h) - unit(r);
        }
    };
    // A wide loop: along the moon's orbit out to the far push, then down to the pass and away with v-inf w; st as in straight(),
    // 0 or more. The directions are seen with the moon's orbit as x and y, w above x.
    // Flat, the push at the far end only slows the ship down. Where w is so steep that the far end lies high above the moon's
    // orbit plane, the flight crosses that plane close to the planet, and the best push comes farther out, with the flight from the
    // moon a little tilted, and with a higher pass.
    struct Loop {
        double moon = 0;                   // v-inf from the moon
        double extra = 0, push = 0;        // the pushes at the pass and far out
        double lacks = 0;                  // how far it is from a loop that makes sense, where w is tilted too much (0 or below: it is one)
        double first = 0, second = 0;      // the times from the moon to the far push and from there to the pass
        double low = 0, in = 0, out = 0;   // the pass: its distance, the speeds before and after its push
        double3 place{}, flight{};         // the pass: its place, and the flight there
        double3 at{}, before{}, after{};   // the far push: where, and the speeds before and after it
        double3 start{}, leave{};          // the moon's place when the ship leaves it, and the speed there, seen from the planet
        double time() const { return first + second; }
    };
    Loop wide(double w, double st, const Track& track, const LoopShape& shape) const {
        Loop o;
        const double low = o.low = lowP * exp(shape[kHigher]), far = R * exp(shape[kFar]);
        o.out = sqrt(w * w + 2 * muP / low); o.in = sqrt(2 * muP / (low * (1 + low / far))); o.extra = o.out - o.in;
        // The plane of the flight past the planet can lie any way around w. Best is the one that has its far end in the moon's
        // orbit plane; where there is none, nearly the one that comes closest to that.
        const double eo = low * o.out * o.out / muP - 1, cn = -1 / eo, sn = sqrt(1 - cn * cn), ct = sqrt(fmax(1e-12, 1 - st * st));
        const double need = -st * cn / (ct * sn), n8 = pow(need, 8), q4 = sqrt(n8 / (1 + n8)), q2 = sqrt(q4), cp = copysign(sqrt(q2), need);
        const double sp = -sqrt(1 / ((1 + n8) * (1 + q4) * (1 + q2)));                       // (the sine; cp is the cosine)
        const double3 s = { ct, 0, st }, p = { cn * ct - sn * cp * st, sn * sp, cn * st + sn * cp * ct }, f = (1 / sn) * (s - cn * p);
        const double3 n = cross(p, f), z = { 0, 0, 1 };
        const double node = kPi + atan2(p.z, f.z + 1e-30), at = node + shape[kBeyond] * (kPi - node);
        const double e = (far - low) / (far + low), P = low * (1 + e), d = P / (1 + e * cos(at));
        const double3 to = cos(at) * p - sin(at) * f;
        const double up = -sqrt(muP / P) * e * sin(at), v1 = sqrt(muP * P) / d;
        // The flight from the moon: its direction there; how far around the planet it has come from the moon, a little more than
        // half a turn, because it crosses the moon's orbit plane there and half a turn later; and of all such flights the one that
        // passes the moon at that angle from its low point.
        const double flat = fmax(1e-12, sqrt(to.x * to.x + to.y * to.y)), tilted = shape[kTilted];
        const double3 side = (1 / flat) * cross(z, to), on = sqrt(1 - tilted * tilted) * side + tilted * cross(to, side);
        const double round = kPi + (fabs(to.z) < 1e-12 ? 0 : atan2(to.z, tilted * flat)), a0 = -shape[kAside], ca = cos(a0), c2 = cos(a0 + round), s2 = sin(a0 + round);
        const double3 m = cos(round) * to - sin(round) * on;
        const double r = track.size / (1 + dot(track.e, m)), e2 = fmax(1e-9, (d - r) / fmax(0.1 * r, r * ca - d * c2)), p2 = r * (1 + e2 * ca), h2 = sqrt(muP / p2);
        o.place = p; o.flight = f;
        o.at = d * to; o.after = up * to + v1 * cross(n, to); o.before = h2 * e2 * s2 * to + (h2 * p2 / d) * on;
        o.start = r * m; o.leave = h2 * (e2 * sin(a0) * m + (1 + e2 * ca) * cross(cross(to, on), m));
        o.push = norm(o.after - o.before); o.moon = norm(o.leave - track.speed * cross(z, track.e + m));
        auto since = [&](double p, double e, double c, double s) {   // the lowest point, from the cosine and sine of the anomaly (-pi to pi)
            const double half = 0.5 * atan2(s, c), E = 2 * atan2(sqrt(1 - e) * sin(half), sqrt(1 + e) * cos(half)), a = p / (1 - e * e);
            return sqrt(a * a * a / muP) * (E - e * sin(E));
        };
        const double a1 = 0.5 * (far + low), a2 = p2 / fmax(1e-3, 1 - e2 * e2), turn1 = 2 * kPi * sqrt(a1 * a1 * a1 / muP), turn2 = 2 * kPi * sqrt(a2 * a2 * a2 / muP);
        const double t1 = since(P, e, cos(at), sin(at)), t2 = e2 < 0.9995 ? since(p2, e2, c2, s2) : 0.5 * turn2;
        o.second = t1 < 0 ? t1 + turn1 : t1; o.first = (t2 < 0 ? t2 + turn2 : t2) - (e2 < 0.9995 ? since(p2, e2, ca, sin(a0)) : 0);
        o.lacks = fmax(fmax(1.2 - d / r, o.time() / (2 * kLongestLoop) - 1), 10 * (e2 - 0.99));
        return o;
    }
    // The best loops for every v-inf from the planet and tilt, from a quick one to one that takes little fuel: each is the best one
    // where a day counts half as much as for the one before.
    static constexpr int kLoopSpeeds = 50, kPrices = 9;
    static constexpr double kDearest = 30e-6 / kDay;       // (Mm/s for a unit of time)
    std::vector<LoopShape> loops;
    // burn: the timed burn of a push from the orbit; together: the most that the pushes on the way may take.
    template <class Burn> void makeLoops(const Burn& burn, double together) {
        constexpr int S = kLoopSpeeds, T = kTilts, J = kPrices;
        loops.assign((size_t)S * T * J, {});
        const double lo = log(nearest / R), hi = log(farthest / R);
        parallelFor(S, [&](int i) {
            const double w = fmax(1e-6, kMaxSpeed * i / (S - 1));
            if (sqrt(w * w + 2 * muP / lowP) - toReach(farthest) > together + 1e-3) return;
            for (int j = 0; j < T; j++) for (int m = 0; m < J; m++) {
                const double st = sin(0.5 * kPi * j / (T - 1)), price = kDearest * pow(0.5, m);
                LoopShape best{};
                double least = 1e300;
                auto look = [&](const LoopShape& q) {
                    if (q[kFar] < lo || q[kFar] > hi || q[kHigher] < 0 || q[kHigher] > 3 || fabs(q[kBeyond] - 0.5) > 0.5 || fabs(q[kTilted] - 0.45) > 0.45 || fabs(q[kAside] - 0.5) > 0.5) return false;
                    const Loop l = wide(w, st, { R, V }, q);
                    const double t = l.time(), late = t / kLongestLoop, odd = q[kHigher] + q[kBeyond] + q[kTilted] + q[kAside];   // (odd: where it does not matter, the plain one)
                    const double c = burn(push(l.moon)) + l.extra + l.push + price * t * (1 + late * late * late * late) + fmax(0.0, l.lacks) + 1e-7 * odd;
                    if (!(c < least - 1e-9)) return false;
                    least = c; best = q;
                    return true;
                };
                // Down from one shape: along each number in turn, and on where that led.
                LoopShape& own = loops[((size_t)i * T + j) * J + m];
                double most = 1e300;
                auto down = [&](const LoopShape& from) {
                    least = 1e300; look(from);
                    for (double d = 0.1; d > 2e-3;) {
                        LoopShape was = best;
                        for (int n = 0; n < kShape; n++) for (double h : { d, -d }) { LoopShape q = best; q[n] += h; if (look(q)) break; }
                        if (best == was) { d *= 0.5; continue; }
                        for (;;) { LoopShape q; for (int n = 0; n < kShape; n++) q[n] = 2 * best[n] - was[n]; was = best; if (!look(q)) break; }
                    }
                    if (least < most) { most = least; own = best; }
                };
                // From the neighbours in the table; and from one with a tilt, because from a flat one the search does not find these.
                if (m == 0) { for (int n = 0; n <= 40; n++) look({ 0, lo + (hi - lo) * n / 40, 0, 0, 0 }); down(best); }
                if (m > 0) down((&own)[-1]);
                if (j > 0) down((&own)[-J]);
                down({ own[kHigher], own[kFar], 0.1, 0.1, 0 });
            }
        });
    }
    // The loop there for a flight with v-inf w; own: its place in that row, between 0 and kPrices - 1.
    LoopShape loopFor(double w, double st, double own) const {
        constexpr int S = kLoopSpeeds, T = kTilts, J = kPrices;
        const double x = fmin(w / kMaxSpeed * (S - 1), S - 1.001), y = asin(fmin(fabs(st), 1.0)) / (0.5 * kPi) * (T - 1), z = fmin(fmax(own, 0.0), J - 1.0);
        const int i = (int)x, j = std::min((int)y, T - 2), m = std::min((int)z, J - 2);
        const LoopShape* a = &loops[((size_t)i * T + j) * J + m];
        const double u = x - i, v = y - j, t = z - m;
        LoopShape q;
        for (int n = 0; n < kShape; n++) {
            auto row = [&](const LoopShape* b) { return (1 - v) * ((1 - t) * b[0][n] + t * b[1][n]) + v * ((1 - t) * b[J][n] + t * b[J + 1][n]); };
            q[n] = (1 - u) * row(a) + u * row(a + T * J);
        }
        return q;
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
    double push = 1, lacks = 1;            // from the orbit; how far the geometry is from possible (0 or below: possible)
    double bad() const { return fmax(0.0, lacks); }
    double3 leave{};                       // v-inf from the body itself
    double on = 0;                         // the pushes on the way over the moon's own planet: at its pass, and far out on a wide loop
    // On that way: the pass, and the time between the moon and it.
    double fall = 0, in = 0, out = 0;      // speeds at the pass, before and after the push there
    double3 place{}, flight{};
    double3 at{}, before{}, after{};       // a wide loop's far push: where, seen from the planet, and the speeds before and after it
    double lasts = 0, low = 0;             // and the time between that push and the pass; that one's distance
    double own = 0;                        // the loop's place in the row (TripEnd::loopFor)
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
// Directions at a body on its way: ahead, to the side (towards the centre on a circle), and up.
struct Frame {
    double3 ahead, side, up;
    Frame(double3 r, double3 V) : ahead(unit(V)), up(unit(cross(r, V))) { side = cross(up, ahead); }
    double3 out(double3 a) const { return a.x * ahead + a.y * side + a.z * up; }
    double3 in(double3 v) const { return { dot(v, ahead), dot(v, side), dot(v, up) }; }
};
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
    const int n = (int)nodes.size();
    for (int k = 0; k < n; k++) s += (k ? ", " : "") + std::string(kBodyNames[nodes[k].body]) + ((k == 1 && wide[0]) || (k == n - 2 && wide[1]) ? kWideLoop : "");
    return s;
}

// A plan that was worked out backwards in time, as it is flown.
void turnRound(Plan& p) {
    std::reverse(p.nodes.begin(), p.nodes.end()); std::reverse(p.middleT.begin(), p.middleT.end()); std::reverse(p.middle.begin(), p.middle.end());
    for (PlanNode& n : p.nodes) { n.t = -n.t; n.flight = -n.flight; std::swap(n.before, n.after); }
    for (double& t : p.middleT) t = -t;
    std::reverse(p.middleAt.begin(), p.middleAt.end());
    for (size_t k = 0; k < p.middleAt.size(); k++) { ShipState& s = p.middleAt[k]; s.t = -s.t; s.v = -(s.v + p.middle[k]); }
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
    double soonest = 1e300;                // Value::arrival of the best route so far: a later departure cannot beat it
    double fuel = trip.maxTotal;           // the limit, Mm/s
    double lateUnit = kYear;               // a flight that is this much too long or too late is as bad as 1 km/s too much
    double longest = 0, shortest = 1e300;  // around a planet: the months of the trip's moons
    double3 pole = kNorth;                 // the bodies go round about this
    PlanetTable planets;
    double weight;                         // of what is over the fuel limit: little if that may be broken
    double mostPush = 0, mostMiddle = 0;   // how large the push from the start and those on the way are tried (instant)
    BurnTable burns[2];                    // at the start, at the target
    double muSun;
    TripEnd ends[2];                       // start, target
    std::vector<double> bestExtra[2];
    std::vector<double> farPass = std::vector<double>(NUM_BODIES, 0.0);   // the farthest closest point of a slingshot at each body
    std::vector<double> years = std::vector<double>(NUM_BODIES, 0.0);     // the planets' (not around a planet)

    Impl(const World& w, const Trip& t, bool leastFuel)
        : w(w), backward(t.aroundPlanet() && t.to == t.centre), trip(backward ? backwards(t) : t), fromCentre(trip.from == trip.centre), planets(w, trip, backward),
          weight(leastFuel ? 0.1 : 1),
          burns{ { trip.gm(trip.from), trip.fromLow, trip.maxTotal + kOpenRoom, trip, backward }, { trip.gm(trip.to), trip.toLow, trip.maxTotal + kOpenRoom, trip, !backward } },
          muSun(trip.gm(trip.centre)) {
        if (backward) mustEnd = -t.leaveTo;
        if (!trip.aroundPlanet()) for (int p = kFirstPlanet; p <= kLastPlanet; p++) years[p] = periodOf(p);
        if (trip.aroundPlanet()) {
            for (int b : { trip.from, trip.to }) if (b != trip.centre) { longest = fmax(longest, periodOf(b)); shortest = fmin(shortest, periodOf(b)); }
            for (int p : trip.passBodies) { longest = fmax(longest, periodOf(p)); shortest = fmin(shortest, periodOf(p)); }
            lateUnit = 0.5 * longest;
            double3 r, v; planets.at(trip.to, trip.leaveFrom, r, v);
            pole = unit(cross(r, v));
        }
        for (int p : trip.passBodies) {
            const double low = trip.lowestPass(p);
            farPass[p] = (p >= 5 ? 60 : 30) * low;
            if (trip.aroundPlanet()) {                     // inside the moon's own field
                double3 at, v; planets.at(p, trip.leaveFrom, at, v);
                farPass[p] = fmax(1.5 * low, fmin(farPass[p], 0.4 * norm(at) * cbrt(trip.gm(p) / (3 * muSun))));
            }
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
            // A wide loop stays well inside the space where the planet's gravity rules.
            const double far = 0.25 * t.hill(e.planet, norm(p.r - w.force->body(trip.centre, t.leaveFrom).r));
            if (far > 2 * e.R) { e.nearest = 1.5 * e.R; e.farthest = far; }
        }
        // What the other burns leave of the fuel at most: every end takes at least what brings the ship free of it.
        const double all = trip.maxTotal + (leastFuel ? kOpenRoom : 0);
        double least[2] = { 0, 0 };
        for (int k = 0; k < 2; k++) if (ends[k].body != trip.centre) least[k] = burns[k].timed(ends[k].push(0));
        mostPush = burns[0].instant(fmax(0.2 * all, all - least[1]));
        mostMiddle = fmax(0.2 * all, all - least[0] - least[1]);
        for (int k = 0; k < 2; k++) if (ends[k].moon) { makePassTable(k); if (ends[k].farthest > 0) ends[k].makeLoops([&](double push) { return burns[k].timed(push); }, mostMiddle); }
    }

    // The push at a moon's own planet that costs the least fuel together with the one at the moon, by v-inf from the planet
    // and |sin(tilt)| like TripEnd::table.
    double viaCost(int k, double w, double st, double extra) const {
        double lacks = 0;
        const double v = ends[k].viaPlanet(w, st, extra, lacks);
        return burns[k].timed(ends[k].push(v)) + extra + 0.1 * fmax(0.0, lacks);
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
    // The unknown of the way from the moon by its planet, about the best one, for a flight that leaves the planet with v-inf w
    // at time t: the push at the pass, or the place of the wide loop in its row (TripEnd::loopFor). The later the arrival, the less
    // fuel a day less takes: about 7 km/s divided by the time. At the start a day more mostly does not matter, but there has to
    // be time for the loop.
    double ownFor(int k, Way way, double t, double3 w) const {
        const double wn = norm(w), st = tilt(k, t, w);
        if (way != kWide) return way ? extraFor(k, wn, st) : 0;
        const TripEnd& e = ends[k];
        const Range r = ownRange(k, kWide);
        if (k) return fmin(r.hi, fmax(r.lo, log2(TripEnd::kDearest * fmax(t - trip.leaveFrom, kDay) / 7e-3)));
        double own = 5;
        for (int n = 0; n < 6; n++) {
            const double takes = e.wide(wn, fabs(st), { e.R, e.V }, e.loopFor(wn, st, own)).time(), there = t - trip.leaveFrom;
            if (takes <= there) break;
            own = fmax(r.lo, own + log2(fmax(0.01, there / takes)) / 0.6 - 0.02);
        }
        return own;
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

    // The ways between the moon of end k and its planet, up to this one. (Its planet has to be among the bodies that may give a
    // slingshot.)
    Way mostWay(int k) const {
        const TripEnd& e = ends[k];
        if (!e.moon || std::find(trip.passBodies.begin(), trip.passBodies.end(), e.planet) == trip.passBodies.end()) return kStraight;
        return e.farthest > 0 ? kWide : kVia;
    }

    // ---- One order of slingshots
    struct Order {
        std::vector<int> planets;
        Way viaStart = kStraight, viaEnd = kStraight;   // a moon's trip that first (last) swings by its own planet and pushes there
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
        const int n = (int)b.size();
        std::string s;
        for (int k = 0; k < n; k++) s += (k ? ", " : "") + std::string(kBodyNames[b[k]]) + ((k == 1 && o.viaStart == kWide) || (k == n - 2 && o.viaEnd == kWide) ? kWideLoop : "");
        return s;
    }
    // Unknowns: departure time, v-inf (size, two angles), the push at the start's own planet (viaStart), then per leg its
    // time and when its push comes (part of the leg), per slingshot the closest point and the plane, and the push at the
    // target's own planet (viaEnd).
    // From an orbit around the centre itself: departure time, push, where the orbit's low point is (two angles, the first
    // one from the place of the next body then), and the turn of the flight out of the bodies' plane there; the legs as before.
    struct Range { double lo, hi; bool turns = false; };   // turns: an angle
    // part (0 to 1): which part of the departure window. Around a planet everything comes again within weeks, so every try
    // looks at a few months of the moons, 0: the first ones. within: for arrivals no later than this (Value::arrival).
    std::vector<Range> ranges(const Order& o, double part, double within = 1e300) const {
        std::vector<Range> r;
        const double whole = lastStart(o) - trip.leaveFrom, some = trip.aroundPlanet() ? fmin(whole, 2 * longest) : whole;
        const double first = part * (whole - some), last = fmax(first + 0.1 * some, fmin(first + some, fmin(within, soonest)));
        if (backward) r.push_back({ trip.leaveTo - last, trip.leaveTo - first }); else r.push_back({ trip.leaveFrom + first, trip.leaveFrom + last });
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
        if (o.viaStart) r.push_back(ownRange(0, o.viaStart));
        addLegs(r, o, within);
        return r;
    }
    // The last date for x[0] of fly(): with a wide loop the ship leaves the moon long before its planet.
    double lastStart(const Order& o) const { return trip.leaveTo + (o.viaStart == kWide ? kLongestLoop : 0); }
    Range ownRange(int k, Way way) const {
        return way == kWide ? Range{ 0, TripEnd::kPrices - 1.0 } : Range{ 0, way ? mostMiddle : 0 };
    }
    // How long a leg from one body to another may take. No time at all (hi < lo) if there is none of this kind.
    Range legTimes(int from, int to, LegKind kind = kArc) const {
        const double a = periodOf(from), b = periodOf(to);
        const double half = 0.5 * pow(0.5 * (pow(a, 2.0 / 3) + pow(b, 2.0 / 3)), 1.5);   // the half ellipse between both orbits
        Range r{ fmax(20 * kDay, 0.12 * half), fmin(3 * half, half + 2.5 * kYear) };
        if (trip.aroundPlanet()) r = { 0.08 * half, 3 * half + fmax(a, b) };
        if (from == to) r = { 0.3 * a, 3.3 * a };
        if (kind >= 2) {
            if (!trip.aroundPlanet() && std::max(from, to) > 4) return { 1, 0 };
            r.lo = fmax(r.lo, kind / 2 * 0.354 * fmax(a, b));   // (the shortest orbit that comes as far as the farther one)
        }
        return r;
    }
    void addLegs(std::vector<Range>& r, const Order& o, double within) const {
        for (int k = 0; k < o.legs(); k++) {
            r.push_back(legTimes(o.planets[k], o.planets[k + 1]));
            r.back().hi = fmin(r.back().hi, fmax(1.5 * r.back().lo, within));
            r.push_back({ 0.02, 0.98 });
        }
        for (int k = 1; k < o.legs(); k++) {
            r.push_back({ log(trip.lowestPass(o.planets[k])), log(farPass[o.planets[k]]) });
            r.push_back({ -kPi, kPi, true });
            r.push_back({ -1, 1 });
        }
        if (o.viaEnd) r.push_back(ownRange(1, o.viaEnd));
    }
    // The same around one set of unknowns: wide enough to bring a moon to any place on its orbit.
    std::vector<Range> rangesAround(const Order& o, const std::vector<double>& x) const {
        std::vector<Range> r = ranges(o, 0);
        r[0] = { trip.leaveFrom, lastStart(o) };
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

    // The rest of a leg, after its push at r1: the flight to r2 in the time T that takes the smallest push from v1. It may go
    // around once more or once less than without any push.
    bool restOfLeg(double3 r1, double3 v1, double3 r2, double T, double3& u1, double3& u2) const {
        bool any = LambertArc::solve(r1, r2, T, muSun, pole, u1, u2);
        const double inverse = 2 / norm(r1) - dot(v1, v1) / muSun, turns = inverse > 0 ? T * sqrt(muSun * inverse * inverse * inverse) / (2 * kPi) : 0;
        if (turns < 0.7) return any;
        double least = any ? norm(u1 - v1) : 1e300;
        for (int n = std::max(1, (int)(turns - 0.5)); n <= (int)(turns + 0.3); n++) for (int second : { 0, 1 }) {
            double3 a, b;
            if (!LambertArc::solve(r1, r2, T, muSun, pole, a, b, 2 * n + second)) continue;
            const double push = norm(a - v1);
            if (push < least) { least = push; u1 = a; u2 = b; any = true; }
        }
        return any;
    }

    // The push at a slingshot's closest point, and back: a third of the unknown's range stands for none at all.
    double passPush(double x) const { return x == 0 ? 0 : copysign(fmax(0.0, fabs(x) - kNone) / (1 - kNone) * mostMiddle, x); }
    double fromPush(double push) const { return push == 0 ? 0 : copysign(fmin(1.0, kNone + fabs(push) / mostMiddle * (1 - kNone)), push); }
    static constexpr double kNone = 0.33;

    // What is over the limits, and the arrival in s after the departure window opens: the days before the start count like those
    // of the flight.
    struct Value { double over = 0, arrival = 0; bool operator<(const Value& b) const { return over != b.over ? over < b.over : arrival < b.arrival; } };
    static constexpr double kNever = 1e12;

    // Flies one set of unknowns. real: the moons where they are (otherwise at the best place of their orbits).
    // plan (optional, with real): everything about it. sums (optional): some speeds on the way.
    struct Sums {
        double3 leave[kMostPasses + 1];                    // the speed at the begin of every leg, seen from its body
        double3 far[2];                                    // v-inf from the planet at the start and (reversed) at the target
        double loop[2] = { 0, 0 };                         // the places of the wide loops there in their rows, as flown
    };
    // From an orbit around the centre itself: where the ship pushes and which way it goes from there.
    void fromOrbit(const Order& o, double t, double lon, double sl, double turn, double3& place, double3& way) const {
        double3 next, v;
        planets.at(o.planets[1], fmin(t, trip.latest), next, v);
        const double cl = sqrt(1 - sl * sl);
        const double3 f1 = unit(next - dot(next, pole) * pole), f2 = cross(pole, f1);
        place = (cl * cos(lon)) * f1 + (cl * sin(lon)) * f2 + sl * pole;
        const double3 east = unit(cross(pole, place));
        way = cos(turn) * east + sin(turn) * cross(place, east);
    }
    Value fly(const Order& o, const double* x, bool real, Plan* plan = nullptr, Sums* sums = nullptr) const {
        const int legs = o.legs();
        const double* g = x;
        double t = *g++, wn = *g++, lon = *g++, sl = *g++;
        const double turn0 = fromCentre ? *g++ : 0;
        const double own0 = o.viaStart ? *g++ : 0;
        const double *leg = g, *pass = g + 2 * legs;
        const double ownN = o.viaEnd ? pass[3 * (legs - 1)] : 0;
        double3 r, v, V{};
        double middle = (o.viaStart == kVia ? fabs(own0) : 0) + (o.viaEnd == kVia ? fabs(ownN) : 0), total = 0;   // total: of the timed burns at both ends, then of all
        double fall[2] = { 0, 0 };                         // the time between a moon and its own planet
        Value val;
        auto count = [&](int k, double3 w) {
            const Way way = k ? o.viaEnd : o.viaStart;
            const EndPoint e = endPoint(k, fmin(t, trip.latest), w, way, k ? ownN : own0, real);
            total += burns[k].timed(e.push);
            if (way == kWide) middle += e.on;
            fall[k] = e.fall;
            if (sums) { sums->far[k] = w; sums->loop[k] = e.own; }
            val.over += e.bad();
            if (plan) plan->beside[k] = e.bad();
            if (plan) addEnd(*plan, k, t, e, way);
        };
        if (plan) *plan = Plan{};
        if (fromCentre) {
            double3 place, way;
            fromOrbit(o, t, lon, sl, turn0, place, way);
            const double low = trip.fromLow, orbitSpeed = ends[0].orbitSpeed;
            r = low * place; v = (orbitSpeed + wn) * way;
            total += burns[0].timed(wn);
            if (plan) { plan->push = wn; plan->nodes.push_back({ trip.from, t, low, place, way, orbitSpeed, orbitSpeed + wn }); }
        } else {
            planets.at(o.planets[0], t, r, V);
            const Frame f(r, V);
            const double cl = sqrt(1 - sl * sl);
            const double3 w0 = f.out(wn * make_double3(cl * cos(lon), cl * sin(lon), sl));
            count(0, w0);
            v = V + w0;
        }
        const double t0 = t;
        auto noFlight = [&](double over) {                 // the plan ends here
            val.over += over; val.arrival = kNever;
            if (plan) plan->over = val.over;
            return val;
        };
        for (int k = 0; k < legs; k++) {
            const double T = leg[2 * k], part = leg[2 * k + 1];
            double3 r1, v1, r2, V2, u1, u2;
            if (t + T > trip.latest + 400 * kDay) return noFlight(100 + (t + T - trip.latest) / kYear);
            planets.at(o.planets[k + 1], fmin(t + T, trip.latest), r2, V2);
            if (!keplerStep(r, v, part * T, muSun, r1, v1) || !restOfLeg(r1, v1, r2, (1 - part) * T, u1, u2)) return noFlight(100);
            const double3 dv = u1 - v1, in = u2 - V2;
            middle += norm(dv);
            if (sums) sums->leave[k] = v - V;
            const double low = !trip.aroundPlanet() ? 0 : (k == 0 && fromCentre ? 0 : tooLow(r, v, r1, v1, part * T)) + tooLow(r1, u1, r2, u2, (1 - part) * T);
            val.over += low;
            if (o.planets[k] == o.planets[k + 1]) val.over += tooSlow(o.planets[k], r, norm(v - V)) + tooSlow(o.planets[k], r2, norm(in));
            val.over += fmax(0.0, tooNear(o.planets[k], o.planets[k + 1], t, T, [&](double s, double3& rs, double3& vs) {
                return s < part * T ? keplerStep(r, v, s, muSun, rs, vs) : keplerStep(r1, u1, s - part * T, muSun, rs, vs); }));
            if (plan) plan->tooLow += low;
            if (plan) { plan->middleT.push_back(t + part * T); plan->middle.push_back(dv); plan->middleAt.push_back({ t + part * T, r1, v1 }); }
            t += T; r = r2; V = V2;
            if (k == legs - 1) { count(1, -in); break; }
            // The slingshot, with a push along the flight at its closest point.
            const double close = exp(pass[3 * k]), beta = pass[3 * k + 1], extra = passPush(pass[3 * k + 2]), mu = trip.gm(o.planets[k + 1]);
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
        judge(val, t0 - fall[0], t + fall[1], total);
        if (plan) { plan->middleSum = middle; plan->flight = plan->nodes.back().t - plan->nodes.front().t; plan->over = val.over; }
        return val;
    }

    // ---- The same flight, seen leg by leg. The unknowns of fly() hang together: a slingshot that turns a little more throws the
    // ship far off in all that comes after it. Here every leg begins with a speed of its own, and a slingshot is whatever joins
    // it to the leg before (swing()). That is what a local search needs.
    struct Path {
        // Departure; for every leg its time, when its push comes (part of the leg) and the speed at its begin, seen from the
        // body (as in Frame), or, from an orbit around the centre, the push and two angles as in fly(). After the legs: the turn
        // of the flight in that orbit, the push at the start's own planet, the one at the target's.
        std::vector<double> y;
        std::vector<LegKind> kinds;                        // of the legs: that speed counts from an arc of this kind (kLoop: from none)
        double* leg(int k) { return &y[1 + 5 * k]; }
        const double* leg(int k) const { return &y[1 + 5 * k]; }
        explicit Path(int legs = 0) : y(1 + 5 * legs + 3, 0.0), kinds(legs, kLoop) { for (int k = 0; k < legs; k++) leg(k)[1] = 0.5; }
        double* rest() { return &y[y.size() - 3]; }
        const double* rest() const { return &y[y.size() - 3]; }
    };
    // A leg from time t on: the speeds from the bodies at its ends, its push in deep space, and how far it is over some limits
    // (below 0: within): too low past the centre before and after the push, too slow to get away from its body and back, too
    // near its planets on the way.
    static constexpr int kLegLimits = 5;
    struct LegAt { double3 out{}, in{}, deep{}; double limit[kLegLimits] = { -1, -1, -1, -1, -1 }; bool ok = false; };
    LegAt legAt(const Order& o, int k, LegKind kind, double t, const double* u, double turn0) const {
        LegAt a;
        const double T = u[0], part = u[1];
        if (t + T > trip.latest + 400 * kDay) return a;
        const bool local = trip.aroundPlanet(), orbit = k == 0 && fromCentre;
        double3 r, V{}, v, r1, v1, r2, V2, u1, u2;
        planets.at(o.planets[k + 1], fmin(t + T, trip.latest), r2, V2);
        bool pushes = true;
        if (orbit) {
            double3 place, way;
            if (!(fabs(u[4]) < 1)) return a;
            fromOrbit(o, t, u[3], u[4], turn0, place, way);
            r = trip.fromLow * place; v = (ends[0].orbitSpeed + u[2]) * way;
        } else {
            planets.at(o.planets[k], fmin(t, trip.latest), r, V);
            v = V + Frame(r, V).out({ u[2], u[3], u[4] });
            if (kind != kLoop) {
                if (!LambertArc::solve(r, r2, T, muSun, pole, u1, u2, kind)) return a;
                pushes = u[2] != 0 || u[3] != 0 || u[4] != 0;
                if (pushes) v = v + (u1 - V); else v = u1;
            }
        }
        if (pushes) {
            if (!keplerStep(r, v, part * T, muSun, r1, v1) || !restOfLeg(r1, v1, r2, (1 - part) * T, u1, u2)) return a;
            a.deep = u1 - v1;
            if (local) { if (!orbit) a.limit[0] = below(r, v, r1, v1, part * T); a.limit[1] = below(r1, u1, r2, u2, (1 - part) * T); }
        } else if (local) a.limit[1] = below(r, u1, r2, u2, T);
        a.out = v - V; a.in = u2 - V2;
        if (!local) a.limit[4] = tooNear(o.planets[k], o.planets[k + 1], t, T, [&](double s, double3& rs, double3& vs) {
            return !pushes || s < part * T ? keplerStep(r, v, s, muSun, rs, vs) : keplerStep(r1, u1, s - part * T, muSun, rs, vs); });
        if (o.planets[k] == o.planets[k + 1]) { a.limit[2] = kKms * (leastToReturn(o.planets[k], r) - norm(a.out)); a.limit[3] = kKms * (leastToReturn(o.planets[k], r2) - norm(a.in)); }
        a.ok = true;
        return a;
    }

    // ---- The same order without pushes in deep space: every leg is one arc, and every slingshot pushes at its closest point
    // so much that it joins the arcs before and after it. Only times are unknown (the departure and every leg), so the whole
    // range can be searched well.
    using Kinds = std::vector<LegKind>;                    // of all legs
    std::vector<Range> glideRanges(const Order& o, const Kinds& kinds, double part = 0, double within = 1e300) const {
        const std::vector<Range> all = ranges(o, part, within);
        std::vector<Range> r{ all[0] };
        for (int k = 0; k < o.legs(); k++) {
            r.push_back(all[4 + (o.viaStart ? 1 : 0) + 2 * k]);
            r.back().lo = legTimes(o.planets[k], o.planets[k + 1], kinds[k]).lo; r.back().hi = fmax(r.back().hi, 1.2 * r.back().lo);
        }
        for (int k = 1; k < o.legs(); k++) if (kinds[k] == kLoop) r.push_back({ -kPi, kPi, true });
        return r;
    }
    // A slingshot from `in` to `out` (both from the body): its closest point and push, and what is left to push after it.
    // smooth: for a local search, without a bend where it can just turn that far. The closest point may then be too low (which
    // makes the push there smaller: that counts as missing too), and below 0 `missing` tells how far it is from that.
    struct Swing { double low, extra, missing; };
    Swing swing(int planet, double3 in, double3 out, bool smooth = false) const {
        const double mu = trip.gm(planet), u2 = dot(in, in), w2 = dot(out, out), least = trip.lowestPass(planet), most = farPass[planet];
        const double angle = acos(fmax(-1.0, fmin(1.0, dot(in, out) / sqrt(u2 * w2))));
        auto turn = [&](double low) { return asin(1 / (1 + low * u2 / mu)) + asin(1 / (1 + low * w2 / mu)); };
        auto push = [&](double low) { return sqrt(w2 + 2 * mu / low) - sqrt(u2 + 2 * mu / low); };
        auto left = [&](double a) { return 2 * sqrt(w2) * sin(0.5 * a); };
        const double lacks = angle - turn(least), tooMuch = turn(most) - angle;
        if (tooMuch >= 0) return { most, push(most), left(tooMuch) };
        if (lacks <= 0 || smooth) {
            // Newton's method, from what would be right if both speeds were the same.
            const double lowest = smooth ? 0.3 * least : least;
            double low = fmin(most, fmax(lowest, mu / sqrt(u2 * w2) * (1 / sin(0.5 * angle) - 1)));
            for (int i = 0; i < 12; i++) {
                const double a = low * u2 / mu, b = low * w2 / mu;
                const double step = (turn(low) - angle) / (sqrt(a / (a + 2)) / (1 + a) + sqrt(b / (b + 2)) / (1 + b));
                const double was = low;
                low = fmin(most, fmax(lowest, low * exp(fmin(1.0, fmax(-1.0, step)))));
                if (fabs(low - was) < 1e-10 * low) break;
            }
            if (!smooth) return { low, push(low), 0 };
            const double p = push(low);
            return { low, p, left(fmax(lacks, tooMuch)) + fabs(push(least)) - fabs(p) };
        }
        // It cannot turn that far, so the rest is pushed far out. That changes the speed a little as well: the push at the
        // closest point, somewhere from none to all of it, is the one with the least sum. `slope`: of the sum there.
        const double w = sqrt(w2), whole = push(least), sign = whole < 0 ? -1 : 1, free2 = 2 * mu / least, before = sqrt(u2 + free2), in0 = asin(1 / (1 + least * u2 / mu));
        double miss = 0;
        auto slope = [&](double p) {
            const double q = before + p, a2 = q * q - free2, a = sqrt(a2), c = least * a2 / mu, d = angle - in0 - asin(1 / (1 + c));
            const double cd = d > 0 ? cos(d) : 1, sd = d > 0 ? sin(d) : 0;
            miss = sqrt(fmax(1e-20, w2 + a2 - 2 * w * a * cd));
            return sign + (a - w * cd + w * sd * 2 * c / ((1 + c) * sqrt(c * (c + 2)))) / miss * q / a;
        };
        // Between p0 (nearer to none) and p1 the slope, seen from none to all, goes from below 0 to above 0.
        double p0 = 0, p1 = whole, s0 = sign * slope(0);
        if (s0 >= 0) return { least, 0, miss };
        double s1 = sign * slope(whole), p = whole;
        if (s1 > 0) for (int i = 0, last = 0; i < 8; i++) {   // regula falsi (Illinois)
            p = (p0 * s1 - p1 * s0) / (s1 - s0);
            const double t = sign * slope(p);
            if (fabs(t) < 1e-6) break;
            if (t < 0) { p0 = p; s0 = t; if (last < 0) s1 *= 0.5; last = -1; } else { p1 = p; s1 = t; if (last > 0) s0 *= 0.5; last = 1; }
        }
        return { least, p, miss };
    }
    // A leg back to the same body is better flown another way: out into an orbit that takes a whole number of the body's
    // years, with a small push at its far end that changes the speed at which the ship meets the body again. The ship's speed
    // at the begin of such a loop of about the time T, and the least v-inf for it.
    double speedOfLoop(int body, double3 r, double T) const {
        const double P = periodOf(body), a = cbrt(muSun * pow(fmax(1.0, ::round(T / P)) * P / (2 * kPi), 2));
        return sqrt(muSun * (2 / norm(r) - 1 / a));
    }
    double leastForLoop(int body, double3 r, double3 V, double T) const {
        return fmax(fabs(speedOfLoop(body, r, T) - norm(V)), 1.001 * leastToReturn(body, r));
    }
    // The ways into it with v-inf w are a circle around the body's own velocity: the one on this side.
    double3 intoLoop(int body, double3 r, double3 V, double T, double w, double3 side) const {
        const double v = speedOfLoop(body, r, T), Vn = norm(V), c = w > 0 ? fmax(-1.0, fmin(1.0, (v * v - Vn * Vn - w * w) / (2 * Vn * w))) : 1;
        return w * (c * unit(V) + sqrt(1 - c * c) * side);
    }
    // (The push comes a little before the far end: from exactly opposite the body, the arc back could lie in any plane.)
    static constexpr double kHalfLoop = 0.46;
    // After a slingshot the place on the circle is one more unknown. path (optional): the same flight leg by leg.
    Value glide(const Order& o, const double* x, const Kinds& kinds, Path* path = nullptr) const {
        const int legs = o.legs();
        const double* g = x + 1;
        double t = x[0], own0 = 0, fall0 = 0, middle = 0, total = 0;
        const double t0 = t, *way = g + legs;
        Value val;
        double3 r, V, in{};
        planets.at(o.planets[0], t, r, V);
        if (path) { *path = Path(legs); path->y[0] = t; }
        for (int k = 0; k < legs; k++) {
            const double T = g[k];
            double3 r2, V2, u1, u2;
            if (t + T > trip.latest + 400 * kDay) { val.over += 100 + (t + T - trip.latest) / kYear; val.arrival = kNever; return val; }
            planets.at(o.planets[k + 1], fmin(t + T, trip.latest), r2, V2);
            constexpr double part = kHalfLoop;
            double3 out;
            if (kinds[k] == kLoop) {
                const double least = leastForLoop(o.planets[k], r, V, T);
                double3 side = squareTo(V, k == 0 ? r : in);
                if (k > 0) side = turned(side, unit(V), *way++);
                out = intoLoop(o.planets[k], r, V, T, k == 0 ? least : fmax(least, norm(in)), side);
                double3 r1, v1, u;
                if (!keplerStep(r, V + out, part * T, muSun, r1, v1) || !LambertArc::solve(r1, r2, (1 - part) * T, muSun, pole, u, u2)) { val.over += 100; val.arrival = kNever; return val; }
                middle += norm(u - v1);
                if (trip.aroundPlanet()) val.over += tooLow(r, V + out, r1, v1, part * T) + tooLow(r1, u, r2, u2, (1 - part) * T);
            } else {
                if (!LambertArc::solve(r, r2, T, muSun, pole, u1, u2, kinds[k])) { val.over += 100; val.arrival = kNever; return val; }
                if (trip.aroundPlanet()) val.over += tooLow(r, u1, r2, u2, T);
                else val.over += fmax(0.0, tooNear(o.planets[k], o.planets[k + 1], t, T, [&](double s, double3& rs, double3& vs) { return keplerStep(r, u1, s, muSun, rs, vs); }));
                out = u1 - V;
            }
            if (k == 0) {
                own0 = ownFor(0, o.viaStart, t, out);
                const EndPoint e = endPoint(0, t, out, o.viaStart, own0, false);
                total += burns[0].timed(e.push); middle += e.on; val.over += e.bad(); fall0 = e.fall;
            } else {
                const Swing s = swing(o.planets[k], in, out);
                middle += fabs(s.extra) + s.missing;
            }
            if (path) {
                double* u = path->leg(k);
                u[0] = T; path->kinds[k] = kinds[k];
                if (kinds[k] == kLoop) { u[1] = part; const double3 more = Frame(r, V).in(out); u[2] = more.x; u[3] = more.y; u[4] = more.z; }
            }
            in = u2 - V2;
            if (o.planets[k] == o.planets[k + 1]) val.over += tooSlow(o.planets[k], r, norm(out)) + tooSlow(o.planets[k], r2, norm(in));
            t += T; r = r2; V = V2;
        }
        const double ownN = ownFor(1, o.viaEnd, fmin(t, trip.latest), -in);
        const EndPoint e = endPoint(1, fmin(t, trip.latest), -in, o.viaEnd, ownN, false);
        middle += e.on; total += burns[1].timed(e.push) + middle; val.over += e.bad();
        if (path) { path->rest()[1] = own0; path->rest()[2] = ownN; }
        judge(val, t0 - fall0, t + e.fall, total);
        return val;
    }
    // From the unknowns of fly() to a Path and back. (No legs if there is no such flight.)
    Path pathOf(const Order& o, const std::vector<double>& x) const {
        const int legs = o.legs(), firstLeg = 4 + (fromCentre ? 1 : 0) + (o.viaStart ? 1 : 0);
        Sums q;
        if (fly(o, x.data(), false, nullptr, &q).arrival >= kNever) return Path(0);
        Path p(legs);
        p.y[0] = x[0];
        if (fromCentre) p.rest()[0] = x[4];
        if (o.viaStart) p.rest()[1] = x[firstLeg - 1];
        if (o.viaEnd) p.rest()[2] = x.back();
        double t = x[0];
        for (int k = 0; k < legs; k++) {
            double* u = p.leg(k);
            u[0] = x[firstLeg + 2 * k]; u[1] = x[firstLeg + 2 * k + 1];
            if (k == 0 && fromCentre) { for (int i = 0; i < 3; i++) u[2 + i] = x[1 + i]; t += u[0]; continue; }
            double3 r, V, r2, V2, u1, u2;
            planets.at(o.planets[k], fmin(t, trip.latest), r, V); t += u[0]; planets.at(o.planets[k + 1], fmin(t, trip.latest), r2, V2);
            double3 more = q.leave[k];
            double off = 0.05 * norm(V);
            for (LegKind kind : kindsFor(o.planets[k], o.planets[k + 1])) {
                if (kind == kLoop || !LambertArc::solve(r, r2, u[0], muSun, pole, u1, u2, kind)) continue;
                const double3 d = V + q.leave[k] - u1;
                if (norm(d) < off) { off = norm(d); p.kinds[k] = kind; more = d; }
            }
            if (p.kinds[k] != kLoop && norm(more) < 1e-8) more = { 0, 0, 0 };
            more = Frame(r, V).in(more);
            u[2] = more.x; u[3] = more.y; u[4] = more.z;
        }
        return p;
    }
    std::vector<double> unknownsOf(const Order& o, const Path& p) const {
        const int legs = o.legs();
        const double* rest = p.rest();
        std::vector<double> x{ p.y[0] }, passes, times;
        double t = p.y[0];
        double3 in{};
        for (int k = 0; k < legs; k++) {
            const double* u = p.leg(k);
            const LegAt a = legAt(o, k, p.kinds[k], t, u, rest[0]);
            if (!a.ok) return {};
            double part = u[1];
            double3 r, V;
            planets.at(o.planets[k], fmin(t, trip.latest), r, V);
            if (k == 0) {
                if (fromCentre) x.insert(x.end(), { u[2], u[3], u[4], rest[0] });
                else { const double3 w = Frame(r, V).in(unit(a.out)); x.insert(x.end(), { norm(a.out), atan2(w.y, w.x), w.z }); }
                if (o.viaStart) x.push_back(rest[1]);
            } else {
                const Swing s = swing(o.planets[k], in, a.out);
                if (s.missing > 0 && !(norm(a.deep) > 0)) part = 0.03;      // (the rest of the turn is that leg's push)
                const double3 i = unit(in), j = unit(cross(i, V)), c = cross(i, j), q = a.out - dot(a.out, i) * i;
                passes.insert(passes.end(), { log(s.low), atan2(dot(q, c), dot(q, j)), fromPush(s.extra) });
            }
            times.push_back(u[0]); times.push_back(part);
            in = a.in; t += u[0];
        }
        x.insert(x.end(), times.begin(), times.end()); x.insert(x.end(), passes.begin(), passes.end());
        if (o.viaEnd) x.push_back(rest[2]);
        return x;
    }
    // The kinds of legs there are from one body to another.
    Kinds kindsFor(int from, int to) const {
        Kinds all{ kArc };
        if (from == to) all.push_back(kLoop);
        for (int k = 2; k < 6; k++) if (const Range r = legTimes(from, to, (LegKind)k); r.lo < r.hi) all.push_back((LegKind)k);
        return all;
    }
    static Kinds arcs(const Order& o) { return Kinds(o.legs(), kArc); }
    // Of each leg some kind, at random: mostly the simple ones, loops or arcs of less than one turn.
    Kinds kindsOf(const Order& o, unsigned long long seed) const {
        std::mt19937_64 rng(seed);
        const bool loops = rng() % 2;
        Kinds some = arcs(o);
        for (int k = 0; k < o.legs(); k++) {
            const Kinds all = kindsFor(o.planets[k], o.planets[k + 1]);
            if (o.planets[k] == o.planets[k + 1] && (loops || rng() % 2)) some[k] = kLoop;
            else if (rng() % 4 == 0) some[k] = all[rng() % all.size()];
        }
        return some;
    }
    double arrival(double t0, double t) const { return backward ? trip.leaveTo - t0 : t - trip.leaveFrom; }
    // The arrival of a flight from t0 to t with so many pushes, and the limits that it breaks.
    void judge(Value& val, double t0, double t, double total) const {
        val.arrival = arrival(t0, t);
        val.over += weight * kKms * fmax(0.0, total - fuel);
        double late[kTimeLimits];
        timeLimits(t0, t, late);
        for (double l : late) val.over += fmax(0.0, l);
    }
    // How far a flight is over the limits of time (below 0: within).
    static constexpr int kTimeLimits = 5;
    static constexpr int kOtherLimits = 2 + kTimeLimits + 1;   // of a flight, besides kLegLimits for every leg (2: EndPoint::lacks, 1: tooLate)
    void timeLimits(double t0, double t, double* late) const {
        late[0] = (t - t0 - trip.maxFlight) / lateUnit; late[1] = (trip.leaveFrom - t0) / lateUnit; late[2] = (t - trip.latest) / lateUnit; late[3] = (mustEnd - t) / lateUnit; late[4] = (t0 - trip.leaveTo) / lateUnit;
    }

    // How far an arc of time T from (r, v) to (r2, v2) goes below the lowest pass of the centre, in parts of that (below 0: it
    // does not).
    double below(double3 r, double3 v, double3 r2, double3 v2, double T) const {
        const double inverse = 2 / norm(r) - dot(v, v) / muSun;   // 1 / half the long axis
        const bool passes = (dot(r, v) < 0 && dot(r2, v2) > 0) || (inverse > 0 && T * sqrt(muSun * inverse * inverse * inverse) > 2 * kPi);
        double low = fmin(norm(r), norm(r2));
        if (passes) { const double3 h = cross(r, v); const double p = dot(h, h) / muSun; low = p / (1 + sqrt(fmax(0.0, 1 - p * inverse))); }
        return 1 - low / trip.lowestPass(trip.centre);
    }
    double tooLow(double3 r, double3 v, double3 r2, double3 v2, double T) const { const double b = below(r, v, r2, v2, T); return b > 0 ? 0.1 + b : 0; }

    // A leg from a body (at r) back to itself needs so much v-inf, there and back, to get out of the body's gravity, which the
    // arcs leave out. And how much too slow w is for that, km/s.
    double leastToReturn(int body, double3 r) const {
        const double mu = trip.gm(body), edge = norm(r) * cbrt(mu / (3 * muSun));
        return sqrt(mu / edge);
    }
    double tooSlow(int body, double3 r, double w) const { return kKms * fmax(0.0, leastToReturn(body, r) - w); }
    // A leg that takes more than a year of the planet it leaves can pass that planet again on the way, a year after the start; or
    // the planet it goes to, a year before the end. The arcs leave out what the planet's pull does then, so such a leg has to
    // keep away from it. How much too near it comes (below 0: it does not). t, T: its start and time; ship: where it is s after
    // the start.
    template <class Ship> double tooNear(int from, int to, double t, double T, const Ship& ship) const {
        constexpr double kAway = 6;                        // times as far as the planet's gravity rules
        double most = -1;
        if (trip.aroundPlanet()) return most;
        for (int end : { 0, 1 }) {
            const int p = end ? to : from;
            const double P = years[p];
            for (double s = P; s < T - 0.1 * P; s += P) {
                const double at = end ? T - s : s;
                double3 R, V, r, v;
                planets.at(p, fmin(t + at, trip.latest), R, V);
                if (!ship(at, r, v)) continue;
                const double3 d = r - R, w = v - V;
                const double w2 = dot(w, w), later = -dot(d, w) / w2;
                if (at + later < 0.1 * P || at + later > T - 0.1 * P) continue;   // (that is the start or the end itself)
                most = fmax(most, 1 - norm(d + later * w) / (kAway * norm(R) * cbrt(trip.gm(p) / (3 * muSun))));
            }
        }
        return most;
    }

    // The start (k 0) or the target (1), left with v-inf w from its planet at time t (an arrival: the reversed one).
    // own: the unknown of its way, see ownFor().
    EndPoint endPoint(int k, double t, double3 w, Way way, double own, bool real) const {
        const TripEnd& e = ends[k];
        EndPoint o;
        o.lacks = -1; o.own = own;
        if (!e.moon) { o.leave = w; o.push = e.push(norm(w)); return o; }
        if (way == kVia) o.on = fabs(own);
        if (!real) {
            const double wn = norm(w), st = tilt(k, t, w);
            if (way == kWide) {
                const TripEnd::Loop l = e.wide(wn, fabs(st), { e.R, e.V }, e.loopFor(wn, st, own));
                o.push = e.push(l.moon); o.on = l.extra + l.push; o.fall = fmin(l.time(), 3 * kLongestLoop); o.lacks = l.lacks;
            } else o.push = e.push(way ? e.viaPlanet(wn, st, own, o.lacks) : e.straight(wn, st));
            return o;
        }
        const double back = k ? -1 : 1;                    // flown backwards, a moon goes round the other way
        double3 m, vm;
        auto moonAt = [&](double s) {                      // (outside of the days with bodies as if alone with its planet)
            const double in = fmax(0.0, fmin(s, this->w.end()));
            const ShipState M = this->w.force->body(e.body, in), P = this->w.force->body(e.planet, in);
            m = M.r - P.r; vm = M.v - P.v;
            if (s != in) { double3 r, v; if (keplerStep(m, vm, s - in, e.muP + e.mu, r, v)) { m = r; vm = v; } }
            vm = back * vm;
        };
        moonAt(t);
        if (way == kStraight) {
            double3 v;
            if (!e.straightOut(m, w, v, o.lacks)) { o.lacks = 1; o.push = 1; return o; }
            o.leave = v - vm;
        } else if (way == kVia) {
            const double wn = norm(w); const double3 s = (1 / wn) * w;
            o.out = sqrt(wn * wn + 2 * e.muP / e.lowP); o.in = o.out - own;
            const double eo = e.lowP * o.out * o.out / e.muP - 1;
            double nu = 0, vt = 0, vr = 0, slow = 0;
            for (int pass = 0; pass < 3; pass++) {         // the moon's distance depends a little on the time of the fall
                const double R = norm(m), least = e.toReach(R), in = fmax(least, o.in), ei = e.lowP * in * in / e.muP - 1;
                slow = least - o.in;
                vt = e.lowP * in / R; vr = sqrt(fmax(0.0, in * in - 2 * e.muP / e.lowP + 2 * e.muP / R - vt * vt));
                nu = acos(fmax(-1.0, fmin(1.0, (e.lowP * (1 + ei) / R - 1) / ei)));
                o.fall = fallTime(e.muP, e.lowP, ei, nu);
                moonAt(t - back * o.fall);
            }
            const double3 mu = unit(m);
            const double turn = nu + acos(-1 / eo), apart = acos(fmax(-1.0, fmin(1.0, dot(mu, s))));
            o.lacks = fmax(fabs(apart - (turn > kPi ? 2 * kPi - turn : turn)) - 0.05, kKms * slow);   // the solver bends the rest
            double3 n = cross(mu, s);
            n = norm(n) > 1e-4 ? (turn > kPi ? -1.0 : 1.0) * unit(n) : squareTo(s, cross(m, vm));
            o.place = turned(s, n, -acos(-1 / eo)); o.flight = cross(n, o.place);
            const double3 from = turned(o.place, n, -nu);
            o.leave = (-vr) * from + vt * cross(n, from) - vm;
        } else {
            // Of the loops in the row that end where the moon is, the one closest to the loop asked for. late: how much later than
            // the ship the moon is there; it grows along the row, because the loops take longer.
            const double wn = norm(w), P = 2 * kPi * e.R / e.V; const Range row = ownRange(k, kWide);
            double x = fmin(row.hi, fmax(row.lo, own)), late = 0, lastX = 0, lastLate = 0, lastTime = 0, slope = 0;
            Range between{ -1, 1e9 };                      // (an earlier step with the moon too early, and one with it too late)
            for (int i = 0; i < 24; i++) {
                const double3 z = unit(cross(m, vm)), s = (1 / wn) * w;
                const double st = dot(s, z), side = st < 0 ? -1 : 1;
                const double3 along = squareTo(z, w), beside = cross(z, along);
                auto there = [&](double3 a) { return a.x * along + a.y * beside + (side * a.z) * z; };
                TripEnd::Track track(m, vm, e.muP + e.mu);
                track.e = { dot(track.e, along), dot(track.e, beside), 0 };
                const TripEnd::Loop l = e.wide(wn, fabs(st), track, e.loopFor(wn, st, x));
                o.on = l.extra + l.push; o.fall = l.time(); o.lasts = l.second; o.low = l.low; o.in = l.in; o.out = l.out; o.lacks = l.lacks;
                o.place = there(l.place); o.flight = there(l.flight); o.at = there(l.at); o.before = there(l.before); o.after = there(l.after);
                moonAt(t - back * l.time());
                const double3 to = there(l.start);
                late = atan2(dot(cross(m, to), z), dot(m, to)) * P / (2 * kPi);
                o.leave = there(l.leave) - vm;
                // The first look only says about when the ship leaves the moon, whose orbit changes a little until then.
                if (i > 0) {
                    late += P * round((lastLate + l.time() - lastTime - late) / P);        // (the same turn of the moon as before)
                    if (fabs(late) < 1e-5 || (fabs(late) < 1e-2 && fabs(late) > 0.5 * fabs(lastLate))) break;   // (or as close as the digits allow)
                    slope = fmax(0.005 * l.time(), fmin(l.time(), x != lastX ? (late - lastLate) / (x - lastX) : 0.2 * l.time()));
                    const double turn = late < 0 && x >= row.hi ? P : late > 0 && x <= row.lo ? -P : 0;   // no longer loop there, or no quicker one
                    if (turn != 0) { late += turn; between = { -1, 1e9 }; }
                    (late < 0 ? between.lo : between.hi) = x;
                }
                lastX = x; lastLate = late; lastTime = l.time();
                if (i == 0) continue;
                x = fmin(row.hi, fmax(row.lo, x - fmax(-2.0, fmin(2.0, late / slope))));
                if (fabs(late) > 0.01 * P && (x <= between.lo || x >= between.hi)) {
                    if (between.hi - between.lo > 2e-3) x = 0.5 * (between.lo + between.hi);
                    else between = { -1, 1e9 };            // (they were about the moon's orbit at another date)
                }
            }
            if (!(fabs(late) < 0.1)) { o.fall = 0; o.lacks = 1; o.push = 1; return o; }
            o.own = x;                                     // (from there the next search begins)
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
    void addEnd(Plan& p, int k, double t, const EndPoint& e, Way way) const {
        const TripEnd& E = ends[k];
        // The low point of an orbit that is left along the flight with v-inf `leave`: the orbit closest to the plane the
        // planets move in.
        const double wn = norm(e.leave), ecc = 1 + E.low * wn * wn / E.mu;
        const double3 n = squareTo(e.leave, k ? -pole : pole), place = turned(unit(e.leave), n, -acos(-1 / ecc));
        const double3 q = cross(n, place);
        const double fast = E.orbitSpeed + e.push;
        PlanNode own = k ? PlanNode{ E.body, t, E.low, place, -q, fast, E.orbitSpeed } : PlanNode{ E.body, t, E.low, place, q, E.orbitSpeed, fast };
        (k ? p.brake : p.push) = e.push;
        if (way == kStraight) { p.nodes.push_back(own); return; }
        own.t += k ? e.fall : -e.fall;
        const double low = way == kWide ? e.low : E.lowP;
        const PlanNode pass = k ? PlanNode{ E.planet, t, low, e.place, -e.flight, e.out, e.in } : PlanNode{ E.planet, t, low, e.place, e.flight, e.in, e.out };
        p.nodes.push_back(k ? pass : own); p.nodes.push_back(k ? own : pass);
        double3 at, v, r1, v1;
        if (way == kWide) {
            const double push = k ? t + e.lasts : t - e.lasts;
            planets.at(E.planet, push, at, v);
            p.wide[k] = true;
            p.middleT.push_back(push); p.middle.push_back(e.after - e.before); p.middleAt.push_back({ push, at + e.at, v + (k ? -e.after : e.before) });
            return;
        }
        const double half = 0.5 * (own.t + t);
        planets.at(E.planet, half, at, v);
        if (!keplerStep(E.lowP * e.place, (k ? -e.in : e.in) * e.flight, half - t, E.muP, r1, v1)) { r1 = E.lowP * e.place; v1 = { 0, 0, 0 }; }
        p.middleT.push_back(half); p.middle.push_back({ 0, 0, 0 }); p.middleAt.push_back({ half, at + r1, v + v1 });
    }

    // ---- All orders and dates at once, by a timetable (route_timetable.h).
    // May a flight go from planet p to planet q? The same rules as in orders().
    bool follows(int p, int q) const {
        const int a = ends[0].planet, b = ends[1].planet, farther = std::max(a, b);
        const int last = a > b ? q : p, next = a > b ? p : q;
        return next == farther || (next <= 4 ? last <= 4 : next > last && next < farther);
    }
    struct Draft { Order order; std::vector<double> x; Kinds kinds; };   // x: for glide()
    std::vector<Draft> drafts(int count, int each) const {
        TimetableTrip T;
        const int a = ends[0].planet, b = ends[1].planet;
        T.from = a; T.to = b;
        for (int p : trip.passBodies) if (p <= 4 || (p > std::min(a, b) && p < std::max(a, b))) T.passes.push_back(p);
        T.follows = [&](int p, int q) { return follows(p, q); };
        T.least = trip.minPasses; T.most = trip.maxPasses;
        for (int k = 0; k < 2; k++) T.ways[k] = mostWay(k) + 1;
        T.lateStart = T.ways[0] > kWide ? kLongestLoop : 0;
        T.leaveFrom = trip.leaveFrom; T.leaveTo = trip.leaveTo; T.latest = trip.latest; T.longest = trip.maxFlight;
        T.fuel = fuel; T.muSun = muSun; T.pole = pole;
        T.at = [&](int p, double t, double3& r, double3& v) { planets.at(p, t, r, v); };
        T.gm = [&](int p) { return trip.gm(p); }; T.lowest = [&](int p) { return trip.lowestPass(p); }; T.period = [&](int p) { return periodOf(p); };
        T.times = [&](int p, int q, LegKind kind, double& lo, double& hi) { const Range r = legTimes(p, q, kind); lo = r.lo; hi = r.hi; return lo < hi; };
        T.burn = [&](bool target, double t, double3 w, int way, double& time) {
            t = fmin(t, trip.latest);
            const EndPoint e = endPoint(target, t, w, (Way)way, ownFor(target, (Way)way, t, w), false);
            time = e.fall;
            return burns[target].timed(e.push) + e.on + e.bad() / kKms;
        };
        T.loop = [&](double t, double time, double3& out, double3& in) {
            double3 r, V, r1, v1, r2, V2, u, u2;
            planets.at(a, t, r, V); planets.at(a, fmin(t + time, trip.latest), r2, V2);
            out = intoLoop(a, r, V, time, leastForLoop(a, r, V, time), squareTo(V, r));
            if (!keplerStep(r, V + out, 0.5 * time, muSun, r1, v1) || !LambertArc::solve(r1, r2, 0.5 * time, muSun, pole, u, u2)) return -1.0;
            in = u2 - V2;
            return norm(u - v1);
        };
        // Where the fuel limit may be broken, or no route comes near it, those that take the least, however much that is.
        T.leastFuel = weight < 1;
        std::vector<TimetableRoute> routes = timetableRoutes(T, count, each);
        for (double more : { 2.5e-3, 5e-3, kOpenRoom }) if (routes.empty()) { T.leastFuel = true; T.fuel = fuel + more; routes = timetableRoutes(T, count, each); }
        std::vector<Draft> out;
        for (const TimetableRoute& r : routes) {
            Draft d; d.order.planets = r.planets; d.order.viaStart = (Way)r.ways[0]; d.order.viaEnd = (Way)r.ways[1]; d.kinds = r.kinds;
            d.x.push_back(r.t[0]);
            for (size_t k = 1; k < r.t.size(); k++) d.x.push_back(r.t[k] - r.t[k - 1]);
            for (int k = 1; k < d.order.legs(); k++) if (d.kinds[k] == kLoop) d.x.push_back(0);
            out.push_back(d);
        }
        return out;
    }

    // ---- Search: differential evolution that learns its own step sizes (after Tanabe and Fukunaga's L-SHADE).
    struct Found { Value value{ 1e9, kNever }; std::vector<double> x; };
    // within: a later arrival than this counts as too late.
    template <class Fly> Found evolve(const Fly& flight, const std::vector<Range>& R, int tries, unsigned long long seed, const std::vector<std::vector<double>>& start = {}, double within = 1e300) const {
        auto value = [&](const std::vector<double>& x) {
            Value v = flight(x.data());
            if (v.arrival > within) v.over += (fmin(v.arrival, trip.leaveTo - trip.leaveFrom + trip.maxFlight) - within) / lateUnit;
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

    // ---- Local search: from one flight to the earliest arrival nearby within the limits, by sequential quadratic programming:
    // each step is the least of a model of the flight. In the model the arrival is quadratic and everything else is linear, but
    // the size of a push is taken as it is: it has a sharp bend at 0, and most pushes on the way are best at 0.
    //
    // What it needs to know of a flight: the arrival (in parts of arrivalUnit()) and a list of numbers. First km/s over the fuel
    // limit (or under it) without the pushes that follow; then those pushes in km/s: ones along a line, which count with either
    // sign, ones that count only above 0; then how far the flight is over the other limits (below 0: within); then pushes that
    // may go in any direction, three numbers each.
    static constexpr int kLegs = kMostPasses + 1, kNumbers = 1 + 2 * kMostPasses + (kLegLimits * kLegs + kOtherLimits) + 3 * kLegs;
    struct Seen { double arrival = 1e9; double v[kNumbers]; bool ok() const { return arrival < 1e9; } };
    struct Layout {                                        // how many of each, and where they begin
        int lines, aboves, limits, frees;
        int above() const { return 1 + lines; }
        int limit() const { return above() + aboves; }
        int free() const { return limit() + limits; }
        int all() const { return free() + 3 * frees; }
        double fuel(const Seen& a) const {
            double s = a.v[0];
            for (int k = 1; k < above(); k++) s += fabs(a.v[k]);
            for (int k = above(); k < limit(); k++) s += fmax(0.0, a.v[k]);
            for (int k = 0; k < frees; k++) s += norm(push(a, k));
            return s;
        }
        double over(const Seen& a) const { double s = 0; for (int k = limit(); k < free(); k++) s = fmax(s, a.v[k]); return s; }
        double3 push(const Seen& a, int k) const { const double* p = &a.v[free() + 3 * k]; return { p[0], p[1], p[2] }; }
    };
    // unit: a step of ordinary size, for every unknown. beat: the arrival of a route within the limits; if this one is far from
    // it after a few steps, it is given up (then without a result).
    // at: all(x) looks at a flight; so does changed(x, j) after keep(c), if only x[j] is not as in c.
    template <class At> static std::vector<double> descend(At& at, const Layout& n, std::vector<double> x, const std::vector<double>& lo, const std::vector<double>& hi, const std::vector<double>& unit, int most, double beat = kAnyTime) {
        std::vector<int> who;                              // the unknowns that may change
        for (int j = 0; j < (int)x.size(); j++) if (hi[j] > lo[j]) who.push_back(j);
        const int D = (int)who.size(), K = n.all();
        struct Slopes { std::vector<double> f, v; };       // v: D for every number
        auto slopesAt = [&](const std::vector<double>& c, const Seen& here, Slopes& s) {
            constexpr double h = 1e-4;
            s.f.resize(D); s.v.resize((size_t)K * D);
            std::vector<double> z = c;
            at.keep(c);
            for (int i = 0; i < D; i++) {
                const int j = who[i];
                const double way = c[j] + h * unit[j] > hi[j] ? -h : h;
                z[j] = c[j] + way * unit[j];
                const Seen p = at.changed(z, j);
                z[j] = c[j];
                s.f[i] = p.ok() ? (p.arrival - here.arrival) / way : 0;
                for (int k = 0; k < K; k++) s.v[(size_t)k * D + i] = p.ok() ? (p.v[k] - here.v[k]) / way : 0;
            }
        };
        // The model's unknowns: the step (D, in units), the size of every push, and what is over the fuel limit and the others.
        // A push in any direction is at least as large as its part in each: directions are added until that is its size.
        const int pushes = n.lines + n.aboves + n.frees, overFuel = D + pushes, overOther = overFuel + 1, N = overOther + 1;
        const int sizeOfFree = D + n.lines + n.aboves;
        std::vector<double3> dirs[kLegs];
        std::vector<double> B((size_t)D * D), M((size_t)N * N), g(N), low(N), high(N);
        LimitedLeast least;
        double worth = 1, price = 1;                       // of 1 km/s: what it brings, and what a flight pays that is over
        // hold: how much every number holds the step back.
        struct Step { std::vector<double> d; double fuel = 0, over = 0, gain = 0, longest = 0, hold[kNumbers] = {}; };
        std::vector<int> rowOf(n.limits);
        std::vector<std::pair<int, double3>> used;         // the directions in the model: of which push, and which way
        auto solve = [&](const std::vector<double>& c, const Seen& now, const Slopes& s, double reach, Step& out) {
            std::fill(M.begin(), M.end(), 0.0);
            for (int i = 0; i < D; i++) for (int j = 0; j < D; j++) M[(size_t)i * N + j] = B[(size_t)i * D + j];
            for (int j = D; j < N; j++) M[(size_t)j * N + j] = 1e-3 * (j < overFuel ? worth : price);
            for (int j = 0; j < N; j++) {
                g[j] = j < D ? s.f[j] : j < overFuel ? 0 : price;
                low[j] = j < D ? -fmin(reach, fmax(0.0, (c[who[j]] - lo[who[j]]) / unit[who[j]])) : 0;
                high[j] = j < D ? fmin(reach, fmax(0.0, (hi[who[j]] - c[who[j]]) / unit[who[j]])) : 1e30;
            }
            if (!least.start(N, M, g, low, high)) return false;
            // `sign` times number k is at most the model's unknown `size`.
            auto row = [&](int k, double sign, int size) {
                const double* v = &s.v[(size_t)k * D];
                double* a = least.row(-sign * now.v[k]);
                for (int j = 0; j < D; j++) a[j] = sign * v[j];
                a[size] = -1;
                return a;
            };
            double* fuel = row(0, 1, overFuel);
            for (int j = D; j < overFuel; j++) fuel[j] = 1;
            least.limit[0] -= 3e-5;                        // (a hair to spare)
            for (int k = 0; k < n.lines; k++) { row(1 + k, 1, D + k); row(1 + k, -1, D + k); }
            for (int k = 0; k < n.aboves; k++) row(n.above() + k, 1, D + n.lines + k);
            for (int k = 0; k < n.limits; k++) {           // those within reach
                const int e = n.limit() + k;
                double can = now.v[e];
                for (int j = 0; j < D; j++) can += reach * fabs(s.v[(size_t)e * D + j]);
                rowOf[k] = can > 0 ? (int)least.limit.size() : -1;
                if (can > 0) row(e, 1, overOther);
            }
            used.clear();
            const int first = (int)least.limit.size();
            auto addDirection = [&](int k, double3 u) {
                const int e = n.free() + 3 * k;
                const double *a = &s.v[(size_t)e * D], *b = a + D, *q = b + D;
                double* w = least.row(-dot(u, n.push(now, k)));
                for (int j = 0; j < D; j++) w[j] = u.x * a[j] + u.y * b[j] + u.z * q[j];
                w[sizeOfFree + k] = -1;
                used.push_back({ k, u });
            };
            for (int k = 0; k < n.frees; k++) for (const double3& u : dirs[k]) addDirection(k, u);
            const std::vector<double>& w = least.x;
            Seen model;                                    // the numbers after the step
            for (int turn = 0; ; turn++) {
                if (!least.solve()) return false;
                for (int k = 0; k < K; k++) { double q = now.v[k]; const double* v = &s.v[(size_t)k * D]; for (int j = 0; j < D; j++) q += v[j] * w[j]; model.v[k] = q; }
                std::pair<int, double3> more[kLegs]; int count = 0;
                for (int k = 0; k < n.frees; k++) {
                    const double3 q = n.push(model, k);
                    const double size = norm(q);
                    if (size > w[sizeOfFree + k] + 1e-5) more[count++] = { k, (1 / size) * q };
                }
                if (!count || turn >= 25) break;
                least.makeRoom(count);
                for (int i = 0; i < count; i++) addDirection(more[i].first, more[i].second);
            }
            out.fuel = n.fuel(model); out.over = n.over(model);
            std::fill(out.hold, out.hold + K, 0.0);
            out.hold[0] = least.hold(0);
            for (int k = 0; k < n.lines; k++) out.hold[1 + k] = least.hold(1 + 2 * k) - least.hold(2 + 2 * k);
            for (int k = 0; k < n.aboves; k++) out.hold[n.above() + k] = least.hold(1 + 2 * n.lines + k);
            for (int k = 0; k < n.limits; k++) if (rowOf[k] >= 0) out.hold[n.limit() + k] = least.hold(rowOf[k]);
            for (int k = 0; k < n.frees; k++) dirs[k].clear();
            for (size_t i = 0; i < used.size(); i++) {     // only the directions that count are kept for the next step
                const double m = least.hold(first + (int)i);
                if (!(m > 0)) continue;
                const auto& [k, u] = used[i];
                double* h = &out.hold[n.free() + 3 * k];
                h[0] += m * u.x; h[1] += m * u.y; h[2] += m * u.z;
                dirs[k].push_back(u);
            }
            out.d.assign(w.begin(), w.begin() + D);
            out.gain = out.longest = 0;
            for (int j = 0; j < D; j++) {
                out.gain -= s.f[j] * w[j]; out.longest = fmax(out.longest, fabs(w[j]));
                for (int i = 0; i < D; i++) out.gain -= 0.5 * w[j] * B[(size_t)j * D + i] * w[i];
            }
            return true;
        };
        auto after = [&](const std::vector<double>& c, const std::vector<double>& d) { std::vector<double> y = c; for (int j = 0; j < D; j++) y[who[j]] += unit[who[j]] * d[j]; return y; };
        Seen now = at.all(x);
        if (!now.ok()) return x;
        Slopes here, there;
        slopesAt(x, now, here);
        worth = 0.05 * now.arrival; price = now.arrival;
        auto fresh = [&] { std::fill(B.begin(), B.end(), 0.0); for (int j = 0; j < D; j++) B[(size_t)j * D + j] = 0.05; };
        fresh();
        for (int k = 0; k < n.frees; k++) { const double3 q = n.push(now, k); if (norm(q) > 1e-9) dirs[k].push_back((1 / norm(q)) * q); }
        double reach = 5, lastArrival = 1e300, lastOver = 1e300;
        bool stuck = false;
        Step step, again;
        std::vector<double> y, z, d(D), Bs(D);
        auto overOf = [&](const Seen& a) { return fmax(0.0, n.fuel(a)) + n.over(a); };
        for (int it = 0; it < most; it++) {
            const double over = overOf(now);
            if (it == 8 && std::isfinite(beat) && (over > 0.1 || now.arrival > 1.05 * beat)) return {};
            if (stuck) {                                   // once more with a new matrix, as long as that helps
                if (!(now.arrival < lastArrival * (1 - 2e-4)) && !(over < 0.9 * lastOver)) {
                    if (over < 1e-3 || price > 50 * now.arrival) break;
                    price *= 10;                           // (the limits count too little)
                }
                lastArrival = now.arrival; lastOver = over; stuck = false; reach = 2;
                fresh();
            }
            if (!solve(x, now, here, reach, step)) { stuck = true; continue; }
            if (step.hold[0] > 0) worth = step.hold[0];
            const double hoped = step.gain + price * (over - fmax(0.0, step.fuel) - step.over);
            if (hoped < 0 && step.gain > 1e-4 * now.arrival) { reach = 0.3 * fmin(reach, step.longest); if (reach < 1e-5) stuck = true; continue; }
            if (hoped < 1e-6 * now.arrival) { stuck = true; continue; }
            auto gainOf = [&](const Seen& a) { return a.ok() ? now.arrival - a.arrival + price * (over - overOf(a)) : -1e300; };
            y = after(x, step.d);
            Seen next = at.all(y);
            double gain = gainOf(next);
            // The flight is not quite like the model, so the step ends beside the limits: again, with every number moved by what
            // it was off there.
            for (int fix = 0; fix < 3 && next.ok() && !(gain > 0.7 * hoped); fix++) {
                Seen moved = now;
                for (int k = 0; k < K; k++) { const double* v = &here.v[(size_t)k * D]; double q = 0; for (int j = 0; j < D; j++) q += v[j] * step.d[j]; moved.v[k] = next.v[k] - q; }
                if (!solve(x, moved, here, reach, again)) break;
                z = after(x, again.d);
                const Seen other = at.all(z);
                const double g2 = gainOf(other);
                if (!(g2 > gain)) break;
                gain = g2; next = other; y.swap(z); std::swap(step, again);
            }
            if (!(gain > 0.05 * hoped)) {
                reach = 0.3 * fmin(reach, step.longest);
                if (reach < 1e-5) stuck = true;
                continue;
            }
            if (gain > 0.7 * hoped) { if (step.longest > 0.9 * reach) reach = fmin(20.0, 2 * reach); }
            else if (gain < 0.3 * hoped) reach *= 0.5;
            x = y; now = next;
            slopesAt(x, now, there);
            // Damped BFGS on what the model did not know of the slope of "arrival + hold x numbers".
            for (int j = 0; j < D; j++) d[j] = there.f[j] - here.f[j];
            for (int k = 0; k < K; k++) if (step.hold[k] != 0) { const double *a = &there.v[(size_t)k * D], *b = &here.v[(size_t)k * D]; for (int j = 0; j < D; j++) d[j] += step.hold[k] * (a[j] - b[j]); }
            double sBs = 0, sy = 0;
            for (int j = 0; j < D; j++) { Bs[j] = 0; for (int i = 0; i < D; i++) Bs[j] += B[(size_t)j * D + i] * step.d[i]; }
            std::swap(here, there);
            for (int j = 0; j < D; j++) { sBs += step.d[j] * Bs[j]; sy += step.d[j] * d[j]; }
            if (!(sBs > 0)) { fresh(); continue; }
            if (sy < 0.2 * sBs) { const double th = 0.8 * sBs / (sBs - sy); for (int j = 0; j < D; j++) d[j] = th * d[j] + (1 - th) * Bs[j]; sy = 0.2 * sBs; }
            for (int j = 0; j < D; j++) for (int i = 0; i < D; i++) B[(size_t)j * D + i] += d[j] * d[i] / sy - Bs[j] * Bs[i] / sBs;
        }
        return x;
    }
    double arrivalUnit() const { return trip.aroundPlanet() ? 0.01 * shortest : 10 * kDay; }
    // How much too late an arrival is that must not come after `within`: as bad as so many km/s too much.
    double tooLate(double arrival, double within) const { return std::isfinite(within) ? 10 * (arrival - within) / arrivalUnit() : -1; }

    // A Path for descend(). real: the moons where they are. dear: what a slingshot cannot turn counts so many times. within: the
    // latest arrival, if there is one.
    struct OnPath {
        const Impl& I;
        const Order& o;
        const Kinds& kinds;
        const bool real;
        const double dear, within = kAnyTime;
        const int legs = o.legs(), tail = 1 + 5 * legs;
        Layout layout() const { return { legs - 1, legs - 1, kLegLimits * legs + kOtherLimits, legs }; }
        struct Flight { double t[kLegs + 1]; LegAt leg[kLegs]; Swing pass[kLegs]; EndPoint end[2]; double burn[2]; } kept{};
        // Only unknown j is not as it was in s (-1: all).
        bool look(const std::vector<double>& y, int j, Flight& s) const {
            const double* rest = &y[tail];
            // A new departure or time of a leg moves everything after it.
            int a = 0, b = legs - 1;
            if (j >= tail) { if (j == tail) b = 0; else a = legs; }
            else if (j > 0) { a = (j - 1) / 5; if ((j - 1) % 5) b = a; }
            if (a <= b) {
                s.t[0] = y[0];
                for (int k = a; k < legs; k++) s.t[k + 1] = s.t[k] + y[1 + 5 * k];
                for (int k = a; k <= b; k++) { s.leg[k] = I.legAt(o, k, kinds[k], s.t[k], &y[1 + 5 * k], rest[0]); if (!s.leg[k].ok) return false; }
                for (int k = std::max(a, 1); k <= std::min(b + 1, legs - 1); k++) s.pass[k] = I.swing(o.planets[k], s.leg[k - 1].in, s.leg[k].out, true);
            }
            if (a == 0 || j == tail + 1) {
                if (I.fromCentre) { s.end[0] = EndPoint{}; s.end[0].lacks = -1; s.end[0].push = y[3]; }
                else s.end[0] = I.endPoint(0, fmin(s.t[0], I.trip.latest), s.leg[0].out, o.viaStart, rest[1], real);
                s.burn[0] = I.burns[0].timed(s.end[0].push);
            }
            if ((a <= b && b == legs - 1) || j == tail + 2) {
                s.end[1] = I.endPoint(1, fmin(s.t[legs], I.trip.latest), -s.leg[legs - 1].in, o.viaEnd, rest[2], real);
                s.burn[1] = I.burns[1].timed(s.end[1].push);
            }
            return true;
        }
        Seen numbers(const std::vector<double>& y, const Flight& s) const {
            Seen a;
            const double t0 = s.t[0] - s.end[0].fall, t = s.t[legs] + s.end[1].fall, arrival = I.arrival(t0, t);
            a.arrival = arrival / I.arrivalUnit();
            double* v = a.v;
            *v++ = kKms * (s.burn[0] + s.burn[1] + s.end[0].on + s.end[1].on - I.fuel);
            for (int k = 1; k < legs; k++) *v++ = kKms * s.pass[k].extra;
            for (int k = 1; k < legs; k++) *v++ = dear * kKms * s.pass[k].missing;
            for (int k = 0; k < legs; k++) for (double l : s.leg[k].limit) *v++ = l;
            *v++ = s.end[0].lacks; *v++ = s.end[1].lacks;
            I.timeLimits(t0, t, v); v += kTimeLimits;
            if (o.viaStart != kWide) v[-1] = -1;   // (no later than the first planet's date, which is kept within the window)
            *v++ = I.tooLate(arrival, within);
            for (int k = 0; k < legs; k++) { const double3 q = kKms * s.leg[k].deep; *v++ = q.x; *v++ = q.y; *v++ = q.z; }
            return a;
        }
        Seen all(const std::vector<double>& y) const { Flight s; return look(y, -1, s) ? numbers(y, s) : Seen{}; }
        void keep(const std::vector<double>& y) { look(y, -1, kept); }
        Seen changed(const std::vector<double>& y, int j) const { Flight s = kept; return look(y, j, s) ? numbers(y, s) : Seen{}; }
    };
    // dates: only those, and the loops; no other pushes in deep space than there are. No legs if it is given up (beat).
    Path descend(const Order& o, const Path& start, int most, bool dates, bool real = false, double beat = kAnyTime, double within = kAnyTime) const {
        const int legs = (int)start.kinds.size();
        if (!legs) return start;
        const std::vector<Range> R = ranges(o, 0);
        const int D = (int)start.y.size(), firstLeg = 4 + (fromCentre ? 1 : 0) + (o.viaStart ? 1 : 0), tail = D - 3;
        std::vector<double> x = start.y, lo(D, -1e9), hi(D, 1e9), unit(D, 2e-4);
        lo[0] = trip.leaveFrom; hi[0] = lastStart(o); unit[0] = trip.aroundPlanet() ? 0.02 * shortest : 5 * kDay;
        for (int k = 0; k < legs; k++) {
            const int j = 1 + 5 * k;
            // A leg back to the same body needs time to get out of its gravity.
            const double least = o.planets[k] == o.planets[k + 1] ? R[firstLeg + 2 * k].lo : 0;
            x[j] = fmax(x[j], least);
            unit[j] = 0.01 * x[j]; lo[j] = fmax(least, 0.05 * x[j]); hi[j] = 20 * x[j];
            unit[j + 1] = 0.03; lo[j + 1] = 0.01; hi[j + 1] = 0.99;
            if (dates && start.kinds[k] != kLoop) for (int i = 1; i < 5; i++) lo[j + i] = hi[j + i] = x[j + i];
        }
        lo[tail] = hi[tail] = 0;
        if (fromCentre) {
            lo[3] = R[1].lo; hi[3] = R[1].hi;
            unit[4] = 0.05; lo[5] = R[3].lo; hi[5] = R[3].hi; unit[5] = 0.02;
            lo[tail] = R[4].lo; hi[tail] = R[4].hi; unit[tail] = 0.02;
        }
        for (int k = 0; k < 2; k++) {
            const Way way = k ? o.viaEnd : o.viaStart;
            const Range own = ownRange(k, way);
            lo[tail + 1 + k] = own.lo; hi[tail + 1 + k] = own.hi;
            if (way == kWide) unit[tail + 1 + k] = 0.3;
        }
        for (int j = 0; j < D; j++) x[j] = fmin(hi[j], fmax(lo[j], x[j]));
        Path p = start;
        // In the end a push in deep space does what a slingshot cannot turn: there it is cheaper.
        OnPath at{ *this, o, p.kinds, real, dates ? 1.0 : 2.0, within };
        p.y = descend(at, at.layout(), x, lo, hi, unit, most, beat / arrivalUnit());
        return p.y.empty() ? Path(0) : p;
    }
    Value valueOf(const Order& o, const Path& p, bool real = false) const {
        if (p.kinds.empty()) return { 1e9, kNever };
        const OnPath at{ *this, o, p.kinds, real, 1.0 };
        const Seen a = at.all(p.y);
        const Layout n = at.layout();
        return a.ok() ? Value{ weight * fmax(0.0, n.fuel(a)) + n.over(a), a.arrival * arrivalUnit() } : Value{ 1e9, kNever };
    }
    // beat, within: arrivals, as in descend(). The result has the unknowns of fly().
    Found polish(const Order& o, const Path& start, int most, bool real = false, double beat = kAnyTime, double within = kAnyTime) const {
        const Path p = descend(o, start, most, false, real, beat, within);
        if (p.kinds.empty()) return {};
        Found f;
        f.x = unknownsOf(o, p);
        if (f.x.empty()) return f;
        Sums s;
        f.value = fly(o, f.x.data(), real, nullptr, &s);
        if (real) {                                        // (the next search shall begin with the loops as they are now)
            if (o.viaStart == kWide) f.x[4] = s.loop[0];
            if (o.viaEnd == kWide) f.x.back() = s.loop[1];
        }
        return f;
    }
    Found polish(const Order& o, const std::vector<double>& x, int most, bool real = false, double beat = kAnyTime) const { return polish(o, pathOf(o, x), most, real, beat); }

    // Leg k as a loop of so many years (see glide()), its way out turned by so much around the body's own velocity.
    void makeLoop(const Order& o, Path& p, int k, double years, double way) const {
        double t = p.y[0];
        double3 r, V, in{};
        for (int i = 0; i < k; i++) {
            if (i == k - 1) in = legAt(o, i, p.kinds[i], t, p.leg(i), p.rest()[0]).in;
            t += p.leg(i)[0];
        }
        const int body = o.planets[k];
        const double T = years * periodOf(body);
        planets.at(body, fmin(t, trip.latest), r, V);
        const double3 out = Frame(r, V).in(intoLoop(body, r, V, T, fmax(leastForLoop(body, r, V, T), norm(in)), turned(squareTo(V, r), unit(V), way)));
        double* u = p.leg(k);
        u[0] = T; u[1] = kHalfLoop; u[2] = out.x; u[3] = out.y; u[4] = out.z;
        p.kinds[k] = kLoop;
    }
    // Another flight that is a little or a lot different: one to three times some bodies in a row are met earlier or later,
    // by a little or by whole turns of one of them; or a loop goes another way or takes another number of years; or there is
    // another push in deep space. True if it was only the dates.
    template <class Uniform> bool shake(const Order& o, Path& p, Uniform& uniform) const {
        const int legs = o.legs();
        std::vector<int> loops;
        for (int k = 0; k < legs; k++) if (o.planets[k] == o.planets[k + 1]) loops.push_back(k);
        const double what = uniform();
        if (!loops.empty() && what < 0.25) {
            const int k = loops[(size_t)(uniform() * loops.size())];
            const double was = p.leg(k)[0], now = fmax(1.0, ::round(was / periodOf(o.planets[k])));
            const double years = uniform() < 0.5 ? now : now > 1 && (now > 2 || uniform() < 0.5) ? now - 1 : now + 1;
            const double later = years * periodOf(o.planets[k]) - was;
            // The bodies before it are met earlier, or those after it later, or the next leg makes up for it.
            const double how = uniform();
            if (how < 0.4) p.y[0] = fmin(lastStart(o), fmax(trip.leaveFrom, p.y[0] - later));
            else if (how < 0.6 && k + 1 < legs) p.leg(k + 1)[0] = fmax(0.3 * p.leg(k + 1)[0], p.leg(k + 1)[0] - later);
            makeLoop(o, p, k, years, kPi * (2 * uniform() - 1));
            return true;
        }
        if (what < 0.75) {
            double t[kLegs + 1] = { p.y[0] };
            for (int k = 0; k < legs; k++) t[k + 1] = t[k] + p.leg(k)[0];
            for (int n = 1 + (int)(3 * uniform()); n > 0; n--) {
                int a = (int)(uniform() * (legs + 1)), b = (int)(uniform() * (legs + 1));
                const double P = periodOf(o.planets[a]), way = uniform() < 0.5 ? -1 : 1;
                const double d = way * (uniform() < 0.25 && P < 3 * kYear ? P * (1 + (int)(2 * uniform())) : fmin(P, 2 * kYear) * pow(10, -4 + 3.8 * uniform()));
                if (a > b) std::swap(a, b);
                auto rigid = [&](int k) { return p.kinds[k] == kLoop && !(k == 0 && fromCentre); };   // (such a leg keeps its time)
                while (a > 0 && rigid(a - 1)) a--;
                while (b < legs && rigid(b)) b++;
                for (int k = a; k <= b; k++) t[k] += d;
            }
            const std::vector<Range> R = ranges(o, 0);
            const int firstLeg = 4 + (fromCentre ? 1 : 0) + (o.viaStart ? 1 : 0);
            p.y[0] = fmin(lastStart(o), fmax(trip.leaveFrom, t[0]));
            for (int k = 0; k < legs; k++) p.leg(k)[0] = fmin(R[firstLeg + 2 * k].hi, fmax(R[firstLeg + 2 * k].lo, t[k + 1] - t[k]));
            return true;
        }
        const int k = (int)(uniform() * legs);
        double* u = p.leg(k);
        if (k == 0 && fromCentre) {
            const double far = pow(10, -2.5 + 2.5 * uniform());
            u[2] *= 1 + 0.1 * far * (2 * uniform() - 1); u[3] += 3 * far * (2 * uniform() - 1); u[4] += 0.3 * far * (2 * uniform() - 1);
        } else {
            const bool none = p.kinds[k] != kLoop && uniform() < 0.3;
            const double size = 1e-3 * pow(10, -2 + 2.3 * uniform());
            for (int i = 2; i < 5; i++) u[i] = none ? 0 : u[i] + size * (2 * uniform() - 1);
        }
        u[1] = 0.05 + 0.9 * uniform();
        return false;
    }
    // With the moons where they are: the start's or the target's in one of the next months, when it is at a good place.
    template <class Uniform> void otherMonth(const Order& o, Path& p, Uniform& uniform) const {
        const int legs = o.legs();
        double t[kLegs + 1] = { p.y[0] };
        for (int k = 0; k < legs; k++) t[k + 1] = t[k] + p.leg(k)[0];
        const double3 far[2] = { legAt(o, 0, p.kinds[0], t[0], p.leg(0), p.rest()[0]).out, -legAt(o, legs - 1, p.kinds[legs - 1], t[legs - 1], p.leg(legs - 1), p.rest()[0]).in };
        for (int k = 0; k < 2; k++) {
            const double P = moonPeriod(k);
            const Way way = k ? o.viaEnd : o.viaStart;
            if (P == 0) continue;
            if (way == kWide) { if (uniform() < 0.5) p.rest()[1 + k] = otherLoop(k, far[k], p.rest()[1 + k], floor(5 * uniform()) - 2); continue; }
            double move = 0.05 * P * pow(2 * uniform() - 1, 3);
            const std::vector<double> good = goodPlaces(k, t[k ? legs : 0], far[k], way, p.rest()[1 + k]);
            if (!good.empty() && uniform() < 0.7) move += good[(size_t)(uniform() * good.size())] + P * (floor(4 * uniform()) - 2);
            if (k == 0) { move = fmin(trip.leaveTo, fmax(trip.leaveFrom, t[0] + move)) - t[0]; p.y[0] += move; p.leg(0)[0] = fmax(0.3 * p.leg(0)[0], p.leg(0)[0] - move); }
            else p.leg(legs - 1)[0] = fmax(0.3 * p.leg(legs - 1)[0], p.leg(legs - 1)[0] + move);
        }
    }
    // The place in the row of a wide loop that takes so many turns of its moon more.
    double otherLoop(int k, double3 w, double own, double turns) const {
        const TripEnd& e = ends[k];
        const Range r = ownRange(k, kWide);
        const double takes = e.wide(norm(w), 0, { e.R, e.V }, e.loopFor(norm(w), 0, own)).time();
        return fmin(r.hi, fmax(r.lo, own + log2(fmax(0.1, 1 + turns * moonPeriod(k) / takes)) / 0.6));
    }
    // The same route with the moons where they are, at every good place that they come by within a month or two: the last leg may
    // end some turns of the target earlier. Dates only.
    std::vector<Path> places(const Order& o, const Path& p) const {
        const int legs = (int)p.kinds.size();
        if (!legs) return {};
        double t = p.y[0], last = 0;
        std::vector<double> moves[2], loops[2];
        for (int k = 0; k < legs; k++) { last = t; t += p.leg(k)[0]; }
        const double3 far[2] = { legAt(o, 0, p.kinds[0], p.y[0], p.leg(0), p.rest()[0]).out, -legAt(o, legs - 1, p.kinds[legs - 1], last, p.leg(legs - 1), p.rest()[0]).in };
        for (int k = 0; k < 2; k++) {
            const double P = moonPeriod(k), at = k ? t : p.y[0], own = p.rest()[1 + k];
            const Way way = k ? o.viaEnd : o.viaStart;
            loops[k] = { own };
            // With a wide loop that takes as long as the moon needs, the dates can stay as they are: a turn more or less then.
            if (way == kWide) for (int turn : { -2, -1, 1 }) loops[k].push_back(otherLoop(k, far[k], own, turn));
            if (P == 0 || way == kWide) { moves[k].push_back(0); continue; }
            for (double g : goodPlaces(k, at, far[k], way, own)) for (int turn = k ? -3 : -2; turn <= 1; turn++) {
                const double move = g + turn * P;
                if (k || (at + move >= trip.leaveFrom && at + move <= trip.leaveTo)) moves[k].push_back(move);
            }
        }
        std::vector<Path> out;
        for (double a : moves[0]) for (double b : moves[1]) {
            Path q = p;
            q.y[0] += a; q.leg(0)[0] -= a; q.leg(legs - 1)[0] += b;
            if (!(q.leg(0)[0] > 0.3 * p.leg(0)[0] && q.leg(legs - 1)[0] > 0.3 * p.leg(legs - 1)[0])) continue;
            for (double c : loops[0]) for (double d : loops[1]) { q.rest()[1] = c; q.rest()[2] = d; out.push_back(q); }
        }
        return out;
    }
    // How much later within a month the moon of end k is at a place that takes little fuel, for a flight that leaves (reversed:
    // comes) with v-inf w about the time t.
    std::vector<double> goodPlaces(int k, double t, double3 w, Way way, double own) const {
        constexpr int n = 30;                              // places in one turn
        const double P = moonPeriod(k);
        double cost[n];
        for (int i = 0; i < n; i++) {
            const EndPoint e = endPoint(k, fmin(t + P * i / n, trip.latest), w, way, own, true);
            cost[i] = burns[k].timed(e.push) + 0.02 * e.bad();
        }
        std::vector<double> good;
        for (int i = 0; i < n; i++) if (cost[i] <= cost[(i + 1) % n] && cost[i] <= cost[(i + n - 1) % n]) good.push_back(P * i / n);
        return good;
    }

    // From a route to others nearby, and from each down to the earliest arrival there; the better one is kept every time.
    // real: the moons where they are. within: only an arrival no later than this counts.
    Found hop(const Order& o, const Found& start, int hops, int steps, unsigned long long seed, bool real = false, double within = kAnyTime) const {
        std::mt19937_64 rng(seed);
        auto uniform = [&] { return (rng() >> 11) * ldexp(1.0, -53); };
        auto better = [&](Value a, Value b) { a.over += fmax(0.0, tooLate(a.arrival, within)); b.over += fmax(0.0, tooLate(b.arrival, within)); return a < b; };
        Found best = start;
        Path from = pathOf(o, best.x);
        for (int i = 0; i < hops && !from.kinds.empty(); i++) {
            Path p = from;
            bool dates = true;
            if (real && uniform() < 0.6) otherMonth(o, p, uniform); else dates = shake(o, p, uniform);
            if (dates) {
                p = descend(o, p, 30, true, real, kAnyTime, within);
                const Value v = valueOf(o, p, real);
                if (v.over > best.value.over + 3 || v.arrival > 1.5 * best.value.arrival) continue;
            }
            const Found f = polish(o, p, steps, real, real || best.value.over > 0 ? kAnyTime : best.value.arrival, within);
            if (better(f.value, best.value)) { best = f; from = pathOf(o, best.x); }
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
    // A route for one order, taken over to the same order with another way between the start (or the target) and its own planet:
    // all unknowns of fly(), or none if the orders differ otherwise.
    std::vector<double> withOwnPush(const Order& from, const std::vector<double>& x, const Order& to) const {
        if (from.planets != to.planets || (from.viaStart != to.viaStart) + (from.viaEnd != to.viaEnd) != 1) return {};
        std::vector<double> y = x;
        const int k = from.viaStart == to.viaStart;        // the end that differs
        const Way was = k ? from.viaEnd : from.viaStart, way = k ? to.viaEnd : to.viaStart;
        if (was) y.erase(k ? y.end() - 1 : y.begin() + 4);
        if (!way) return y;
        const size_t at = k ? y.size() : 4;
        const Range r = ownRange(k, way);
        y.insert(y.begin() + at, r.lo);
        Value best{ 1e9, kNever };
        double own = r.lo;
        for (int i = 0; i <= 40; i++) {
            y[at] = r.lo + (r.hi - r.lo) * i / 40;
            const Value v = fly(to, y.data(), false);
            if (v < best) { best = v; own = y[at]; }
        }
        y[at] = own;
        return y;
    }
    // A route for one order, taken over to another that has one slingshot more, one less or one at another body (and maybe a push
    // at the own planet more or less): unknowns of glide() near it, `count` of them. None if the orders differ by more.
    std::vector<std::vector<double>> takenOver(const Order& from, const std::vector<double>& x, const Order& to, const Kinds& kinds, int count, unsigned long long seed) const {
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
        const std::vector<Range> R = glideRanges(to, kinds);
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
                } else {
                    const int at = std::min(k, n - 1);     // (once more past the target: that comes before the last time)
                    s.insert(s.begin() + at, t[at - 1] + (0.1 + 0.8 * uniform()) * (t[at] - t[at - 1]));
                }
            }
            std::vector<double> y{ s[0] + 30 * kDay * (uniform() - 0.5) };
            const double wide = pow(10, -2 + 1.3 * uniform());
            for (int k = 0; k + 1 < m; k++) y.push_back(fmax(kDay, (s[k + 1] - s[k]) * (1 + wide * (2 * uniform() - 1))));
            while (y.size() < R.size()) y.push_back(kPi * (2 * uniform() - 1));
            y[0] = fmin(lastStart(to), fmax(trip.leaveFrom, y[0]));
            for (size_t j = 1; j < y.size(); j++) y[j] = fmin(R[j].hi, fmax(R[j].lo, y[j]));
            out.push_back(y);
        }
        return out;
    }

    // The same order at other dates: up to three times some bodies in a row are met earlier or later, by a little or by whole
    // turns of one of them, while the others keep their dates. Unknowns of glide(), `count` of them.
    std::vector<std::vector<double>> otherDates(const Order& o, const std::vector<double>& x, const Kinds& kinds, int count, unsigned long long seed) const {
        const int legs = o.legs(), firstLeg = 4 + (fromCentre ? 1 : 0) + (o.viaStart ? 1 : 0);
        std::mt19937_64 rng(seed);
        auto uniform = [&] { return (rng() >> 11) * ldexp(1.0, -53); };
        const std::vector<Range> R = glideRanges(o, kinds);
        std::vector<std::vector<double>> out;
        for (int i = 0; i < count; i++) {
            std::vector<double> t{ x[0] };
            for (int k = 0; k < legs; k++) t.push_back(t.back() + x[firstLeg + 2 * k]);
            for (int n = i ? 1 + (int)(3 * uniform()) : 0; n > 0; n--) {
                int a = (int)(uniform() * (legs + 1)), b = (int)(uniform() * (legs + 1));
                const double P = periodOf(o.planets[a]), way = uniform() < 0.5 ? -1 : 1;
                const double d = way * (uniform() < 0.25 && P < 3 * kYear ? P * (1 + (int)(2 * uniform())) : fmin(P, 2 * kYear) * pow(10, -4 + 3.8 * uniform()));
                if (a > b) std::swap(a, b);
                for (int k = a; k <= b; k++) t[k] += d;
            }
            std::vector<double> y{ fmin(lastStart(o), fmax(trip.leaveFrom, t[0])) };
            for (int k = 0; k < legs; k++) y.push_back(fmin(R[k + 1].hi, fmax(R[k + 1].lo, t[k + 1] - t[k])));
            while (y.size() < R.size()) y.push_back(kPi * (2 * uniform() - 1));
            out.push_back(y);
        }
        return out;
    }

    // Unknowns of glide() a little from these, about as far as the timetable's dates are off: `count` of them, the first one as
    // it is.
    std::vector<std::vector<double>> nearDates(const Order& o, const std::vector<double>& x, const Kinds& kinds, int count, unsigned long long seed) const {
        std::mt19937_64 rng(seed);
        auto uniform = [&] { return (rng() >> 11) * ldexp(1.0, -53); };
        const std::vector<Range> R = glideRanges(o, kinds);
        std::vector<std::vector<double>> out{ x };
        while ((int)out.size() < count) {
            std::vector<double> y = x;
            double before = 0;
            for (int k = 0; k <= o.legs(); k++) {
                const double d = fmin(0.006 * periodOf(o.planets[k]), 30 * kDay) * (2 * uniform() - 1);
                y[k] = fmin(R[k].hi, fmax(R[k].lo, y[k] + d - before));
                before = d;
            }
            for (size_t j = o.legs() + 1; j < y.size(); j++) y[j] = kPi * (2 * uniform() - 1);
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
        auto close = [&] {
            for (int s = 0; s <= mostWay(0); s++) for (int e = 0; e <= mostWay(1); e++) {
                const int passes = (int)seq.size() + (s > 0) + (e > 0);
                if (passes < trip.minPasses || passes > trip.maxPasses) continue;
                Order o; o.planets = seq; o.viaStart = (Way)s; o.viaEnd = (Way)e;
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
        std::vector<Found> close = {};                     // takes a little too much, but would arrive before the best one of all orders
        double handedOn = 1e300;                           // the promise when it was handed on
        double seen = 1e300;                               // the promise when hop() last found it better,
        int idle = 0;                                      // and its runs since then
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
        return P.weight < 1 ? 1e12 * v.over + v.arrival : v.arrival * (1 + 0.3 * v.over);
    };
    auto first = [](const std::vector<Entry>& of) -> const Entry& {
        return *std::min_element(of.begin(), of.end(), [](const Entry& a, const Entry& b) { return a.best[0].value < b.best[0].value; });
    };
    constexpr int kEach = 3, kClose = 6;
    const double other = P.trip.aroundPlanet() ? 0.4 * P.shortest : 20 * kDay;   // plans this far apart are two
    double turn = other;                                   // the same for plans that take a little too much
    for (int k = 0; k < 2; k++) if (P.moonPeriod(k) > 0) turn = fmin(turn, 0.4 * P.moonPeriod(k));
    auto add = [&](Entry& e, const Found& f) {
        if (f.x.empty()) return;
        if (f.value.over > 0 && f.value.over < 0.5) {
            const auto same = std::find_if(e.close.begin(), e.close.end(), [&](const Found& g) { return fabs(g.x[0] - f.x[0]) < turn && fabs(g.value.arrival - f.value.arrival) < turn; });
            if (same == e.close.end()) e.close.push_back(f); else if (f.value < same->value) *same = f;
        }
        if (e.best[0].x.empty()) e.best.clear();
        const auto same = std::find_if(e.best.begin(), e.best.end(), [&](const Found& g) {
            return fabs(g.x[0] - f.x[0]) < other && fabs(g.value.arrival - f.value.arrival) < other; });
        if (same == e.best.end()) e.best.push_back(f); else if (f.value < same->value) *same = f;
        std::sort(e.best.begin(), e.best.end(), [](const Found& a, const Found& b) { return a.value < b.value; });
        if ((int)e.best.size() > kEach) e.best.resize(kEach);
    };
    std::string said;
    bool quiet = false;
    auto say = [&](const char* what, int orders, const std::vector<Entry>& of, bool onlyNews = false) {
        if (quiet) return;
        const Entry& e = first(of);
        const Impl::Value& v = e.best[0].value;
        std::string now = "nothing yet";
        if (!e.best[0].x.empty()) {
            now = P.nameOf(e.order) + ", arrives " + P.w.dateOf(P.backward ? v.arrival - P.trip.leaveTo : v.arrival + P.trip.leaveFrom).substr(0, P.trip.aroundPlanet() ? 16 : 10);
            if (v.over > 0) now += fmt(", %.2f over the limits", v.over / P.weight);
        }
        if (onlyNews && now == said) return;
        said = now;
        log("  %6.1f s, %4d orders of slingshots, %s: %s\n", clock() - start, orders, what, now.c_str());
    };
    auto sortByPromise = [&](std::vector<Entry>& of) {
        std::sort(of.begin(), of.end(), [&](const Entry& a, const Entry& b) { return promise(a) < promise(b); });
        const Impl::Value& best = first(of).best[0].value;
        P.soonest = best.over <= 0 ? best.arrival : 1e300;
    };
    // So many runs for each of the first n orders. What they find is kept, and the most promising orders come first.
    auto each = [&](std::vector<Entry>& of, int n, int runs, auto&& one) {
        std::vector<Found> got((size_t)n * runs);
        const unsigned long long base = seed; seed += got.size();
        parallelFor((int)got.size(), [&](int k) { got[k] = one(of[k / runs], k % runs, base + k); });
        for (size_t k = 0; k < got.size(); k++) add(of[k / runs], got[k]);
        sortByPromise(of);
    };
    auto better = [](Found a, Found b) { return b.value < a.value ? b : a; };

    // Left to itself, a run settles on whatever route is easy to find within the limits, mostly a late one. So once there is a
    // route, every second run looks only for earlier arrivals: from 0.3 times the best one's time from the opening of the window
    // up to all of it.
    struct Aim { double part, within; };
    auto aim = [&](int i, int runs) {
        const Impl::Value& best = first(all).best[0].value;
        const double spread = 0.618034 * (i + 1) - floor(0.618034 * (i + 1));   // (0 to 1, evenly, not in step with part)
        const bool found = best.over <= 0;
        return Aim{ found || i % 4 < 2 ? 0 : (i + 0.5) / runs, found && i % 2 ? (0.3 + 0.7 * spread) * best.arrival : 1e300 };
    };
    // First without pushes in deep space, then with them near what that found, then down to the earliest arrival there.
    auto fromGlide = [&](const Order& o, const std::vector<Impl::Range>& R, const Impl::Kinds& kinds, int tries, int steps, unsigned long long seed, const std::vector<Unknowns>& starts, double within) {
        const Found f = P.evolve([&](const double* x) { return P.glide(o, x, kinds); }, R, tries, seed, starts, within);
        if (f.value.over > 20 || f.value.arrival >= Impl::kNever) return Found{};
        Impl::Path path;
        P.glide(o, f.x.data(), kinds, &path);
        const Unknowns x = P.unknownsOf(o, path);
        if (x.empty()) return Found{};
        Found g = P.evolve([&](const double* x) { return P.fly(o, x, false); }, P.rangesAround(o, x), tries / 4, seed, { x }, within);
        g.value = P.fly(o, g.x.data(), false);             // (without `within`)
        return steps > 0 ? better(g, P.polish(o, g.x, steps)) : g;
    };
    auto glide = [&](int orders, int runs, int tries, int steps) {
        const int n = std::min(orders, (int)all.size());
        std::vector<Aim> a; for (int i = 0; i < runs; i++) a.push_back(aim(i, runs));
        each(all, n, runs, [&](const Entry& e, int i, unsigned long long seed) {
            const Impl::Kinds kinds = i % 2 ? P.kindsOf(e.order, seed) : P.arcs(e.order);
            return fromGlide(e.order, P.glideRanges(e.order, kinds, a[i].part, a[i].within), kinds, tries, steps, seed, {}, a[i].within);
        });
        say("pushes only near bodies", n, all);
    };
    // With all unknowns from the start. Every second pair of runs also starts from the best so far.
    auto whole = [&](int orders, int runs, int tries, int steps) {
        const int n = std::min(orders, (int)all.size());
        if (n == 0) return;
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
        auto news = [&](Entry& e) {
            if (!(promise(e) < e.seen * (1 - 1e-3))) return false;
            e.seen = promise(e); e.idle = 0;
            return true;
        };
        for (Entry& e : of) news(e);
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
            for (int k = 0; k < runs; k++) add(e, got[i * runs + k]);
            if (!news(e)) e.idle += runs;
        }
        sortByPromise(of);
        say(real ? "moons where they are" : "from the best to others nearby", (int)which.size(), of, !real);
        return true;
    };
    // Routes that take a little too much and would arrive before the best one: from them to others nearby that still do, until
    // one is within the limits. And so on from the new best one, until so many rounds in a row bring nothing.
    auto beat = [&](std::vector<Entry>& of, int routes, int runs, bool real, int patience = 3) {
        struct Job { double over; int entry, place; };
        double least = 1e300;                              // of what they take too much
        for (int round = 0, same = 0; round < 30 && same < patience; round++, same++) {
            const Impl::Value best = first(of).best[0].value;
            if (best.over > 0) return;
            const double within = best.arrival - 1e-3 * P.arrivalUnit();
            std::vector<Job> jobs;
            for (int k = 0; k < (int)of.size(); k++) {
                Entry& e = of[k];
                e.close.erase(std::remove_if(e.close.begin(), e.close.end(), [&](const Found& f) { return f.value.arrival > within; }), e.close.end());
                std::sort(e.close.begin(), e.close.end(), [](const Found& a, const Found& b) { return a.value < b.value; });
                if ((int)e.close.size() > kClose) e.close.resize(kClose);
                for (int i = 0; i < (int)e.close.size(); i++) jobs.push_back({ e.close[i].value.over, k, i });
            }
            std::sort(jobs.begin(), jobs.end(), [](const Job& a, const Job& b) { return a.over < b.over; });
            if ((int)jobs.size() > routes) jobs.resize(routes);
            if (jobs.empty()) return;
            if (jobs[0].over < 0.9 * least) { least = jobs[0].over; same = 0; }
            std::vector<Found> got(jobs.size() * runs);
            const unsigned long long base = seed; seed += got.size();
            parallelFor((int)got.size(), [&](int k) {
                const Job& j = jobs[k / runs];
                got[k] = P.hop(of[j.entry].order, of[j.entry].close[j.place], 6, 40, base + k, real, within);
            });
            for (size_t k = 0; k < got.size(); k++) add(of[jobs[k / runs].entry], got[k]);
            sortByPromise(of);
            say("from what takes a little too much", (int)jobs.size(), of, true);
            if (first(of).best[0].value < best) { least = 1e300; same = -1; }
        }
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
            const Impl::Kinds kinds = k % 2 ? P.kindsOf(o, base + k) : P.arcs(o);
            got[k] = fromGlide(o, P.glideRanges(o, kinds), kinds, 2500, 40, base + k, P.takenOver(e.order, e.best[0].x, o, kinds, 150, base + k), 1e300);
        });
        for (size_t k = 0; k < jobs.size(); k++) add(all[jobs[k].to], got[k]);
        sortByPromise(all);
    };

    // From dates to routes: first only the dates change, then everything, for the best of each group (`of` at most) that may
    // still arrive before the best one.
    struct Dates { int entry; Unknowns x; Impl::Kinds kinds; int group; };
    auto workOut = [&](const std::vector<Dates>& jobs, int of) {
        std::vector<std::pair<double, int>> ranking(jobs.size());
        std::vector<Impl::Value> values(jobs.size(), { 1e9, Impl::kNever });
        std::vector<Impl::Path> paths(jobs.size(), Impl::Path(0));
        parallelFor((int)jobs.size(), [&](int k) {
            const Dates& d = jobs[k];
            const Order& o = all[d.entry].order;
            Impl::Path p;
            double score = 1e300;
            if (P.glide(o, d.x.data(), d.kinds, &p).arrival < Impl::kNever) {
                paths[k] = P.descend(o, p, 60, true);
                const Impl::Value& v = values[k] = P.valueOf(o, paths[k]);
                score = P.weight < 1 ? 1e12 * v.over + v.arrival : v.arrival * (1 + 0.3 * v.over);
            }
            ranking[k] = { score, k };
        });
        std::sort(ranking.begin(), ranking.end());
        double soonest = Impl::kNever;
        for (const Impl::Value& v : values) if (v.over < 1e-3) soonest = fmin(soonest, v.arrival);
        std::vector<int> which, count(jobs.size(), 0);
        for (const auto& [score, k] : ranking) if (values[k].arrival <= 1.05 * soonest && values[k].over < 5 && count[jobs[k].group]++ < of) which.push_back(k);
        std::vector<Found> got(which.size());
        parallelFor((int)which.size(), [&](int k) { got[k] = P.polish(all[jobs[which[k]].entry].order, paths[which[k]], 40); });
        for (size_t k = 0; k < which.size(); k++) add(all[jobs[which[k]].entry], got[k]);
        sortByPromise(all);
    };
    // Every order at every date of a timetable.
    auto timetable = [&](int count, int ofEach) {
        const std::vector<Impl::Draft> drafts = P.drafts(count, ofEach);
        std::vector<Dates> jobs;
        for (int k = 0; k < (int)drafts.size(); k++) {
            const Impl::Draft& d = drafts[k];
            const auto e = std::find_if(all.begin(), all.end(), [&](const Entry& e) { return e.order.same(d.order); });
            if (e != all.end()) for (const Unknowns& x : P.nearDates(d.order, d.x, d.kinds, 4, seed++)) jobs.push_back({ (int)(e - all.begin()), x, d.kinds, k });
        }
        workOut(jobs, 2);
        say("by timetable", (int)all.size(), all);
        return !drafts.empty();
    };
    // The best orders again at other dates. False if there is none to try.
    auto again = [&](int orders, int runs) {
        const double best = promise(all[0]);
        int n = 0;
        while (n < std::min(orders, (int)all.size()) && !all[n].best[0].x.empty() && promise(all[n]) < 1.8 * best) n++;
        if (n == 0) return false;
        each(all, n, runs, [&](const Entry& e, int i, unsigned long long seed) {
            const Impl::Kinds kinds = i % 2 ? P.kindsOf(e.order, seed) : P.arcs(e.order);
            const Found& f = e.best[i / 2 % e.best.size()];
            return fromGlide(e.order, P.glideRanges(e.order, kinds), kinds, 2500, 40, seed, P.otherDates(e.order, f.x, kinds, 150, seed), i % 4 < 2 ? e.best[0].value.arrival : 1e300);
        });
        return true;
    };

    const int everyOrder = (int)all.size();
    const bool glides = !P.fromCentre;
    const bool drafted = !P.trip.aroundPlanet() && timetable(300, 3);
    if (drafted) {
        // The timetable knows no pushes in deep space. The short orders are quick to search with them.
        const auto isShort = [](const Entry& e) { return e.order.legs() <= 2; };
        std::stable_partition(all.begin(), all.end(), isShort);
        whole((int)std::count_if(all.begin(), all.end(), isShort), many(4), 12000, 40);
        hop(all, 40, many(4), false);
        beat(all, 12, many(4), false);
    }
    // Around a planet, and where the timetable has nothing: every order at random dates.
    if (!drafted) {
        if (glides) {
            glide(everyOrder, many(2), 3000, 0);
            glide(800, many(2), 3000, 25);
            handOn(24, 2);
            glide(160, many(6), 5000, 40);
        } else whole(everyOrder, many(3), 12000, 25);
        whole(40, many(4), 8000, 40);
        hop(all, 80, many(6), false);
    }
    double was = promise(all[0]);
    for (int same = 0; same < 6; same++) {                 // until nothing better has come for six rounds
        if (glides && !drafted) { handOn(12, 2); again(20, many(6)); }
        if (!hop(all, 20, many(6), false)) break;
        if (promise(all[0]) < 0.999 * was) { was = promise(all[0]); same = -1; }
    }
    beat(all, 12, many(4), false);

    // The best of them again, with the moons where they really are: a moon is at the right place only once in its month. Every
    // good place around the dates of each route is tried, first only the dates, then all unknowns for the best of them.
    std::sort(all.begin(), all.end(), [](const Entry& a, const Entry& b) { return a.best[0].value < b.best[0].value; });
    all.resize(std::min((int)all.size(), 2 * keep));
    std::vector<Entry> placed;
    auto place = [&](int of) {
        struct Try { int entry; Impl::Path path; Impl::Value value; };
        std::vector<Try> tries;
        for (int k = 0; k < (int)all.size(); k++) for (const Found& f : all[k].best) if (!f.x.empty())
            for (const Impl::Path& p : P.places(all[k].order, P.pathOf(all[k].order, f.x))) tries.push_back({ k, p, {} });
        parallelFor((int)tries.size(), [&](int k) {
            Try& t = tries[k];
            t.path = P.descend(all[t.entry].order, t.path, 40, true, true);
            t.value = P.valueOf(all[t.entry].order, t.path, true);
        });
        std::sort(tries.begin(), tries.end(), [](const Try& a, const Try& b) { return a.value.arrival * (1 + 0.3 * a.value.over) < b.value.arrival * (1 + 0.3 * b.value.over); });
        std::vector<int> which, count(all.size(), 0);
        for (int k = 0; k < (int)tries.size(); k++) if (count[tries[k].entry]++ < of) which.push_back(k);
        std::vector<Found> got(which.size());
        parallelFor((int)which.size(), [&](int k) { const Try& t = tries[which[k]]; got[k] = P.polish(all[t.entry].order, t.path, 60, true); });
        for (const Entry& e : all) placed.push_back({ e.order, { Found{} } });
        for (size_t k = 0; k < which.size(); k++) add(placed[tries[which[k]].entry], got[k]);
        sortByPromise(placed);
        say("moons where they are", (int)placed.size(), placed);
    };
    const bool moons = P.ends[0].moon || P.ends[1].moon;
    if (moons) {
        auto runs = [&](int n) { return std::max(1, (int)lround(n * effort)); };
        place(24);
        hop(placed, 2 * keep, runs(12), true);
        beat(placed, 8, runs(12), true);
        hop(placed, 4, runs(40), true);
    } else placed = std::move(all);

    // Full physics can take some m/s more than a plan, and a route at the very tip of what the fuel allows does not hold then.
    // So the best orders get a second route with that much to spare.
    std::sort(placed.begin(), placed.end(), [](const Entry& a, const Entry& b) { return a.best[0].value < b.best[0].value; });
    std::vector<Entry> spared;
    P.fuel = P.trip.maxTotal - kSpare;
    quiet = true;
    for (const Entry& e : placed) {
        if (P.weight < 1 || (int)spared.size() >= std::min(keep, 4) || e.best[0].x.empty() || e.best[0].value.over > 0) break;
        const int runs = std::max(3, (int)lround(8 * effort));
        std::vector<Entry> one{ { e.order, { Found{} } } };
        for (const std::vector<Found>* list : { &e.best, &e.close }) for (Found f : *list) { f.value = P.fly(e.order, f.x.data(), moons); add(one[0], f); }
        for (int round = 0; round < 6 && one[0].best[0].value.over > 0; round++) hop(one, 1, runs, moons);
        beat(one, 6, runs, moons, 2);
        spared.push_back(one[0]);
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

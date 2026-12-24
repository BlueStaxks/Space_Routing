// The general search, step by step:
//   route finder    every order of slingshots with two-body arcs, all dates and pushes free (route_plan.h)
//   full physics    its best plans in the 29-body model with timed burns, each made as short as the limits allow (route_chain.h)
//   check           the shortest of them as one straight flight and some orbits, then again at half the steps: that one is kept (route_flight.h)
//   files           for the viewer; the other routes go along as dim lines
#include "route_run.h"
#include "body_rotation.h"
#include "globals.h"
#include "parallel.h"
#include "route_chain.h"
#include "route_files.h"
#include "route_flight.h"
#include "text.h"
#include "two_body.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <memory>
#include <mutex>

using route::Flight;
using route::Log;
using route::Track;
using route::World;

namespace {

constexpr double kDay = 86400, kAU = 149597.8707;

// Prints, and keeps the text for route_summary.txt.
class Report {
public:
    void operator()(const char* f, ...) {
        va_list ap;
        va_start(ap, f);
        const std::string s = vfmt(f, ap);
        va_end(ap);
        printf("%s", s.c_str()); fflush(stdout);
        text += s;
    }
    std::string text;
};

std::string kst(const World& w, double t) { return w.dateOf(t).substr(0, 23); }
// A flight around a planet takes days, not years: then with the hour, and with decimals.
std::string when(const World& w, const Trip& t, double at) { return w.dateOf(at).substr(0, t.aroundPlanet() ? 16 : 10); }
int decimals(const Trip& t) { return t.aroundPlanet() ? 2 : 0; }
std::string orbitText(double lowKm, double highKm) { return highKm - lowKm < 0.5 ? fmt("%.0f km", lowKm) : fmt("%.0f x %.0f km", lowKm, highKm); }

// What the trip takes in km/s of timed burns if it goes by this plan: push, pushes on the way, brake.
struct Fuel { double part[3], total; };
Fuel fuelOf(const Trip& t, const Plan& p) {
    Fuel f{ { t.timed(false, p.push) * 1e3, p.middleSum * 1e3, t.timed(true, p.brake) * 1e3 }, 0 };
    f.total = f.part[0] + f.part[1] + f.part[2];
    return f;
}
// The line that gives the ship that many km/s in all (rounded up to 0.1% of fuel), or why there is none.
std::string fuelLine(const Trip& t, double kms, const std::string& route) {
    const double percent = ceil(10 * fuelOfKms(t.ship, kms) - 1e-9) / 10, now = 100 * t.fuelTons / t.startTons;
    if (percent > kMostFuelPercent) return fmt("    It takes %.1f km/s: this engine cannot give that much to any ship (s.ship.ispSeconds).\n", kms);
    return fmt("    s.ship.fuelPercent = %.1f   (now %g)%s: %.2f km/s instead of %.2f\n  should be enough", percent, now, route.c_str(), kmsOfFuel(t.ship, percent), t.maxTotal * 1e3);
}

// Which plans to solve: the best one of every order of slingshots, then other dates of them. None that is far over a limit.
std::vector<int> chooseBest(const std::vector<Plan>& plans, int most) {
    constexpr double kFarOver = 0.5;                       // km/s: full physics cannot save that much
    std::vector<int> best;
    for (int round = 0; round < 3; round++) for (int i = 0; i < (int)plans.size() && (int)best.size() < most; i++) {
        if (plans[i].over > kFarOver || std::find(best.begin(), best.end(), i) != best.end()) continue;
        int same = 0;
        for (int b : best) same += plans[b].name() == plans[i].name();
        if (same == round) best.push_back(i);
    }
    return best;
}

// ---------------------------------------------------------------------------------------------
// The check
// ---------------------------------------------------------------------------------------------
struct Checked {
    FlownRoute one, rough;                                 // the flight, and the same with steps twice as long
    double pushesDiffer = 0;                               // the most a push on the way differs between them, Mm/s
    std::vector<std::string> wrong;
    bool orbitFails = false;                               // the target orbit does not hold
    double over = 0;                                       // what it takes over the limit if nothing else is wrong, Mm/s
};

constexpr double kPushesMayDiffer = 10e-9;                 // 1 cm/s

Checked checkRoute(const RouteChain& C) {
    const Trip& t = C.trip;
    Checked c;
    Log log(true);
    c.rough = flyRoute(C, { 0.0015, 10240, 1.0 }, false, nullptr, log);
    c.one = flyRoute(C, { 0.00075, 10240, 0.5 }, true, &c.rough, log);
    const FlownRoute& r = c.one;
    for (size_t k = 0; k < r.pushes.size(); k++) c.pushesDiffer = fmax(c.pushesDiffer, norm(r.pushes[k] - c.rough.pushes[k]));
    auto need = [&](bool ok, const std::string& what) { if (!ok) c.wrong.push_back(what); };
    need(r.ok && c.rough.ok, "a burn misses its goal");
    need(r.inOrder && c.rough.inOrder, "two burns are at the same time, or out of order");
    need(r.total() <= t.maxTotal, fmt("push, pushes on the way and brake are together %.3f m/s over the limit", 1e6 * (r.total() - t.maxTotal)));
    for (const RoutePass& p : r.passes) need(p.altitude >= t.lowestPass(p.body) - t.radius(p.body), std::string("the flight passes ") + kBodyNames[p.body] + " too low");
    need(r.nearestAlt > 0, r.nearest >= 0 ? std::string("the flight hits ") + kBodyNames[r.nearest] : "");
    // The first orbit within 20 km or 2% of the one asked for, and no crash on the later ones.
    for (const FlownRoute* f : { &c.one, &c.rough }) {
        const double lo = f->lo1 + t.radius(t.to), hi = f->hi1 + t.radius(t.to);
        need(fabs(lo - t.toLow) < fmax(0.02, 0.02 * t.toLow) && fabs(hi - t.toHigh) < fmax(0.02, 0.02 * t.toHigh), fmt("the orbit does not hold: its first round is %.0f x %.0f km", f->lo1 * 1e3, f->hi1 * 1e3));
        need(f->lo > 0, "the ship comes down on the target");
        c.orbitFails = f->ok && !c.wrong.empty() && (f->lo <= 0 || c.wrong[0].rfind("the orbit", 0) == 0);
    }
    need(c.pushesDiffer < kPushesMayDiffer, "half the time steps give other pushes");
    if (c.wrong.size() == 1) c.over = fmax(0.0, r.total() - t.maxTotal);
    return c;
}

// A push under 5 mm/s only corrects the aim: it is flown, but not listed or marked.
bool isCorrection(const RouteBurn& b) { return b.dv < 5e-9; }

// The result in words: where every burn happens, which way it pushes, and the two orbits.
class Describer {
public:
    Describer(Report& say, const World& w, const Trip& t, const Checked& c) : say(say), w(w), t(t), c(c), r(c.one) {}

    void all() {
        const double a = 0.5 * (t.fromLow + t.fromHigh);
        say("  %-11s %s up around %s, %.2f h a round\n", "start orbit", orbitText(altitude(t.from, t.fromLow), altitude(t.from, t.fromHigh)).c_str(), kBodyNames[t.from],
            2 * kPi * sqrt(a * a * a / t.gm(t.from)) / 3600);
        more(tilt(t.from, r.start));
        int corrections = 0;
        size_t passed = 0;
        for (const RouteBurn& b : r.burns) {
            while (passed < r.passes.size() && r.passes[passed].t < b.t1) pass(r.passes[passed++]);
            if (isCorrection(b)) corrections++;
            else if (b.body < 0) onTheWay(b);
            else atBody(b);
        }
        say("  %-11s %s around %s: %.1f to %.1f km up on the first orbit (asked for: %s); %.1f to %.1f km over %.1f orbits of %.2f h\n", "in orbit", kst(w, r.cut.t).c_str(),
            kBodyNames[t.to], r.lo1 * 1e3, r.hi1 * 1e3, orbitText(altitude(t.to, t.toLow), altitude(t.to, t.toHigh)).c_str(), r.lo * 1e3, r.hi * 1e3, r.orbits, r.period / 3600);
        more(tilt(t.to, r.cut));
        double tons[3] = { 0, 0, 0 };                      // push, on the way, brake
        for (const RouteBurn& b : r.burns) tons[&b == &r.burns.front() ? 0 : &b == &r.burns.back() ? 2 : 1] += burned(b);
        say("  %-11s %.1f of %g t: push %.1f + on the way %.1f + brake %.1f\n", "fuel used", tons[0] + tons[1] + tons[2], t.fuelTons, tons[0], tons[1], tons[2]);
        say("  %-11s that gave %.2f of %.2f m/s: push %.2f + on the way %.2f + brake %.2f", "", r.total() * 1e6, t.maxTotal * 1e6, r.push * 1e6, r.middle * 1e6, r.brake * 1e6);
        if (corrections) say("; %d more under 5 mm/s only correct the aim", corrections);
        say("\n");
        if (r.nearest >= 0) say("  lowest flight over any other body: %s, %.0f km\n", kBodyNames[r.nearest], r.nearestAlt * 1e3);
        say("  %-11s flown twice, the second time with half the time steps (shown here): the pushes on the way differ by at most %.4f mm/s (%g allowed), the first orbit by %.1f km\n", "accuracy",
            c.pushesDiffer * 1e9, kPushesMayDiffer * 1e9, fmax(fabs(r.lo1 - c.rough.lo1), fabs(r.hi1 - c.rough.hi1)) * 1e3);
    }

private:
    Report& say;
    const World& w;
    const Trip& t;
    const Checked& c;
    const FlownRoute& r;
    struct Seen { double3 r, v; };                         // the ship as seen from a body

    // "447.02 s at 1.07 to 2.23 G, 6495.25 m/s". The crew feels the engine alone: gravity pulls ship and crew alike.
    std::string burn(const RouteBurn& b) const {
        const std::string first = fmt("%.2f", t.ship.accAt(b.given) / kStandardG), last = fmt("%.2f", t.ship.accAt(b.given + b.dv) / kStandardG);
        return fmt("%.2f s at %s G, %.2f m/s", b.t1 - b.t0, (first == last ? first : first + " to " + last).c_str(), b.dv * 1e6);
    }
    double burned(const RouteBurn& b) const { return t.tonsLeft(b.given) - t.tonsLeft(b.given + b.dv); }
    // "fuel: 2604.7 t burned, 1395.3 t left; the ship weighs 5000.0 t before and 2395.3 t after"
    std::string fuel(const RouteBurn& b) const {
        const double before = t.tonsLeft(b.given), after = t.tonsLeft(b.given + b.dv);
        return fmt("fuel: %.1f t burned, %.1f t left; the ship weighs %.1f t before and %.1f t after", before - after, after - (t.startTons - t.fuelTons), before, after);
    }
    void more(const std::string& line) { say("  %-11s %s\n", "", line.c_str()); }
    double altitude(int body, double radius) const { return (radius - t.radius(body)) * 1e3; }
    static std::string nameOf(int body) { return body == kSunId ? "the Sun" : kBodyNames[body]; }
    BodyAxes axesOf(int body, double at) const { return bodyAxes(body, w.jd0 + at / kDay); }
    Seen from(int body, const ShipState& s) const { const ShipState B = w.force->body(body, s.t); return { s.r - B.r, s.v - B.v }; }
    // The flight's step closest to that time (every burn begins and ends with one).
    const ShipState& at(double time) const {
        auto p = std::lower_bound(r.track.begin(), r.track.end(), time, [](const ShipState& a, double x) { return a.t < x; });
        if (p == r.track.end() || (p != r.track.begin() && time - (p - 1)->t < p->t - time)) --p;
        return *p;
    }

    // "tilted 27.3 degrees to Earth's equator, going round the way Earth turns"
    std::string tilt(int body, const ShipState& s) const {
        const BodyAxes a = axesOf(body, s.t), later = axesOf(body, s.t + 60);
        const double turns = dot(cross(a.x, later.x), a.z) < 0 ? -1 : 1;   // (Venus turns backwards about its north pole)
        const Seen o = from(body, s);
        const double angle = acos(fmax(-1.0, fmin(1.0, turns * dot(unit(cross(o.r, o.v)), a.z)))) * kDeg;
        const char* name = kBodyNames[body];
        return fmt("tilted %.1f degrees to %s's equator, going round %s %s turns", fmin(angle, 180 - angle), name, angle <= 90 ? "the way" : "against the way", name);
    }
    // "500 km above 12.3 N 45.6 E"
    std::string place(int body, const ShipState& s) const {
        const BodyAxes a = axesOf(body, s.t);
        const double3 d = from(body, s).r;
        const double lat = asin(dot(d, a.z) / norm(d)) * kDeg, lon = atan2(dot(d, a.y), dot(d, a.x)) * kDeg;
        return fmt("%.0f km above %.1f %c %.1f %c", altitude(body, norm(d)), fabs(lat), lat < 0 ? 'S' : 'N', fabs(lon), lon < 0 ? 'W' : 'E');
    }
    // "flying north-east (compass 48)"
    std::string heading(int body, const ShipState& s) const {
        const double3 pole = axesOf(body, s.t).z;
        const Seen o = from(body, s);
        const double3 up = unit(o.r), east = cross(pole, up), north = cross(up, east);
        double angle = atan2(dot(o.v, east), dot(o.v, north)) * kDeg;
        if (angle < 0) angle += 360;
        static const char* const names[8] = { "north", "north-east", "east", "south-east", "south", "south-west", "west", "north-west" };
        return fmt("flying %s (compass %.0f)", names[(int)lround(angle / 45) % 8], angle);
    }
    // A speed split up along a path around `centre` with the ship or body now at o: "8.10 ahead, 3.00 toward the Sun, 2.10
    // to the north". North is the ecliptic's side of the path.
    static std::string split(const Seen& o, double3 v, double scale, int digits, int centre) {
        const double3 ahead = unit(o.v), away = unit(o.r - dot(o.r, ahead) * ahead);
        double3 north = cross(away, ahead);
        if (north.y < 0) north = -north;
        const double a = scale * dot(v, ahead), b = scale * dot(v, away), n = scale * dot(v, north);
        return fmt("%.*f %s, %.*f %s %s, %.*f to the %s", digits, fabs(a), a < 0 ? "back" : "ahead", digits, fabs(b), b < 0 ? "toward" : "away from", nameOf(centre).c_str(), digits, fabs(n),
                   n < 0 ? "south" : "north");
    }
    // How the ship goes away from a body after the push, or came to it before the brake.
    std::string farAway(int body, const ShipState& s, bool after) const {
        const Seen o = from(body, s);
        const double mu = t.gm(body);
        const double3 v = farSpeed(o.r, o.v, mu, after);
        const char* name = kBodyNames[body];
        if (!(norm(v) > 0)) {                              // it stays bound to the body: how high the path goes
            const double3 e = (1 / mu) * cross(o.v, cross(o.r, o.v)) - unit(o.r);
            const double high = (1 + norm(e)) / (2 / norm(o.r) - dot(o.v, o.v) / mu);
            return fmt(after ? "goes up on a path that reaches %.0f km above %s" : "comes down on a path from %.0f km above %s", altitude(body, high), name);
        }
        const int parent = parentOf(body);
        const ShipState B = w.force->body(body, s.t);
        return fmt("%s %s at %.2f km/s. Along %s's path around %s that is %s", after ? "leaves" : "comes to", name, norm(v) * 1e3, name, nameOf(parent).c_str(),
                   split(from(parent, B), v, 1e3, 2, parent).c_str());
    }

    void atBody(const RouteBurn& b) {
        const bool push = &b == &r.burns.front(), brake = &b == &r.burns.back();
        const ShipState &begin = at(b.t0), &end = at(b.t1);
        const char* name = kBodyNames[b.body];
        say("  %-11s %s, %s at %s%s\n", push ? "push" : brake ? "brake" : "on the way", kst(w, b.t0).c_str(), burn(b).c_str(), name, push || brake ? "" : "'s closest point");
        if (brake) more(farAway(b.body, begin, false));
        more("from " + place(b.body, begin) + ", " + heading(b.body, begin) + ", to " + place(b.body, end));
        more(fmt("direction: straight %s the flight all the time, speed around %s %.2f to %.2f km/s", b.sgn < 0 ? "against" : "ahead along", name, norm(from(b.body, begin).v) * 1e3,
                 norm(from(b.body, end).v) * 1e3));
        more(fuel(b));
        if (push) more(farAway(b.body, end, true));
    }
    void onTheWay(const RouteBurn& b) {
        const ShipState& s = at(0.5 * (b.t0 + b.t1));
        const Seen o = from(t.centre, s);
        const std::string where = t.aroundPlanet() ? fmt("%.0f km above %s", altitude(t.centre, norm(o.r)), kBodyNames[t.centre]) : fmt("%.2f AU from the Sun", norm(o.r) / kAU);
        say("  %-11s %s, %s, %s\n", "on the way", kst(w, b.t0).c_str(), burn(b).c_str(), where.c_str());
        const BodyAxes sky = celestialAxes();
        double ra = atan2(dot(b.dir, sky.y), dot(b.dir, sky.x)) * kDeg;
        if (ra < 0) ra += 360;
        more(fmt("direction: %.1f degrees off straight ahead: %s, in m/s", acos(fmax(-1.0, fmin(1.0, dot(b.dir, unit(o.v))))) * kDeg, split(o, b.dv * b.dir, 1e6, 1, t.centre).c_str()));
        more(fmt("fixed in the sky: right ascension %.1f, declination %.1f degrees (J2000)", ra, asin(dot(b.dir, sky.z)) * kDeg));
        more(fuel(b));
    }
    void pass(const RoutePass& p) {
        double before = p.t, after = p.t;                  // around the burn there, if there is one
        for (const RouteBurn& b : r.burns) if (b.body == p.body && b.t0 <= p.t && p.t <= b.t1) { before = b.t0; after = b.t1; }
        const Seen in = from(p.body, at(before)), out = from(p.body, at(after));
        const double3 v0 = farSpeed(in.r, in.v, t.gm(p.body), false), v1 = farSpeed(out.r, out.v, t.gm(p.body), true);
        const bool comes = norm(v0) > 0, leaves = norm(v1) > 0;   // else it is bound to the body: a trip from or to its moon, or a push in two
        const bool round = (p.body == t.from && !comes) || (p.body == t.to && !leaves);
        say("  %-11s %s closest to %s, %.1f km up at %.2f km/s (floor %.0f km)\n", round ? "one round" : "slingshot", kst(w, p.t).c_str(), kBodyNames[p.body], p.altitude * 1e3, p.speed * 1e3,
            altitude(p.body, t.lowestPass(p.body)));
        if (p.body == t.centre) return;
        if (comes != leaves) more(farAway(p.body, at(leaves ? after : before), leaves));
        if (!comes || !leaves) return;
        const double3 V = from(t.centre, w.force->body(p.body, p.t)).v;
        more(fmt("turns the flight by %.1f degrees, speed around %s %.2f to %.2f km/s", acos(fmax(-1.0, fmin(1.0, dot(unit(v0), unit(v1))))) * kDeg, nameOf(t.centre).c_str(), norm(V + v0) * 1e3,
                 norm(V + v1) * 1e3));
    }
};

// ---------------------------------------------------------------------------------------------
// The viewer's files
// ---------------------------------------------------------------------------------------------
// The flight and the days in the target orbit after it (until the ship comes down, if it does), and the ship's place at
// every frame of the bodies file.
struct ShownFlight { Track steps; std::vector<double3> frames; };

ShownFlight showFlight(const World& w, const Trip& t, const FlownRoute& r, double until) {
    ShownFlight o;
    Track& u = o.steps;
    for (const ShipState& a : r.track) if (u.empty() || a.t > u.back().t + 1e-6) u.push_back(a);
    Flight f(*w.force, u.back(), 0.003, 10240);
    for (double kept = u.back().t; f.stepToward(until);) {
        const bool down = norm(f.state().r - f.bodyPos(t.to)) < t.radius(t.to);
        if (down || f.state().t - kept >= 60 || f.state().t >= until) { u.push_back(f.state()); kept = f.state().t; }
        if (down) break;
    }

    // Before ignition on the start orbit, after the shown days on the target orbit: ellipses. Between: the flight's steps.
    const double dt = w.eph.dt;
    o.frames.resize(w.eph.numFrames);
    auto onOrbit = [&](int body, const ShipState& at, double time) {
        const ShipState B = w.force->body(body, at.t);
        double3 p, v;
        if (!keplerStep(at.r - B.r, at.v - B.v, time - at.t, t.gm(body), p, v)) p = at.r - B.r;
        return w.force->body(body, time).r + p;
    };
    parallelBlocks(o.frames.size(), 4096, [&](size_t from, size_t to) {
        size_t k = 0;
        for (size_t i = from; i < to; i++) {
            const double time = i * dt;
            if (time <= u.front().t) { o.frames[i] = onOrbit(t.from, u.front(), time); continue; }
            if (time >= u.back().t) { o.frames[i] = onOrbit(t.to, u.back(), time); continue; }
            if (k == 0) k = std::upper_bound(u.begin(), u.end(), time, [](double x, const ShipState& a) { return x < a.t; }) - u.begin() - 1;
            while (u[k + 1].t < time) k++;
            const ShipState &A = u[k], &B = u[k + 1];
            const double h = B.t - A.t, x = (time - A.t) / h, x2 = x * x, x3 = x2 * x;
            o.frames[i] = (2 * x3 - 3 * x2 + 1) * A.r + (h * (x3 - 2 * x2 + x)) * A.v + (3 * x2 - 2 * x3) * B.r + (h * (x3 - x2)) * B.v;
        }
    });
    return o;
}

// A flight as a line of the viewer: a point whenever the ship has moved 1% of its distance to the nearest body (at most 2 h
// apart, in the target orbit 60 s), and whenever its direction has turned 0.0005 rad; in pieces that fit a slot.
std::vector<DrawnPath> lineOf(const World& w, int kind, const Track& u, double cut, double until) {
    std::vector<DrawnPath> pieces;
    DrawnPath line;
    line.kind = kind;
    double lastT = -1e300;
    double3 lastV{};
    BodiesAt at;
    for (size_t j = 0; j < u.size() && u[j].t <= until; j++) {
        const ShipState& a = u[j];
        double near = 2 * 3600.0;
        if (a.t > cut) near = 60;
        else {
            w.force->sample(a.t, at);
            for (int b = 0; b < NUM_BODIES; b++) near = fmin(near, 0.01 * norm(a.r - at.pos(b)) / fmax(norm(a.v - at.vel(b)), 1e-9));
        }
        const bool last = j + 1 == u.size() || u[j + 1].t > until, turned = !line.t.empty() && dot(unit(a.v), lastV) < cos(5e-4);
        if (!line.t.empty() && !last && !turned && a.t - lastT < near - 1e-6) continue;
        line.t.push_back(a.t); line.pos.push_back(a.r);
        lastT = a.t; lastV = unit(a.v);
        if ((int)line.t.size() == kPathPoints - 8) { pieces.push_back(line); line.t = { a.t }; line.pos = { a.r }; }
    }
    if (line.t.size() > 1) pieces.push_back(line);
    return pieces;
}

// Saves the route for the viewer. others: the other routes that were solved.
bool saveRoute(Report& say, const World& w, const Trip& t, const Checked& c, const std::vector<const RouteChain*>& others, double parkedDays, const std::string& dir) {
    const FlownRoute& r = c.one;
    const double end = (w.eph.numFrames - 1) * w.eph.dt, wanted = fmin(end, r.cut.t + fmax(parkedDays * kDay, fmin(r.period, 10 * kDay)));
    const ShownFlight shown = showFlight(w, t, r, wanted);
    const double playEnd = shown.steps.back().t;
    if (playEnd < wanted - 1)
        say("  This orbit does not last: the pull of the other bodies brings the ship down on %s after %.1f days. A higher or a rounder one lasts longer.\n", kBodyNames[t.to],
            (playEnd - r.cut.t) / kDay);
    writeShipFrames(dir + "route.bin", shown.frames);

    std::vector<std::vector<DrawnPath>> dim(others.size());
    parallelFor((int)others.size(), [&](int k) {
        Log log(true);
        const FlownRoute q = flyRoute(*others[k], { 0.004, 20480, 4 }, true, nullptr, log);
        if (q.ok) dim[k] = lineOf(w, PATH_OTHER, q.track, 1e300, q.cut.t + fmin(q.period, 10 * kDay));
    });
    std::vector<DrawnPath> paths;
    for (auto& d : dim) paths.insert(paths.end(), d.begin(), d.end());
    for (auto& p : lineOf(w, PATH_ROUTE, shown.steps, r.cut.t, playEnd)) paths.push_back(std::move(p));
    for (const RouteBurn& b : r.burns) {
        Track part;
        for (const ShipState& a : shown.steps) if (a.t >= b.t0 - 1e-6 && a.t <= b.t1 + 1e-6) part.push_back(a);
        if (part.size() < 2) continue;
        DrawnPath line;
        line.kind = PATH_BURN;
        for (const ShipState& a : part) { line.t.push_back(a.t); line.pos.push_back(a.r); }
        paths.push_back(std::move(line));
    }
    writePaths(dir + "route_swarm.bin", paths);

    FILE* f = fopen((dir + "route_info.txt").c_str(), "w");
    if (!f) { printf("Cannot write %sroute_info.txt\n", dir.c_str()); return false; }
    auto altitude = [&](int body, double radius) { return (radius - t.radius(body)) * 1e3; };
    const RouteBurn &push = r.burns.front(), &brake = r.burns.back();
    fprintf(f, "from %d\nto %d\nstartFrame %d\nflightHours %.6f\npushMs %.4f\nbrakeMs %.4f\nmiddleMs %.4f\nverified %d\n", t.from, t.to,
            (int)floor(r.start.t / w.eph.dt), r.flight() / 3600, r.push * 1e6, r.brake * 1e6, r.middle * 1e6, c.wrong.empty() ? 1 : 0);
    fprintf(f, "parkingAltKm %.3f\nparkingHighKm %.3f\nlunarAltKm %.3f\ntargetHighKm %.3f\n", altitude(t.from, t.fromLow), altitude(t.from, t.fromHigh), altitude(t.to, t.toLow),
            altitude(t.to, t.toHigh));
    fprintf(f, "burn1Start %.6f\nburn1End %.6f\nburn2Start %.6f\nburn2End %.6f\ninOrbitT %.3f\nplayEndT %.3f\nparkedDays %.4f\n", push.t0, push.t1, brake.t0, brake.t1, r.cut.t,
            playEnd, (playEnd - r.cut.t) / kDay);
    for (const RouteBurn& b : r.burns) if (&b != &push && &b != &brake && !isCorrection(b)) fprintf(f, "wayBurn %d\nwayBurnStart %.6f\nwayBurnEnd %.6f\nwayBurnMs %.4f\n", b.body, b.t0, b.t1, b.dv * 1e6);
    for (const RoutePass& p : r.passes) fprintf(f, "slingshot %d\nslingshotTime %.3f\nslingshotAltKm %.4f\n", p.body, p.t, p.altitude * 1e3);
    fclose(f);
    return true;
}

// ---------------------------------------------------------------------------------------------
// The steps
// ---------------------------------------------------------------------------------------------
// How far a plan got in full physics (out here because Visual Studio does not find a local enum in a local struct's defaults).
enum Stage { kNo, kRough, kFine, kFailed, kKept };
struct Solved { const Plan* plan = nullptr; std::unique_ptr<RouteChain> C; Stage stage = kNo; double days = 0; std::string note; bool orbitFails = false, second = false; int again = 0; };

// What keeps a route from fitting in full physics, where the solver gave up.
std::string whyNot(const RouteChain& C) {
    const RouteChain::State& s = C.now;
    const Trip& t = C.trip;
    if (!(s.miss() < 0.1)) return "does not fit: its arcs do not join in full physics";
    std::string o;
    auto add = [&](const std::string& a) { o += (o.empty() ? "" : ", ") + a; };
    if (s.total() > t.maxTotal + 1e-7) add(fmt("takes %.3f km/s too much", (s.total() - t.maxTotal) * 1e3));
    const double leaves = s.y[0], arrives = leaves + s.flight;
    if (leaves < t.leaveFrom - 60 || leaves > t.leaveTo + 60) add("leaves outside the departure window");
    if (arrives > t.latest + 60) add(fmt("arrives %.0f days too late", (arrives - t.latest) / kDay));
    for (int k = 1; k < C.legs(); k++) {
        const double low = t.lowestPass(C.body[k]) - s.y[C.at(k) + RouteChain::kLow];
        if (low > 1e-4) add(fmt("passes %s %.0f km too low", kBodyNames[C.body[k]], low * 1e3));
    }
    return "does not fit: " + (o.empty() ? std::string("the solver found no route that keeps every limit") : o);
}

// A route that passes may have a shorter one next to it that no change bit by bit leads to: with the push at the start or the
// brake at the target in two (splitPush), or with a start or target moon some turns earlier or later: twice as many as long as
// that helps, then fewer again. Not on trips of days, where a round more takes too long.
void refine(Solved& S, const BodySum& all, Checked& check) {
    const Trip& t = S.C->trip;
    if (S.days < 50) return;
    struct Way { bool target; int turns; bool open = true; };   // turns 0: in two
    std::vector<Way> ways = { { false, 0 }, { true, 0 } };
    for (bool target : { false, true }) if (isMoon(target ? t.to : t.from)) for (int turns : { 1, -1 }) ways.push_back({ target, turns });
    for (int round = 0; round < 20; round++) {
        std::vector<std::unique_ptr<RouteChain>> tries(ways.size());
        std::vector<int> order;
        parallelFor((int)ways.size(), [&](int i) {
            if (!ways[i].open) return;
            auto C = std::make_unique<RouteChain>(*S.C);
            const bool fits = (ways[i].turns ? C->shiftEnd(ways[i].target, ways[i].turns) : C->splitPush(ways[i].target, 0.4)) && C->solveFinely(all);
            if (fits && C->now.flight < (1 - 1e-5) * S.C->now.flight) tries[i] = std::move(C);
        });
        for (int i = 0; i < (int)ways.size(); i++) if (tries[i]) order.push_back(i);
        std::sort(order.begin(), order.end(), [&](int a, int b) { return tries[a]->now.flight < tries[b]->now.flight; });
        int taken = -1;
        for (int i : order) {
            Checked c = checkRoute(*tries[i]);
            for (int again = 0; again < 3 && c.over > 0 && tries[i]->spareFuel(c.over + 0.05e-6); again++) c = checkRoute(*tries[i]);
            if (!c.wrong.empty() || tries[i]->now.flight >= S.C->now.flight) { tries[i] = nullptr; continue; }
            S.C = std::move(tries[i]); S.days = S.C->now.flight / kDay; check = c;
            taken = i;
            break;
        }
        bool more = false;
        for (int i = 0; i < (int)ways.size(); i++) {
            Way& way = ways[i];
            if (i == taken) {
                const char* end = kBodyNames[way.target ? t.to : t.from];
                const std::string what = way.turns ? fmt("%s %d turn%s of %s %s", way.target ? "the arrival" : "the start", abs(way.turns), abs(way.turns) > 1 ? "s" : "", end, way.turns < 0 ? "earlier" : "later")
                                                   : fmt("the %s in two, one round between", way.target ? "brake" : "push at the start");
                printf("  Shorter with %s: %.2f days\n", what.c_str(), S.days);
                fflush(stdout);
                if (way.turns) way.turns *= 2; else way.open = false;
            } else if (way.open && !tries[i]) {
                if (abs(way.turns) > 1) way.turns /= 2; else way.open = false;
            }
            more = more || way.open;
        }
        if (!more) return;
    }
}

// The plans in full physics: all of them roughly, then the shortest ones finely until one passes its check. Sorts them, the
// shortest first. Returns the one that passed, or -1.
int solvePlans(const World& w, const Trip& t, const BodySum& calm, std::vector<Solved>& solved, Checked& check, bool quiet = false) {
    std::mutex talk;
    auto tell = [&](const Solved& S, const char* what) {
        if (quiet) return;
        std::lock_guard<std::mutex> one(talk);
        printf("  %-34s %s\n", S.C->name().c_str(), S.stage == kNo ? S.note.c_str() : fmt("%s%.2f days", what, S.days).c_str());
        fflush(stdout);
    };
    // As flown, the longer routes take some cm/s more than the solver sees: those are left over from the start.
    auto begin = [&](Solved& S, const Plan& p, double spareAtLeg) {
        S.C = std::make_unique<RouteChain>(w, t, p, calm);
        S.C->spare = spareAtLeg * S.C->legs();
    };
    // Where a plan does not fit, its order's second one is tried, which has some fuel to spare: most of that is kept until
    // the route is solved with all bodies, which takes some m/s. Without a second one: the same again, keeping a little.
    auto second = [&](Solved& S, bool finely) {
        const bool spare = !S.plan->instead.empty();
        if (S.second || (!spare && S.plan->over > 0)) return false;
        S.second = true;
        begin(S, spare ? S.plan->instead[0] : *S.plan, 0.1e-6);
        return S.C->solveRoughly(spare ? 20e-6 : 10e-6) && (!finely || S.C->solveFinely(*w.force));
    };
    auto solve = [&](Solved& S, bool finely) { return (finely ? S.C->solveFinely(*w.force) : S.C->solveRoughly()) || second(S, finely); };
    parallelFor((int)solved.size(), [&](int k) {
        Solved& S = solved[k];
        begin(S, *S.plan, 0.03e-6);
        S.stage = solve(S, false) ? kRough : kNo;
        S.days = S.C->now.flight / kDay;
        S.note = S.stage == kNo ? whyNot(*S.C) : "(not worked out further)";
        tell(S, "about ");
    });
    auto shorter = [](const Solved& a, const Solved& b) { return (a.stage == kNo) != (b.stage == kNo) ? b.stage == kNo : a.days < b.days; };
    std::stable_sort(solved.begin(), solved.end(), shorter);
    for (int from = 0; from < (int)solved.size(); from += 2) {
        const int to = std::min(from + 2, (int)solved.size());
        parallelFor(to - from, [&](int i) {
            Solved& S = solved[from + i];
            if (S.stage != kRough) return;
            S.stage = solve(S, true) ? kFine : kNo;
            S.days = S.C->now.flight / kDay;
            S.note = S.stage == kNo ? whyNot(*S.C) : "";
            tell(S, "");
        });
        std::stable_sort(solved.begin() + from, solved.begin() + to, shorter);
        for (int k = from; k < to; k++) {
            Solved& S = solved[k];
            if (S.stage != kFine) continue;
            if (!quiet) printf("  Straight flight and check: %s...\n", S.C->name().c_str());
            check = checkRoute(*S.C);
            if (check.wrong.empty()) {
                if (!quiet) refine(S, *w.force, check);
                S.stage = kKept; S.note = "PASS, kept";
                return k;
            }
            // Only a little too much fuel: again with that much to spare, unless another one is the shorter one then.
            if (check.over > 0 && S.again < 3 && S.C->spareFuel(check.over + 0.05e-6)) {
                S.again++;
                S.days = S.C->now.flight / kDay;
                if (!quiet) printf("  It takes %.3f m/s too much as flown; solved again with that to spare: %.2f days\n", 1e6 * check.over, S.days);
                std::stable_sort(solved.begin() + k, solved.begin() + to, shorter);
                k--;
                continue;
            }
            const std::string wrong = check.wrong[0];
            const bool orbitFails = check.orbitFails;
            // Into a moon whose pull saves fuel: past it at a safe height, as one more slingshot.
            if (check.one.nearestAlt <= 0 && check.one.nearest >= 0 && S.again < 3 && S.C->addPass(check.one.track, check.one.nearest)) {
                S.again++;
                if (S.C->solveFinely(*w.force)) {
                    S.days = S.C->now.flight / kDay;
                    if (!quiet) printf("  It fails: %s. Led past it: %.2f days\n", wrong.c_str(), S.days);
                    std::stable_sort(solved.begin() + k, solved.begin() + to, shorter);
                    k--;
                    continue;
                }
            }
            if (second(S, true)) {
                S.days = S.C->now.flight / kDay;
                if (!quiet) printf("  It fails: %s. Again with some fuel to spare: %.2f days\n", wrong.c_str(), S.days);
                std::stable_sort(solved.begin() + k, solved.begin() + to, shorter);
                k--;
                continue;
            }
            S.stage = kFailed; S.note = "FAIL: " + wrong; S.orbitFails = orbitFails;
        }
    }
    return -1;
}

// Why no route was found: the closest plan against the limits, and what would be enough, found by searching again: first
// more slingshots, which take no more fuel (flown in full physics), then more fuel (a two-body estimate). lacks: what the
// best route in full physics takes too much if that is all that is wrong with it, km/s (else 0).
void explainFailure(const World& w, const TripRequest& request, const Trip& t, const BodySum& calm, const RunSettings& s, const Plan& p, bool solved, bool orbitFails, double lacks) {
    constexpr double kClose = 0.02;                        // km/s
    printf("\nNo route: %s is not possible with these settings%s.\n", request.name.c_str(), solved ? " (plans came close, but none kept every limit in full physics, see above)" : "");
    if (p.over >= 50 || p.nodes.size() < 2 || p.nodes.back().body != t.to) {
        printf("  No flight joins the two bodies within the departure window and the longest flight (%.0f days).\n"
               "  Widen s.trip.departureWindow or raise s.trip.maxFlightYears.\n", t.maxFlight / kDay);
        return;
    }
    const Fuel takes = fuelOf(t, p);
    const double most = t.maxTotal * 1e3, missing = takes.total - most;
    auto altitude = [&](int body, double radius) { return (radius - t.radius(body)) * 1e3; };

    printf("  The closest plan: %s, leaves %s\n", p.name().c_str(), when(w, t, p.nodes[0].t).c_str());
    const char* what[3] = { "push", "on the way", "brake" };
    for (int k = 0; k < 3; k++) printf("    %-11s %6.2f km/s\n", what[k], takes.part[k]);
    printf("    %-11s %6.2f km/s, limit %.2f  %s\n", "total", takes.total, most, missing > 0.005 ? fmt("<- %.2f too much", missing).c_str() : missing > -kClose ? "all used" : "ok");
    const double late = p.flight - t.maxFlight, tight = t.aroundPlanet() ? 0.03 * t.maxFlight : 10 * kDay;
    printf("    %-11s %6.*f days, limit %.*f  %s\n", "flight", decimals(t), p.flight / kDay, decimals(t), t.maxFlight / kDay,
           late > 0.05 * tight ? fmt("<- %.*f too long", decimals(t), late / kDay).c_str() : late > -tight ? "all used" : "ok");

    // Where the fuel goes at both ends: the speeds behind it.
    for (int k : { 0, 1 }) {
        if (missing <= 0.005) break;
        const int body = k ? t.to : t.from;
        const PlanNode& n = k ? p.nodes.back() : p.nodes.front();
        const double low = k ? t.toLow : t.fromLow, high = k ? t.toHigh : t.fromHigh, widest = request.most[k];
        const std::string orbit = orbitText(altitude(body, low), altitude(body, high));
        if (k) printf("       It comes past %s at %.2f km/s, %.0f km up. To stay in the %s orbit it must slow down to %.2f km/s.\n", kBodyNames[body], n.before * 1e3, altitude(body, low), orbit.c_str(), n.after * 1e3);
        else printf("  Why: the ship must leave %s at %.2f km/s, %.0f km up. In the %s orbit it has %.2f km/s.\n", kBodyNames[body], n.after * 1e3, altitude(body, low), orbit.c_str(), n.before * 1e3);
        if (widest > 0 && high >= widest * (1 - 1e-9)) printf("       That orbit is already stretched as far as it lasts.\n");
        else if (!(widest > 0) && high < 1e3 * low) printf("       A higher s.trip.%sOrbitHighKm (or 0: as high as needed) makes this smaller.\n", k ? "to" : "from");
    }

    // What is wrong with the way itself: more fuel, time or slingshots allow another one.
    bool wrongWay = false;
    for (int k = 0; k < 2; k++) {
        if (p.beside[k] <= 0.005) continue;
        const int moon = k ? t.to : t.from, planet = parentOf(moon), last = (int)p.nodes.size() - 1;
        const bool turns = last > 1 && p.nodes[k ? last - 1 : 1].body == planet;   // it swings by the moon's own planet
        const char *M = kBodyNames[moon], *P = kBodyNames[planet];
        wrongWay = true;
        if (!turns) printf("  Why: %s %s this way, the ship would come too close to %s.\n", k ? "to reach" : "to leave", M, P);
        else if (p.beside[k] >= 1) printf("  Why: from its closest point at %s this flight does not go out as far as %s.\n", P, M);
        else printf("  Why: the turn at %s does not line up with the orbit of %s: the flight goes about %.0f degrees beside it.\n", P, M, (p.beside[k] + 0.05) * 180 / 3.14159265358979);
    }
    if (p.tooLow > 0.005) { wrongWay = true; printf("  Why: on the way the ship would come too close to %s.\n", kBodyNames[t.centre]); }

    if (orbitFails) {
        printf("  Why: %s pulls the ship out of an orbit %.0f km above %s, see above. ", kBodyNames[parentOf(t.to)], altitude(t.to, t.toLow), kBodyNames[t.to]);
        printf(t.isRound(true) ? "A lower s.trip.toOrbitKm holds better.\n" : "A rounder orbit holds better (s.trip.toOrbitHighKm; it takes a stronger brake).\n");
    }
    if (t.maxPasses > 0 && t.maxPasses < kMostPasses && !t.passBodies.empty()) {
        printf("  Searching with more slingshots and the same fuel...\n");
        fflush(stdout);
        bool enough = false;
        for (int n = t.maxPasses + 1; !enough && n <= kMostPasses; n++) {
            Trip more = t;
            more.minPasses = more.maxPasses = n;           // (fewer were tried already)
            Log quiet(true);
            const std::vector<Plan> plans = RoutePlanner(w, more).search(s.trip.solve, s.trip.effort, quiet);
            const std::vector<int> best = chooseBest(plans, s.trip.solve);
            std::vector<Solved> flown(best.size());
            for (size_t k = 0; k < best.size(); k++) flown[k].plan = &plans[best[k]];
            Checked check;
            const int kept = solvePlans(w, more, calm, flown, check, true);
            enough = kept >= 0;
            if (enough) printf("    s.trip.maxSlingshots = %d   (now %d)  %s, %.*f days\n  is enough: this route passed its check.\n", n, t.maxPasses, flown[kept].C->name().c_str(), decimals(t), flown[kept].days);
            else printf("    %d: no route\n", n);
            fflush(stdout);
        }
    }
    if (missing > 0.005 || wrongWay) {
        printf("  Searching how much fuel would be enough, with all other settings as they are...\n");
        fflush(stdout);
        // Everything but the fuel has to fit. Then a little more than the estimate, for full physics, rounded up to 0.1 km/s.
        Log quiet(true);
        const std::vector<Plan> plans = RoutePlanner(w, t, true).search(s.trip.solve, s.trip.effort, quiet);
        const Plan* best = nullptr;
        double least = 1e300;
        for (const Plan& q : plans) {
            const double all = fuelOf(t, q).total;
            if (q.over - 0.1 * fmax(0.0, all - most) < 0.005 && all < least) { best = &q; least = all; }
        }
        if (best) printf("%s. It is an estimate: if it just fails, add 0.2.\n", fuelLine(t, 1.01 * least + 0.02, fmt("  %s, %.*f days", best->name().c_str(), decimals(t), best->flight / kDay)).c_str());
        else printf("    More fuel alone does not help (tried up to %.1f km/s).\n", most + 1e3 * kOpenRoom);
    } else if (lacks > 0 && lacks < 1) {
        printf("  Why: with all bodies and timed burns the best one takes %.3f km/s too much.\n%s.\n", lacks, fuelLine(t, most + lacks + 0.02, "").c_str());
    }
    if (late > -tight) printf("  The longest flight is used up too: s.trip.maxFlightYears = %g would allow slower routes.\n",
                              t.aroundPlanet() ? ceil(200 * t.maxFlight / (365.25 * kDay)) / 100 : ceil(t.maxFlight / (365.25 * kDay) + 1));
    if (!t.aroundPlanet() && (p.nodes[0].t < t.leaveFrom + 3 * kDay || p.nodes[0].t > t.leaveTo - 3 * kDay)) printf("  It leaves at the edge of s.trip.departureWindow: a wider window may help.\n");
    if (t.maxPasses == 0) printf("  Slingshots are switched off (s.trip.slingshots, s.trip.maxSlingshots): they may help.\n");
}

// Where the best plan takes more fuel than there is, and the settings leave the high point of an orbit open, the orbits are
// stretched by what is missing. Returns what was done, or "".
std::string stretch(const TripRequest& request, Trip& t, const Plan& p) {
    const double missing = totalOf(t, p) - t.maxTotal;
    if (missing < 1e-6) return "";
    const Trip was = t;
    stretchOrbits(t, request.most, { [&](const Trip& o) {  // the plan with other orbits
        Plan q = p;
        q.push = fmax(0.0, p.push + was.startSpeed() - o.startSpeed()); q.brake = fmax(0.0, p.brake + was.targetSpeed() - o.targetSpeed());
        return totalOf(o, q);
    } }, t.maxTotal - 0.05e-3);
    std::string done;
    for (int k = 0; k < 2; k++) {
        const int body = k ? t.to : t.from;
        const double low = k ? t.toLow : t.fromLow, high = k ? t.toHigh : t.fromHigh, R = t.radius(body);
        if (high <= (k ? was.toHigh : was.fromHigh) * (1 + 1e-6)) continue;
        done += fmt("The orbit around %s is stretched further, to %.0f x %.0f km: the best route takes %.2f km/s too much. Searching again.\n", kBodyNames[body], (low - R) * 1e3, (high - R) * 1e3,
                    missing * 1e3);
    }
    return done;
}

}  // namespace

// ---------------------------------------------------------------------------------------------
bool searchTrip(const RunSettings& s, const TripRequest& request, const std::string& ephPath, const BodySet& bodies, const std::string& dir) {
    using Clock = std::chrono::steady_clock;
    Clock::time_point t0 = Clock::now();
    auto lap = [&] { const double sec = std::chrono::duration<double>(Clock::now() - t0).count(); t0 = Clock::now(); return sec; };
    const auto world = route::loadWorld(ephPath, bodies);
    if (!world) return false;
    const World& w = *world;
    Trip t = request.trip;
    t.bodies = &bodies;
    t.leaveTo = w.timeOf(request.windowTo);
    // Before the first frame of the bodies file there is nothing to fly by, and the solver needs some room to move a departure.
    const double opens = w.timeOf(request.windowFrom), first = fmax(3600.0, fmin(2 * kDay, 0.1 * (t.leaveTo - opens)));
    t.leaveFrom = fmax(first, opens);
    if (first - opens > 0.5 * kDay) printf("  The bodies file begins with the departure window: departures are searched from %s on\n", when(w, t, first).c_str());
    t.latest = (w.eph.numFrames - 1) * w.eph.dt - (kDaysAfterArrival - 5) * kDay;
    const BodySum calm = calmForce(w, t);
    Report say;

    std::vector<Plan> plans;
    std::vector<Solved> solved;
    Checked check;
    int kept = -1;
    for (int round = 0; kept < 0; round++) {
        printf("[2/4] Route finder: every order of slingshots, all dates and pushes free (two-body arcs)...\n");
        Log log;
        plans = RoutePlanner(w, t).search(s.trip.solve, s.trip.effort, log);
        if (plans.empty()) { printf("These settings allow no order of slingshots (s.trip.slingshots, minSlingshots, maxSlingshots).\n"); return false; }
        const std::vector<int> best = chooseBest(plans, s.trip.solve);
        if (!best.empty()) say("Best plans of the route finder (two-body arcs, instant pushes), %.0f s:\n", lap());
        for (int k : best) {
            const Plan& p = plans[k];
            say("  %-34s leaves %s, %6.*f days, push %.2f, on the way %.2f, brake %.2f km/s%s\n", p.name().c_str(), when(w, t, p.nodes[0].t).c_str(), decimals(t), p.flight / kDay, p.push * 1e3,
                p.middleSum * 1e3, p.brake * 1e3, p.over > 1e-6 ? fmt(", %.2f over the limits", p.over).c_str() : "");
        }

        // Full physics, unless a more stretched orbit can bring the plans within the limits first.
        Trip wider = t;
        const std::string how = round < 3 ? stretch(request, wider, plans[0]) : "";
        if (!best.empty() && (how.empty() || plans[0].over < 0.1)) {
            printf("[3/4] Full physics (29 bodies, timed burns) for %d of them...\n", (int)best.size());
            solved.clear();
            solved.resize(best.size());
            for (size_t k = 0; k < best.size(); k++) solved[k].plan = &plans[best[k]];
            kept = solvePlans(w, t, calm, solved, check);
            say("\nThe same in full physics (29 bodies at 1.5PN, timed burns), %.0f s:\n", lap());
            for (const Solved& S : solved) {
                const RouteChain::State& q = S.C->now;
                say("  %-34s ", S.C->name().c_str());
                if (S.stage == kNo) say("%s\n", S.note.c_str());
                else say("leaves %s, %s%.*f days, push %.2f, on the way %.2f, brake %.2f km/s, arrives %s  %s\n", when(w, t, q.y[0]).c_str(), S.stage == kRough ? "about " : "",
                         (S.stage == kRough ? 0 : 2) + decimals(t), S.days, q.push * 1e3, q.middle * 1e3, q.brake * 1e3, when(w, t, q.y[0] + q.flight).c_str(), S.note.c_str());
            }
        }
        if (kept >= 0) break;
        if (how.empty()) {
            bool orbitFails = false;
            double lacks = 0;
            for (const Solved& S : solved) {
                orbitFails = orbitFails || (S.stage == kFailed && S.orbitFails);
                const double more = 1e3 * (S.C->now.total() - t.maxTotal);
                if (S.stage == kNo && S.C->now.miss() < 0.1 && more > 1e-4 && S.C->now.over() < 1e3 * more + 1 && (lacks == 0 || more < lacks)) lacks = more;
            }
            explainFailure(w, request, t, calm, s, plans[0], !best.empty(), orbitFails, lacks);
            return false;
        }
        say("%s", how.c_str());
        t = wider;
    }

    const FlownRoute& r = check.one;
    say("\n%s in %.3f days: %s (one straight flight, 29 bodies at 1.5PN, timed burns)\n", request.name.c_str(), r.flight() / kDay, solved[kept].C->name().c_str());
    Describer(say, w, t, check).all();
    say("  check: PASS (%.0f s)\n", lap());
    std::vector<const RouteChain*> others;
    for (int k = 0; k < (int)solved.size(); k++) if (k != kept && solved[k].stage != kNo) others.push_back(solved[k].C.get());
    if (!saveRoute(say, w, t, check, others, s.viewParkedDays, dir)) return false;
    if (FILE* f = fopen((dir + "route_summary.txt").c_str(), "w")) { fputs(say.text.c_str(), f); fclose(f); }
    return true;
}

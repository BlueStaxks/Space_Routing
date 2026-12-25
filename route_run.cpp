// The general search, step by step:
//   route finder    every order of slingshots with two-body arcs, all dates and pushes free (route_plan.h)
//   full physics    its best plans in the 29-body model with timed burns, each arriving as early as the limits allow (route_chain.h)
//   check           the earliest of them as one straight flight and some orbits, then again at half the steps: that one is kept (route_flight.h)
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
// On top of `most` come the other dates that arrive before the third order: if the first plan only works with two-body arcs,
// the same order some months later is often better than any other one.
std::vector<int> chooseBest(const std::vector<Plan>& plans, int most) {
    constexpr double kFarOver = 0.5;                       // km/s: full physics cannot save that much
    std::vector<int> best;
    for (int round = 0; round < 3; round++) for (int i = 0; i < (int)plans.size() && (int)best.size() < most; i++) {
        if (plans[i].over > kFarOver || std::find(best.begin(), best.end(), i) != best.end()) continue;
        int same = 0;
        for (int b : best) same += plans[b].name() == plans[i].name();
        if (same == round) best.push_back(i);
    }
    if (best.size() > 2) for (int i = 0; i < best[2]; i++) if (plans[i].over <= 0 && std::find(best.begin(), best.end(), i) == best.end()) best.push_back(i);
    std::sort(best.begin(), best.end());                   // (the plans come with the earliest arrival first)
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
    need(r.total() <= t.maxTotal, fmt("all burns together are %.3f m/s over the limit", 1e6 * (r.total() - t.maxTotal)));
    for (const RoutePass& p : r.passes) need(p.altitude >= p.floor, std::string("the flight passes ") + kBodyNames[p.body] + " too low");
    need(r.nearestAlt > 0, r.nearest >= 0 ? std::string("the flight hits ") + kBodyNames[r.nearest] : "");
    // The first orbit within 20 km or 2% of the one asked for, and no crash on the later ones.
    for (const FlownRoute* f : { &c.one, &c.rough }) {
        const double lo = f->lo1 + t.radius(t.to), hi = f->hi1 + t.radius(t.to);
        need(fabs(lo - t.toLow) < fmax(0.02, 0.02 * t.toLow) && fabs(hi - t.toHigh) < fmax(0.02, 0.02 * t.toHigh), fmt("the orbit does not hold: its first round is %.0f x %.0f km", f->lo1 * 1e3, f->hi1 * 1e3));
        need(f->lo > 0, "the ship comes down on the target");
        c.orbitFails = f->ok && !c.wrong.empty() && (f->lo <= 0 || c.wrong[0].rfind("the orbit", 0) == 0);
    }
    need(c.pushesDiffer < kPushesMayDiffer, "half the time steps give other burns");
    if (c.wrong.size() == 1) c.over = fmax(0.0, r.total() - t.maxTotal);
    return c;
}

// A push under 5 mm/s only corrects the aim: it is flown, but not listed or marked.
bool isCorrection(const RouteBurn& b) { return b.dv < 5e-9; }

// The result in words: when the engine is on and what for, where that is and which way it pushes, and the two orbits.
class Describer {
public:
    Describer(Report& say, const World& w, const Trip& t, const Checked& c) : say(say), w(w), t(t), c(c), r(c.one) {}

    void all() {
        say("  ENGINE ON is a burn: it takes fuel and changes the ship's speed. ENGINE OFF takes no fuel: the ship coasts, only gravity bends its path.\n");
        const double a = 0.5 * (t.fromLow + t.fromHigh);
        say("  %-11s %s up around %s, %.2f h a round\n", "start orbit", orbitText(altitude(t.from, t.fromLow), altitude(t.from, t.fromHigh)).c_str(), kBodyNames[t.from],
            2 * kPi * sqrt(a * a * a / t.gm(t.from)) / 3600);
        more(tilt(t.from, r.start));
        for (const RouteBurn& b : r.burns) if (!isCorrection(b)) burns.push_back(&b);
        size_t passed = 0;
        for (size_t i = 0; i < burns.size(); i++) {
            const RouteBurn& b = *burns[i];
            std::vector<const RoutePass*> between;
            const RoutePass* here = nullptr;               // the slingshot that this burn is in
            for (; passed < r.passes.size() && r.passes[passed].t < b.t1 + 60; passed++) {
                const RoutePass& p = r.passes[passed];
                if (p.body == b.body && p.t > b.t0 - 60) here = &p;
                else between.push_back(&p);
            }
            if (i > 0) engineOff(*burns[i - 1], b, between);
            if (b.body < 0) farOut(b, i + 1);
            else atBody(b, i + 1, here);
        }
        say("  %-11s %s around %s: %.1f to %.1f km up on the first orbit (asked for: %s); %.1f to %.1f km over %.1f orbits of %.2f h\n", "in orbit", kst(w, r.cut.t).c_str(),
            kBodyNames[t.to], r.lo1 * 1e3, r.hi1 * 1e3, orbitText(altitude(t.to, t.toLow), altitude(t.to, t.toHigh)).c_str(), r.lo * 1e3, r.hi * 1e3, r.orbits, r.period / 3600);
        more(tilt(t.to, r.cut));
        double tons = 0;
        std::string eachTons, eachSpeed;
        for (const RouteBurn& b : r.burns) tons += burned(b);
        for (const RouteBurn* b : burns) {
            eachTons += (eachTons.empty() ? "" : " + ") + fmt("%.1f", burned(*b));
            eachSpeed += (eachSpeed.empty() ? "" : " + ") + fmt("%.2f", b->dv * 1e6);
        }
        say("  %-11s %.1f of %g t in %d burns: %s\n", "fuel used", tons, t.fuelTons, (int)burns.size(), eachTons.c_str());
        say("  %-11s that changed the speed by %.2f m/s, of %.2f that the fuel is good for: %s", "", r.total() * 1e6, t.maxTotal * 1e6, eachSpeed.c_str());
        const int corrections = (int)(r.burns.size() - burns.size());
        if (corrections) say("; %d more of under 5 mm/s only correct%s the aim", corrections, corrections > 1 ? "" : "s");
        say("\n");
        if (r.nearest >= 0) say("  lowest flight over any other body: %s, %.0f km\n", kBodyNames[r.nearest], r.nearestAlt * 1e3);
        say("  %-11s flown twice, the second time with half the time steps (shown here): the burns differ by at most %.4f mm/s (%g allowed), the first orbit by %.1f km\n", "accuracy",
            c.pushesDiffer * 1e9, kPushesMayDiffer * 1e9, fmax(fabs(r.lo1 - c.rough.lo1), fabs(r.hi1 - c.rough.hi1)) * 1e3);
    }

private:
    Report& say;
    const World& w;
    const Trip& t;
    const Checked& c;
    const FlownRoute& r;
    std::vector<const RouteBurn*> burns;                   // without the small corrections
    struct Seen { double3 r, v; };                         // the ship as seen from a body

    // "lasts 447.02 s at 1.07 to 2.23 G, changes the speed by 6495.25 m/s". The crew feels the engine alone: gravity pulls ship and crew alike.
    std::string burn(const RouteBurn& b) const {
        const std::string first = fmt("%.2f", t.ship.accAt(b.given) / kStandardG), last = fmt("%.2f", t.ship.accAt(b.given + b.dv) / kStandardG);
        return fmt("lasts %.2f s at %s G, changes the speed by %.2f m/s", b.t1 - b.t0, (first == last ? first : first + " to " + last).c_str(), b.dv * 1e6);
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

    // The first line of a burn: what it is for.
    void engineOn(const RouteBurn& b, size_t number, const std::string& what) {
        say("  %-11s burn %d of %d: %s\n", "ENGINE ON", (int)number, (int)burns.size(), what.c_str());
        more(kst(w, b.t0) + ", " + burn(b));
    }
    bool isBound(int body, const ShipState& s) const {
        const Seen o = from(body, s);
        return !(norm(farSpeed(o.r, o.v, t.gm(body), true)) > 0);
    }
    std::string purpose(const RouteBurn& b) const {
        const std::string name = kBodyNames[b.body];
        const bool last = &b == &r.burns.back(), before = isBound(b.body, at(b.t0)), after = isBound(b.body, at(b.t1));
        if (b.sgn < 0) return "slows down " + (last ? "into the orbit around " + name : before ? "around " + name : after ? "so that " + name + "'s gravity catches the ship" : "during the slingshot at " + name);
        return "speeds up " + (!before ? "during the slingshot at " + name : after ? "around " + name + ", into a longer ellipse" : "and leaves " + name);
    }
    // From one burn to the next.
    void engineOff(const RouteBurn& last, const RouteBurn& next, const std::vector<const RoutePass*>& passes) {
        const double time = next.t0 - last.t1;
        const int before = last.body < 0 ? planetNear(at(last.t1)) : last.body, after = next.body < 0 ? planetNear(at(next.t0)) : next.body;
        const std::string name = after < 0 ? "" : kBodyNames[after];
        std::string way = "flies on, far from every planet";
        if (next.body < 0) { if (after >= 0) way = "flies on " + ((before == after || after == t.centre ? "around " : "to ") + name); }
        else if (last.body == next.body && passes.empty() && isBound(last.body, at(last.t1))) way = "goes once around " + name + ", back to its lowest point";
        else way = (before == after ? "flies back to " : "flies to ") + name;
        say("  %-11s for %s: %s\n", "ENGINE OFF", (time < 2 * kDay ? fmt("%.2f hours", time / 3600) : fmt("%.1f days", time / kDay)).c_str(), way.c_str());
        for (const RoutePass* p : passes) pass(*p, nullptr);
    }
    void atBody(const RouteBurn& b, size_t number, const RoutePass* here) {
        const bool push = &b == &r.burns.front(), brake = &b == &r.burns.back();
        const ShipState &begin = at(b.t0), &end = at(b.t1);
        const char* name = kBodyNames[b.body];
        engineOn(b, number, purpose(b));
        if (here) pass(*here, &b);
        if (brake) more(farAway(b.body, begin, false));
        more("from " + place(b.body, begin) + ", " + heading(b.body, begin) + ", to " + place(b.body, end));
        more(fmt("direction: straight %s the flight all the time, speed around %s %.2f to %.2f km/s", b.sgn < 0 ? "against" : "ahead along", name, norm(from(b.body, begin).v) * 1e3,
                 norm(from(b.body, end).v) * 1e3));
        more(fuel(b));
        if (push) more(farAway(b.body, end, true));
    }
    // The planet of this trip whose pull rules where the ship is, or -1.
    int planetNear(const ShipState& s) const {
        if (t.aroundPlanet()) return t.centre;
        std::vector<int> planets = { t.carrier(t.from), t.carrier(t.to) };
        for (const RoutePass& p : r.passes) planets.push_back(t.carrier(p.body));
        for (int p : planets) if (norm(from(p, s).r) < 0.9 * t.hill(p, norm(from(t.centre, w.force->body(p, s.t)).r))) return p;
        return -1;
    }
    void farOut(const RouteBurn& b, size_t number) {
        const ShipState& s = at(0.5 * (b.t0 + b.t1));
        const Seen o = from(t.centre, s);
        const int near = planetNear(s);
        const std::string where = near >= 0 ? fmt("%.0f km above %s", altitude(near, norm(from(near, s).r)), kBodyNames[near]) : fmt("far from every planet, %.2f AU from the Sun", norm(o.r) / kAU);
        const double off = acos(fmax(-1.0, fmin(1.0, dot(b.dir, unit(o.v))))) * kDeg;   // from straight ahead
        engineOn(b, number, (off < 45 ? "speeds up, " : off > 135 ? "slows down, " : "turns the path, ") + where);
        const BodyAxes sky = celestialAxes();
        double ra = atan2(dot(b.dir, sky.y), dot(b.dir, sky.x)) * kDeg;
        if (ra < 0) ra += 360;
        more(fmt("direction: %.1f degrees off straight ahead: %s, in m/s", off, split(o, b.dv * b.dir, 1e6, 1, t.centre).c_str()));
        more(fmt("fixed in the sky: right ascension %.1f, declination %.1f degrees (J2000)", ra, asin(dot(b.dir, sky.z)) * kDeg));
        more(fuel(b));
    }
    // The closest point to a body, with the engine off or in a burn.
    void pass(const RoutePass& p, const RouteBurn* burn) {
        const double before = burn ? burn->t0 : p.t, after = burn ? burn->t1 : p.t;
        const Seen in = from(p.body, at(before)), out = from(p.body, at(after));
        const double3 v0 = farSpeed(in.r, in.v, t.gm(p.body), false), v1 = farSpeed(out.r, out.v, t.gm(p.body), true);
        const bool comes = norm(v0) > 0, leaves = norm(v1) > 0;   // else it is bound to the body: a trip from or to its moon, or a push in two
        const bool round = (p.body == t.from && !comes) || (p.body == t.to && !leaves);
        const char* name = kBodyNames[p.body];
        more((burn ? std::string("closest to ") + name : round ? std::string("lowest point around ") + name : std::string("slingshot at ") + name + ", only gravity bends the path: closest") +
             fmt(" at %s, %.1f km up at %.2f km/s (allowed: %.0f km up or more)", kst(w, p.t).c_str(), p.altitude * 1e3, p.speed * 1e3, p.floor * 1e3));
        if (p.body == t.centre) return;
        if (comes != leaves) more(farAway(p.body, at(leaves ? after : before), leaves));
        if (!comes || !leaves) return;
        const int centre = isMoon(p.body) ? parentOf(p.body) : t.centre;
        const double3 V = from(centre, w.force->body(p.body, p.t)).v;
        more(fmt("turns the flight by %.1f degrees, speed around %s %.2f to %.2f km/s", acos(fmax(-1.0, fmin(1.0, dot(unit(v0), unit(v1))))) * kDeg, nameOf(centre).c_str(), norm(V + v0) * 1e3,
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
    o.frames.resize(w.frames());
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
    const double wanted = fmin(w.end(), r.cut.t + fmax(parkedDays * kDay, fmin(r.period, 10 * kDay)));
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
            std::max(0, (int)floor(r.start.t / w.eph.dt)), r.flight() / 3600, r.push * 1e6, r.brake * 1e6, r.middle * 1e6, c.wrong.empty() ? 1 : 0);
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
enum Stage { kNo, kRough, kFine, kFailed, kPassed };
struct Solved {
    const Plan* plan = nullptr;
    std::unique_ptr<RouteChain> C;
    Stage stage = kNo;
    std::string note;
    bool orbitFails = false, second = false;
    int again = 0;
    double days() const { return C->now.flight / kDay; }
    double arrival() const { return C->now.arrival; }
};

// "arrives 2038-06-06, 3819.44 days"
std::string arrivalOf(const World& w, const Solved& S) { return (S.stage == kRough ? "arrives about " : "arrives ") + when(w, S.C->trip, S.arrival()) + fmt(", %.2f days", S.days()); }

// What keeps a route from fitting in full physics, where the solver gave up.
std::string whyNot(const RouteChain& C) {
    const RouteChain::State& s = C.now;
    const Trip& t = C.trip;
    if (!(s.miss() < 0.1)) return "does not fit: its arcs do not join in full physics";
    std::string o;
    auto add = [&](const std::string& a) { o += (o.empty() ? "" : ", ") + a; };
    const double over = 1e6 * (s.total() - t.maxTotal);    // m/s
    if (over > 0.1) add(over < 10 ? fmt("takes %.1f m/s too much", over) : fmt("takes %.3f km/s too much", 1e-3 * over));
    const double leaves = s.y[0], arrives = s.arrival;
    if (leaves < t.leaveFrom - 60 || leaves > t.leaveTo + 60) add("leaves outside the departure window");
    if (arrives > t.latest + 60) add(fmt("arrives %.0f days too late", (arrives - t.latest) / kDay));
    for (int k = 1; k < C.legs(); k++) {
        const double low = C.lowest(k) - s.y[C.at(k) + RouteChain::kLow];
        if (low > 1e-4) add(fmt("passes %s %.0f km too low", kBodyNames[C.body[k]], low * 1e3));
    }
    return "does not fit: " + (o.empty() ? std::string("the solver found no route that keeps every limit") : o);
}

// A route that passes may have one next to it that arrives earlier, but that no change bit by bit leads to. So such changes are
// tried, one kind after the other. First what saves fuel, because whole turns of a target moon pay with that.
// (Not for trips of days, where a round more takes too long.)
class Refiner {
public:
    Refiner(const World& w, Solved& S, const BodySum& all, Checked& check) : w(w), t(S.C->trip), S(S), all(all), check(check) {}

    void run() {
        splitPushes();
        passOnTheWayOut();
        passOne(true, calmed());
    }

    // The last changes, when the arrival of the earliest one of the other routes is known.
    void runTurns(double first) {
        leaveOtherTurns(first);
        do arriveTurnsSooner(); while (moveBothEnds(first));
    }

private:
    enum What { kPushes, kMoon, kTurns };
    struct Change { What what; bool target; int turns = 0; RouteChain::MoonPass pass = {}; int start = 0; };   // (start: turns of the start moon with it)

    // The push at the start, or the brake at the target, in two and then in three. (A fourth brings next to nothing.)
    void splitPushes() {
        std::vector<Change> open = { { kPushes, false }, { kPushes, true } };
        while (!open.empty()) {
            keepBest(open, *S.C);
            for (int i = (int)open.size() - 1; i >= 0; i--) if (!good[i] || S.C->rounds[open[i].target] > 1) open.erase(open.begin() + i);
        }
    }

    // A slingshot at a big moon of the start planet. It saves up to 80 m/s. A target moon is in the right place only once in each of
    // its turns, and that may not pay for one turn less, but nearly. So first for the route that arrives a turn earlier and lacks
    // fuel.
    void passOnTheWayOut() {
        if (std::none_of(t.nearMoons.begin(), t.nearMoons.end(), [&](int m) { return parentOf(m) == t.from; })) return;
        if (isMoon(t.to)) {
            arriveTurnsSooner();
            const RouteChain bare = *S.C;
            for (;;) {
                RouteChain next = bare;
                next.latest = S.arrival();
                next.shiftEnd(true, (int)lround((S.arrival() - bare.now.arrival) / bare.turnOf(t.to, S.arrival())) - 1);
                next.solveChange(all);
                if (next.now.total() - t.maxTotal > 100e-6 || !next.calmDown() || !passOne(false, next)) break;
                arriveTurnsSooner();
            }
            if (S.C->legs() > bare.legs()) return;
        }
        passOne(false, calmed());
    }

    // Leaving a start moon some turns earlier or later. Often each of them brings only minutes more: not worth it where that cannot
    // make this route the earliest one.
    void leaveOtherTurns(double first) {
        std::vector<Change> open;
        if (isMoon(t.from) && S.arrival() - first < 2 * S.C->turnOf(t.from, S.C->now.y[0])) open = { { kTurns, false, 1 }, { kTurns, false, -1 } };
        while (!open.empty()) {
            const double before = S.arrival();
            const int taken = keepBest(open, *S.C);
            if (S.arrival() - first > 20 * (before - S.arrival())) break;
            for (int i = (int)open.size() - 1; i >= 0; i--) {
                if (i == taken) open[i].turns *= 2;
                else if (!good[i] && abs(open[i].turns) > 1) open[i].turns /= 2;
                else if (!good[i]) open.erase(open.begin() + i);
            }
        }
    }

    // Arriving some turns earlier of the target moon, or of the moon that is passed before the brake: several numbers at once,
    // but not more than 2% of the flight.
    void arriveTurnsSooner() {
        int tooMany = S.C->moonAt(true) >= 0 && S.arrival() != noSooner ? 1000 : 0;   // so many are known not to fit
        while (tooMany > 1) {
            std::vector<Change> turns;
            const double turn = S.C->turnOf(S.C->moonAt(true), S.arrival());
            for (int n : { 1, 2, 3, 4, 8, 16 }) if (n < tooMany && (n == 1 || n * turn < 0.02 * S.C->now.flight) && (n != 3 || tooMany == 4)) turns.push_back({ kTurns, true, -n });
            const int taken = keepBest(turns, *S.C), n = taken < 0 ? 0 : -turns[taken].turns;
            for (size_t i = 0; i < turns.size(); i++) if (!good[i] && -turns[i].turns > n) tooMany = std::min(tooMany, -turns[i].turns);
            tooMany -= n;
        }
        noSooner = S.arrival();
    }

    // Where a moon has to be in the right place at the target, too: arriving one turn of it earlier may just pay with another start.
    bool moveBothEnds(double first) {
        if (!isMoon(t.from) || S.C->moonAt(true) < 0 || S.arrival() - first > S.C->turnOf(S.C->moonAt(true), S.arrival())) return false;
        return keepBest({ { kTurns, true, -1, {}, -1 }, { kTurns, true, -1, {}, 1 } }, *S.C) >= 0;
    }

    // The route now, but closed in the pull that its changes are solved in first.
    RouteChain calmed() const {
        RouteChain C = *S.C;
        return C.calmDown() ? C : *S.C;
    }

    // A slingshot at a big moon of the start planet on the way out, or of the target planet on the way in, at one of the dates that
    // hardly take more fuel than there is. (Those guesses are up to 50 m/s too high.)
    bool passOne(bool target, const RouteChain& from) {
        const double lacks = fmax(0.0, 1e6 * (from.now.total() - t.maxTotal));
        std::vector<Change> dates;
        for (int m : t.nearMoons) if (parentOf(m) == (target ? t.to : t.from))
            for (const auto& p : from.moonPasses(target, m)) if (p.costs + lacks < 60) dates.push_back({ kMoon, target, 0, p });
        std::sort(dates.begin(), dates.end(), [&](const Change& a, const Change& b) { return target ? a.pass.low < b.pass.low : a.pass.costs < b.pass.costs; });
        for (size_t i = 0, atOnce = target ? 6 : 12; i < dates.size(); i += atOnce) {
            const std::vector<Change> some(dates.begin() + i, dates.begin() + std::min(i + atOnce, dates.size()));
            if (keepBest(some, from) >= 0) return true;
            if (!target) break;                            // (on the way out, later ones take more fuel)
        }
        return false;
    }

    // Tries all these changes of a route at once and keeps the one that arrives first, if that is earlier than now and it passes
    // its check. Returns which one, or -1.
    int keepBest(const std::vector<Change>& changes, const RouteChain& from) {
        const int n = (int)changes.size();
        // Where a target moon has to be there, the date hardly moves, and the fuel that a change saves shows only as minutes.
        const double least = (S.C->moonAt(true) >= 0 ? 1e-6 : 1e-5) * S.C->now.flight;
        std::vector<std::unique_ptr<RouteChain>> tries(n);
        parallelFor(n, [&](int i) {
            const Change& c = changes[i];
            auto C = std::make_unique<RouteChain>(from);
            C->latest = S.arrival() - (c.what == kTurns && c.target ? 0.3 * C->turnOf(C->moonAt(true), S.arrival()) : 0);   // (a later one is of no use)
            if (c.what == kPushes && !C->splitPush(c.target, 0.4)) return;
            if (c.what == kMoon) C->passMoon(c.target, c.pass);
            if (c.what == kTurns) C->shiftEnd(c.target, c.turns);
            if (c.start) C->shiftEnd(false, c.start);
            if (C->solveChange(all) && C->now.arrival < S.arrival() - least) tries[i] = std::move(C);
        });
        std::vector<int> order;
        for (int i = 0; i < n; i++) if (tries[i]) order.push_back(i);
        std::sort(order.begin(), order.end(), [&](int a, int b) { return tries[a]->now.arrival < tries[b]->now.arrival; });
        good.assign(n, 0);
        int taken = -1;
        for (int i : order) {
            good[i] = 1;
            if (taken >= 0) continue;
            Checked c = checkRoute(*tries[i]);
            for (int again = 0; again < 3 && c.over > 0 && tries[i]->spareFuel(c.over + 0.05e-6); again++) c = checkRoute(*tries[i]);
            if (!c.wrong.empty() || tries[i]->now.arrival >= S.arrival()) { good[i] = 0; continue; }
            S.C = std::move(tries[i]);
            S.C->latest = t.latest;
            check = c;
            taken = i;
        }
        if (taken >= 0) tell(changes[taken]);
        return taken;
    }

    void tell(const Change& c) const {
        auto named = [](int moon) { return moon == kLastPlanet + 1 ? std::string("the Moon") : std::string(kBodyNames[moon]); };
        std::string change = fmt("the %s burn in %s", c.target ? "last" : "first", S.C->rounds[c.target] > 1 ? "three" : "two");
        if (c.what == kMoon) change = fmt("a slingshot at %s on the way %s", named(c.pass.moon).c_str(), c.target ? "in" : "out");
        auto moved = [&](bool target, int turns) {
            return fmt("%s %d turn%s of %s %s", target ? "the arrival" : "the start", abs(turns), abs(turns) > 1 ? "s" : "", named(S.C->moonAt(target)).c_str(), turns < 0 ? "earlier" : "later");
        };
        if (c.what == kTurns) change = moved(c.target, c.turns);
        if (c.start) change += " and " + moved(false, c.start);
        printf("  %-34s %s, with %s\n", S.C->name().c_str(), arrivalOf(w, S).c_str(), change.c_str());
        fflush(stdout);
    }

    const World& w;
    const Trip& t;
    Solved& S;
    const BodySum& all;
    Checked& check;
    std::vector<char> good;                                // which of the changes tried last gave an earlier arrival
    double noSooner = 0;                                   // the arrival for which one turn of the target moon less is known not to fit
};

// The plans in full physics: all of them roughly, then the earliest ones finely, two to four at once, until one passes its check.
// Sorts them, the earliest arrival first. Returns the one that is kept, or -1.
int solvePlans(const World& w, const Trip& t, const BodySum& calm, std::vector<Solved>& solved, Checked& check, bool quiet = false) {
    constexpr int kTogether = 4;
    std::mutex talk;
    auto tell = [&](const Solved& S) {
        if (quiet) return;
        std::lock_guard<std::mutex> one(talk);
        printf("  %-34s %s\n", S.C->name().c_str(), S.stage == kNo ? S.note.c_str() : arrivalOf(w, S).c_str());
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
    // A moon as the target is at the right place only once in each of its turns. Where the fuel just misses for the turn of the
    // plan, a later one takes less: the first of those that fits.
    auto later = [&](Solved& S, const RouteChain& rough) {
        const int turns[] = { 1, 2, 3, 4, 6, 8 };
        std::unique_ptr<RouteChain> tries[6];
        if (!isMoon(t.to) || S.days() < 50) return false;
        const int k = firstThatPasses(6, 3, [&](int i) {
            tries[i] = std::make_unique<RouteChain>(rough);
            return tries[i]->shiftEnd(true, turns[i]) && tries[i]->solveFinely(*w.force);
        });
        if (k < 0) return false;
        S.C = std::move(tries[k]);
        return true;
    };
    auto solve = [&](Solved& S, bool finely) {
        if (!finely) return S.C->solveRoughly() || second(S, false);
        const RouteChain rough = *S.C;
        return S.C->solveFinely(*w.force) || later(S, rough) || second(S, true);
    };
    parallelFor((int)solved.size(), [&](int k) {
        Solved& S = solved[k];
        begin(S, *S.plan, 0.03e-6);
        S.stage = solve(S, false) ? kRough : kNo;
        S.note = S.stage == kNo ? whyNot(*S.C) : "(not worked out further)";
        tell(S);
    });
    auto sooner = [](const Solved& a, const Solved& b) { return (a.stage == kNo) != (b.stage == kNo) ? b.stage == kNo : a.arrival() < b.arrival(); };
    std::stable_sort(solved.begin(), solved.end(), sooner);
    // Where one passes, another one may still be the earliest after the changes of Refiner: so it gets them too, if it is there
    // hardly later. Not if it is the same route some turns of a moon later: those are among the changes.
    auto hardlyLater = [&](const Solved& S, const Solved& first) {
        return !quiet && S.stage != kNo && S.arrival() < first.arrival() + 0.01 * first.C->now.flight && !((isMoon(t.from) || isMoon(t.to)) && S.C->body == first.C->body);
    };
    int kept = -1;
    for (int from = 0, to; kept < 0 && from < (int)solved.size(); from = to) {
        to = std::min(from + 2, (int)solved.size());
        while (to < std::min(from + kTogether, (int)solved.size()) && hardlyLater(solved[to], solved[from])) to++;
        parallelFor(to - from, [&](int i) {
            Solved& S = solved[from + i];
            if (S.stage != kRough) return;
            S.stage = solve(S, true) ? kFine : kNo;
            S.note = S.stage == kNo ? whyNot(*S.C) : "";
            tell(S);
        });
        std::stable_sort(solved.begin() + from, solved.begin() + to, sooner);
        Checked checks[kTogether];
        for (int k = from; k < to; k++) {
            Solved& S = solved[k];
            if (S.stage != kFine || (solved[from].stage == kPassed && k > from && !hardlyLater(S, solved[from]))) continue;
            if (!quiet) printf("  Straight flight and check: %s...\n", S.C->name().c_str());
            const Checked& c = checks[k - from] = checkRoute(*S.C);
            if (c.wrong.empty()) { S.stage = kPassed; S.note = "PASS"; continue; }
            // Only a little too much fuel: again with that much to spare, unless another one is the earlier one then.
            if (c.over > 0 && S.again < 3 && S.C->spareFuel(c.over + 0.05e-6)) {
                S.again++;
                if (!quiet) printf("  It takes %.3f m/s too much as flown; solved again with that to spare: %s\n", 1e6 * c.over, arrivalOf(w, S).c_str());
                std::stable_sort(solved.begin() + k, solved.begin() + to, sooner);
                k--;
                continue;
            }
            const std::string wrong = c.wrong[0];
            // Into a moon whose pull saves fuel: past it at a safe height, as one more slingshot.
            if (c.one.nearestAlt <= 0 && c.one.nearest >= 0 && S.again < 3 && S.C->addPass(c.one.track, c.one.nearest)) {
                S.again++;
                if (S.C->solveFinely(*w.force)) {
                    if (!quiet) printf("  It fails: %s. Led past it: %s\n", wrong.c_str(), arrivalOf(w, S).c_str());
                    std::stable_sort(solved.begin() + k, solved.begin() + to, sooner);
                    k--;
                    continue;
                }
            }
            if (second(S, true)) {
                if (!quiet) printf("  It fails: %s. Again with some fuel to spare: %s\n", wrong.c_str(), arrivalOf(w, S).c_str());
                std::stable_sort(solved.begin() + k, solved.begin() + to, sooner);
                k--;
                continue;
            }
            S.stage = kFailed; S.note = "FAIL: " + wrong; S.orbitFails = c.orbitFails;
        }
        if (!quiet) {
            std::unique_ptr<Refiner> refiners[kTogether];
            for (int i = 0; i < to - from; i++) if (solved[from + i].stage == kPassed && solved[from + i].days() > 50) refiners[i] = std::make_unique<Refiner>(w, solved[from + i], *w.force, checks[i]);
            parallelFor(to - from, [&](int i) { if (refiners[i]) refiners[i]->run(); });
            double first = 1e300;
            for (int k = from; k < to; k++) if (solved[k].stage == kPassed) first = fmin(first, solved[k].arrival());
            parallelFor(to - from, [&](int i) { if (refiners[i]) refiners[i]->runTurns(first); });
        }
        for (int k = from; k < to; k++) if (solved[k].stage == kPassed && (kept < 0 || solved[k].arrival() < solved[kept].arrival())) kept = k;
        if (kept >= 0) check = std::move(checks[kept - from]);
    }
    if (kept < 0) return -1;
    solved[kept].note = "PASS, kept";
    std::rotate(solved.begin(), solved.begin() + kept, solved.begin() + kept + 1);
    return 0;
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
    const char* what[3] = { "first burn", "in between", "last burn" };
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
        printf(t.isRound(true) ? "A lower s.trip.toOrbitKm holds better.\n" : "A rounder orbit holds better (s.trip.toOrbitHighKm; it takes a stronger last burn).\n");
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
            if (enough) printf("    s.trip.maxSlingshots = %d   (now %d)  %s, %s\n  is enough: this route passed its check.\n", n, t.maxPasses, flown[kept].C->name().c_str(), arrivalOf(w, flown[kept]).c_str());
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
    t.leaveFrom = fmax(0.0, w.timeOf(request.windowFrom)) + 60;   // (the solver keeps a date to half a minute)
    t.latest = w.end() - (kDaysAfterArrival - 5) * kDay;
    const BodySum calm = calmForce(w, t);
    Report say;

    std::vector<Plan> plans;
    std::vector<Solved> solved;
    Checked check;
    int kept = -1;
    for (int round = 0; kept < 0; round++) {
        printf("[2/4] Route finder: every order of slingshots, all dates and burns free (two-body arcs)...\n");
        Log log;
        plans = RoutePlanner(w, t).search(s.trip.solve, s.trip.effort, log);
        if (plans.empty()) { printf("These settings allow no order of slingshots (s.trip.slingshots, minSlingshots, maxSlingshots).\n"); return false; }
        const std::vector<int> best = chooseBest(plans, s.trip.solve);
        if (!best.empty()) say("Best plans of the route finder (two-body arcs, instant burns), %.0f s:\n", lap());
        for (int k : best) {
            const Plan& p = plans[k];
            say("  %-34s arrives %s, leaves %s, %6.*f days, first burn %.2f, in between %.2f, last burn %.2f km/s%s\n", p.name().c_str(), when(w, t, p.nodes.back().t).c_str(), when(w, t, p.nodes[0].t).c_str(),
                decimals(t), p.flight / kDay, p.push * 1e3, p.middleSum * 1e3, p.brake * 1e3, p.over > 1e-6 ? fmt(", %.2f over the limits", p.over).c_str() : "");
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
                else say("arrives %s%s, leaves %s, %.*f days, first burn %.2f, in between %.2f, last burn %.2f km/s  %s\n", S.stage == kRough ? "about " : "", when(w, t, q.arrival).c_str(), when(w, t, q.y[0]).c_str(),
                         (S.stage == kRough ? 0 : 2) + decimals(t), S.days(), q.push * 1e3, q.middle * 1e3, q.brake * 1e3, S.note.c_str());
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
    say("\n%s: in orbit on %s, %.3f days after leaving on %s\n  %s (one straight flight, 29 bodies at 1.5PN, timed burns)\n", request.name.c_str(), kst(w, r.cut.t).c_str(), r.flight() / kDay,
        kst(w, r.start.t).c_str(), solved[kept].C->name().c_str());
    Describer(say, w, t, check).all();
    say("  check: PASS (%.0f s)\n", lap());
    std::vector<const RouteChain*> others;
    for (int k = 0; k < (int)solved.size(); k++) if (k != kept && solved[k].stage != kNo) others.push_back(solved[k].C.get());
    if (!saveRoute(say, w, t, check, others, s.viewParkedDays, dir)) return false;
    if (FILE* f = fopen((dir + "route_summary.txt").c_str(), "w")) { fputs(say.text.c_str(), f); fclose(f); }
    return true;
}

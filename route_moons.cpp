// RouteChain: slingshots at the big moons of the start planet on the way out, and of the target planet on the way in, as Galileo
// did at Io before its brake at Jupiter.
//
// Such a moon is in the right place once in each of its turns. moonPasses() looks at all of those dates in short, and the solver
// gets the best of them as its first guess (passMoon). A route that flies on around the Sun: two-body arcs from the low point at
// the planet past the moon and to the next push, some milliseconds. A route that comes back to the planet first (Loops):
// flights backward from the next push there, some seconds.
#include "route_chain.h"
#include "parallel.h"
#include "two_body.h"
#include <algorithm>
#include <cmath>

using namespace route;

namespace {

constexpr double kNear = 0.3;                  // of the moon's distance: two bodies are enough from there to the low point

struct Seen { double3 r, v; };

// The speed at `place`, seen from a planet, of a flight that is left with the speed `far` in the end (Battin).
double3 speedToward(double3 place, double3 far, double mu) {
    const double R = norm(place), V = norm(far);
    const double3 r = (1 / R) * place, s = (1 / V) * far;
    const double D = sqrt(mu / (R * (1 + dot(r, s))) + 0.25 * V * V);
    return (D + 0.5 * V) * s + (D - 0.5 * V) * r;
}

// The last low point of the flight that is at (r, v), and how long ago it was there.
Seen lowPoint(double3 r, double3 v, double mu, double& ago) {
    const double R = norm(r);
    double alpha = 2 / R - dot(v, v) / mu;                 // 1 / semi-major axis
    if (fabs(alpha * R) < 1e-7) alpha = 1e-7 / R;          // (a parabola: as good as this ellipse)
    const double c = 1 - alpha * R, s = dot(r, v) * sqrt(fabs(alpha) / mu), turn = sqrt(mu * fabs(alpha)) * fabs(alpha);
    double round = alpha > 0 ? atan2(s, c) : 0;
    if (round < 0) round += 2 * kPi;                       // (it is coming down again)
    ago = alpha > 0 ? (round - s) / turn : (s - atanh(s / c)) / turn;
    const double3 h = cross(r, v), e = (1 / mu) * cross(v, h) - unit(r), x = unit(e), y = cross(unit(h), x);
    const double low = dot(h, h) / (mu * (1 + norm(e)));
    return { low * x, (norm(h) / low) * y };
}

}  // namespace

// The flight between the low point at a planet and one of its moons, all of it as a flight away from the planet: on the way in,
// time runs backward (way -1) and the speeds are turned round.
struct RouteChain::Climb {
    double way = 1, mu = 0, muMoon = 0;        // GM of the planet and of the moon
    int moon = -1;
    double closest = 0;                        // the lowest pass there
    Seen low = {};                             // the low point at the planet now, as two bodies see it,
    double late = 0;                           // and how much later the route has its own

    Axes axesOf(double3 place, double3 flight) const { return { place, way * flight, cross(place, way * flight) }; }

    // Which flight from a low point as low as now costs the least, if the moon is at M at the time t and the ship has to leave it
    // with the speed w2? In every plane there is one that is fast enough at the moon, on the way up, and maybe one on the way down
    // again. What the moon cannot turn takes a push. False if there is none.
    bool to(double t, const Seen& M, double3 w2, MoonPass& p) const {
        const double R = norm(M.r), r0 = norm(low.r), v0 = norm(low.v), w = norm(w2), sharpest = 2 * asin(1 / (1 + closest * w * w / muMoon));
        const double3 r = (1 / R) * M.r, x = unit(M.v - dot(M.v, r) * r), y = cross(r, x);
        const double up = dot(M.v, r), rest = w * w - dot(M.v, M.v), part = r0 * r0 / (R * R - r0 * r0), fall = 2 * mu * (1 / r0 - 1 / R);
        double3 before{}, w1{};
        double bend = 0;
        auto comes = [&](double plane, double sign) {
            const double3 side = cos(plane) * x + sin(plane) * y;
            const double along = dot(M.v, side);
            double vr = sign * w, vs = 0;
            for (int i = 0; i < 7; i++) {
                vs = sqrt(part * (vr * vr + fall));
                const double root = up * up + rest - vs * vs + 2 * vs * along;
                if (!(root > 0) || !((vr = up + sign * sqrt(root)) * sign > 0)) return 1e9;
            }
            const double fast2 = vr * vr + vs * vs;
            if (sign < 0 && fast2 > 1.98 * mu / R) return 1e9;                 // (it never turned round)
            before = vr * r + vs * side; w1 = before - M.v;
            bend = acos(fmax(-1.0, fmin(1.0, dot(w1, w2) / (norm(w1) * w))));
            return 1e6 * (sqrt(fast2 + fall) - v0 + 2 * w * sin(0.5 * fmax(0.0, bend - sharpest)));
        };
        double plane = 0, sign = 1, least = 1e9, step = 2 * kPi / 24;
        auto attempt = [&](double a, double s) { const double c = comes(a, s); if (c < least) { least = c; plane = a; sign = s; } };
        for (double s : { 1.0, -1.0 }) for (int i = 0; i < 24; i++) attempt(i * step, s);
        for (int i = 0; i < 12; i++) { step *= 0.6; const double a = plane; attempt(a - step, sign); attempt(a + step, sign); }
        if (least > 1e8) return false;
        comes(plane, sign);
        double ago;
        const Seen L = lowPoint(M.r, before, mu, ago);
        p.moon = moon; p.time = t; p.costs = least;
        p.low = t - way * (ago + late);
        p.more = norm(L.v) - v0;
        p.was = axesOf(unit(low.r), unit(low.v));
        p.is = axesOf(unit(L.r), unit(L.v));
        p.there = axesOf(unit(w1 - w2), unit(w1 + w2));
        p.radius = fmax(closest, muMoon / (w * w) * (1 / sin(0.5 * bend) - 1));
        p.speed = sqrt(w * w + 2 * muMoon / p.radius);
        return true;
    }
};

// The route leaves its planet with hardly more than it takes to get away, and comes back for the main push. Such a ship stays
// near for weeks or months; where it goes then is up to the Sun's and the moon's pull, and two-body arcs know nothing about it.
// So the ways in are flown backward from the main push, which stays as it is: with all speeds before it and in all planes
// around the way out that are of use, until they come near the moon. Newton's method then turns the best ones, so that the
// moon takes them down to the start orbit.
struct RouteChain::Loops {
    // A way in: how much less speed than now it has before the main push, which makes up for it (Mm/s); how far it is turned around
    // the way out; and how much more is given at the start than now. (Mostly that is less, and the ship heavier at the main push.)
    struct Way { double less = 0, turn = 0, more = 0; };
    // How it passes the moon: when, how fast it leaves there, and how far beside the moon it would go straight on (a vector).
    struct Past { double t = 0; double3 w, beside; };

    static constexpr int kSpeeds = 90, kPlanes = 72;

    const RouteChain& C;
    const Climb& climb;
    const int next, planet;                    // the main push: the slingshot at the start planet that comes next,
    const double* const own;                   // and its unknowns
    const double tPush, tJoint;
    const BodySum pull;                        // calm, with the moon's
    ShipState P, joint;                        // the planet at the main push; the rest of the route where that meets it
    double3 place, flight, out, e1, e2;        // the main push and the way along there, seen from the planet; the way out, and beside it
    double reach = 0, month = 0;               // how far the planet holds a ship (Hill), and the time that goes with it: 1.5 million km
                                               // and 34 days at Earth
    double moonAway = 0, wanted = 0;           // how far the moon is; the start orbit's low point
    double usual = 0;                          // the speeds before the main push that matter are some of these (12 m/s at Earth) around
    double none = 0;                           // the one that is just enough to have come from far away: so much less than now
    double slowest = 0;                        // the slowest way to the moon takes so much more at the start than now
    std::vector<double3> fixes;                // fixOf: for every plane,
    double3 byLess{}, byMore{};                // and how that grows

    Loops(const RouteChain& C, const Climb& climb);
    std::vector<MoonPass> find() const;

    double3 turned(double3 a, double turn, double3 fix) const { return rotateAbout(rotateAbout(rotateAbout(a, out, turn), e1, fix.x), e2, fix.y); }
    Seen from(int b, const ShipState& s) const { const ShipState B = pull.body(b, s.t); return { s.r - B.r, s.v - B.v }; }
    ShipState begin(const Way& in, double3 fix, Burn& b) const;
    double3 fitRest(const Way& in) const;
    double3 fixOf(const Way& in) const;
    std::vector<Past> back(const Way& in, double near) const;
    bool fits(const Way& in, const Past& past, MoonPass& p, double3& off) const;
    bool flown(const Way& in, double t, MoonPass& p, double& off) const;
    bool toMoon(Way& in, Past& past, MoonPass& p, double2& x, double2& y) const;
    bool toOrbit(Way& in, double t, MoonPass& p, double2 x, double2 y) const;

private:
    static std::vector<int> with(std::vector<int> bodies, int moon) { bodies.push_back(moon); return bodies; }
};

RouteChain::Loops::Loops(const RouteChain& C, const Climb& climb)
    : C(C), climb(climb), next(C.rounds[0] + 1), planet(C.body[next]), own(&C.now.y[C.at(next)]), tPush(own[kTime]), tJoint(C.pushTime(C.now.y, next)),
      pull(calmForce(C.w, C.trip, with(C.body, climb.moon))), fixes(kPlanes) {
    const double mu = climb.mu;
    P = pull.body(planet, tPush);
    const ShipState S = C.shipAt(next, own);
    place = S.r - P.r; flight = unit(S.v - P.v);
    const Seen A = from(planet, C.arc(next, own, true, tPush + C.burnAt(next, own).after + 600));
    out = unit(farSpeed(A.r, A.v, mu, true));
    perp(out, e1, e2);
    LongFlight::Steps any, other;
    joint = C.arc(pull, next + 1, &C.now.y[C.at(next + 1)], false, tJoint, any);
    reach = norm(P.r - pull.body(kSunId, tPush).r) * cbrt(mu / (3 * C.trip.gm(kSunId)));
    month = sqrt(reach * reach * reach / mu);
    moonAway = norm(pull.body(climb.moon, tPush).r - P.r);
    wanted = norm(climb.low.r);
    slowest = sqrt(2 * mu * moonAway / (wanted * (wanted + moonAway))) - norm(climb.low.v);

    Burn b;
    LongFlight f(pull, begin({}, {}, b), C.tolerance);
    f.burnAndCoast(b.e, -b.before, tPush - b.before - 1, kMaxArcSteps, other);
    const Seen s = from(planet, f.state());
    const double away = sqrt(2 * mu / own[kLow]);
    none = sqrt(fmax(0.0, dot(s.v, s.v) + 2 * mu * (1 / own[kLow] - 1 / norm(s.r)))) - away;
    usual = mu / reach / (2 * away);

    parallelFor(kPlanes, [&](int k) { fixes[k] = fitRest({ none, 2 * kPi * k / kPlanes, slowest }); });
    byLess = (1 / usual) * (fitRest({ none + usual, 0, slowest }) - fixes[0]);
    byMore = (1 / usual) * (fitRest({ none, 0, slowest + usual }) - fixes[0]);
}

// The main push with that way in. `fix`: what the rest of the route wants so that it still fits, two little turns and speed after
// the push.
ShipState RouteChain::Loops::begin(const Way& in, double3 fix, Burn& b) const {
    std::vector<double> u(own, own + kExtra + 1);
    u[kSpeed] += 0.5 * (fix.z - in.less); u[kExtra] += fix.z + in.less;
    b = C.burnAt(next, u.data(), in.more);
    return { tPush, P.r + turned(place, in.turn, fix), P.v + u[kSpeed] * turned(flight, in.turn, fix) };
}

// That `fix`, by flying on to the next joint.
double3 RouteChain::Loops::fitRest(const Way& in) const {
    auto miss = [&](double3 fix) {
        Burn b;
        LongFlight f(pull, begin(in, fix, b), C.tolerance);
        LongFlight::Steps steps;
        f.burnAndCoast(b.e, b.after, tJoint, kMaxArcSteps, steps);
        return f.state().r - joint.r;
    };
    double3 fix{}, off = miss(fix);
    const double3 x = 1e5 * (miss({ 1e-5, 0, 0 }) - off), y = 1e5 * (miss({ 0, 1e-5, 0 }) - off), z = 1e7 * (miss({ 0, 0, 1e-7 }) - off);
    const double det = dot(x, cross(y, z));
    for (int i = 0; i < 4; i++) {
        fix -= (1 / det) * make_double3(dot(off, cross(y, z)), dot(off, cross(z, x)), dot(off, cross(x, y)));
        off = miss(fix);
    }
    return fix;
}

// The same from what the constructor found: a cubic through the four planes around it, and the rest, which turns with the plane.
double3 RouteChain::Loops::fixOf(const Way& in) const {
    const double at = in.turn / (2 * kPi) * kPlanes, k = floor(at), f = at - k;
    double3 sum = (in.less - none) * byLess + (in.more - slowest) * byMore;
    const double3 side = rotateAbout(sum.x * e1 + sum.y * e2, out, in.turn);
    sum.x = dot(side, e1); sum.y = dot(side, e2);
    for (int i = -1; i <= 2; i++) {
        double part = 1;
        for (int j = -1; j <= 2; j++) if (j != i) part *= (f - j) / (i - j);
        sum += part * fixes[(((int)k + i) % kPlanes + kPlanes) % kPlanes];
    }
    return sum;
}

// Flies that way in backward: every pass of the moon within `near`.
std::vector<RouteChain::Loops::Past> RouteChain::Loops::back(const Way& in, double near) const {
    std::vector<Past> found;
    Burn b;
    LongFlight f(pull, begin(in, fixOf(in), b), 1e-6);
    LongFlight::Steps steps;
    if (!f.burnAndCoast(b.e, -b.before, tPush - b.before - 0.01 * month, kMaxArcSteps, steps)) return found;
    const double end = fmax(C.trip.leaveFrom, tPush - 6 * month);
    Past last;
    double before = 1e300, closest = 1e300;
    bool closing = false;
    while (f.state().t > end) {
        const double t = f.state().t, high = norm(from(planet, f.state()).r);
        const Seen s = from(climb.moon, f.state());
        const double far = norm(s.r);
        if (closing && far > before && closest < near) found.push_back(last);
        if (high < C.trip.lowestPass(planet) || high > 4 * reach) break;
        closing = far < before; before = far;
        if (closing) {
            const double ago = dot(s.r, s.v) / dot(s.v, s.v);
            closest = norm(s.r - ago * s.v);
            last.t = t - ago;
            last.w = farSpeed(s.r, s.v, climb.muMoon, true);
            last.beside = (1 / dot(last.w, last.w)) * cross(last.w, cross(s.r, s.v));
        }
        // Not further than about half of the way that the two can come closer in that time.
        if (!f.coast(fmax(end, t - fmax(0.003 * month, 0.22 * far / sqrt(climb.mu / moonAway))), kMaxArcSteps)) break;
    }
    return found;
}

// That pass with the flight from the start orbit to the moon that suits it best. `off`: how far beside that one it goes.
bool RouteChain::Loops::fits(const Way& in, const Past& past, MoonPass& p, double3& off) const {
    const ShipState M = pull.body(climb.moon, past.t), B = pull.body(planet, past.t);
    if (!climb.to(past.t, { M.r - B.r, M.v - B.v }, past.w, p)) return false;
    const double w2 = dot(past.w, past.w);
    const double3 side = p.there.x - (dot(p.there.x, past.w) / w2) * past.w;
    off = past.beside - (p.radius * sqrt(1 + 2 * climb.muMoon / (p.radius * w2)) / norm(side)) * side;
    p.costs += 1e6 * in.less;
    return true;
}

// All the way in as it is flown: through the slingshot, which comes at about the time t, and down to the planet. `off`: how much
// too high its low point is there (as a part of the root of it). False also if it does not leave in the time that the trip has.
bool RouteChain::Loops::flown(const Way& in, double t, MoonPass& p, double& off) const {
    const double3 fix = fixOf(in);
    Burn b;
    LongFlight f(pull, begin(in, fix, b), 1e-7);
    LongFlight::Steps steps;
    if (!f.burnAndCoast(b.e, -b.before, t + 0.01 * month, kMaxArcSteps, steps)) return false;
    double step = 1e300;
    for (int i = 0; i < 40 && fabs(step) > 0.1; i++) {
        const Seen s = from(climb.moon, f.state());
        const double v2 = dot(s.v, s.v), most = 0.003 * month;
        step = fmax(-most, fmin(most, -dot(s.r, s.v) / fmax(0.3 * v2, v2 - climb.muMoon / norm(s.r))));
        if (!f.coast(f.state().t + step, kMaxArcSteps)) return false;
    }
    const Seen m = from(climb.moon, f.state());
    if (fabs(step) > 0.1 || norm(m.r) < 0.5 * climb.closest) return false;
    p.moon = climb.moon; p.time = f.state().t; p.radius = norm(m.r); p.speed = norm(m.v);
    p.there = climb.axesOf(unit(m.r), unit(m.v));
    Seen s = from(planet, f.state());
    while (norm(s.r) > kNear * moonAway) {
        if (f.state().t < p.time - month || !f.coast(f.state().t - fmax(1e-3 * month, 0.3 * (norm(s.r) - 0.8 * kNear * moonAway) / norm(s.v)), kMaxArcSteps)) return false;
        s = from(planet, f.state());
    }
    double ago;
    const Seen L = lowPoint(s.r, s.v, climb.mu, ago);
    const double high = norm(L.r);
    off = sqrt(high / wanted) - 1;
    p.low = f.state().t - ago + climb.late;
    p.more = sqrt(dot(L.v, L.v) + 2 * climb.mu * (1 / wanted - 1 / high)) - norm(climb.low.v);
    p.was = climb.axesOf(unit(climb.low.r), unit(climb.low.v));
    p.is = climb.axesOf(unit(L.r), unit(L.v));
    p.loop = true;
    p.back = climb.axesOf(turned(unit(place), in.turn, fix), turned(flight, in.turn, fix));
    p.before = -in.less; p.after = fix.z;
    p.costs = 1e6 * (p.more + in.less + fix.z);
    const double leaves = C.now.y[0] + p.low - C.now.y[C.at(next - 1)];
    return leaves >= C.trip.leaveFrom && leaves <= C.trip.leaveTo;
}

// Turns a way in so that two-body arcs from the start orbit fit it at the moon. False if there is none nearby that saves fuel.
// (x, y): so much less speed, and turn, moves the pass by one in two directions beside the ship's way at the moon.
bool RouteChain::Loops::toMoon(Way& in, Past& past, MoonPass& p, double2& x, double2& y) const {
    const double t = past.t;
    auto attempt = [&](const Way& to, Past& then, MoonPass& q, double3& off) {
        const std::vector<Past> all = back(to, moonAway);
        if (all.empty()) return false;
        then = *std::min_element(all.begin(), all.end(), [&](const Past& a, const Past& b) { return fabs(a.t - t) < fabs(b.t - t); });
        return fabs(then.t - t) < 0.1 * month && fits(to, then, q, off);
    };
    double3 off;
    if (!fits(in, past, p, off) || p.costs > 0) return false;
    for (int it = 0; it < 12; it++) {
        const double less = 2e-3 * usual, turn = 4e-4;
        Past then;
        MoonPass q;
        double3 a, b, u, v;
        if (!attempt({ in.less + less, in.turn, in.more }, then, q, a) || !attempt({ in.less, in.turn + turn, in.more }, then, q, b)) return false;
        a = (1 / less) * (a - off); b = (1 / turn) * (b - off);
        perp(unit(past.w), u, v);
        const double det = dot(a, u) * dot(b, v) - dot(b, u) * dot(a, v);
        x = { dot(b, v) / det, -dot(a, v) / det }; y = { -dot(b, u) / det, dot(a, u) / det };
        if (norm(off) < 0.02 * climb.closest) return p.costs < 0;
        const double sLess = -(dot(off, u) * x.x + dot(off, v) * y.x), sTurn = -(dot(off, u) * x.y + dot(off, v) * y.y);
        double part = fmin(1.0, fmin(0.3 * usual / (fabs(sLess) + 1e-300), 0.15 / (fabs(sTurn) + 1e-300)));
        bool closer = false;
        for (int cut = 0; cut < 6 && !closer; cut++, part *= 0.4) {
            const Way to{ in.less + part * sLess, in.turn + part * sTurn, in.more };
            closer = attempt(to, then, q, a) && norm(a) < norm(off);
            if (closer) { in = to; past = then; p = q; off = a; }
        }
        if (!closer) return false;
    }
    return false;
}

// Then so that the flight itself comes from the start orbit's low point, and with as much given there as it says.
bool RouteChain::Loops::toOrbit(Way& in, double t, MoonPass& p, double2 x, double2 y) const {
    const double h = 0.01 * climb.closest;
    for (int it = 0; it < 15; it++) {
        double off, a, b;
        if (!flown(in, t, p, off)) return false;
        t = p.time;
        if (fabs(off) < 1e-3 && fabs(p.more - in.more) < 2e-7) return p.costs < 0;
        in.more = p.more;
        MoonPass q;
        if (!flown(in, t, p, off) || !flown({ in.less + h * x.x, in.turn + h * x.y, in.more }, t, q, a) ||
            !flown({ in.less + h * y.x, in.turn + h * y.y, in.more }, t, q, b)) return false;
        a = (a - off) / h; b = (b - off) / h;
        const double steep = sqrt(a * a + b * b), most = 0.2 * p.radius;
        double step = -fmax(-most, fmin(most, off / steep));
        bool closer = false;
        for (int cut = 0; cut < 5 && !closer; cut++, step *= 0.4) {
            const double dx = step * a / steep, dy = step * b / steep;
            const Way to{ in.less + dx * x.x + dy * y.x, in.turn + dx * x.y + dy * y.y, in.more };
            double then;
            closer = flown(to, t, q, then) && fabs(then) < fabs(off) + 1e-4;
            if (closer) in = to;
        }
        if (!closer) return false;
    }
    return false;
}

std::vector<RouteChain::MoonPass> RouteChain::Loops::find() const {
    std::vector<std::vector<MoonPass>> found(kSpeeds);
    parallelFor(kSpeeds, [&](int i) {
        for (int k = 0; k < kPlanes; k++) {
            const Way first{ none + (5.5 - 0.1 * i) * usual, 2 * kPi * k / kPlanes, slowest };
            for (Past past : back(first, kNear * moonAway)) {
                Way in = first;
                MoonPass p;
                double2 x{}, y{};
                if (toMoon(in, past, p, x, y) && toOrbit(in, past.t, p, x, y)) found[i].push_back(p);
            }
        }
    });
    // The cheapest of those that are at the moon at about the same time.
    std::vector<MoonPass> all, best;
    for (const auto& some : found) all.insert(all.end(), some.begin(), some.end());
    std::sort(all.begin(), all.end(), [](const MoonPass& a, const MoonPass& b) { return a.costs < b.costs; });
    for (const MoonPass& p : all)
        if (std::none_of(best.begin(), best.end(), [&](const MoonPass& q) { return fabs(p.time - q.time) < 0.03 * month; })) best.push_back(p);
    return best;
}

std::vector<RouteChain::MoonPass> RouteChain::moonPasses(bool target, int moon) const {
    const int n = legs(), node = target ? n - rounds[1] : rounds[0], leg = target ? node - 1 : node, planet = body[node];
    const double mu = trip.gm(planet), muSun = trip.gm(kSunId), way = target ? -1 : 1;
    const double tLow = now.y[at(node)];
    auto seen = [&](int b, int from, double t) {
        const ShipState B = force->body(b, t), F = force->body(from, t);
        return Seen{ B.r - F.r, way * (B.v - F.v) };
    };
    // The route now, where it is as far from the planet as the moon (a loop: still near the planet).
    auto ship = [&](double t) {
        const ShipState S = arc(node, &now.y[at(node)], !target, t), P = force->body(planet, t);
        return Seen{ S.r - P.r, way * (S.v - P.v) };
    };
    const bool loop = !target && node + 1 < n && body[node + 1] == planet && noPush[leg];
    auto outside = [&](double after) { const double t = tLow + way * after; return norm(ship(t).r) > (loop ? kNear : 1) * norm(seen(moon, planet, t).r); };
    double in = 0, out = 600;
    for (int i = 0; i < 20 && !outside(out); i++) { in = out; out *= 1.6; }
    for (int i = 0; i < 20; i++) { const double mid = 0.5 * (in + out); (outside(mid) ? out : in) = mid; }
    const Seen S = ship(tLow + way * out);
    double ago;
    Climb climb;
    climb.way = way; climb.mu = mu; climb.muMoon = trip.gm(moon); climb.moon = moon; climb.closest = trip.lowestPass(moon);
    climb.low = lowPoint(S.r, S.v, mu, ago);
    climb.late = out - ago;
    if (loop) return Loops(*this, climb).find();

    // The arc around the Sun from the planet at another time to the next push, where the rest of the route goes on as it is:
    // the speed far from the planet, and at that push.
    const double3 far0 = farSpeed(S.r, S.v, mu, true);
    double tPush = 0;
    double3 place{}, push0{};
    auto around = [&](double t, int kind, double3& far, double3& end) {
        const Seen P = seen(planet, kSunId, t);
        double3 v;
        if (!LambertArc::solve(P.r, place, way * (tPush - t), muSun, cross(P.r, P.v), v, end, kind)) return false;
        far = v - P.v;
        return true;
    };
    int kind = -1;
    double3 farThen{}, endThen{};
    // Takes the push at the time t for the next one. False if the arc then tells little about the flight now. (A ship that leaves
    // slowly is still pulled by the planet for weeks.)
    auto pushAt = [&](double t, const ShipState& mine, const ShipState& rest) {
        tPush = t; place = rest.r - force->body(kSunId, t).r; push0 = way * (rest.v - mine.v); kind = -1;
        for (int k = 0; k < 6; k++) {
            double3 f, e;
            if (around(tLow, k, f, e) && (kind < 0 || norm(f - far0) < norm(farThen - far0))) { kind = k; farThen = f; endThen = e; }
        }
        return kind >= 0 && norm(farThen - far0) <= fmax(0.3e-3, 0.1 * norm(far0));
    };
    if (norm(far0) < 1e-3) return {};
    if (!pushAt(pushTime(now.y, leg), (target ? now.back : now.ahead)[leg], (target ? now.ahead : now.back)[leg])) {
        if (!noPush[leg]) return {};
        // Where there is no push now, the next one may come anywhere on the way: half way then.
        const double half = 0.5 * (now.y[at(leg)] + now.y[at(leg + 1)]);
        const ShipState there = arc(node, &now.y[at(node)], !target, half);
        if (!pushAt(half, there, there)) return {};
    }

    auto look = [&](double t) {
        MoonPass p;
        p.time = t; p.costs = 1e9; p.next = tPush;
        double3 far, end;
        if (!around(t, kind, far, end)) return p;
        far += far0 - farThen;
        const Seen M = seen(moon, planet, t);
        if (1 + dot(unit(M.r), unit(far)) < 0.05 || !climb.to(t, M, speedToward(M.r, far, mu) - M.v, p)) return p;   // (behind the planet)
        const double leaves = now.y[0] + p.low - tLow;
        if (target ? p.low > tLow : leaves < trip.leaveFrom || leaves > trip.leaveTo) { p.costs = 1e9; return p; }
        // Leaving at another time costs a push on the way. An earlier arrival may cost less than that: what one costs elsewhere.
        double onWay = 1e6 * (norm(push0 - (end - endThen)) - norm(push0));
        if (target && fuelWorth > 0) onWay = fmin(onWay, (tLow - p.low) / 3600 / fuelWorth);
        p.costs += onWay;
        return p;
    };
    // Every date that could be of use, some degrees of the moon's turn after each other, and the best ones exactly.
    const double step = turnOf(moon, tLow) / 60;
    const double first = target ? fmax(tLow - 0.03 * now.flight, tPush + step) : trip.leaveFrom, last = target ? tLow : tPush - step;
    std::vector<MoonPass> looks, best;
    for (double t = first; t <= last; t += step) looks.push_back(look(t));
    for (size_t i = 0; i < looks.size(); i++) {
        MoonPass p = looks[i];
        if (p.costs > 1e8 || (i > 0 && looks[i - 1].costs <= p.costs) || (i + 1 < looks.size() && looks[i + 1].costs < p.costs)) continue;
        for (double d = 0.5 * step; d > 0.01 * step; d *= 0.5) for (double t : { p.time - d, p.time + d }) { const MoonPass q = look(t); if (q.costs < p.costs) p = q; }
        best.push_back(p);
    }
    return best;
}

void RouteChain::passMoon(bool target, const MoonPass& pass) {
    recentre();
    const int n = legs(), node = target ? n - rounds[1] : rounds[0], leg = target ? node - 1 : node;
    const double shift = pass.low - now.y[at(node)];
    auto turned = [&](double3 a) { return dot(a, pass.was.x) * pass.is.x + dot(a, pass.was.y) * pass.is.y + dot(a, pass.was.z) * pass.is.z; };
    for (int k = target ? node : 0; k <= (target ? n : node); k++) {
        now.y[at(k)] += shift;
        axes[k] = { turned(axes[k].x), turned(axes[k].y), turned(axes[k].z) };
    }
    double* low = &now.y[at(node)];
    if (isEnd(node)) low[kPush] = fmax(0.0, low[kPush] + pass.more);
    else { low[kExtra] += target ? -pass.more : pass.more; low[kSpeed] += 0.5 * pass.more; }
    const double begins = now.y[at(leg)], ends = now.y[at(leg + 1)];
    if (pass.loop) {
        double* main = &now.y[at(node + 1)];
        axes[node + 1] = pass.back;
        main[kSpeed] += 0.5 * (pass.before + pass.after); main[kExtra] += pass.after - pass.before;
    }
    now.y[partAt(leg)] = ((pass.loop ? pass.time + 0.3 * (ends - pass.time) : pass.next) - begins) / (ends - begins);
    noPush[leg] = pass.loop;                               // (on the way around the Sun it may need one now)
    insertPass(leg, pass.moon, pass.there, { pass.time, 0, 0, 0, pass.radius, pass.speed, 0 });
    noPush[legs() + leg] = 1;
    visit();
    now = fly(now.y);
    weigh();
}

#pragma once
// The general search's full-physics solver: a route as arcs flown from the closest points of its bodies, forward and
// backward in time, that meet at one deep-space push per leg (multiple shooting). 29 bodies, 1.5PN, timed burns.
//
//   start orbit, push -> arc | deep-space push | <- arc, slingshot, arc -> | deep-space push | <- arc, brake, target orbit
//
// Unknowns, body by body:
//   start      ignition time, three angles (which orbit, and where on it), push
//   slingshot  time, three angles, closest distance, speed there, push there (along the flight, around the closest point)
//   target     cutoff time, three angles, brake
// and per leg the part of its time at which its deep-space push comes. The two arcs of a leg must meet there (3
// joints); the difference of their speeds is the push. A push of a few minutes in deep space moves the ship like an
// instant one at its middle, so only the burns near a body are flown as burns here.
//
// How fast a burn is depends on the fuel burned before it. While the solver moves the unknowns, each burn starts with the
// tanks as they were found last (`given`); weigh() brings them up to date, and that is done until it changes nothing more.
#include "long_flight.h"
#include "route_plan.h"
#include "route_trip.h"
#include "route_base.h"
#include <memory>
#include <string>
#include <vector>

constexpr int kMaxArcSteps = 5000;             // of an arc: a try that is left on an orbit around a planet is given up

class RouteChain {
public:
    // A body's unknowns, in this order. Start and target have the first five; kLow stands where their push is.
    enum { kTime, kLon, kLat, kTurn, kPush, kLow = kPush, kSpeed, kExtra };
    struct Axes { double3 x, y, z; };          // of a body's angles: at 0, 0, 0 the closest point is at x and the flight along y

    // One set of unknowns and what was flown from it.
    struct State {
        std::vector<double> y;
        std::vector<ShipState> ahead, back;    // per leg: the forward and the backward arc at the deep-space push
        std::vector<LongFlight::Steps> steps;  // of those arcs, leg by leg
        std::vector<double> joints;            // 3 per leg, km; then the pushes that are held at 0, 0.1 m/s
        std::vector<double> limits;            // what must not be above 0 (m/s, km, h)
        double push = 0, middle = 0, brake = 0;   // Mm/s; middle: all pushes on the way together
        double total() const { return push + middle + brake; }
        double flight = 0, arrival = 0;        // from ignition to cutoff, s; the cutoff, s since frame 0
        double miss() const;                   // rms of the joints, km
        double over() const;                   // the sum of what is over a limit
    };

    RouteChain(const route::World& w, const Trip& trip, const Plan& plan, const BodySum& force);
    // Flies on under other forces (the joints open a little).
    void setForce(const BodySum& f);

    // A plan in full physics, roughly: closed, brought within the limits and then some steps toward an earlier arrival, enough
    // to see which routes are the early ones. True if it fits the limits. `keep`: this much fuel is left over (Mm/s).
    bool solveRoughly(double keep = 0, route::Log* log = nullptr);
    // Then under all forces, as early as the limits allow, to the last m/s (with the fuel kept before, as far as it helps).
    bool solveFinely(const BodySum& all, route::Log* log = nullptr);
    // The same after one of the changes below to a route that has passed. That can start far from where it ends, and there are many
    // changes to try: so it gets more rounds as long as the fuel that it lacks gets less, and is given up when it no longer does.
    bool solveChange(const BodySum& all);
    // Closes a route that has passed under the pull that its changes are solved in first, so that they have less to close.
    bool calmDown();
    // After solveFinely: the same with this much fuel more left over (Mm/s). A push on the way that comes soon after a body
    // takes a little more as a burn than in an instant, which only the check flight shows. False if that does not fit; the
    // route then stays as it was.
    bool spareFuel(double more, route::Log* log = nullptr);

    // Shapes the start and the target orbit so that they have the low and the high point asked for as they are flown, with
    // the pull of the moons and the Sun. The joints open a little.
    void fitOrbits(route::Log* log = nullptr);
    // Brings the ship's mass at every burn, and the time the burns take, up to date with the burns before it. The joints open
    // a little. Returns the most that changed (Mm/s given until then).
    double weigh();
    // Closes the joints (to 10 m). False if they do not close.
    bool close(route::Log* log = nullptr);
    // Goes to the earliest arrival nearby that keeps the limits; ends when two steps in a row gain less than `enough`
    // hours, or when it only creeps. False if the limits cannot be kept.
    bool arriveSooner(double enough, int maxSteps, route::Log* log = nullptr);

    // The flight `track` (this route as flown) comes too close to a body that is not in the chain, mostly a moon near the
    // target whose pull saves fuel. This makes that body a slingshot of the chain, so that its lowest pass is kept; the
    // joints open. False if the ship is not on its way then, or hits its start or target.
    bool addPass(const route::Track& track, int passed);
    // Splits the push at the start (the brake at the target) in two, with one round of the body between them: `part` of it in
    // the start (target) orbit, the rest back at the low point. The engine then works closer to the low point, where a push
    // is worth the most. Called again, it splits the part in the start (target) orbit once more. The joints open.
    bool splitPush(bool target, double part);
    // A slingshot at a big moon of the start planet on the way out, or of the target planet on the way in, as Galileo did at Io
    // before its brake at Jupiter. moonPasses: every date at which the moon is in the right place, with what the route takes then,
    // as far as two-body arcs tell. passMoon puts one of them into the route. The joints open. (route_moons.cpp)
    struct MoonPass {
        int moon = -1;
        double time = 0, low = 0;              // of the slingshot; and of the start (arrival), or of its last (first) round, s
        double next = 0;                       // when the push comes that leads on from there (on the way in: the one before it)
        double costs = 0;                      // more fuel than now, m/s; less than 0 if it saves some; 0 if that is not known
        double more = 0;                       // of that at the planet, Mm/s
        double radius = 0, speed = 0;          // of the closest point at the moon
        Axes there;                            // and where that is
        Axes was, is;                          // how the low point at the planet turns
        bool loop = false;                     // it comes back to the planet for the main push:
        Axes back;                             // where the closest point is then,
        double before = 0, after = 0;          // and how much faster it is before and after that push, Mm/s
    };
    std::vector<MoonPass> moonPasses(bool target, int moon) const;
    void passMoon(bool target, const MoonPass& pass);
    // The moon that has to be in the right place at the start (target): the start (target) itself, or one of its moons that is
    // passed next. -1: none.
    int moonAt(bool target) const;
    // Leaves (arrives) this many turns of that moon later, with the pass next to the start (target). The joints open. False if
    // there is no such moon.
    bool shiftEnd(bool target, int turns);
    double turnOf(int moon, double t) const;   // how long it takes around its planet, s

    std::string name() const;                  // "Moon, Earth, Jupiter", "Earth (two pushes), Saturn, Titan"
    bool wideLoop(bool target) const;          // from the start's planet (to the target) by a wide loop, see route_plan.cpp
    int legs() const { return (int)body.size() - 1; }
    int at(int node) const { return offset[node]; }                  // index of a body's first unknown
    int partAt(int leg) const { return offset[body.size()] + leg; }
    int size() const { return offset[body.size()] + legs(); }
    double lowest(int node) const;             // how low the pass there may be, from the middle of the body
    double pushTime(const std::vector<double>& y, int leg) const { const double a = y[at(leg)], b = y[at(leg + 1)]; return a + y[partAt(leg)] * (b - a); }
    double3 middlePush(const State& s, int leg) const { return s.back[leg].v - s.ahead[leg].v; }
    // The ship at a body's own time: at ignition (start), at the closest point (slingshot), at cutoff (target).
    // own: the body's unknowns.
    ShipState shipAt(int node, const double* own) const;
    // The burn at a body: its engine, and how long it runs before and after the body's own time. At a slingshot half of the
    // push is given before the closest point; at the start and the target half of it before the low point of the orbit.
    struct Burn { Engine e; double before = 0, after = 0; double time() const { return before + after; } };
    // more: the ship has given this much more before it than weigh() found.
    Burn burnAt(int node, const double* own, double more = 0) const;
    // Flies from a body's own time to tEnd: the burn, then coasting (or both backwards). With the steps in `steps`, or, if
    // there are none, puts there what it took.
    ShipState arc(const BodySum& pull, int node, const double* own, bool forward, double tEnd, LongFlight::Steps& steps) const;
    ShipState arc(int node, const double* own, bool forward, double tEnd) const { LongFlight::Steps any; return arc(*force, node, own, forward, tEnd, any); }
    State fly(const std::vector<double>& y) const;

    const route::World& w;
    const Trip& trip;
    const BodySum* force;                      // what the route flies in now: calm, or all bodies
    const BodySum* calm;                       // without the moons that it does not visit (calmForce)
    std::shared_ptr<const BodySum> ownCalm;    // that one, where the route passes more moons than the trip's others
    std::vector<int> body;
    std::vector<Axes> axes;
    struct OrbitFit { double low = 0, speed = 0; };   // added to the low point and the speed there
    OrbitFit fit[2];                           // of the start and the target orbit (fitOrbits)
    std::vector<double> given;                 // per body: what the ship has given before the burn there, Mm/s; target: with the brake
    struct Busy { double atBegin = 0, atEnd = 0; };
    std::vector<Busy> busy;                    // per leg: the burns, and half its own push, take that much of either end, s (weigh)
    std::vector<char> noPush;                  // per leg, then per slingshot: its push on the way is held at 0
    double tolerance = 1e-7;                   // of the arcs (LongFlight)
    double smooth = 50e-6;                     // pushes on the way are rounded off below about this size (Mm/s)
    double margin = 0.2;                       // stay this much inside the limits (m/s, km)
    double spare = 0;                          // and this much more inside the fuel (Mm/s)
    double kept = 0;                           // the part of it that solveFinely gives back
    double latest = 0;                         // no arrival after this: the trip's last one, or where only an earlier one is of use
    double fuelWorth = 0;                      // how much 1 m/s of it brings the arrival forward, hours (from the last step)
    int rounds[2] = { 0, 0 };                  // between the pushes at the start, between the brakes at the target (splitPush)
    bool change = false;                       // solveChange
    State now;

private:
    struct ArcShape;
    struct Shape;
    struct Climb;                              // from a low point at a planet to its moon (route_moons.cpp)
    struct Loops;                              // and past it, out and back to the planet
    std::vector<int> offset;
    std::vector<double> sizes;                 // a usual change of every unknown
    int own(int node) const { return offset[node + 1] - offset[node]; }
    bool isEnd(int node) const { return node == 0 || node == legs(); }
    bool flownOrbit(int node, double& low, double& high) const;
    bool flownRound(double* off) const;
    void setSizes();
    // Brings every body's flights, to it and from it, to the places that the plan's pushes on the way have.
    void followPlan(const Plan& plan);
    void recentre();                           // turns the axes so that all angles are 0
    double3 farOut(int node, const double* own) const;
    double3 halfWay(int node, double t, double3 r, double3 v) const;
    double grain() const { return fmin(1.0, now.flight / (100 * 86400.0)); }   // hours that count: 1, less on a flight of some days
    void aimEnd(int node, double3 far);
    // A new slingshot on leg k, with these unknowns. (fly and weigh have to follow, and visit() if it is at a moon.)
    void insertPass(int k, int passed, const Axes& there, const std::vector<double>& own);
    void visit();                              // the calm pull with that of all moons of the route
    void sum(State& s) const;                  // joints and limits from the arcs
    bool finish(route::Log* log);              // solveFinely's last bit
    bool giveBack();                           // takes what the route lacks from the fuel kept back; false if it lacks more
    std::vector<int> heldRows() const;
    bool choosePushes(double small, route::Log* log);
    std::vector<double> goalSlope(const Shape& d, int NJ, bool leastFuel) const;
    enum Slopes { kOneSided, kFirst, kSecond };   // first derivatives to about 1%, exact ones, second ones as well
    // As in the calm pull, because flights past all moons take several times longer. `exact`: with the pull of now.
    Shape shapeOf(const State& s, Slopes what, bool exact) const;
    std::vector<double> curvature(const State& s, const Shape& d, const std::vector<double>& lam, const std::vector<double>& mu, double onMiddle) const;
    bool improve(bool leastFuel, double enough, int maxSteps, route::Log* log);
    bool closeFrom(State& s, const Shape* near, const std::vector<int>& held, int maxIt, route::Log* log) const;
};

// The pull of w's bodies without the moons that the trip, or this route, does not visit. A big moon that happens to be near the
// ship's way moves the other end of a leg by a million km, differently every hour; so a route is first solved without them.
BodySum calmForce(const route::World& w, const Trip& trip, const std::vector<int>& route = {});

// min g'w + 1/2 w'Mw with G w <= b (m rows), after Goldfarb and Idnani. False if M is not positive definite or no w
// keeps the limits. mult: the limits' multipliers.
bool convexQP(int n, const std::vector<double>& M, const std::vector<double>& g, int m, const std::vector<double>& G, const std::vector<double>& b,
              std::vector<double>& w, std::vector<double>& mult);

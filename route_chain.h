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
#include <string>
#include <vector>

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
        double flight = 0;                     // from ignition to cutoff, s
        double miss() const;                   // rms of the joints, km
        double over() const;                   // the sum of what is over a limit
    };

    RouteChain(const route::World& w, const Trip& trip, const Plan& plan, const BodySum& force);
    // Flies on under other forces (the joints open a little).
    void setForce(const BodySum& f);

    // A plan in full physics, roughly: closed, brought within the limits and shortened by some steps, enough to see which
    // routes are the short ones. True if it fits the limits. `keep`: this much fuel is left over (Mm/s).
    bool solveRoughly(double keep = 0, route::Log* log = nullptr);
    // Then under all forces, as short as the limits allow, to the last m/s (with the fuel kept before, as far as it helps).
    bool solveFinely(const BodySum& all, route::Log* log = nullptr);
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
    // Goes to the shortest flight nearby that keeps the limits; ends when two steps in a row gain less than `enough`
    // hours, or when it only creeps. False if the limits cannot be kept.
    bool shorten(double enough, int maxSteps, route::Log* log = nullptr);

    // The flight `track` (this route as flown) comes too close to a body that is not in the chain, mostly a moon near the
    // target whose pull saves fuel. This makes that body a slingshot of the chain, so that its lowest pass is kept; the
    // joints open. False if the ship is not on its way then, or hits its start or target.
    bool addPass(const route::Track& track, int passed);
    // Splits the push at the start (the brake at the target) in two, with one round of the body between them: `part` of it in
    // the start (target) orbit, the rest back at the low point. The engine then works closer to the low point, where a push
    // is worth the most. The joints open.
    bool splitPush(bool target, double part);
    // The start (target) is a moon: leaves (arrives) this many of its turns around the planet later. The joints open.
    bool shiftEnd(bool target, int turns);

    std::string name() const;                  // "Moon, Earth, Jupiter", "Earth (two pushes), Saturn"
    int legs() const { return (int)body.size() - 1; }
    int at(int node) const { return offset[node]; }                  // index of a body's first unknown
    int partAt(int leg) const { return offset[body.size()] + leg; }
    int size() const { return offset[body.size()] + legs(); }
    double pushTime(const std::vector<double>& y, int leg) const { const double a = y[at(leg)], b = y[at(leg + 1)]; return a + y[partAt(leg)] * (b - a); }
    double3 middlePush(const State& s, int leg) const { return s.back[leg].v - s.ahead[leg].v; }
    // The ship at a body's own time: at ignition (start), at the closest point (slingshot), at cutoff (target).
    // own: the body's unknowns.
    ShipState shipAt(int node, const double* own) const;
    // The burn at a body: its engine, and how long it runs before and after the body's own time. At a slingshot half of the
    // push is given before the closest point; at the start and the target half of it before the low point of the orbit.
    struct Burn { Engine e; double before = 0, after = 0; double time() const { return before + after; } };
    Burn burnAt(int node, const double* own) const;
    // Flies from a body's own time to tEnd: the burn, then coasting (or both backwards). With the steps in `steps`, or, if
    // there are none, puts there what it took.
    ShipState arc(int node, const double* own, bool forward, double tEnd, LongFlight::Steps& steps) const;
    ShipState arc(int node, const double* own, bool forward, double tEnd) const { LongFlight::Steps any; return arc(node, own, forward, tEnd, any); }
    State fly(const std::vector<double>& y) const;

    const route::World& w;
    const Trip& trip;
    const BodySum* force;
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
    bool inTwo[2] = { false, false };          // the push at the start, the brake at the target (splitPush)
    State now;

private:
    struct ArcShape;
    struct Shape;
    std::vector<int> offset;
    std::vector<double> sizes;                 // a usual change of every unknown
    int own(int node) const { return offset[node + 1] - offset[node]; }
    bool isEnd(int node) const { return node == 0 || node == legs(); }
    bool flownOrbit(int node, double& low, double& high) const;
    void setSizes();
    void recentre();                           // turns the axes so that all angles are 0
    double3 farOut(int node, const double* own) const;
    double3 halfWay(int node, double t, double3 r, double3 v) const;
    double grain() const { return fmin(1.0, now.flight / (100 * 86400.0)); }   // hours that count: 1, less on a flight of some days
    void aimEnd(int node, double3 far);
    // A new slingshot on leg k, with these unknowns. (fly and weigh have to follow)
    void insertPass(int k, int passed, const Axes& there, const std::vector<double>& own);
    void sum(State& s) const;                  // joints and limits from the arcs
    bool finish(route::Log* log);              // solveFinely's last bit
    bool giveBack();                           // takes what the route lacks from the fuel kept back; false if it lacks more
    std::vector<int> heldRows() const;
    bool choosePushes(double small, route::Log* log);
    std::vector<double> goalSlope(const Shape& d, int NJ, bool leastFuel) const;
    Shape shapeOf(const State& s, bool second) const;
    std::vector<double> curvature(const State& s, const Shape& d, const std::vector<double>& lam, const std::vector<double>& mu, double onMiddle) const;
    bool improve(bool leastFuel, double enough, int maxSteps, route::Log* log);
    bool closeFrom(State& s, const Shape* near, const std::vector<int>& held, int maxIt, route::Log* log) const;
};

// The pull of w's bodies without the moons that the trip does not visit. A big moon that happens to be near the ship's way
// moves the other end of a leg by a million km, differently every hour; so a route is first solved without them.
BodySum calmForce(const route::World& w, const Trip& trip);

// min g'w + 1/2 w'Mw with G w <= b (m rows), after Goldfarb and Idnani. False if M is not positive definite or no w
// keeps the limits. mult: the limits' multipliers.
bool convexQP(int n, const std::vector<double>& M, const std::vector<double>& g, int m, const std::vector<double>& G, const std::vector<double>& b,
              std::vector<double>& w, std::vector<double>& mult);

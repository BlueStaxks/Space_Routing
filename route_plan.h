#pragma once
// The route planner of the general search: two-body arcs around the Sun, planets as points, pushes in an instant.
// It tries every order of slingshots by itself and hands the best plans to the full-physics solver (route_chain.h).
#include "route_trip.h"
#include "route_base.h"
#include <memory>
#include <string>
#include <vector>

// One body of a plan with the route's closest point to it: the start (the low point of its orbit), a slingshot, the target.
struct PlanNode {
    int body = 0;
    double t = 0;                          // s since frame 0
    double low = 0;                        // closest distance (radius)
    double3 place{}, flight{};             // directions: from the body to the closest point, and of the flight there
    double before = 0, after = 0;          // speed there, before and after the push along the flight (Mm/s)
};
struct Plan {
    std::vector<PlanNode> nodes;
    std::vector<double> middleT;           // per leg: the deep-space push,
    std::vector<double3> middle;
    std::vector<ShipState> middleAt;       // and the ship right before it, seen from the centre
    double push = 0, middleSum = 0, brake = 0, flight = 0;   // instant pushes, Mm/s; s
    double over = 0;                       // what is over the limits, km/s (0: the plan fits; days too long and the like count as km/s)
    // Where the flight cannot go that way, at the start and at the target (a moon that is left or reached by its own planet).
    // 0: it can. Below 1: how far beside the moon it goes, rad. From 1 on: it does not come to the moon at all.
    double beside[2] = { 0, 0 };
    bool wide[2] = { false, false };       // from the start (to the target), a moon, by a wide loop around its planet
    double tooLow = 0;                     // around a planet: by how much of its lowest pass the flight comes too close to it
    // The same order with a little fuel to spare (one plan, or none): for when full physics takes a little more than this plan.
    std::vector<Plan> instead;
    std::string name() const;              // "Moon, Earth, Jupiter"
};

// What the name of a route has after a planet that the ship swings around in a wide loop from or to its moon.
constexpr const char* kWideLoop = " (wide loop)";

// What a plan's push, pushes on the way and brake take together as timed burns (Mm/s).
double totalOf(const Trip& trip, const Plan& plan);

constexpr double kOpenRoom = 10e-3;         // Mm/s

class RoutePlanner {
public:
    // leastFuel: searches for the least that Trip::maxTotal would have to be (up to kOpenRoom above it), with every other
    // limit kept.
    RoutePlanner(const route::World& w, const Trip& trip, bool leastFuel = false);
    ~RoutePlanner();
    // The best plans, the earliest arrival first: at most `keep`, each with another order of slingshots.
    // effort: 1 is the normal search.
    std::vector<Plan> search(int keep, double effort, route::Log& log) const;

    struct Impl;
private:
    std::unique_ptr<Impl> impl;
};

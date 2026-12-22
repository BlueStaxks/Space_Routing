#pragma once
// The route planner of the general search: two-body arcs around the Sun, planets as points, pushes in an instant.
// It tries every order of slingshots by itself and hands the best plans to the full-physics solver (route_chain.h).
#include "route_trip.h"
#include "titan_flight.h"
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
    std::vector<double> middleT;           // per leg: the deep-space push
    std::vector<double3> middle;
    double push = 0, middleSum = 0, brake = 0, flight = 0;   // instant pushes, Mm/s; s
    double over = 0;                       // what is over the limits, km/s (0: the plan fits)
    std::string name() const;              // "Moon, Earth, Jupiter"
};

// Instant pushes that timed burns at the trip's limits amount to (Mm/s).
struct InstantLimits { double push, middle, brake; };
InstantLimits instantLimits(const Trip& trip);

// Which limit a search may break, to find the least it would have to be while all the others are kept.
enum class Spare { NONE, PUSH, MIDDLE, BRAKE };
constexpr double kSpareRoom = 6e-3;        // how far above its limit such a push is searched (Mm/s)

class RoutePlanner {
public:
    RoutePlanner(const titan::World& w, const Trip& trip, Spare spare = Spare::NONE);
    ~RoutePlanner();
    // The best plans, the shortest flight first: at most `keep`, each with another order of slingshots.
    // effort: 1 is the normal search.
    std::vector<Plan> search(int keep, double effort, titan::Log& log) const;

    struct Impl;
private:
    std::unique_ptr<Impl> impl;
};

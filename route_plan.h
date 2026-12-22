#pragma once
// The route planner of the general search: two-body arcs around the Sun, planets as points, pushes in an instant.
// It tries every order of slingshots by itself and hands the best plans to the full-physics solver (route_chain.h).
#include "route_trip.h"
#include "titan_flight.h"
#include <memory>
#include <string>
#include <vector>

// One planet of a plan: the start's, a slingshot's or the target's.
struct PlanNode {
    int planet = 0;
    double t = 0;                          // s since frame 0
    double3 in{}, out{};                   // speed far from the planet, before and after (relative to it, Mm/s)
    double low = 0;                        // closest point (radius); 0: none (start or target)
    double extra = 0;                      // push at the closest point (along the flight), Mm/s
};
struct Plan {
    std::vector<PlanNode> nodes;           // the start's planet, slingshots, the target's planet
    bool viaStart = false, viaEnd = false; // a moon's trip that first (last) swings by its own planet, with nodes[].extra there
    std::vector<double> middleT;           // per leg: the deep-space push
    std::vector<double3> middle;
    double push = 0, middleSum = 0, brake = 0, flight = 0;   // instant pushes, Mm/s; s
    double over = 0;                       // what is over the limits, km/s (0: the plan fits)
    std::vector<double> genes;             // the planner's own unknowns
    std::string name() const;              // "Moon, Earth, Jupiter"
};

// Instant pushes that timed burns at the trip's limits amount to (Mm/s).
struct InstantLimits { double push, middle, brake; };
InstantLimits instantLimits(const Trip& trip);

class RoutePlanner {
public:
    RoutePlanner(const titan::World& w, const Trip& trip);
    ~RoutePlanner();
    // The best plans, the shortest flight first: at most `keep`, each with another order of slingshots.
    // effort: 1 is the normal search.
    std::vector<Plan> search(int keep, double effort, titan::Log& log) const;

    struct Impl;
private:
    std::unique_ptr<Impl> impl;
};

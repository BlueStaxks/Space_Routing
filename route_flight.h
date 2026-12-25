#pragma once
// The general search's last step: the route as one straight flight, from the start orbit through every burn and every
// slingshot into the target orbit, all burns taking their time. The pushes on the way are aimed again from where the ship
// really is, the brake is tuned until the orbit is the one asked for, and the ship then stays there for some orbits.
#include "route_chain.h"
#include <string>
#include <vector>

struct FlightStep { double eta, hMax, burn; };   // step rule (eta sqrt(r^3 / GM)), longest coasting step (s), burn step (s)
// body -1: on the way, along dir; else at a body, along the flight around it (sgn 1) or against it (-1).
// given: by all the burns before it (Mm/s), so how much fuel is gone when it begins.
struct RouteBurn { int body = -1; double t0 = 0, t1 = 0, dv = 0; double3 dir{}; double sgn = 1; double given = 0; };
struct RoutePass { int body = 0; double t = 0, altitude = 0, speed = 0, floor = 0; };   // the closest point and the lowest allowed, Mm above the ground
struct FlownRoute {
    bool ok = false;                       // every aim was met
    bool inOrder = true;                   // no burn or slingshot before the one before it is over
    std::vector<double3> pushes;           // per leg, Mm/s
    double brakeAt = 0, brakeTime = 0;     // s
    std::vector<RouteBurn> burns;          // in the order of the flight
    std::vector<RoutePass> passes;
    double push = 0, middle = 0, brake = 0;   // Mm/s
    double total() const { return push + middle + brake; }
    ShipState start{}, cut{};              // at ignition, and in the target orbit when the brake ends
    int nearest = -1; double nearestAlt = 0;  // the lowest flight over any body (the trip's own ones and slingshots left out)
    // In the target orbit: the lowest and the highest point of the first orbit, and over all that were flown.
    double lo1 = 0, hi1 = 0, lo = 0, hi = 0, orbits = 0, period = 0;
    route::Track track;                    // every step (if asked for)
    double flight() const { return cut.t - start.t; }
};

// step: of this flight. near: another flight of the same route whose pushes are close (the same with longer steps).
FlownRoute flyRoute(const RouteChain& C, FlightStep step, bool keepTrack, const FlownRoute* near, route::Log& log);

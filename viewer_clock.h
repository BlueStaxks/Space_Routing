#pragma once
// The clocks of the bodies and the ship next to the clocks on Earth, for the viewer.
#include "viewer_route.h"
#include <map>

// A clock runs slower the faster it moves and the deeper it is in the pull of the bodies: by the part
// (v^2 / 2 + sum of GM / r) / c^2. A body's clock stands on its ground, the ship's is on board.
class Clocks {
public:
    static constexpr int kOnShip = -1;

    // All clocks are set to Earth's at the time `begin` (s since frame 0). eph, radius and route must outlive this.
    Clocks(const Ephemeris& eph, const double* radius, const ViewerRoute& route, double begin) : eph(eph), radius(radius), route(route), begin(begin) {}
    // Seconds that the clock of a body, or the ship's, is ahead of the clocks on Earth's ground at time t (0 before begin).
    double aheadOfEarth(int whose, double t);

private:
    // The seconds a clock has lost since begin, against one at rest far from everything.
    struct Table { std::vector<double> t, lost; };
    const Table& of(int whose);
    double lost(int whose, double t);
    double slowing(int whose, double t, double3 p, double speed2) const;

    const Ephemeris& eph;
    const double* radius;
    const ViewerRoute& route;
    double begin;
    std::map<int, Table> tables;   // made when first asked for
};

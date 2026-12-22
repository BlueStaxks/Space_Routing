#pragma once
// The Earth-loop route to Titan with instant pushes, as three arcs joined at two meeting points
// (multiple shooting):
//   A  forward from the push point on the parking orbit (day t0) to the deep-space push (day td)
//   B  from the closest point of the Earth pass (day t2): backward to td, forward to the midpoint tm
//   C  backward from the closest point at Titan (day tA, on the circular orbit's radius) to tm
// Unknowns x (13): A departure v-inf (0-2) and the parking plane's turn about it (3); B the closest point's
// direction (4, 5), the turn of the pass plane (6), its radius and speed (7, 8); C the closest point's
// direction (9, 10), the turn of the arrival plane (11) and the speed there (12).
// Conditions (9): A and B meet at td (position; the velocity jump is the deep-space push), B and C meet
// at tm (position and velocity).
#include "titan_flight.h"
#include "titan_seed.h"

namespace titan {

// What the route designer found (tools/route_designer.py, <out>.seed.txt): dates and hyperbolic speeds.
struct DesignerSeed {
    double jdLeave, jdMiddle, jdPass, jdArrive;
    double3 leaveVinf, middleDv, earthIn, earthOut, saturnIn;   // km/s
    double passAltKm = 300;
};
bool readDesignerSeed(const std::string& path, DesignerSeed& s);

struct Chain {
    const BodySum* F = nullptr;
    double t0, td, t2, tm, tA;          // s since frame 0
    double parkR, rTitanOrbit;          // Mm
    double muE, muT, muS;               // Mm^3/s^2
    double eta = 0.012, hMax = 10240;

    // The parking and Titan orbits of tp around these bodies (the event times are left to the caller).
    void setOrbits(const World& w, const BodySet& bodies, const TitanParams& tp);

    St body(int j, double t) const { return F->body(j, t); }
    St departure(const double* x, double* push) const;    // on the parking orbit just after the push
    // At the closest point to body j, direction (lon, lat) from it, moving at vp square to that direction.
    St periapsis(int j, double t, double lon, double lat, double chi, double rp, double vp) const;
    St pass(const double* x) const { return periapsis(kEarth, t2, x[4], x[5], x[6], x[7], x[8]); }
    double titanPeriod(double t) const;                   // of the orbit around Saturn that Titan is on at t, s
    St arrival(const double* x) const { return periapsis(kTitan, tA, x[9], x[10], x[11], rTitanOrbit, x[12]); }

    // The four flights of one try.
    struct Arcs { Arc a, bBack, bOn, c; };   // A to td; B back to td; B on to tm; C back to tm
    // r (9): 3 position (Mm) at td, 3 position (Mm) and 3 velocity (x 1e5 s -> Mm) at tm.
    // known: arcs flown before, used again where they are the same (see flyArc).
    void residual(const double* x, double* r, Arcs& out, const Arcs* known = nullptr, bool keepSteps = true) const;
};

// Closes the chain from a start (the swarm matcher's, or the designer's v-inf values), then makes the
// flight as short as the limits allow. Writes <outDir>titan_seed.txt.
// orbitsEarlier: also try arriving one Titan orbit (15.9 days) earlier, and so on while that fits.
struct SeedResult { bool fits = false; TitanStart end{}; double flight() const { return end.tA - end.t0; } };   // s
SeedResult closeSeed(const World& w, const BodySet& bodies, const DesignerSeed& sd, const std::string& outDir, const TitanParams& tp,
                     const TitanStart* start, bool orbitsEarlier, Log& log);

}  // namespace titan

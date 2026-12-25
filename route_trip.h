#pragma once
// The trip of the general search: from an orbit around any body to an orbit around any other,
// with slingshots on the way. Between two planets (or their moons) it goes around the Sun, between bodies of one planet
// around that planet. Units Mm, s, Mm/s.
#include "settings.h"
#include "ship_engine.h"
#include "solar_system_data.h"
#include <cmath>
#include <functional>
#include <string>
#include <vector>

constexpr int kSunId = 0, kFirstPlanet = 1, kLastPlanet = 8;
constexpr int kMostPasses = 5;                // slingshots that s.trip.maxSlingshots may allow
constexpr double kStandardG = 9.80665e-6;     // Mm/s^2: 1 G
constexpr double kMostFuelPercent = 99;
// What a ship can give in all with so much fuel on board (in % of its mass at the start), km/s, and the other way round.
inline double kmsOfFuel(const ShipEngine& e, double percent) { return -1e3 * e.exhaust * log1p(-percent / 100); }
inline double fuelOfKms(const ShipEngine& e, double kms) { return -100 * expm1(-kms * 1e-3 / e.exhaust); }
extern const char* const kBodyNames[NUM_BODIES];
int bodyByName(const std::string& name);      // any case; -1 if there is none
int parentOf(int body);                       // a moon's planet, a planet's Sun
inline bool isMoon(int body) { return body > kLastPlanet; }
// The giant planets are flattened. Their radius at the equator, where the air pressure is that of Earth's ground (IAU), Mm: Saturn's
// is 2000 km more than its mean radius.
inline bool isGiant(int body) { return body >= 5 && body <= kLastPlanet; }
constexpr double kGiantEquator[4] = { 71.492, 60.268, 25.559, 24.764 };
inline int planetOf(int body) { return isMoon(body) ? parentOf(body) : body; }
// What a flight between two bodies goes around: the Sun, or the planet they both belong to.
inline int centreOf(int from, int to) { return planetOf(from) == planetOf(to) ? planetOf(from) : kSunId; }

struct Trip {
    int from = 3, to = 4;                     // body ids
    double fromLow = 0, fromHigh = 0;         // the start orbit's low and high point (radius)
    double toLow = 0, toHigh = 0;             // the target orbit's
    double maxTotal = 0;                      // push, all pushes on the way and brake together, as timed burns: all the fuel
    ShipEngine ship;
    double startTons = 0, fuelTons = 0;       // the ship with full tanks, and the fuel in it
    double leaveFrom = 0, leaveTo = 0;        // departure window, s since frame 0
    double maxFlight = 0;                     // from the push to the orbit
    double latest = 0;                        // the last arrival the bodies file allows
    int centre = kSunId;                      // what the flight goes around (centreOf)
    std::vector<int> passBodies;              // planets that may be used for slingshots (a moon's own planet as well); around a planet: its moons
    int minPasses = 0, maxPasses = 3;         // slingshots, a moon's own planet included
    std::vector<int> nearMoons;               // the big moons of the start and the target: one of each may be passed as well, on top of maxPasses
    double passAltitude = 0.3;                // lowest slingshot above a rocky planet or a moon; giants: 3% of their radius if that is more
    const BodySet* bodies = nullptr;

    bool aroundPlanet() const { return centre != kSunId; }
    // The body that goes around the centre with this end of the trip: a moon's planet, or around a planet the moon itself.
    int carrier(int body) const { return aroundPlanet() ? body : planetOf(body); }
    double gm(int body) const { return G_CONST * bodies->mass[body]; }
    // What heights are measured from: the mean radius, but the equator's of a giant planet.
    double radius(int body) const { return isGiant(body) ? kGiantEquator[body - 5] : bodies->radius[body]; }
    double lowestPass(int body) const { return radius(body) + (isGiant(body) ? fmax(passAltitude, 0.03 * radius(body)) : passAltitude); }
    // How far around a planet its pull rules, not the Sun's (its Hill radius), where it is `away` from the Sun.
    double hill(int planet, double away) const { return away * cbrt(gm(planet) / (3 * gm(centre))); }
    // Speed at the low point of the start or target orbit.
    double orbitSpeed(int body, double low, double high) const { return sqrt(gm(body) * 2 * high / (low * (low + high))); }
    double startSpeed() const { return orbitSpeed(from, fromLow, fromHigh); }
    double targetSpeed() const { return orbitSpeed(to, toLow, toHigh); }
    // The burn that does what an instant push out of the start orbit (a brake into the target orbit) would do. The brake is
    // the last burn: it ends with empty tanks.
    double timed(bool target, double push) const;
    double tonsLeft(double given) const { return startTons * ship.massLeft(given); }   // the whole ship
    bool isRound(bool target) const { const double a = target ? toLow : fromLow, b = target ? toHigh : fromHigh; return b - a < 1e-3 * (b + a); }
};

// The trip that the settings ask for. What they leave open is worked out from the bodies' orbits.
struct TripRequest {
    Trip trip;                                // all but its bodies and the times since frame 0
    double windowFrom = 0, windowTo = 0;      // departure, Julian dates (UTC)
    double bodiesFrom = 0, bodiesTo = 0;      // the span the bodies file has to cover (the same)
    std::string name;                         // "Moon to Jupiter"
    std::string settings;                     // everything that shapes the route, one value a line
    std::string folder;                       // the route's folder name, another one for other settings
    double most[2] = { 0, 0 };                // start, target: an orbit whose high point the settings leave open may go up to here (radius; else 0)
    std::vector<std::string> notes;           // what was worked out, for the reader
    std::vector<std::string> problems;        // why it cannot be flown
};
constexpr double kDaysAfterArrival = 75;      // the bodies file goes on after the last arrival: orbits, days parked
TripRequest readTrip(const RunSettings& s, const BodySet& start);
// Stretches the trip's orbits as far as one of the `ways` to fly it needs to stay within `limit` (each gives what the trip
// with those orbits takes): the target orbit if that is enough, else the start orbit, else both alike. most: how far each may
// go (start, target; radius; 0: it stays). False if no way fits: then both go as far as they may.
bool stretchOrbits(Trip& t, const double (&most)[2], const std::vector<std::function<double(const Trip&)>>& ways, double limit);

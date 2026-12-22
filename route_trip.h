#pragma once
// The trip of the general search (Target::TRIP): from an orbit around any body to an orbit around any other,
// with slingshots on the way. Between two planets (or their moons) it goes around the Sun, between bodies of one planet
// around that planet. Units Mm, s, Mm/s.
#include "settings.h"
#include "solar_system_data.h"
#include <cmath>
#include <string>
#include <vector>

constexpr int kSunId = 0, kFirstPlanet = 1, kLastPlanet = 8;
extern const char* const kBodyNames[NUM_BODIES];
int bodyByName(const std::string& name);      // any case; -1 if there is none
int parentOf(int body);                       // a moon's planet, a planet's Sun
inline bool isMoon(int body) { return body > kLastPlanet; }
inline int planetOf(int body) { return isMoon(body) ? parentOf(body) : body; }
// What a flight between two bodies goes around: the Sun, or the planet they both belong to.
inline int centreOf(int from, int to) { return planetOf(from) == planetOf(to) ? planetOf(from) : kSunId; }

struct Trip {
    int from = 3, to = 4;                     // body ids
    double fromLow = 0, fromHigh = 0;         // the start orbit's low and high point (radius)
    double toLow = 0, toHigh = 0;             // the target orbit's
    double maxPush = 0, maxMiddle = 0, maxBrake = 0;   // as timed burns; maxMiddle: all pushes on the way together
    double acc = 1.05e-5;                     // engine
    double leaveFrom = 0, leaveTo = 0;        // departure window, s since frame 0
    double maxFlight = 0;                     // from the push to the orbit
    double latest = 0;                        // the last arrival the bodies file allows
    int centre = kSunId;                      // what the flight goes around (centreOf)
    std::vector<int> passBodies;              // planets that may be used for slingshots (a moon's own planet as well); around a planet: its moons
    int minPasses = 0, maxPasses = 3;         // slingshots, a moon's own planet included
    double passAltitude = 0.3;                // lowest slingshot above a rocky planet; giants: 3% of their radius if that is more
    const BodySet* bodies = nullptr;

    bool aroundPlanet() const { return centre != kSunId; }
    // The body that goes around the centre with this end of the trip: a moon's planet, or around a planet the moon itself.
    int carrier(int body) const { return aroundPlanet() ? body : planetOf(body); }
    double gm(int body) const { return G_CONST * bodies->mass[body]; }
    double radius(int body) const { return bodies->radius[body]; }
    double lowestPass(int body) const { return radius(body) + (body >= 5 && body <= kLastPlanet ? fmax(passAltitude, 0.03 * radius(body)) : passAltitude); }
    // Speed at the low point of the start or target orbit.
    double orbitSpeed(int body, double low, double high) const { return sqrt(gm(body) * 2 * high / (low * (low + high))); }
    double startSpeed() const { return orbitSpeed(from, fromLow, fromHigh); }
    double targetSpeed() const { return orbitSpeed(to, toLow, toHigh); }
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
    double fromMost = 0, toMost = 0;          // an orbit whose high point the settings leave open may go up to here (radius; else 0)
    std::vector<std::string> notes;           // what was worked out, for the reader
    std::vector<std::string> problems;        // why it cannot be flown
};
constexpr double kDaysAfterArrival = 75;      // the bodies file goes on after the last arrival: orbits, days parked
TripRequest readTrip(const RunSettings& s, const BodySet& start);
// The high point of an orbit with this low point and this speed there (1e300: it does not come back).
double highPoint(double mu, double low, double speed);

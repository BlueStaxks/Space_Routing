#pragma once
// The trip of the general search (Target::ROUTE): from an orbit around any body to an orbit around any other,
// with slingshots on the way. Filled from the settings by route_run.cpp; units Mm, s, Mm/s.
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

struct Trip {
    int from = 3, to = 4;                     // body ids
    double fromLow = 0, fromHigh = 0;         // the start orbit's low and high point (radius)
    double toLow = 0, toHigh = 0;             // the target orbit's
    double maxPush = 0, maxMiddle = 0, maxBrake = 0;   // as timed burns; maxMiddle: all pushes on the way together
    double acc = 1.05e-5;                     // engine
    double leaveFrom = 0, leaveTo = 0;        // departure window, s since frame 0
    double maxFlight = 0;                     // from the push to the orbit
    double latest = 0;                        // the last arrival the bodies file allows
    std::vector<int> passBodies;              // planets that may be used for slingshots
    int maxPasses = 3;                        // slingshots at planets on the way, at most
    double passAltitude = 0.3;                // lowest slingshot above a rocky planet; giants: 3% of their radius if that is more
    const BodySet* bodies = nullptr;

    double gm(int body) const { return G_CONST * bodies->mass[body]; }
    double radius(int body) const { return bodies->radius[body]; }
    double lowestPass(int body) const { return radius(body) + (body >= 5 && body <= kLastPlanet ? fmax(passAltitude, 0.03 * radius(body)) : passAltitude); }
    // Speed at the low point of the start or target orbit.
    double orbitSpeed(int body, double low, double high) const { return sqrt(gm(body) * 2 * high / (low * (low + high))); }
    double startSpeed() const { return orbitSpeed(from, fromLow, fromHigh); }
    double targetSpeed() const { return orbitSpeed(to, toLow, toHigh); }
};

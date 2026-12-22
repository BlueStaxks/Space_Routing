#pragma once
// What the three Titan solvers (titan_seed.cpp, titan_timed.cpp, titan_search.cpp) share: the loaded
// bodies, flights in the full force model (29 bodies at 1.5PN, Saturn's flattening) and a few vectors.
#include "ephemeris.h"
#include "flight.h"
#include "route_files.h"
#include "solar_system_data.h"
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace titan {

constexpr int kSun = 0, kEarth = 3, kMoon = 9, kSaturn = 6, kTitan = 16;

using St = ShipState;
using Track = std::vector<St>;
DrawnPath drawnPath(int kind, const Track& track);   // for the viewer

// The bodies file, loaded once and shared by the seed, swarm and timed-burn runs.
struct World {
    Ephemeris eph;
    std::unique_ptr<BodySum> force;
    double jd0 = 0;   // TDB Julian date of frame 0
    double timeOf(double jdUtc) const { return (jdUtc + tdbMinusUtc(jdUtc) / 86400.0 - jd0) * 86400.0; }
    std::string dateOf(double t) const { return calendarAll(jd0 + t / 86400.0); }
};
// Null (and a message) if the file cannot be read.
std::shared_ptr<const World> loadWorld(const std::string& ephPath, const BodySet& bodies);

// Where a solver prints: straight to the console, or kept while several run side by side.
class Log {
public:
    explicit Log(bool keep = false) : keep(keep) {}
    void operator()(const char* f, ...);
    std::string text;
private:
    bool keep;
};

// ---------------------------------------------------------------------------------------------
// Flights
// ---------------------------------------------------------------------------------------------
class Flight : public ShipFlight {
public:
    // Rounding errors are carried along: the Earth pass makes 1 cm before it kilometers at Titan.
    Flight(const BodySum& F, const St& start, double eta, double hMax, const St& low = St{}) : ShipFlight(F, start, low), eta(eta), hMax(hMax) {}
    // Step rule: eta * min over every body of sqrt(r^3 / GM), at most hMax, at least 1 s.
    double ruleStep() { return fmax(1.0, fmin(hMax, eta * sqrt(stepTau2()))); }
    // One step of the rule toward tEnd, never past it. False if already there.
    bool stepToward(double tEnd);
    // Coasts with the step rule until exactly tEnd (either direction).
    // track: the start, then every step at least trackEvery seconds after the last kept one, then the end.
    void coast(double tEnd, Track* track = nullptr, double trackEvery = 0);
    // Engine on for dur seconds (either sign) in equal steps of at most stepMax. track: every tenth step and the last.
    void burn(const Engine& e, double dur, double stepMax, Track* track = nullptr);
    double3 bodyPos(int j) { return bodies().pos(j); }

private:
    double eta, hMax;
};

// A burn along the velocity takes time, in which the planet pulls it back, so it gives less than an instant
// push of the same size. Both from a circular orbit (radius r around mu), two bodies; the brake into the orbit
// is the same flown backwards. instantPush: the instant push that gives the same speed far out as a burn of dv
// at acceleration acc. timedPush: the burn that replaces an instant push of dv. (Mm, s)
double instantPush(double mu, double r, double dv, double acc);
double timedPush(double mu, double r, double dv, double acc);

// The end of a coast from s to tEnd.
St fly(const BodySum& F, const St& s, double tEnd, double eta, double hMax, Track* track = nullptr, double trackEvery = 0);
// The same with guards: false below a body's surface or after maxSteps. radius: by body id.
bool flyGuarded(const BodySum& F, St& s, double tEnd, double eta, double hMax, const double* radius, long long maxSteps);

// One coast that was flown, with the state at the start of every step. A solver flies nearly the same
// arcs again and again: an arc from the same start to the same time is taken as it is, and one from the
// same start to another time goes on from the last step both have in common. Either way the end is the
// one a flight from the start gives, to the last bit. An arc of too many steps (a try that leaves the ship on
// an orbit around a planet) is given up: its end is not a number, so no joint closes with it.
struct Arc {
    struct Step { St s, low; };
    St from{}, to{};
    double tEnd = 0, eta = 0, hMax = 0;
    std::shared_ptr<const std::vector<Step>> stepStarts;   // null: not kept
    bool flown = false;
};
Arc flyArc(const BodySum& F, const St& from, double tEnd, double eta, double hMax, const Arc* known = nullptr, bool keepSteps = true);

inline bool sameBits(double a, double b) { return memcmp(&a, &b, sizeof a) == 0; }
inline bool sameBits(const double3& a, const double3& b) { return memcmp(&a, &b, sizeof a) == 0; }
inline bool sameBits(const St& a, const St& b) { return sameBits(a.t, b.t) && sameBits(a.r, b.r) && sameBits(a.v, b.v); }

// ---------------------------------------------------------------------------------------------
// Directions
// ---------------------------------------------------------------------------------------------
void perp(double3 u, double3& e1, double3& e2);          // two unit vectors square to u and to each other
double3 dirOf(double lon, double lat);
void anglesOf(double3 p, double& lon, double& lat);
double3 rotateAbout(double3 v, double3 k, double a);     // Rodrigues, k unit

}  // namespace titan

#pragma once
// What the files of the general search (route_*.cpp) share: the loaded bodies, flights in the full force model
// (29 bodies at 1.5PN, Saturn's flattening), burns that take time, and a few directions.
#include "ephemeris.h"
#include "flight.h"
#include "force_model.cuh"
#include "solar_system_data.h"
#include <memory>
#include <string>
#include <vector>

namespace route {

using Track = std::vector<ShipState>;

// The loaded bodies file and the bodies' pull. The bodies are known for 30 days before the file begins as well: a trip that
// leaves in its first minute is on its start orbit before that.
struct World {
    Ephemeris eph;
    std::unique_ptr<BodySum> force;
    double jd0 = 0;   // TDB Julian date of the file's first frame, time 0
    int frames() const { return eph.numFrames - eph.before; }          // in the file
    double end() const { return (frames() - 1) * eph.dt; }             // time of its last one
    double timeOf(double jdUtc) const { return (jdUtc + tdbMinusUtc(jdUtc) / 86400.0 - jd0) * 86400.0; }
    std::string dateOf(double t) const { return calendarAll(jd0 + t / 86400.0); }
};
// Null (and a message) if the file cannot be read.
std::unique_ptr<const World> loadWorld(const std::string& ephPath, const BodySet& bodies);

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
    Flight(const BodySum& F, const ShipState& start, double eta, double hMax) : ShipFlight(F, start), eta(eta), hMax(hMax) {}
    // Step rule: eta * min over every body of sqrt(r^3 / GM), at most hMax, at least 1 s.
    double ruleStep() { return fmax(1.0, fmin(hMax, eta * sqrt(stepTau2()))); }
    // One step of the rule toward tEnd, never past it. False if already there.
    bool stepToward(double tEnd);
    // Coasts with the step rule until exactly tEnd (either direction).
    // track: the start, then every step at least trackEvery seconds after the last kept one, then the end.
    void coast(double tEnd, Track* track = nullptr, double trackEvery = 0);
    // Engine on for dur seconds (either sign), each part of the burn (Engine::parts) in equal steps of at most stepMax.
    // track: every tenth step and the last.
    void burn(const Engine& e, double dur, double stepMax, Track* track = nullptr);
    double3 bodyPos(int j) { return bodies().pos(j); }

private:
    double eta, hMax;
};

// The end of a coast from s to tEnd.
ShipState fly(const BodySum& F, const ShipState& s, double tEnd, double eta, double hMax, Track* track = nullptr, double trackEvery = 0);

// A burn along the velocity takes time, in which the planet pulls it back, so it gives less than an instant
// push of the same size. Both from a circular orbit (radius r around mu), two bodies; the brake into the orbit
// is the same flown backwards. instantPush: the instant push that gives the same speed far out as a burn of dv.
// timedPush: the burn that replaces an instant push of dv. (Mm, s)
// given: what the ship has given in all when it is in that orbit (before a push out of it, after a brake into it).
double instantPush(double mu, double r, double dv, const ShipEngine& ship, double given, bool brake);
double timedPush(double mu, double r, double dv, const ShipEngine& ship, double given, bool brake);

// ---------------------------------------------------------------------------------------------
// Directions
// ---------------------------------------------------------------------------------------------
void perp(double3 u, double3& e1, double3& e2);          // two unit vectors square to u and to each other
double3 rotateAbout(double3 v, double3 k, double a);     // Rodrigues, k unit

}  // namespace route

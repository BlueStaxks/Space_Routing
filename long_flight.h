#pragma once
// A ship's flight in long steps of an 8th-order method (dop853.h). For the same error it asks for the bodies' pull about
// a fifth as often as the RK4 of flight.h; the general search flies its many thousand arcs with it (route_chain.cpp). The
// flights that check a route stay with RK4.
#include "flight.h"
#include <vector>

class LongFlight {
public:
    // The steps of a burn (of its two parts, Engine::parts) and of the coast after it, as parts of their whole times.
    struct Steps { std::vector<double> burn[2], coast; };

    // tolerance: about a million times the error of a step's speed (Mm/s); 1e-7 brings a ship through years in
    // deep space to within some 10 m.
    LongFlight(const BodySum& F, const ShipState& start, double tolerance) : F(F), s(start), tolerance(tolerance) { F.sample(s.t, bodies); }
    const ShipState& state() const { return s; }
    double3 pull() const { return F.accel(bodies, s.r, s.v); }
    // Engine on for dur seconds (either sign).
    void burn(const Engine& e, double dur);
    // Coasts until exactly tEnd (either direction). False if that takes more than maxSteps steps: then it is on its way.
    bool coast(double tEnd, int maxSteps);
    // Burn, then coast, and the steps that took. Or with the steps of a flight close by: the difference of the two ends is
    // then exact to many digits, while the error of each jumps by some metres when a flight takes one step more.
    bool burnAndCoast(const Engine& e, double dur, double tEnd, int maxSteps, Steps& taken);
    void burnAndCoast(const Engine& e, double dur, double tEnd, const Steps& same);

private:
    const BodySum& F;
    ShipState s;
    double tolerance;
    BodiesAt bodies;           // at the ship's time
    // The longest step that keeps the tolerance here. thrust: of the engine, Mm/s^2; growth: Engine::growth.
    double ruleStep(double thrust, double growth) const;
    // The same in a burn that goes on for `left` seconds (either sign).
    double burnStep(const Engine& e, double left);
    // In steps by that rule (taken: which ones), or in those of a flight close by.
    void burn(const Engine& e, double dur, Steps& taken);
    void burnAs(const Engine& e, double dur, const Steps& same);
    void step(double h, const Engine* e);
    void arriveAt(double t);                   // takes the rounding off the time
};

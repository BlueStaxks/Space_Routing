#pragma once
// A ship's flight in long steps of an 8th-order method (dop853.h). For the same error it asks for the bodies' pull about
// a fifth as often as the RK4 of flight.h; the general search flies its many thousand arcs with it (route_chain.cpp). The
// flights that check a route stay with RK4.
#include "flight.h"

class LongFlight {
public:
    // tolerance: about a million times the error of a step's speed (Mm/s); 1e-7 brings a ship through years in
    // deep space to within some 10 m.
    LongFlight(const BodySum& F, const ShipState& start, double tolerance) : F(F), s(start), tolerance(tolerance) { F.sample(s.t, bodies); }
    const ShipState& state() const { return s; }
    double3 pull() const { return F.accel(bodies, s.r, s.v); }
    // Engine on for dur seconds (either sign).
    void burn(const Engine& e, double dur);
    // Coasts until exactly tEnd (either direction). False if that takes more than maxSteps steps: then it is on its way.
    bool coast(double tEnd, int maxSteps);
    int steps = 0;

private:
    const BodySum& F;
    ShipState s;
    double tolerance;
    BodiesAt bodies;           // at the ship's time
    // The longest step that keeps the tolerance here. thrust: of the engine, Mm/s^2.
    double ruleStep(double thrust) const;
    void step(double h, const Engine* e);
};

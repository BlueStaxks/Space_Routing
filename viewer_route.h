#pragma once
// A saved route as the viewer shows it, and the vertices of its drawn paths.
#include "ephemeris.h"
#include "renderer.h"
#include "route_files.h"

struct ViewerRoute {
    bool loaded = false;

    // route_info.txt (times: s since frame 0; -1: not in the file)
    int from = -1, to = -1;                   // the start and the target
    int startFrame = 0;
    double flightHours = 0, pushMs = 0, brakeMs = 0;
    int verified = 0;
    double burn1Start = 0, burn1End = 0, burn2Start = 0, burn2End = 0;   // the push and the brake
    double startLowKm = 0, startHighKm = 0, targetLowKm = 0, targetHighKm = 0;   // both orbits, altitudes
    struct WayBurn { int body; double start, end, ms; };       // body -1: in deep space, else at a slingshot
    struct Slingshot { int body; double t, altKm; };
    std::vector<WayBurn> wayBurns;
    std::vector<Slingshot> slingshots;
    double middleMs = 0;                                       // the pushes on the way together
    double inOrbitT = -1, playEndT = -1, parkedDays = 0;       // in orbit, end of the parked month (playback loops there)

    std::vector<double3> ship;                // position at every ephemeris frame
    std::vector<DrawnPath> paths;             // at most kPathSlots

    // Reads the route files in dir. False if there is no route, or not one of this ephemeris (then with a message).
    bool load(const std::string& dir, const Ephemeris& eph);
    // The start, the bodies of its slingshots and the target, in the order of the flight, a moon with its planet.
    std::vector<int> stops() const;
    // The ship at time t, on the route line. False outside it.
    bool positionAt(double t, double3& p) const;

private:
    bool readInfo(const std::string& file);
};

// The route's paths relative to a body, for Renderer::setPaths. The vertices depend on nothing else (not the
// camera, not the playback time), unless the frame changes from prevBody (-1: none) at time now: then their
// third part is the change of each vertex's drawn position.
PathSet buildPaths(const ViewerRoute& r, const Ephemeris& eph, int body, int prevBody, double now, std::vector<float4>& vertices);

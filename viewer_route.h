#pragma once
// A saved route as the viewer shows it, and the vertices of its drawn paths.
#include "ephemeris.h"
#include "renderer.h"
#include "route_files.h"

struct ViewerRoute {
    bool loaded = false;

    // route_info.txt (times: s since frame 0; -1: not in the file)
    int startFrame = 0;
    double flightHours = 0, pushMs = 0, brakeMs = 0;
    int verified = 0;
    int gradual = 0;                          // flown with timed burns
    double burn1Start = 0, burn1End = 0, burn2Start = 0, burn2End = 0;
    double parkingAltKm = -1, lunarAltKm = -1;  // saved with the route (older saves: 185 / 100 km)
    // ... of a route with pushes and slingshots on the way
    struct WayBurn { int body; double start, end, ms; };       // body -1: in deep space, else at a slingshot
    struct Slingshot { int body; double t, altKm; };
    std::vector<WayBurn> wayBurns;
    std::vector<Slingshot> slingshots;
    double middleMs = 0;                                       // all of them together
    // ... of the general search: its start and target, and the highest points of both orbits
    int from = -1, to = -1;
    double parkingHighKm = -1, targetHighKm = -1;
    int denseRoute = 0;                       // the route line and the burns come in route_swarm.bin
    int fromSwarm = 0;                        // seeded by the swarm search
    double swarmInOrbitT = -1, designerInOrbitT = -1;       // both routes' arrival on the orbit
    double inOrbitT = -1, playEndT = -1, parkedDays = 0;    // in orbit, end of the parked month (playback loops there)

    std::vector<double3> ship;                // position at every ephemeris frame
    std::vector<DrawnPath> paths;             // at most SWARM_SIZE

    // Reads the route files in dir. False if there is no route, or it was made for an ephemeris of another length.
    bool load(const std::string& dir, const Ephemeris& eph, const MissionConfig& cfg);
    double departure(double dt) const { return gradual ? burn1Start : startFrame * dt; }
    double arrival(double dt) const { return gradual ? burn2Start : startFrame * dt + flightHours * 3600.0; }
    bool general() const { return from >= 0; }
    // The start, the bodies of its slingshots and the target, in the order of the flight, a moon with its planet.
    std::vector<int> stops(const MissionConfig& cfg) const;
    // The ship at time t, on the route line. False outside it.
    bool positionAt(double t, double3& p) const;

private:
    bool readInfo(const std::string& file);
    void addRouteLine(const Ephemeris& eph, const MissionConfig& cfg);
    void addBurns(double dt);
};

// The route's paths relative to a body, for Renderer::setPaths. The vertices depend on nothing else (not the
// camera, not the playback time), unless the frame changes from prevBody (-1: none) at time now: then their
// third part is the change of each vertex's drawn position.
PathSet buildPaths(const ViewerRoute& r, const Ephemeris& eph, const MissionConfig& cfg, int body, int prevBody, double now,
                   std::vector<float4>& vertices);

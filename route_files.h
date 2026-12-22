#pragma once
// The files a route is saved in, written by the searches and read by the viewer:
//   route.bin        int frames, then the ship's position (double3, Mm) at every ephemeris frame
//   route_swarm.bin  the drawn paths: int count, then per path int kind, int points, and per point its time
//                    (double, s since frame 0) and position (double3); titan_swarm_paths.bin is the same
#include <vector_types.h>
#include <string>
#include <vector>

// What a drawn path is. The viewer adds the route line and the burns itself where a file has none.
enum PathKind {
    PATH_FORWARD = 0, PATH_BACKWARD = 1, PATH_ROUTE = 2, PATH_BURN = 3, PATH_FINE_TUNE = 4,
    PATH_FORWARD_ZOOM = 5, PATH_BACKWARD_ZOOM = 6,
};

struct DrawnPath {
    int kind = PATH_FORWARD;
    std::vector<double> t;
    std::vector<double3> pos;
};

// Both writers print a message if the file cannot be written.
void writePaths(const std::string& file, const std::vector<DrawnPath>& paths);
std::vector<DrawnPath> readPaths(const std::string& file);   // the complete paths in it, none if there is no file

void writeShipFrames(const std::string& file, const std::vector<double3>& frames);
bool readShipFrames(const std::string& file, std::vector<double3>& frames);

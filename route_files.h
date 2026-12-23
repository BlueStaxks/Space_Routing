#pragma once
// The files a route is saved in, written by the search and read by the viewer:
//   route.bin        int frames, then the ship's position (double3, Mm) at every ephemeris frame
//   route_swarm.bin  (the name is from the first search) the drawn paths: int count, then per path int kind, int points, and per point its time
//                    (double, s since frame 0) and position (double3)
#include <vector_types.h>
#include <string>
#include <vector>

// What a drawn path is: another route that was worked out, the route, an engine burn. (The numbers in the files.)
enum PathKind { PATH_OTHER = 0, PATH_ROUTE = 2, PATH_BURN = 3 };

struct DrawnPath {
    int kind = PATH_OTHER;
    std::vector<double> t;
    std::vector<double3> pos;
};

// Both writers print a message if the file cannot be written.
void writePaths(const std::string& file, const std::vector<DrawnPath>& paths);
std::vector<DrawnPath> readPaths(const std::string& file);   // the complete paths in it, none if there is no file

void writeShipFrames(const std::string& file, const std::vector<double3>& frames);
bool readShipFrames(const std::string& file, std::vector<double3>& frames);

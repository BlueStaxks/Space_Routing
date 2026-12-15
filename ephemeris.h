#pragma once
// Loads ephemeris.bin (int numBodies, int totalFrames, body-major double3 positions)
// and builds the nav table the ship code uses. The file format is never changed.
#include <vector>
#include <string>
#include "nav_table.cuh"
#include "config.h"

class Ephemeris {
public:
    int numBodies = 0;
    int numFrames = 0;
    double dt = 10.0;
    std::vector<double3> pos;      // body-major, numBodies * numFrames
    std::vector<double> mass;
    std::vector<double3> spin;
    std::vector<NavFrame> nav;

    // Reads the file and builds the nav table. mass/spin: NUM_BODIES entries.
    bool load(const std::string& path, const double* h_mass, const double3* h_spin, const MissionConfig& cfg);
    // Builds the nav table from pos (also used for synthetic test tables).
    void buildNav(const MissionConfig& cfg);

    NavTable hostNav() const;
    FullEphem hostFull() const;

    // Device copy of the nav table (allocated on first call).
    NavTable deviceNav();
    void freeDevice();
    ~Ephemeris() { freeDevice(); }

    // Earth-Moon plane basis at frame f: U = unit(Moon - Earth), n = unit(r1 x r2) with r2
    // taken planeLeadFrames later (clamped), V = n x U.
    void planeBasis(int frame, const MissionConfig& cfg, double3& U, double3& V, double3& n) const;

    double3 bodyPos(int body, int frame) const { return pos[(size_t)body * numFrames + frame]; }

private:
    NavFrame* d_nav = nullptr;
    int earthId = 3, moonId = 9, sunId = 0;
};

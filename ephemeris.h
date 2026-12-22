#pragma once
// Loads an ephemeris file and builds the nav table the ship code uses. Two formats:
//   original (ephemeris.bin and every file before 2026-12-15): int numBodies, int numFrames, then
//            body-major double3 positions; frames are 10 s apart.
//   EPH1:    int magic 'EPH1', int version 1, int numBodies, int numFrames, double frameDt (s), then
//            the same body-major positions. Written by --generate-ephemeris before 2026-12-17.
//   EPH1 v2: as v1, then the key of what the bodies depend on (EphKey below), then the positions.
//            Written by --generate-ephemeris since 2026-12-17; a run reuses a file whose key matches.
#include <cuda_runtime.h>
#include <vector>
#include <string>
#include <istream>

constexpr int kEphMagic = 0x31485045;   // "EPH1" in the file's first four bytes
// Everything the stored bodies depend on, besides the frame step and count.
struct EphKey {
    double startJD = 0;              // TDB Julian date of frame 0
    double integrationDt = 10;       // s
    int physicsFlags = 0;            // 1: Saturn's flattening (J2)
    int reserved = 0;
    unsigned long long sourceHash = 0;  // FNV-1a of the starting states, masses, spins and epoch
    char built[32] = {};             // build time, local, "YYYY-MM-DD HH:MM"
};
struct EphHeader { int numBodies = 0, numFrames = 0, version = 0; double dt = 10.0; long long dataOffset = 8; EphKey key; };
// Reads either header. False (and a message) if it is neither or the sizes are impossible.
bool readEphemerisHeader(std::istream& in, const std::string& path, EphHeader& h);
// The key for bodies simulated from b (startJD is set by the caller: the epoch of frame 0).
struct BodySet;
EphKey ephemerisKey(const BodySet& b, double integrationDt, int physicsFlags);
// Writes an EPH1 v2 file from body-major positions, and <path>.bodies.txt (the bodies at frame 0) beside it.
bool writeEphemeris(const std::string& path, const EphKey& key, double frameDt, const std::vector<double3>& pos, const BodySet& frame0, const std::string& note);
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

    // Reads the bodies' positions. mass/spin: NUM_BODIES entries.
    bool loadPositions(const std::string& path, const double* h_mass, const double3* h_spin);
    // The same, then builds the nav table.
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
    // taken planeLeadSec later (clamped), V = n x U.
    void planeBasis(int frame, const MissionConfig& cfg, double3& U, double3& V, double3& n) const;

    double3 bodyPos(int body, int frame) const { return pos[(size_t)body * numFrames + frame]; }

private:
    NavFrame* d_nav = nullptr;
    int earthId = 3, moonId = 9, sunId = 0;
    std::vector<int> nearIds{ 0, 3, 9 };   // ephemeris body of each nav slot
    int targetSlot = NB_MOON;
};

#pragma once
// Loads and writes ephemeris files, the positions of the bodies over time. Two formats:
//   original (ephemeris.bin and every file before 2026-12-15): int numBodies, int numFrames, then
//            body-major double3 positions; frames are 10 s apart.
//   EPH1:    int magic 'EPH1', int version 1, int numBodies, int numFrames, double frameDt (s), then
//            the same body-major positions. Written by --generate-ephemeris before 2026-12-17.
//   EPH1 v2: as v1, then the key of what the bodies depend on (EphKey below), then the positions.
//            Written by --generate-ephemeris since 2026-12-17; a run reuses a file whose key matches.
#include "full_ephem.cuh"
#include <istream>
#include <string>
#include <vector>

constexpr int kEphMagic = 0x31485045;   // "EPH1" in the file's first four bytes
// Everything the stored bodies depend on, besides the frame step and count.
struct EphKey {
    double startJD = 0;              // TDB Julian date of frame 0
    double integrationDt = 10;       // s
    int physicsFlags = 0;            // force_model.cuh: which planets are flattened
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

class Ephemeris {
public:
    int numBodies = 0;
    int numFrames = 0;
    int before = 0;                // so many of them come before the file's first frame (time 0)
    double dt = 10.0;
    int physicsFlags = 0;          // EphKey
    std::vector<double3> pos;      // body-major, numBodies * numFrames
    std::vector<double> mass;
    std::vector<double3> spin;

    // Reads the bodies' positions. mass/spin: NUM_BODIES entries. False, with a message, if the file cannot be read.
    // daysBefore: leaves room for the frames of so many days before the file's first one (simulateBefore fills them).
    bool load(const std::string& path, const double* h_mass, const double3* h_spin, double daysBefore = 0);
    // The view that the flights use; this object must outlive it.
    FullEphem view() const;
    double3 bodyPos(int body, int frame) const { return pos[(size_t)body * numFrames + frame]; }
};

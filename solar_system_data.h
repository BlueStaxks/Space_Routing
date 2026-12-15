#pragma once
#include <cuda_runtime.h>
#include <string>
#include "globals.h"

// Masses, radii, spins and initial states of the 29 bodies (units: 1e24 kg, Mm, Mm/s;
// spin in 1e24 kg Mm^2/s) at epochJD (TDB).
struct BodySet {
    double mass[NUM_BODIES], radius[NUM_BODIES];
    double3 spin[NUM_BODIES], pos[NUM_BODIES], vel[NUM_BODIES];
    double epochJD = 2451545.0;
    double frame0OffsetSec = 0;          // time of ephemeris frame 0 after the epoch (legacy file: one 10 s step)
    double3 removedVel = { 0, 0, 0 };    // mean velocity removed at load (barycentric data -> zero momentum)
    std::string source;
};

// A data file from tools/fetch_nasa_bodies.py (e.g. data/bodies_2026-01-01.txt). Total momentum is set to zero.
bool loadBodyFile(const std::string& path, BodySet& b);
// The old hand-typed J2000 tables (only for ephemeris_j2000_legacy.bin).
void legacyBodySet(BodySet& b);
// The body set an ephemeris was recorded from: its sidecar <file>.bodies.txt, or the legacy tables.
bool bodySetForEphemeris(const std::string& ephemerisPath, BodySet& b);
std::string bodySidecar(const std::string& ephemerisPath);
// Writes a body file (same format) with this set's states as the epoch states.
bool writeBodyFile(const std::string& path, const BodySet& b, const std::string& note);
// "YYYY-MM-DD hh:mm:ss TDB"
std::string calendarTDB(double jd);
// TDB - UTC in seconds (leap seconds since 1999 + 32.184 s; TDB-TT periodic terms < 2 ms ignored).
double tdbMinusUtc(double jdTdb);
// "YYYY-MM-DD hh:mm:ss KST (hh:mm:ss UTC, hh:mm:ss TDB)" for a TDB Julian date.
std::string calendarAll(double jdTdb);

// Default data for new ephemerides.
static const char* kDefaultBodyFile = "data/bodies_2026-01-01.txt";

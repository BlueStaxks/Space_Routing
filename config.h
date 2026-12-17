#pragma once
#include <cmath>
#include <cstdio>
#include <string>
// The mission and search settings, with their default values. To change them, edit the SETTINGS and
// ADVANCED blocks at the top of main.cpp: they set every value below that is meant to be changed.
// What only stays here: the body indices and radii (they belong to the ephemeris), the ephemeris
// frame step (the ephemeris files are written at 10 s), and the display trace size.
// Units: Mm, s, 1e24 kg (so 1 km/s = 1e-3 Mm/s).

struct MissionConfig {
    // --- Orbits --- (Henry's original code: R_parking = 6.556 and TARGET_RADIUS = 1.837 in compute.cu.)
    // Change them with --parking-alt-km / --lunar-alt-km (applyOrbitAltitudes below).
    double parkingRadius = 6.556;      // circular LEO radius (Mm), 185 km altitude, prograde with the Moon
    double targetOrbitRadius = 1.837;  // circular orbit radius around the target (Mm); Moon: 100 km altitude

    // --- Burns (instantaneous). Henry, 2026-12-15: today's 300 s and 500 s burns at 10.5 m/s^2 ---
    double maxPushDv = 3.2e-3;         // Mm/s
    double maxBrakeDv = 5.25e-3;       // Mm/s

    // --- Engine for the final route (timed burns). From the original code (types.h before the
    //     refactor: engineAccel = 0.0000105 Mm/s^2, constant acceleration, no mass loss; a 300 s
    //     push window and a 500 s brake budget). Burn time = delta-v / engineAccel, so the limits
    //     above stay in delta-v terms: push <= 304.8 s, brake <= 500 s. ---
    double engineAccel = 1.05e-5;      // Mm/s^2 (10.5 m/s^2)
    double burnStepMax = 1.0;          // s: fixed RK4 step inside a burn (ignition and cutoff on step ends)
    double brakeLeadIn = 600.0;        // s: before the brake, fixed small steps start this early (frame-aligned)

    // --- Bodies (indices into the 29-body ephemeris) ---
    int sunId = 0;
    int earthId = 3;
    int moonId = 9;
    double earthRadius = 6.371;

    // --- Target body (setTarget below): the Moon by default, or Mars ---
    int targetId = 9;
    double targetRadius = 1.737;       // Mm (Moon 1.737, Mars 3.3895)
    double targetGM = 4.9028e-6;       // Mm^3/s^2, for the swarm setup and the range checks (the physics
                                       // uses the ephemeris masses)
    int extraNear[4] = { -1, -1, -1, -1 };   // more bodies summed exactly by the swarm/refine force (Mars:
                                             // Venus, Jupiter, Saturn, Mercury); -1 = unused

    // --- Time ---
    double frameDt = 10.0;                  // seconds per stored frame of an original-format ephemeris (EPH1 files carry their own)
    double stepBase = 10.0;                 // s: shortest ship step; steps are stepBase * 1, 2, 4 ... (independent of the stored frame step)

    // --- Integrator ---
    double stepEta = 0.012;                 // h <= eta * tau (tau = local dynamical time); tuned 2026-12-15
    int stepMaxK = 32;                      // h = 1, 2, 4 ... 2*stepMaxK times stepBase (Moon: 10 s to 640 s)

    // --- Events ---
    double targetSphereRadius = 66.0;       // match sphere around the target (Mm)
    double escapeRadius = 500.0;            // from Earth (Mm): beyond it a path counts as lost (Moon); 1e12 for Mars
    double fallBackRadius = 50.0;           // a forward path past apogee beyond this is falling back

    // --- Forward swarm (from the parking orbit at T0) ---
    int fwdThetaCount = 4096;               // departure angles around the parking orbit
    double fwdDvBelowMin = 0.015e-3;        // start this far below the vis-viva minimum (Mm/s)
    double fwdDvStep0 = 0.001e-3;           // 1 m/s spacing at the minimum ...
    double fwdDvStepGrowth = 0.040e-3;      // ... growing by 1 m/s for every 40 m/s above it
    double fwdPruneAngle = 1.2;            // rad: keep paths whose 2-body conic reaches the Moon's
                                            //      distance within this angle of the Moon
    double fwdPruneApogeeMargin = 30.0;     // Mm: 2-body apogee may fall this far short of the sphere
    // Universal protocol (both targets). Tilt: push tilt out of the parking plane (Moon: none).
    // Departure tilt: for a target beside the origin (Mars) the parking plane's tilt about the Sun-Earth
    // line; for the Moon a push tilt (not swept: level 1 has only 0).
    double fwdTiltStep = 0.0;               // rad, level 1 (0: tilt is not a dimension)
    double fwdTiltHalf = 0.0;               // rad, level 1 covers -half..+half (extended where the best cells touch the edge)
    double fwdPruneMiss = 0.0;              // Mm: heliocentric targets, prune paths whose patched conic misses by more
    int fwdNeedHits = 200;                  // zoom until this many paths entered the target sphere
    int fwdMaxLevels = 6;                   // zoom levels at most (level 1 = the coarse grid)
    int zoomFactor = 3;                     // each zoom level divides every grid step by this
    double fwdZoomMiss1 = 50.0;             // Mm: level-1 cells closer than this to the target are zoomed (then / zoomFactor per level)
    int zoomMaxCells = 3000;                // cells kept per zoom level at most (nearest first)
    double maxFlightDays = 6.0;             // forward paths stop after this long

    // --- Lunar orbit direction: 0 both, +1 prograde only, -1 retrograde only ---
    int lunarDir = 0;

    // --- Matcher (forward and backward crossings of the Moon sphere) ---
    double matchTolPos = 2.0;               // Mm along the sphere, first try (doubled up to 3 times if none match)
    double matchTolVel = 0.05e-3;           // Mm/s (50 m/s)
    double matchTolTime = 3600.0;           // s
    int matchKeepSeeds = 64;                // best pairs kept for refining

    // --- Backward swarm (from the lunar orbit at t2, time reversed) ---
    double bwdT2FirstHours = 12.0;          // first arrival time after T0
    double bwdT2StepHours = 2.0;
    double bwdThetaCount = 180;             // perilune angles around the lunar orbit
    double bwdDvMin = 0.68e-3;              // about the Moon escape excess at the LLO (Mm/s)
    double bwdDvStep = 0.025e-3;            // 25 m/s
    double bwdTiltStep = 0.0;               // rad: target-orbit tilt about the periapsis velocity (Moon: none)
    double bwdTiltHalf = 0.0;               // rad, level 1 covers -half..+half (extended at the edges)
    int bwdMaxLevels = 5;                   // backward zoom levels at most
    double bwdZoomPos = 20.0, bwdZoomVel = 0.2e-3, bwdZoomTime = 12 * 3600.0;   // level-1 match scales for the backward zoom
    double matchTolZ = 1e9;                 // matcher: out-of-plane position and velocity tolerance (Moon: not used)
    double reserveAfterArrivalHours = 22.0; // ephemeris kept after t2 for the brake and 10 lunar orbits

    // --- Refine ---
    int refineMaxSeeds = 12;                // distinct seeds refined (best flight time first)
    double refineTolRadius = 1e-6;          // Mm (1 m) on perilune radius and out-of-plane offset
    int refineMaxIter = 40;
    double refineContinuationStep = 2e-6;   // Mm/s (2 m/s) per continuation step toward maxPushDv

    // --- Verify ---
    int verifyLunarOrbits = 10;
    double verifyAltTolKm = 20.0;           // altitude must stay within this of the nominal (default 100 km)

    // --- Display ---
    int tracePoints = 4096;                 // stored points per traced (drawn) swarm path

    // --- Basis ---
    int planeRule = 1;                      // parking plane: 1 universal (relative motion at T0), 0 original Moon rule
    double planeLeadSec = 259200;           // r2 for the plane normal is taken this long (3 days) after T0
};
// Kernels receive a MissionConfig by value; the host keeps one in NavState.

// Allowed orbit altitudes (km). Parking: below 150 km a real orbit decays within a day (there is no
// atmosphere in the model); above 2000 km the 4096-angle departure grid and the plane setup were not
// tested. Lunar: below 20 km the orbit would clip the Moon's highest terrain (about 10.8 km) once
// the 1.5PN and Earth perturbations act; above 500 km the 10-orbit verify needs more than the
// ephemeris reserve and the backward swarm's Moon-escape start speed drifts out of its tested range.
// Mars: above 100 km (atmosphere below; Olympus Mons is 22 km) up to 5000 km.
constexpr double kParkAltMinKm = 150.0, kParkAltMaxKm = 2000.0;
constexpr double kLunarAltMinKm = 20.0, kLunarAltMaxKm = 500.0;
constexpr double kMarsAltMinKm = 100.0, kMarsAltMaxKm = 5000.0;
constexpr double kTitanAltMinKm = 100.0, kTitanAltMaxKm = 10000.0;   // Titan: the model has no atmosphere (the real haze reaches ~1200 km)
constexpr double kMuMoon = 4.9028e-6;   // G * Moon mass (Mm^3/s^2), for the swarm setup only

enum TargetBody { TARGET_MOON = 0, TARGET_MARS = 1, TARGET_TITAN = 2 };
inline const char* targetName(const MissionConfig& c) { return c.targetId == 4 ? "Mars" : c.targetId == 16 ? "Titan" : "Moon"; }
inline const char* targetAdj(const MissionConfig& c) { return c.targetId == 4 ? "Mars" : c.targetId == 16 ? "Titan" : "lunar"; }
inline double targetAltMinKm(const MissionConfig& c) { return c.targetId == 4 ? kMarsAltMinKm : c.targetId == 16 ? kTitanAltMinKm : kLunarAltMinKm; }
inline double targetAltMaxKm(const MissionConfig& c) { return c.targetId == 4 ? kMarsAltMaxKm : c.targetId == 16 ? kTitanAltMaxKm : kLunarAltMaxKm; }

// Switches the target body. Moon: the values above (unchanged). Mars: body 4, radius and GM from
// NAIF (pck00011, gm_de440), sphere of influence a (m/M)^(2/5) = 577 Mm, escape from Earth is
// the point (not a loss), and longer cruise steps (up to 2 * 512 * 10 s = 2.8 h far from every body).
inline void setTarget(MissionConfig& c, TargetBody t) {
    if (t == TARGET_MARS) {
        c.targetId = 4; c.targetRadius = 3.3895; c.targetGM = 4.282837e-5;
        c.targetOrbitRadius = c.targetRadius + 0.3;
        c.targetSphereRadius = 577.0;
        c.escapeRadius = 1e12;
        c.stepMaxK = 512;
        const int extra[4] = { 2, 5, 6, 1 };
        for (int k = 0; k < 4; k++) c.extraNear[k] = extra[k];
        // Universal protocol grids, sized from the geometry (Stage 2 estimate, 2026-12-15): 1 degree of
        // parking angle moves the arrival about 4.5 Gm, 1 degree of tilt about 0.9 Gm, 20 m/s of push
        // about 0.5 Gm along the path; the sphere is 0.58 Gm. Level 1 is coarse; zoom does the rest.
        c.fwdThetaCount = 360; c.fwdDvStep0 = 0.020e-3; c.fwdDvStepGrowth = 1e9; c.fwdDvBelowMin = 0.050e-3;
        c.fwdTiltStep = 1.0 * 3.141592653589793 / 180; c.fwdTiltHalf = 15.0 * 3.141592653589793 / 180;
        c.fwdPruneMiss = 20000.0; c.fwdZoomMiss1 = 8000.0; c.fwdNeedHits = 300;
        c.bwdT2FirstHours = 60 * 24.0; c.bwdT2StepHours = 96.0; c.bwdThetaCount = 36; c.bwdDvStep = 0.1e-3;
        c.bwdTiltStep = 10.0 * 3.141592653589793 / 180; c.bwdTiltHalf = 20.0 * 3.141592653589793 / 180;
        c.bwdZoomPos = 300.0; c.bwdZoomVel = 0.3e-3; c.bwdZoomTime = 2 * 86400.0;
        c.matchTolPos = 30.0; c.matchTolVel = 0.05e-3; c.matchTolTime = 6 * 3600.0; c.matchTolZ = 30.0;
        c.bwdDvMin = (std::sqrt(2.0) - 1.0) * std::sqrt(c.targetGM / c.targetOrbitRadius) - 0.01e-3;
    } else if (t == TARGET_TITAN) {
        // Titan: body 16, radius 2574.73 km and GM 8978.14 km^3/s^2 (NAIF pck00011, gm_de440); sphere of
        // influence around Saturn a (m/M)^(2/5) = 43 Mm. The route is found by tools/route_designer.py and
        // --titan-seed / --titan-timed (titan_seed.cpp), not by the Moon/Mars swarm search.
        c.targetId = 16; c.targetRadius = 2.57473; c.targetGM = 8.97814e-6;
        c.targetOrbitRadius = c.targetRadius + 1.0;
        c.targetSphereRadius = 43.0;
        c.escapeRadius = 1e12;
        c.stepMaxK = 512;
    } else {
        MissionConfig d;
        c.targetId = d.targetId; c.targetRadius = d.targetRadius; c.targetGM = d.targetGM;
        c.targetOrbitRadius = d.targetOrbitRadius; c.targetSphereRadius = d.targetSphereRadius;
        c.escapeRadius = d.escapeRadius; c.stepMaxK = d.stepMaxK;
        for (int k = 0; k < 4; k++) c.extraNear[k] = d.extraNear[k];
    }
}

// Sets both orbit radii from altitudes (km, < 0 keeps the default) and the settings that follow from
// them. Returns an empty string, or the reason the values cannot be used.
inline std::string applyOrbitAltitudes(MissionConfig& c, double parkKm, double lunarKm) {
    char buf[256];
    if (parkKm >= 0 && (parkKm < kParkAltMinKm || parkKm > kParkAltMaxKm)) {
        snprintf(buf, sizeof buf, "--parking-alt-km %.1f is outside the allowed %.0f to %.0f km", parkKm, kParkAltMinKm, kParkAltMaxKm);
        return buf;
    }
    if (lunarKm >= 0 && (lunarKm < targetAltMinKm(c) || lunarKm > targetAltMaxKm(c))) {
        snprintf(buf, sizeof buf, "the %s orbit altitude %.1f km is outside the allowed %.0f to %.0f km", targetAdj(c), lunarKm,
                 targetAltMinKm(c), targetAltMaxKm(c));
        return buf;
    }
    if (parkKm >= 0) c.parkingRadius = c.earthRadius + parkKm * 1e-3;
    if (lunarKm >= 0) {
        c.targetOrbitRadius = c.targetRadius + lunarKm * 1e-3;
        // Backward swarm starts at the escape excess at this orbit, (sqrt 2 - 1) v_circ
        // (Moon: 0.677 km/s at 100 km, the 0.68 km/s default), less 10 m/s.
        double vc = std::sqrt(c.targetGM / c.targetOrbitRadius);
        c.bwdDvMin = std::fmin(c.bwdDvMin, (std::sqrt(2.0) - 1.0) * vc - 0.01e-3);
        // Ephemeris kept after arrival: the brake plus 10 target orbits, at least the default 22 h.
        double periodH = 2 * 3.141592653589793 * std::sqrt(std::pow(c.targetOrbitRadius, 3) / c.targetGM) / 3600;
        c.reserveAfterArrivalHours = std::fmax(c.reserveAfterArrivalHours, c.verifyLunarOrbits * periodH + 2.5);
    }
    return "";
}
inline double parkingAltKm(const MissionConfig& c) { return (c.parkingRadius - c.earthRadius) * 1e3; }
inline double targetAltKm(const MissionConfig& c) { return (c.targetOrbitRadius - c.targetRadius) * 1e3; }

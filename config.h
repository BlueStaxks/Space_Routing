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
    double lunarOrbitRadius = 1.837;   // circular LLO radius (Mm), 100 km altitude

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
    double moonRadius = 1.737;

    // --- Time ---
    double frameDt = 10.0;                  // seconds between stored ephemeris frames

    // --- Integrator ---
    double stepEta = 0.012;                 // h <= eta * tau (tau = local dynamical time); tuned 2026-12-15
    int stepMaxK = 32;                      // h = 1, 2, 4 ... 2*32 frames (10 s to 640 s)

    // --- Events ---
    double moonSphereRadius = 66.0;         // match sphere around the Moon (Mm)
    double escapeRadius = 500.0;            // from Earth (Mm)
    double fallBackRadius = 50.0;           // a forward path past apogee beyond this is falling back

    // --- Forward swarm (from the parking orbit at T0) ---
    int fwdThetaCount = 4096;               // departure angles around the parking orbit
    double fwdDvBelowMin = 0.015e-3;        // start this far below the vis-viva minimum (Mm/s)
    double fwdDvStep0 = 0.001e-3;           // 1 m/s spacing at the minimum ...
    double fwdDvStepGrowth = 0.040e-3;      // ... growing by 1 m/s for every 40 m/s above it
    double fwdPruneAngle = 1.2;            // rad: keep paths whose 2-body conic reaches the Moon's
                                            //      distance within this angle of the Moon
    double fwdPruneApogeeMargin = 30.0;     // Mm: 2-body apogee may fall this far short of the sphere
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
    int planeLeadFrames = 25920;            // r2 for the plane normal is taken this many frames after T0
};
// Kernels receive a MissionConfig by value; the host keeps one in NavState.

// Allowed orbit altitudes (km). Parking: below 150 km a real orbit decays within a day (there is no
// atmosphere in the model); above 2000 km the 4096-angle departure grid and the plane setup were not
// tested. Lunar: below 20 km the orbit would clip the Moon's highest terrain (about 10.8 km) once
// the 1.5PN and Earth perturbations act; above 500 km the 10-orbit verify needs more than the
// ephemeris reserve and the backward swarm's Moon-escape start speed drifts out of its tested range.
constexpr double kParkAltMinKm = 150.0, kParkAltMaxKm = 2000.0;
constexpr double kLunarAltMinKm = 20.0, kLunarAltMaxKm = 500.0;
constexpr double kMuMoon = 4.9028e-6;   // G * Moon mass (Mm^3/s^2), for the swarm setup only

// Sets both orbit radii from altitudes (km, < 0 keeps the default) and the settings that follow from
// them. Returns an empty string, or the reason the values cannot be used.
inline std::string applyOrbitAltitudes(MissionConfig& c, double parkKm, double lunarKm) {
    char buf[256];
    if (parkKm >= 0 && (parkKm < kParkAltMinKm || parkKm > kParkAltMaxKm)) {
        snprintf(buf, sizeof buf, "--parking-alt-km %.1f is outside the allowed %.0f to %.0f km", parkKm, kParkAltMinKm, kParkAltMaxKm);
        return buf;
    }
    if (lunarKm >= 0 && (lunarKm < kLunarAltMinKm || lunarKm > kLunarAltMaxKm)) {
        snprintf(buf, sizeof buf, "--lunar-alt-km %.1f is outside the allowed %.0f to %.0f km", lunarKm, kLunarAltMinKm, kLunarAltMaxKm);
        return buf;
    }
    if (parkKm >= 0) c.parkingRadius = c.earthRadius + parkKm * 1e-3;
    if (lunarKm >= 0) {
        c.lunarOrbitRadius = c.moonRadius + lunarKm * 1e-3;
        // Backward swarm starts at the Moon escape excess at this orbit, (sqrt 2 - 1) v_circ
        // (0.677 km/s at 100 km, the 0.68 km/s default), less 10 m/s.
        double vc = std::sqrt(kMuMoon / c.lunarOrbitRadius);
        c.bwdDvMin = std::fmin(c.bwdDvMin, (std::sqrt(2.0) - 1.0) * vc - 0.01e-3);
        // Ephemeris kept after arrival: the brake plus 10 lunar orbits, at least the default 22 h.
        double periodH = 2 * 3.141592653589793 * std::sqrt(std::pow(c.lunarOrbitRadius, 3) / kMuMoon) / 3600;
        c.reserveAfterArrivalHours = std::fmax(c.reserveAfterArrivalHours, c.verifyLunarOrbits * periodH + 2.5);
    }
    return "";
}
inline double parkingAltKm(const MissionConfig& c) { return (c.parkingRadius - c.earthRadius) * 1e3; }
inline double lunarAltKm(const MissionConfig& c) { return (c.lunarOrbitRadius - c.moonRadius) * 1e3; }

#pragma once
// All mission and search constants live here. No magic numbers elsewhere.
// Units: Mm, s, 1e24 kg (so 1 km/s = 1e-3 Mm/s).

struct MissionConfig {
    // --- Orbits ---
    double parkingRadius = 6.556;      // circular LEO radius (Mm), prograde with the Moon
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
    double verifyAltTolKm = 20.0;           // altitude must stay within this of the nominal 100 km

    // --- Display ---
    int tracePoints = 4096;                 // stored points per traced (drawn) swarm path

    // --- Basis ---
    int planeLeadFrames = 25920;            // r2 for the plane normal is taken this many frames after T0
};
// Kernels receive a MissionConfig by value; the host keeps one in NavState.

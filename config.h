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

    // --- Basis ---
    int planeLeadFrames = 25920;            // r2 for the plane normal is taken this many frames after T0
};
// Kernels receive a MissionConfig by value; the host keeps one in NavState.

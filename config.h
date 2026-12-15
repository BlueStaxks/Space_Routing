#pragma once
// All mission and search constants live here. No magic numbers elsewhere.
// Units: Mm, s, 1e24 kg.

struct MissionConfig {
    // --- Orbits ---
    double parkingRadius = 6.556;      // circular LEO radius (Mm), prograde with the Moon
    double lunarOrbitRadius = 1.837;   // circular LLO radius (Mm), 100 km altitude

    // --- Bodies (indices into the 29-body ephemeris) ---
    int sunId = 0;
    int earthId = 3;
    int moonId = 9;
    double earthRadius = 6.371;
    double moonRadius = 1.737;

    // --- Legacy Phase 1 (finite-burn TLI search, kept for the baseline benchmark) ---
    double legacyEngineAccel = 0.0000105;   // 10.5 m/s^2
    double legacyBurnSeconds = 300.0;
    double legacyKickSpeed = 0.007797;      // velocity added along the burn direction at t = 0
    double legacyCaptureDistance = 66.0;    // a path "survives" if it gets this close to the Moon
    int legacyEnergyCheckFrame = 31;        // first frame after the burn
    double legacyMinApogee = 300.0;
    double legacyFallbackRadius = 50.0;
    double legacyEscapeRadius = 450.0;

    // --- Basis ---
    int planeLeadFrames = 25920;            // r2 for the plane normal is taken this many frames after T0
};
// Kernels receive a MissionConfig by value; the host keeps one in NavState.

#pragma once
// Numerical checks of the physics (--headless --check NAME). Each writes its numbers to report and returns 0 on pass,
// 1 on fail.
#include "ephemeris.h"
#include <string>

// The advance of Mercury's perihelion from the 1.5PN pull.
int checkMercury(std::string& report);
// The SIMD 29-body pull (body_sum.h) must equal the scalar code to the last bit.
int checkBodySum(const Ephemeris& eph, std::string& report);
// 29 bodies run for 7 days from the body file's epoch with the live N-body physics, compared with
// JPL Horizons states 7 days later. Reports per-body position error; fails if the Moon relative
// to Earth is off by more than 10 km.
int checkHorizons(const std::string& bodyFile, const std::string& horizonsFile, std::string& report);
// The ephemeris against JPL Horizons at a later date (tools/fetch_horizons_at.py).
int checkHorizonsAt(const Ephemeris& eph, const std::string& bodyFile, const std::string& horizonsFile, std::string& report);

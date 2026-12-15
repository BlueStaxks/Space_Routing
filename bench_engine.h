#pragma once
#include "ephemeris.h"
#include <string>
std::string benchEngine(Ephemeris& eph, const MissionConfig& cfg, int n, double days);

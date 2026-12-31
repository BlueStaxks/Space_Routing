#pragma once
// Runs a world and saves its film.
#include "world.h"
#include <string>

// length: how long to simulate; every: time between the film's pictures (both in M).
void makeFilm(const World& world, double length, double every, const std::string& path);

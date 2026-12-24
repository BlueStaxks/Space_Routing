#pragma once
// How each body is turned at a given time: pole and prime meridian from the IAU 2015 report
// (body_rotation_table.h), for Earth its sidereal time. Used to draw the surface maps.
#include "vec3.cuh"

// The body's own axes in simulator axes (x_ecl, z_ecl, -y_ecl): x through longitude 0 on the equator, y through
// 90 degrees east, z the IAU north pole.
struct BodyAxes { double3 x, y, z; };
BodyAxes bodyAxes(int body, double jdTdb);
// The celestial (ICRF) axes, which right ascension and declination are counted from.
BodyAxes celestialAxes();

#include "body_rotation.h"
#include "body_rotation_table.h"
#include "globals.h"
#include "solar_system_data.h"
#include <iterator>

static_assert(std::size(kRotation) == NUM_BODIES);
constexpr int kEarth = 3;

static double poly(const double (&c)[3], double t) { return c[0] + t * (c[1] + t * c[2]); }

// Turns the axes by `angle` (radians) about their own z, x or y axis.
static BodyAxes aboutZ(const BodyAxes& a, double angle) {
    const double c = cos(angle), s = sin(angle);
    return { c * a.x + s * a.y, c * a.y - s * a.x, a.z };
}
static BodyAxes aboutX(const BodyAxes& a, double angle) {
    const double c = cos(angle), s = sin(angle);
    return { a.x, c * a.y + s * a.z, c * a.z - s * a.y };
}
static BodyAxes aboutY(const BodyAxes& a, double angle) {
    const double c = cos(angle), s = sin(angle);
    return { c * a.x - s * a.z, a.y, c * a.z + s * a.x };
}

// The celestial (ICRF) axes in simulator axes: tilted by the obliquity of the J2000 ecliptic.
static BodyAxes celestial() {
    const double e = 84381.448 / 3600 / kDeg, c = cos(e), s = sin(e);
    return { make_double3(1, 0, 0), make_double3(0, -s, -c), make_double3(0, c, -s) };
}

// Earth: precession (IAU 1976), then the sidereal time (IAU 2006). The report's formula for Earth is up to 0.3
// degrees off, because it takes TDB for Earth's own clock. Nutation (0.005 degrees) is left out, UT1 is taken as UTC.
static BodyAxes earthAxes(double jdTdb) {
    const double T = (jdTdb - 2451545.0) / 36525, arcsec = 1 / (3600 * kDeg);
    const double zeta = T * (2306.2181 + T * 0.30188), z = T * (2306.2181 + T * 1.09468), theta = T * (2004.3109 - T * 0.42665);
    const double days = jdTdb - tdbMinusUtc(jdTdb) / 86400 - 2451545.0;
    const double turns = 0.7790572732640 + 0.00273781191135448 * days + fmod(days, 1.0);
    const double sidereal = 2 * kPi * turns + (0.014506 + T * (4612.156534 + T * 1.3915817)) * arcsec;
    return aboutZ(aboutZ(aboutY(aboutZ(celestial(), -zeta * arcsec), theta * arcsec), -z * arcsec), sidereal);
}

BodyAxes bodyAxes(int body, double jdTdb) {
    if (body == kEarth) return earthAxes(jdTdb);
    const RotationRow& r = kRotation[body];
    const double d = jdTdb - 2451545.0, T = d / 36525;
    double ra = poly(r.ra, T), dec = poly(r.dec, T), w = poly(r.pm, d);
    for (int i = r.first; i < r.first + r.count; i++) {
        const RotationTerm& t = kRotationTerms[i];
        const double phase = poly(t.phase, T) / kDeg;
        ra += t.ra * sin(phase);
        dec += t.dec * cos(phase);
        w += t.pm * sin(phase);
    }
    return aboutZ(aboutX(aboutZ(celestial(), (90 + ra) / kDeg), (90 - dec) / kDeg), fmod(w, 360.0) / kDeg);
}

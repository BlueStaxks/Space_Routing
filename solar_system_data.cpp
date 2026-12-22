// Body data sets: the sourced data files (data/bodies_*.txt, from tools/fetch_nasa_bodies.py)
// and the old hand-typed J2000 tables, kept only to read ephemeris_j2000_legacy.bin.
#include "solar_system_data.h"
#include "globals.h"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <filesystem>

// --------------------------------------------------------
// LEGACY: the original hand-typed tables. Approximate J2000 planets; moons placed on +X of
// their planet; axes (x_ecl, z_ecl, y_ecl), a mirror image; spins along +Y. ephemeris.bin was
// recorded from these before the 2026 data, so they stay to interpret that file.
// --------------------------------------------------------
static void initSolarSystemLegacy(double* h_mass, double* h_radius, double3* h_spin, double3* h_pos, double3* h_vel) {
    // Mass in 10^24 kg
    const double massInit[NUM_BODIES] = {
        1988500.0, 0.330103, 4.86731, 5.972167, 0.641691, 1898.125, 568.317, 86.8103, 102.410, // Sun + Planets
        0.07346,                                 // 9: Moon (Earth)
        1.0659e-8, 1.4762e-9,                    // 10-11: Phobos, Deimos (Mars)
        0.089319, 0.04800, 0.14819, 0.10759,     // 12-15: Io, Europa, Ganymede, Callisto (Jupiter)
        0.13452, 0.002306, 0.001805, 0.001095, 0.000617, 0.000108, 0.0000375, // 16-22: Titan, Rhea, Iapetus, Dione, Tethys, Enceladus, Mimas (Saturn)
        0.0034, 0.00301, 0.00117, 0.00135, 0.0000659, // 23-27: Titania, Oberon, Umbriel, Ariel, Miranda (Uranus)
        0.0214                                   // 28: Triton (Neptune)
    };

    // Radius in Mm
    const double radiusInit[NUM_BODIES] = {
        695.700, 2.4397, 6.0518, 6.3710, 3.3895, 69.911, 58.232, 25.362, 24.622, // Sun + Planets
        1.7374,                                  // Moon
        0.0111, 0.0062,                          // Phobos, Deimos
        1.8216, 1.5608, 2.6341, 2.4103,          // Galileans
        2.5747, 0.7638, 0.7345, 0.5614, 0.5311, 0.2521, 0.1982, // Saturnian
        0.7884, 0.7614, 0.5847, 0.5789, 0.2358,  // Uranian
        1.3534                                   // Triton
    };

    // --- ROTATION PERIODS (In Days) ---
    // Note: Negative values indicate retrograde rotation (spin opposite to orbit)
    double h_rot_period_days[NUM_BODIES] = {
        25.38, 58.65, -243.02, 0.997, 1.026, 0.413, 0.445, -0.718, 0.671, // Sun + Planets
        27.32,                                   // Moon
        0.318, 1.263,                            // Phobos, Deimos
        1.769, 3.551, 7.155, 16.69,              // Galileans
        15.95, 4.518, 79.33, 2.737, 1.888, 1.370, 0.942, // Saturnian
        8.706, 13.46, 4.144, 2.520, 1.413,       // Uranian
        -5.877                                   // Triton
    };

    // --- CALCULATE ANGULAR MOMENTUM (SPIN VECTORS) ---
    for (int i = 0; i < NUM_BODIES; i++) { h_mass[i] = massInit[i]; h_radius[i] = radiusInit[i]; }
    for (int i = 0; i < NUM_BODIES; i++) {
        double T_sec = h_rot_period_days[i] * 86400.0;
        // S = (2/5) * M * R^2 * (2*pi / T)
        double S_val = 0.4 * h_mass[i] * h_radius[i] * h_radius[i] * (2.0 * 3.14159265358979323846 / T_sec);

        // We assign this to the Y-axis (OpenGL's "Up") to match NASA's Z-axis.
        h_spin[i] = make_double3(0.0, S_val, 0.0);
    }


    // Heliocentric J2000 State Vectors (Mapped: X, Z, Y -> OpenGL X, Y, Z)
    // 0: Sun
    h_pos[0] = make_double3(0.0, 0.0, 0.0);
    h_vel[0] = make_double3(0.0, 0.0, 0.0);

    // 1: Mercury
    h_pos[1] = make_double3(-25.62447565355755e3, -4.068468205562711e3, -42.34091673898144e3);
    h_vel[1] = make_double3(0.037751965610815754, -0.005085350702157147, -0.015401309852277028);

    // 2: Venus
    h_pos[2] = make_double3(-107.5055375535515e3, 6.117144933909774e3, -3.451076412199086e3);
    h_vel[2] = make_double3(0.001111685955620922, -0.000305844898132801, -0.03487373981896791);

    // 3: Earth
    h_pos[3] = make_double3(-25.21091186847066e3, 0.0220268593306138e3, 144.9279120391311e3);
    h_vel[3] = make_double3(-0.0298396509490013, 0.0000021617255760, -0.0051996307223616);

    // 4: Mars
    h_pos[4] = make_double3(207.9961427181057e3, -5.246305608759557e3, -7.007412140417647e3);
    h_vel[4] = make_double3(0.0012953267568551, 0.0006277636605036, 0.0253813876003714);

    // 5: Jupiter
    h_pos[5] = make_double3(597.1959454152565e3, -15.04900609337574e3, 440.5368367924765e3);
    h_vel[5] = make_double3(-0.0078170792376993, 0.0001799738012625, 0.0106263590504786);

    // 6: Saturn
    h_pos[6] = make_double3(958.5567364175317e3, -39.51563859666018e3, 979.8441995817293e3);
    h_vel[6] = make_double3(-0.0070763991275988, 0.0003050800600494, 0.0066530635206307);

    // 7: Uranus
    h_pos[7] = make_double3(2137.684074219468e3, -32.39884501257404e3, -1952.135967923366e3);
    h_vel[7] = make_double3(0.0046554804342269, -0.0000388713788737, 0.0048604987050549);

    // 8: Neptune
    h_pos[8] = make_double3(2511.874136952865e3, 25.41344265691932e3, -3716.913045330366e3);
    h_vel[8] = make_double3(0.0044673893322106, -0.0001018898150493, 0.0031109033481285);

    // --- MOON INITIALIZATION (Relative to Parent Planets - Corrected Mm Scaling) ---

    // EARTH: Moon (384,400 km -> 384.4 Mm)
    h_pos[9] = make_double3(h_pos[3].x + 384.4, h_pos[3].y, h_pos[3].z);
    h_vel[9] = make_double3(h_vel[3].x, h_vel[3].y, h_vel[3].z + 0.001022);

    // MARS: Phobos (10), Deimos (11)
    h_pos[10] = make_double3(h_pos[4].x + 9.377, h_pos[4].y, h_pos[4].z);
    h_vel[10] = make_double3(h_vel[4].x, h_vel[4].y, h_vel[4].z + 0.00213);
    h_pos[11] = make_double3(h_pos[4].x + 23.460, h_pos[4].y, h_pos[4].z);
    h_vel[11] = make_double3(h_vel[4].x, h_vel[4].y, h_vel[4].z + 0.00135);

    // JUPITER: Io (12), Europa (13), Ganymede (14), Callisto (15)
    h_pos[12] = make_double3(h_pos[5].x + 421.7, h_pos[5].y, h_pos[5].z);
    h_vel[12] = make_double3(h_vel[5].x, h_vel[5].y, h_vel[5].z + 0.01733);
    h_pos[13] = make_double3(h_pos[5].x + 671.1, h_pos[5].y, h_pos[5].z);
    h_vel[13] = make_double3(h_vel[5].x, h_vel[5].y, h_vel[5].z + 0.01374);
    h_pos[14] = make_double3(h_pos[5].x + 1070.4, h_pos[5].y, h_pos[5].z);
    h_vel[14] = make_double3(h_vel[5].x, h_vel[5].y, h_vel[5].z + 0.01088);
    h_pos[15] = make_double3(h_pos[5].x + 1882.7, h_pos[5].y, h_pos[5].z);
    h_vel[15] = make_double3(h_vel[5].x, h_vel[5].y, h_vel[5].z + 0.00820);

    // SATURN: Titan (16), Rhea (17), Iapetus (18), Dione (19), Tethys (20), Enceladus (21), Mimas (22)
    h_pos[16] = make_double3(h_pos[6].x + 1221.8, h_pos[6].y, h_pos[6].z);
    h_vel[16] = make_double3(h_vel[6].x, h_vel[6].y, h_vel[6].z + 0.00557);
    h_pos[17] = make_double3(h_pos[6].x + 527.1, h_pos[6].y, h_pos[6].z);
    h_vel[17] = make_double3(h_vel[6].x, h_vel[6].y, h_vel[6].z + 0.00848);
    h_pos[18] = make_double3(h_pos[6].x + 3560.8, h_pos[6].y, h_pos[6].z);
    h_vel[18] = make_double3(h_vel[6].x, h_vel[6].y, h_vel[6].z + 0.00326);
    h_pos[19] = make_double3(h_pos[6].x + 377.4, h_pos[6].y, h_pos[6].z);
    h_vel[19] = make_double3(h_vel[6].x, h_vel[6].y, h_vel[6].z + 0.01003);
    h_pos[20] = make_double3(h_pos[6].x + 294.6, h_pos[6].y, h_pos[6].z);
    h_vel[20] = make_double3(h_vel[6].x, h_vel[6].y, h_vel[6].z + 0.01135);
    h_pos[21] = make_double3(h_pos[6].x + 237.9, h_pos[6].y, h_pos[6].z);
    h_vel[21] = make_double3(h_vel[6].x, h_vel[6].y, h_vel[6].z + 0.01263);
    h_pos[22] = make_double3(h_pos[6].x + 185.5, h_pos[6].y, h_pos[6].z);
    h_vel[22] = make_double3(h_vel[6].x, h_vel[6].y, h_vel[6].z + 0.01428);

    // URANUS: Titania (23), Oberon (24), Umbriel (25), Ariel (26), Miranda (27)
    h_pos[23] = make_double3(h_pos[7].x + 435.9, h_pos[7].y, h_pos[7].z);
    h_vel[23] = make_double3(h_vel[7].x, h_vel[7].y, h_vel[7].z + 0.00364);
    h_pos[24] = make_double3(h_pos[7].x + 583.5, h_pos[7].y, h_pos[7].z);
    h_vel[24] = make_double3(h_vel[7].x, h_vel[7].y, h_vel[7].z + 0.00315);
    h_pos[25] = make_double3(h_pos[7].x + 266.0, h_pos[7].y, h_pos[7].z);
    h_vel[25] = make_double3(h_vel[7].x, h_vel[7].y, h_vel[7].z + 0.00467);
    h_pos[26] = make_double3(h_pos[7].x + 191.0, h_pos[7].y, h_pos[7].z);
    h_vel[26] = make_double3(h_vel[7].x, h_vel[7].y, h_vel[7].z + 0.00551);
    h_pos[27] = make_double3(h_pos[7].x + 129.4, h_pos[7].y, h_pos[7].z);
    h_vel[27] = make_double3(h_vel[7].x, h_vel[7].y, h_vel[7].z + 0.00666);

    // NEPTUNE: Triton (28) - RETROGRADE
    h_pos[28] = make_double3(h_pos[8].x + 354.7, h_pos[8].y, h_pos[8].z);
    h_vel[28] = make_double3(h_vel[8].x, h_vel[8].y, h_vel[8].z - 0.00439);

    // --- RECALCULATE MOMENTUM BALANCE (Sun's wobble must account for moons too) ---
    double3 netMomentum = make_double3(0.0, 0.0, 0.0);
    for (int i = 1; i < NUM_BODIES; i++) {
        netMomentum.x += h_mass[i] * h_vel[i].x;
        netMomentum.y += h_mass[i] * h_vel[i].y;
        netMomentum.z += h_mass[i] * h_vel[i].z;
    }
    h_vel[0].x = -netMomentum.x / h_mass[0];
    h_vel[0].y = -netMomentum.y / h_mass[0];
    h_vel[0].z = -netMomentum.z / h_mass[0];

}

void legacyBodySet(BodySet& b) {
    initSolarSystemLegacy(b.mass, b.radius, b.spin, b.pos, b.vel);
    b.epochJD = 2451545.0;
    b.frame0OffsetSec = 10.0;   // the live recorder stored the state after each 10 s step
    b.source = "legacy hand-typed J2000 tables";
}

bool loadBodyFile(const std::string& path, BodySet& b) {
    std::ifstream in(path);
    if (!in) { printf("Could not open body data file %s\n", path.c_str()); return false; }
    std::string line;
    int got = 0;
    b.epochJD = 0;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        if (line[0] == '#') {
            size_t k = line.find("epoch JD ");
            if (k != std::string::npos && b.epochJD == 0) b.epochJD = atof(line.c_str() + k + 9);
            continue;
        }
        std::istringstream ss(line);
        int i; std::string name;
        double m, r, s[3], p[3], v[3];
        if (!(ss >> i >> name >> m >> r >> s[0] >> s[1] >> s[2] >> p[0] >> p[1] >> p[2] >> v[0] >> v[1] >> v[2]) ||
            i < 0 || i >= NUM_BODIES) {
            printf("%s: bad line: %s\n", path.c_str(), line.c_str()); return false;
        }
        b.mass[i] = m; b.radius[i] = r;
        b.spin[i] = make_double3(s[0], s[1], s[2]);
        b.pos[i] = make_double3(p[0], p[1], p[2]);
        b.vel[i] = make_double3(v[0], v[1], v[2]);
        got++;
    }
    if (got != NUM_BODIES || b.epochJD == 0) { printf("%s: expected %d bodies and an epoch\n", path.c_str(), NUM_BODIES); return false; }
    // Barycentric states from JPL include bodies the simulator leaves out (Pluto, asteroids):
    // remove the 29-body mean velocity so the total momentum is zero.
    double M = 0; double3 P = make_double3(0, 0, 0);
    for (int i = 0; i < NUM_BODIES; i++) {
        M += b.mass[i];
        P.x += b.mass[i] * b.vel[i].x; P.y += b.mass[i] * b.vel[i].y; P.z += b.mass[i] * b.vel[i].z;
    }
    for (int i = 0; i < NUM_BODIES; i++) { b.vel[i].x -= P.x / M; b.vel[i].y -= P.y / M; b.vel[i].z -= P.z / M; }
    b.removedVel = make_double3(P.x / M, P.y / M, P.z / M);
    b.frame0OffsetSec = 0;
    b.source = path;
    return true;
}

bool writeBodyFile(const std::string& path, const BodySet& b, const std::string& note) {
    FILE* f = fopen(path.c_str(), "w");
    if (!f) { printf("Cannot write %s\n", path.c_str()); return false; }
    fprintf(f, "# Space_Sim body data, epoch JD %.9f TDB (%s)\n# %s\n# from %s\n"
               "# index name mass radius spinX spinY spinZ posX posY posZ velX velY velZ\n",
            b.epochJD, calendarTDB(b.epochJD).c_str(), note.c_str(), b.source.c_str());
    static const char* names[NUM_BODIES] = { "Sun", "Mercury", "Venus", "Earth", "Mars", "Jupiter", "Saturn", "Uranus",
        "Neptune", "Moon", "Phobos", "Deimos", "Io", "Europa", "Ganymede", "Callisto", "Titan", "Rhea", "Iapetus",
        "Dione", "Tethys", "Enceladus", "Mimas", "Titania", "Oberon", "Umbriel", "Ariel", "Miranda", "Triton" };
    for (int i = 0; i < NUM_BODIES; i++)
        fprintf(f, "%d %s %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g\n", i, names[i],
                b.mass[i], b.radius[i], b.spin[i].x, b.spin[i].y, b.spin[i].z,
                b.pos[i].x, b.pos[i].y, b.pos[i].z, b.vel[i].x, b.vel[i].y, b.vel[i].z);
    fclose(f);
    return true;
}

std::string bodySidecar(const std::string& ephemerisPath) { return ephemerisPath + ".bodies.txt"; }

bool bodySetForEphemeris(const std::string& ephemerisPath, BodySet& b) {
    std::string side = bodySidecar(ephemerisPath);
    if (std::filesystem::exists(side)) return loadBodyFile(side, b);
    legacyBodySet(b);
    return true;
}

double tdbMinusUtc(double jdTdb) {
    // TAI - UTC steps (JD of the UTC day the new value starts).
    double taiUtc = 32;
    if (jdTdb >= 2453736.5) taiUtc = 33;   // 2006-01-01
    if (jdTdb >= 2454832.5) taiUtc = 34;   // 2009-01-01
    if (jdTdb >= 2456109.5) taiUtc = 35;   // 2012-07-01
    if (jdTdb >= 2457204.5) taiUtc = 36;   // 2015-07-01
    if (jdTdb >= 2457754.5) taiUtc = 37;   // 2017-01-01 (no leap second announced since)
    return taiUtc + 32.184;
}

std::string calendarAll(double jdTdb) {
    double jdUtc = jdTdb - tdbMinusUtc(jdTdb) / 86400.0;
    std::string kst = calendarTDB(jdUtc + 9.0 / 24.0), utc = calendarTDB(jdUtc), tdb = calendarTDB(jdTdb);
    return kst.substr(0, 19) + " KST (" + utc.substr(11, 8) + " UTC, " + tdb.substr(11, 8) + " TDB)";
}

double julianDate(int y, int m, int d) {   // Meeus
    if (m <= 2) { y--; m += 12; }
    const int A = y / 100, B = 2 - A + A / 4;
    return floor(365.25 * (y + 4716)) + floor(30.6001 * (m + 1)) + d + B - 1524.5;
}

std::string calendarTDB(double jd) {
    // Julian date -> Gregorian calendar (Meeus), TDB.
    double z = floor(jd + 0.5), f = jd + 0.5 - z;
    double alpha = floor((z - 1867216.25) / 36524.25);
    double a = z + 1 + alpha - floor(alpha / 4);
    double bb = a + 1524, c = floor((bb - 122.1) / 365.25), d = floor(365.25 * c), e = floor((bb - d) / 30.6001);
    int day = (int)(bb - d - floor(30.6001 * e));
    int month = (int)(e < 14 ? e - 1 : e - 13);
    int year = (int)(month > 2 ? c - 4716 : c - 4715);
    int sec = (int)floor(f * 86400.0 + 0.5);
    if (sec >= 86400) sec = 86399;
    char buf[64];
    snprintf(buf, sizeof(buf), "%04d-%02d-%02d %02d:%02d:%02d TDB", year, month, day, sec / 3600, (sec / 60) % 60, sec % 60);
    return buf;
}

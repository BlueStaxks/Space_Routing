#include "sky.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>

std::vector<FarStar> makeStars(const StarField& f) {
    std::mt19937 rng(f.seed);
    std::uniform_real_distribution<double> u(0, 1);
    std::normal_distribution<double> g(0, 1);
    double ax[3] = { f.discAxis.x, f.discAxis.y, f.discAxis.z }, e1[3], e2[3];
    const double n = sqrt(ax[0] * ax[0] + ax[1] * ax[1] + ax[2] * ax[2]);
    for (double& a : ax) a /= n;
    const int low = fabs(ax[0]) < fabs(ax[1]) ? 0 : 1;      // any axis not along the disc's
    double t[3] = { 0, 0, 0 };
    t[low] = 1;
    e1[0] = ax[1] * t[2] - ax[2] * t[1]; e1[1] = ax[2] * t[0] - ax[0] * t[2]; e1[2] = ax[0] * t[1] - ax[1] * t[0];
    const double m = sqrt(e1[0] * e1[0] + e1[1] * e1[1] + e1[2] * e1[2]);
    for (double& a : e1) a /= m;
    e2[0] = ax[1] * e1[2] - ax[2] * e1[1]; e2[1] = ax[2] * e1[0] - ax[0] * e1[2]; e2[2] = ax[0] * e1[1] - ax[1] * e1[0];

    std::vector<FarStar> out;
    out.reserve(f.count);
    while ((int)out.size() < f.count) {
        double p[3];
        if (u(rng) < f.disc) {      // the disc is thin, and we are inside it, away from its middle
            const double r = f.farthest * sqrt(u(rng)), a = 2 * kPi * u(rng), z = 0.05 * f.farthest * g(rng);
            const double x = r * cos(a) + 0.4 * f.farthest, y = r * sin(a);
            for (int c = 0; c < 3; c++) p[c] = x * e1[c] + y * e2[c] + z * ax[c];
        } else {
            const double r = f.farthest * cbrt(u(rng));
            double q[3] = { g(rng), g(rng), g(rng) };
            const double k = r / sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2]);
            for (int c = 0; c < 3; c++) p[c] = q[c] * k;
        }
        const double d = sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]);
        if (d < f.nearest) continue;
        // Salpeter's law for the masses (0.2 to 20 Suns), and how size and temperature go with the mass
        const double lo = pow(0.2, -1.35), hi = pow(20.0, -1.35);
        const double mass = pow(lo + u(rng) * (hi - lo), -1 / 1.35);
        const double radius = f.sun * pow(mass, 0.8), kelvin = std::min(5772 * pow(mass, 0.5), 30000.0);
        out.push_back({ { (float)(p[0] / d), (float)(p[1] / d), (float)(p[2] / d) }, (float)kelvin, (float)(kPi * radius * radius / (d * d)) });
    }
    return out;
}

// Colour matching functions of the eye: the fit of Wyman, Sloan and Shirley (2013) to the CIE 1931 tables.
static double lobe(double x, double mid, double below, double above) { const double t = (x - mid) / (x < mid ? below : above); return exp(-0.5 * t * t); }

std::vector<float> makeGlowTable() {
    std::vector<double> out(3 * kGlowSteps);
    auto glow = [](double T, double rgb[3]) {
        double X = 0, Y = 0, Z = 0;
        for (double nm = 360; nm <= 830; nm += 1) {
            const double l = nm * 1e-9, B = pow(l * 1e7, -5) / expm1(1.438776877e-2 / (l * T));      // Planck's law
            X += B * (1.056 * lobe(nm, 599.8, 37.9, 31.0) + 0.362 * lobe(nm, 442.0, 16.0, 26.7) - 0.065 * lobe(nm, 501.1, 20.4, 26.2));
            Y += B * (0.821 * lobe(nm, 568.8, 46.9, 40.5) + 0.286 * lobe(nm, 530.9, 16.3, 31.1));
            Z += B * (1.217 * lobe(nm, 437.0, 11.8, 36.0) + 0.681 * lobe(nm, 459.0, 26.0, 13.8));
        }
        rgb[0] = 3.2406 * X - 1.5372 * Y - 0.4986 * Z;
        rgb[1] = -0.9689 * X + 1.8758 * Y + 0.0415 * Z;
        rgb[2] = 0.0557 * X - 0.2040 * Y + 1.0570 * Z;
        return Y;
    };
    double none[3];
    const double sun = glow(5772, none);
    std::vector<float> table(3 * kGlowSteps);
    for (int n = 0; n < kGlowSteps; n++) {
        double rgb[3];
        glow(500 * pow(2.0, n / 64.0), rgb);
        for (int c = 0; c < 3; c++) table[3 * n + c] = (float)std::max(rgb[c] / sun, 0.0);
    }
    return table;
}

SkyPicture loadSky(const std::string& path) {
    SkyPicture s;
    if (path.empty()) return s;
    int channels;
    float* p = stbi_loadf(path.c_str(), &s.width, &s.height, &channels, 3);
    if (!p) { fprintf(stderr, "No sky picture %s (%s): made-up stars instead.\n", path.c_str(), stbi_failure_reason()); return {}; }
    s.light.assign(p, p + 3 * (size_t)s.width * s.height);
    stbi_image_free(p);
    return s;
}

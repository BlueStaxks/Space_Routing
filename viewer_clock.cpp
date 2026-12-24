#include "viewer_clock.h"
#include <algorithm>
#include <cmath>

constexpr int kEarth = 3;
// On Earth's ground at sea level, from Earth's own pull and turning (the IAU's constant L_G, which defines the clocks we use).
constexpr double kEarthGround = 6.969290134e-10;

double Clocks::slowing(int whose, double t, double3 p, double speed2) const {
    const FullEphem E = eph.view();
    double pull = 0;
    for (int j = 0; j < eph.numBodies; j++) {
        double3 q, v;
        if (j == whose) continue;
        fullSample(E, j, t, q, v);
        pull += G_CONST * eph.mass[j] / norm(p - q);
    }
    const double c2 = C_SPEED * C_SPEED;
    const double ground = whose == kOnShip ? 0 : whose == kEarth ? kEarthGround : G_CONST * eph.mass[whose] / radius[whose] / c2;
    return (0.5 * speed2 + pull) / c2 + ground;
}

const Clocks::Table& Clocks::of(int whose) {
    const auto known = tables.find(whose);
    if (known != tables.end()) return known->second;
    Table& T = tables[whose];
    T.t = { begin };
    T.lost = { 0.0 };
    auto add = [&](double t, double slow) {
        T.lost.push_back(T.lost.back() + slow * (t - T.t.back()));
        T.t.push_back(t);
    };
    if (whose == kOnShip) {
        // Along the route line: its points are close enough together near a body (1% of the distance, 60 s in orbit).
        for (const DrawnPath& path : route.paths) {
            if (path.kind != PATH_ROUTE) continue;
            double before = 0;
            for (size_t j = 0; j < path.t.size(); j++) {
                const double at = slowing(whose, path.t[j], path.pos[j], 0);
                if (j > 0 && path.t[j] > T.t.back()) {
                    const double3 v = 1 / (path.t[j] - path.t[j - 1]) * (path.pos[j] - path.pos[j - 1]);
                    add(path.t[j], 0.5 * (before + at) + 0.5 * dot(v, v) / (C_SPEED * C_SPEED));
                }
                before = at;
            }
        }
        return T;
    }
    const FullEphem E = eph.view();
    const double end = (eph.numFrames - 1) * eph.dt, step = 3600;
    auto at = [&](double t) {
        double3 p, v;
        fullSample(E, whose, t, p, v);
        return slowing(whose, t, p, dot(v, v));
    };
    double before = at(begin);
    for (double t = begin; t < end;) {
        t = std::min(t + step, end);
        const double after = at(t);
        add(t, 0.5 * (before + after));
        before = after;
    }
    return T;
}

double Clocks::lost(int whose, double t) {
    const Table& T = of(whose);
    if (t <= T.t.front() || T.t.size() < 2) return 0;
    const size_t j = std::min<size_t>(std::upper_bound(T.t.begin(), T.t.end(), t) - T.t.begin(), T.t.size() - 1);
    return T.lost[j - 1] + (T.lost[j] - T.lost[j - 1]) * (t - T.t[j - 1]) / (T.t[j] - T.t[j - 1]);
}

double Clocks::aheadOfEarth(int whose, double t) {
    return whose == kEarth ? 0 : lost(kEarth, t) - lost(whose, t);
}

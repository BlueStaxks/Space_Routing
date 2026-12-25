#include "viewer_route.h"
#include "route_trip.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <map>

bool ViewerRoute::readInfo(const std::string& file) {
    const std::map<std::string, double*> numbers = {
        { "flightHours", &flightHours }, { "pushMs", &pushMs }, { "middleMs", &middleMs }, { "brakeMs", &brakeMs },
        { "burn1Start", &burn1Start }, { "burn1End", &burn1End }, { "burn2Start", &burn2Start }, { "burn2End", &burn2End },
        { "parkingAltKm", &startLowKm }, { "parkingHighKm", &startHighKm }, { "lunarAltKm", &targetLowKm }, { "targetHighKm", &targetHighKm },
        { "inOrbitT", &inOrbitT }, { "playEndT", &playEndT }, { "parkedDays", &parkedDays },
    };
    const std::map<std::string, int*> integers = { { "from", &from }, { "to", &to }, { "startFrame", &startFrame }, { "verified", &verified } };
    // The pushes and slingshots on the way, one after another.
    const std::map<std::string, std::function<void(double)>> onTheWay = {
        { "wayBurn", [&](double v) { wayBurns.push_back({ (int)v, -1, -1, 0 }); } },
        { "wayBurnStart", [&](double v) { if (!wayBurns.empty()) wayBurns.back().start = v; } },
        { "wayBurnEnd", [&](double v) { if (!wayBurns.empty()) wayBurns.back().end = v; } },
        { "wayBurnMs", [&](double v) { if (!wayBurns.empty()) wayBurns.back().ms = v; } },
        { "slingshot", [&](double v) { slingshots.push_back({ (int)v, -1, 0 }); } },
        { "slingshotTime", [&](double v) { if (!slingshots.empty()) slingshots.back().t = v; } },
        { "slingshotAltKm", [&](double v) { if (!slingshots.empty()) slingshots.back().altKm = v; } },
    };
    FILE* f = fopen(file.c_str(), "r");
    if (!f) return false;
    char key[64];
    double v;
    while (fscanf(f, "%63s %lf", key, &v) == 2) {
        if (auto n = numbers.find(key); n != numbers.end()) *n->second = v;
        else if (auto i = integers.find(key); i != integers.end()) *i->second = (int)v;
        else if (auto w = onTheWay.find(key); w != onTheWay.end()) w->second(v);
    }
    fclose(f);
    return true;
}

bool ViewerRoute::load(const std::string& dir, const Ephemeris& eph) {
    const std::string file = dir + "route.bin";
    if (!std::filesystem::exists(file) || !readInfo(dir + "route_info.txt")) return false;
    auto isBody = [](int b) { return b >= 0 && b < NUM_BODIES; };
    if (!isBody(from) || !isBody(to)) { printf("%s is from one of the old searches for the Moon, Mars or Titan: it cannot be shown any more\n", file.c_str()); return false; }
    if (!readShipFrames(file, ship)) { printf("%s cannot be read: ignoring it\n", file.c_str()); return false; }
    if ((int)ship.size() != eph.numFrames) {
        printf("%s has %zu frames, the ephemeris has %d: ignoring it\n", file.c_str(), ship.size(), eph.numFrames);
        return false;
    }
    paths = readPaths(dir + "route_swarm.bin");
    // The route and its burns always fit: if there are too many paths, some of the other routes are left out.
    for (int i = (int)paths.size() - 1; i >= 0 && (int)paths.size() > kPathSlots; i--)
        if (paths[i].kind == PATH_OTHER) paths.erase(paths.begin() + i);
    loaded = true;
    printf("Route loaded: %s to %s, flight %.2f h, first burn %.1f m/s, last burn %.1f m/s%s\n", kBodyNames[from], kBodyNames[to], flightHours, pushMs, brakeMs,
           verified ? "" : " (check FAILED)");
    return true;
}

std::vector<int> ViewerRoute::stops() const {
    std::vector<int> all{ from, planetOf(from) };
    for (const Slingshot& s : slingshots) all.push_back(s.body);
    all.push_back(planetOf(to)); all.push_back(to);
    all.erase(std::unique(all.begin(), all.end()), all.end());
    return all;
}

bool ViewerRoute::positionAt(double t, double3& p) const {
    for (const DrawnPath& path : paths) {
        const auto& T = path.t;
        if (path.kind != PATH_ROUTE || T.size() < 2 || t < T.front() || t > T.back()) continue;
        const size_t j = std::min<size_t>(std::max<size_t>(std::upper_bound(T.begin(), T.end(), t) - T.begin(), 1), T.size() - 1);
        const double u = (t - T[j - 1]) / std::max(1e-9, T[j] - T[j - 1]);
        p = path.pos[j - 1] + u * (path.pos[j] - path.pos[j - 1]);
        return true;
    }
    return false;
}

// Drawn around a planet or moon, the other routes fade out beyond three of its spheres of influence.
static double fadeRadius(const Ephemeris& eph, int body) {
    if (body <= kSunId) return 0;
    const int parent = parentOf(body);
    return 3 * norm(eph.bodyPos(body, 0) - eph.bodyPos(parent, 0)) * pow(eph.mass[body] / eph.mass[parent], 0.4);
}
// The shader's smoothstep from R to 1.5 R.
static double fadeFactor(double R, double x) {
    if (!(R > 0)) return 1;
    const double u = std::min(1.0, std::max(0.0, (x - R) / (0.5 * R)));
    return 1 - u * u * (3 - 2 * u);
}

PathSet buildPaths(const ViewerRoute& r, const Ephemeris& eph, int body, int prevBody, double now, std::vector<float4>& vertices) {
    const size_t N = (size_t)kPathSlots * kPathPoints;
    const FullEphem E = eph.view();
    const double tMax = (eph.numFrames - 1) * eph.dt;
    auto bodyAt = [&](int j, double t) { double3 p, v; fullSample(E, j, t, p, v); return p; };
    const double3 bodyNow = bodyAt(body, now), prevNow = prevBody >= 0 ? bodyAt(prevBody, now) : bodyNow;
    const double prevFade = fadeRadius(eph, prevBody);

    vertices.assign(3 * N, make_float4(0, 0, 0, 0));
    PathSet s;
    s.t.assign(N, 0.0); s.rel.assign(N, make_double3(0, 0, 0));
    s.body = body;
    s.fadeRadius = (float)fadeRadius(eph, body);
    s.count = std::min((int)r.paths.size(), kPathSlots);
    for (int i = 0; i < s.count; i++) {
        const DrawnPath& path = r.paths[i];
        const float color = path.kind == PATH_ROUTE ? 43.0f : path.kind == PATH_BURN ? 40.0f : 41.0f;   // ids: the line shader in renderer.cpp
        const int stride = std::max(1, ((int)path.pos.size() + kPathPoints - 1) / kPathPoints);
        size_t at = PathSet::slot(i);
        for (size_t j = 0; j < path.pos.size() && s.points[i] < kPathPoints; j += stride, at++, s.points[i]++) {
            const double t = std::min(std::max(path.t[j], 0.0), tMax);
            const double3 rel = path.pos[j] - bodyAt(body, t);
            const SplitVec f(rel);
            vertices[at] = make_float4(f.hi.x, f.hi.y, f.hi.z, color);
            vertices[N + at] = make_float4(f.lo.x, f.lo.y, f.lo.z, 0.0f);
            s.t[at] = t; s.rel[at] = rel;
            if (prevBody >= 0) {
                const double3 prevRel = path.pos[j] - bodyAt(prevBody, t);
                const double3 d = (prevRel + prevNow) - (rel + bodyNow);
                vertices[2 * N + at] = make_float4((float)d.x, (float)d.y, (float)d.z, (float)fadeFactor(prevFade, norm(prevRel)));
            }
            if (path.kind == PATH_ROUTE && (s.routeVerts.empty() || t > s.t[s.routeVerts.back()])) s.routeVerts.push_back((int)at);
        }
        if (path.kind == PATH_ROUTE || path.kind == PATH_BURN) { if (s.routeFirst < 0) s.routeFirst = i; }
        if (path.kind == PATH_ROUTE) s.routeLineEnd = i + 1;
        if (path.kind == PATH_BURN && s.burnFirst < 0) s.burnFirst = i;
    }
    return s;
}

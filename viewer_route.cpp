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
        { "flightHours", &flightHours }, { "pushMs", &pushMs }, { "brakeMs", &brakeMs },
        { "burn1Start", &burn1Start }, { "burn1End", &burn1End }, { "burn2Start", &burn2Start }, { "burn2End", &burn2End },
        { "parkingAltKm", &parkingAltKm }, { "lunarAltKm", &lunarAltKm }, { "parkingHighKm", &parkingHighKm }, { "targetHighKm", &targetHighKm },
        { "middleMs", &middleMs },
        { "swarmInOrbitT", &swarmInOrbitT }, { "designerInOrbitT", &designerInOrbitT },
        { "inOrbitT", &inOrbitT }, { "playEndT", &playEndT }, { "parkedDays", &parkedDays },
    };
    const std::map<std::string, int*> integers = {
        { "startFrame", &startFrame }, { "verified", &verified }, { "gradual", &gradual },
        { "denseRoute", &denseRoute }, { "fromSwarm", &fromSwarm }, { "from", &from }, { "to", &to },
    };
    // The pushes and slingshots on the way: one after another in a route of the general search, one of each (with the
    // names burn3 and pass) in a Titan route.
    WayBurn push{ -1, -1, -1, 0 };
    Slingshot pass{ 3, -1, 0 };
    const std::map<std::string, std::function<void(double)>> onTheWay = {
        { "wayBurn", [&](double v) { wayBurns.push_back({ (int)v, -1, -1, 0 }); } },
        { "wayBurnStart", [&](double v) { if (!wayBurns.empty()) wayBurns.back().start = v; } },
        { "wayBurnEnd", [&](double v) { if (!wayBurns.empty()) wayBurns.back().end = v; } },
        { "wayBurnMs", [&](double v) { if (!wayBurns.empty()) wayBurns.back().ms = v; } },
        { "slingshot", [&](double v) { slingshots.push_back({ (int)v, -1, 0 }); } },
        { "slingshotTime", [&](double v) { if (!slingshots.empty()) slingshots.back().t = v; } },
        { "slingshotAltKm", [&](double v) { if (!slingshots.empty()) slingshots.back().altKm = v; } },
        { "burn3Start", [&](double v) { push.start = v; } }, { "burn3End", [&](double v) { push.end = v; } },
        { "passTime", [&](double v) { pass.t = v; } }, { "passAltKm", [&](double v) { pass.altKm = v; } },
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
    if (push.start >= 0) { push.ms = middleMs; wayBurns.push_back(push); }
    if (pass.t >= 0) slingshots.push_back(pass);
    return true;
}

bool ViewerRoute::load(const std::string& dir, const Ephemeris& eph, const MissionConfig& cfg) {
    const std::string file = dir + "route.bin";
    if (!std::filesystem::exists(file) || !readInfo(dir + "route_info.txt")) return false;
    if (!readShipFrames(file, ship)) { printf("%s cannot be read: ignoring it\n", file.c_str()); return false; }
    if ((int)ship.size() != eph.numFrames) {
        printf("%s has %zu frames, the ephemeris has %d: ignoring it\n", file.c_str(), ship.size(), eph.numFrames);
        return false;
    }
    paths = readPaths(dir + "route_swarm.bin");
    // A Titan route brings its line and its three burns in route_swarm.bin, from the flight's own steps.
    if (!denseRoute) {
        addRouteLine(eph, cfg);
        if (gradual) addBurns(eph.dt);
    }
    // The route and the burns always fit: if the saved swarm paths leave no room for them in the SWARM_SIZE
    // slots, drop fine-tune paths first, then search paths.
    for (int drop : { PATH_FINE_TUNE, PATH_BACKWARD_ZOOM, PATH_FORWARD_ZOOM, PATH_BACKWARD, PATH_FORWARD })
        for (int i = (int)paths.size() - 1; i >= 0 && (int)paths.size() > SWARM_SIZE; i--)
            if (paths[i].kind == drop) paths.erase(paths.begin() + i);
    loaded = true;
    printf("Route loaded: start frame %d, flight %.2f h, push %.1f m/s, brake %.1f m/s%s%s\n", startFrame, flightHours, pushMs, brakeMs,
           gradual ? ", timed burns" : ", instant burns", verified ? "" : " (verify FAILED)");
    return true;
}

std::vector<int> ViewerRoute::stops(const MissionConfig& cfg) const {
    const int start = general() ? from : cfg.earthId, target = general() ? to : cfg.targetId;
    std::vector<int> all{ start, planetOf(start) };
    for (const Slingshot& s : slingshots) all.push_back(s.body);
    all.push_back(planetOf(target)); all.push_back(target);
    all.erase(std::unique(all.begin(), all.end()), all.end());
    return all;
}

// The route line from the stored frames, in pieces that fit a slot (each starts where the last one ended).
void ViewerRoute::addRouteLine(const Ephemeris& eph, const MissionConfig& cfg) {
    const int frames = eph.numFrames;
    DrawnPath line;
    line.kind = PATH_ROUTE;
    auto add = [&](int i, int pieceSize) {
        line.t.push_back(i * eph.dt); line.pos.push_back(ship[i]);
        if ((int)line.t.size() == pieceSize) {
            paths.push_back(line);
            line.t = { line.t.back() }; line.pos = { line.pos.back() };
        }
    };
    if (cfg.targetId == cfg.moonId) {
        // Every 5th frame (50 s of 7-day data), or coarser so that a longer ephemeris fits 14 pieces.
        const int stride = std::max(5, (frames - startFrame) / (14 * (SWARM_POINTS - 1)) + 1);
        for (int i = startFrame; i < frames; i += stride) add(i, SWARM_POINTS);
    } else {
        // Interplanetary: every frame within 50 Mm of Earth or the target (the parking orbit, the push, the
        // brake and the orbit ring), every 5 frames within 1000 Mm, hourly in the cruise; up to a day after the
        // brake (the ring then repeats).
        const double tEnd = (gradual ? burn2End : arrival(eph.dt)) + 86400.0;
        const int last = std::min(frames - 1, (int)(tEnd / eph.dt));
        for (int i = startFrame; i <= last;) {
            add(i, SWARM_POINTS - 8);
            if (i == last) break;
            const double d = std::min(norm(ship[i] - eph.bodyPos(cfg.earthId, i)), norm(ship[i] - eph.bodyPos(cfg.targetId, i)));
            const int step = d < 50 ? 1 : d < 1000 ? 5 : (int)std::max(1.0, 3600.0 / eph.dt);
            i = std::min(i + step, last);
        }
    }
    if (line.t.size() > 1) paths.push_back(line);
}

// The two burns, every frame, in their own colour.
void ViewerRoute::addBurns(double dt) {
    for (auto [from, to] : { std::pair(burn1Start, burn1End), std::pair(burn2Start, burn2End) }) {
        DrawnPath burn;
        burn.kind = PATH_BURN;
        for (int i = std::max(0, (int)floor(from / dt)); i <= (int)ceil(to / dt) && i < (int)ship.size(); i++) {
            burn.t.push_back(i * dt); burn.pos.push_back(ship[i]);
        }
        paths.push_back(std::move(burn));
    }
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

// Interplanetary trip: around a planet or moon, swarm paths fade out beyond three of its spheres of influence.
static double fadeRadius(const ViewerRoute& r, const Ephemeris& eph, const MissionConfig& cfg, int body) {
    if ((!r.general() && cfg.targetId == cfg.moonId) || body <= kSunId) return 0;
    const int parent = parentOf(body);
    return 3 * norm(eph.bodyPos(body, 0) - eph.bodyPos(parent, 0)) * pow(eph.mass[body] / eph.mass[parent], 0.4);
}
// The shader's smoothstep from R to 1.5 R.
static double fadeFactor(double R, double x) {
    if (!(R > 0)) return 1;
    const double u = std::min(1.0, std::max(0.0, (x - R) / (0.5 * R)));
    return 1 - u * u * (3 - 2 * u);
}

PathSet buildPaths(const ViewerRoute& r, const Ephemeris& eph, const MissionConfig& cfg, int body, int prevBody, double now,
                   std::vector<float4>& vertices) {
    static const float colorOf[] = { 41, 42, 43, 40, 44, 45, 46 };   // by PathKind (ids: the line shader in renderer.cpp)
    const size_t N = (size_t)SWARM_SIZE * SWARM_POINTS;
    const FullEphem E = eph.hostFull();
    const double tMax = (eph.numFrames - 1) * eph.dt;
    auto bodyAt = [&](int j, double t) { double3 p, v; fullSample(E, j, t, p, v); return p; };
    const double3 bodyNow = bodyAt(body, now), prevNow = prevBody >= 0 ? bodyAt(prevBody, now) : bodyNow;
    const double prevFade = fadeRadius(r, eph, cfg, prevBody);

    vertices.assign(3 * N, make_float4(0, 0, 0, 0));
    PathSet s;
    s.t.assign(N, 0.0); s.rel.assign(N, make_double3(0, 0, 0));
    s.body = body;
    s.fadeRadius = (float)fadeRadius(r, eph, cfg, body);
    s.count = std::min((int)r.paths.size(), SWARM_SIZE);
    // A backward path of an interplanetary trip that arrives on another day than the route lies along the
    // target's path at its own date: drawn only at full brightness (H). A route that was made shorter after the
    // search can arrive before all of them: then the day nearest to it counts.
    const double day = 86400.0, tRoute = r.arrival(eph.dt);
    auto daysOff = [&](const DrawnPath& p) {
        if (cfg.targetId == cfg.moonId || p.t.empty() || (p.kind != PATH_BACKWARD && p.kind != PATH_BACKWARD_ZOOM)) return -1.0;
        return fabs(std::max(p.t.front(), p.t.back()) - tRoute) / day;
    };
    double nearest = 1e300;
    for (int i = 0; i < s.count; i++) if (const double d = daysOff(r.paths[i]); d >= 0) nearest = std::min(nearest, d);
    const double shown = nearest <= 1 ? 1 : nearest + 1;
    for (int i = 0; i < s.count; i++) {
        const DrawnPath& path = r.paths[i];
        const float color = path.kind >= 0 && path.kind <= PATH_BACKWARD_ZOOM ? colorOf[path.kind] : 40;
        const int stride = std::max(1, ((int)path.pos.size() + SWARM_POINTS - 1) / SWARM_POINTS);
        size_t at = PathSet::slot(i);
        for (size_t j = 0; j < path.pos.size() && s.points[i] < SWARM_POINTS; j += stride, at++, s.points[i]++) {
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
        s.otherArrival[i] = daysOff(path) > shown;

        if (path.kind == PATH_ROUTE || path.kind == PATH_BURN) { if (s.routeFirst < 0) s.routeFirst = i; }
        if (path.kind == PATH_ROUTE) s.routeLineEnd = i + 1;
        if (path.kind == PATH_BURN && s.burnFirst < 0) s.burnFirst = i;
        if (path.kind == PATH_FINE_TUNE) { if (s.fineFirst < 0) s.fineFirst = i; s.fineEnd = i + 1; }
    }
    return s;
}

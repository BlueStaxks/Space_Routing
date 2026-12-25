#include "route_timetable.h"
#include "parallel.h"
#include "two_body.h"
#include <algorithm>
#include <cmath>

namespace {

constexpr double kDay = 86400;
constexpr float kFar = 1e9f;
constexpr int kLoopYears = 3, kSides = 16;                 // the longest loop; the directions tried on the circle of its ways out
constexpr int kMostTurns = 2;                              // whole turns around the Sun in one leg
constexpr int kWays = 3;                                   // the most of TimetableTrip::ways

// One planet and its dates. A year of it is a whole number of steps, so that a loop ends on a date as well.
struct Station {
    int planet = 0;
    double step = 0;
    int count = 0, year = 0;                               // dates; steps a year (0: too long for a loop)
    std::vector<double3> r, v;
    double mu = 0, low = 0;
    bool pass = false;
    int node = 0;                                          // of its first date, among those of all planets that give a slingshot
};
// All legs of one kind from one planet to another: those from its date i on are the arcs first[i] to first[i + 1] - 1.
struct Pair {
    int a = 0, b = 0;                                      // stations
    LegKind kind = kArc;                                   // (kLoop only from the start: the others are not arcs, see addLoops)
    double lo = 0, hi = 0;                                 // how long they take, s
    std::vector<size_t> first;
    int dates() const { return (int)first.size() - 1; }
};
// The speeds from the planets at both ends, and how far off they can be because the dates are only so good. Mm/s. j: the date
// at its end.
struct Arc { float ox, oy, oz, ix, iy, iz, w, u, wOff, uOff; int j; };
// How the cheapest flight comes onto an arc: the arc before it (or from the start: -1 - the way), and the loops between them.
constexpr int kStart = -1;
struct Before { int arc = kStart; unsigned char n1 = 0, n2 = 0; };
// The cheapest flight on an arc, after so many slingshots.
struct Step { int arc; float cost; Before before; };
// A flight that comes to a planet: its speed from it, what it can turn at the lowest pass, and its speed there.
struct Coming { float x, y, z, u, turn, fast, cost, off; Before before; };

class Table {
public:
    explicit Table(const TimetableTrip& t) : T(t) {
        most = fmin(T.latest, T.leaveTo + T.longest);
        for (int p : T.passes) station(p, true);
        from = station(T.from, false); to = station(T.to, false);
        for (Station& s : stations) fill(s);
        for (int a = 0; a < (int)stations.size(); a++) for (int b = 0; b < (int)stations.size(); b++) {
            const Station &A = stations[a], &B = stations[b];
            if (!((A.pass || a == from) && (B.pass || b == to) && T.follows(A.planet, B.planet))) continue;
            addPair(a, b, kArc);
            for (int k = 2; k < 2 * kMostTurns + 2; k++) addPair(a, b, (LegKind)k);
        }
        if (stations[from].pass && stations[from].year) addPair(from, from, kLoop);
        // What the target takes at least is not left for the way there.
        rest = kFar;
        for (int way = 0; way < T.ways[1]; way++) { endCost[way].assign(arcs.size(), kFar); endTime[way].assign(arcs.size(), 0); }
        for (const Pair& p : pairs) if (p.b == to && p.kind != kLoop) {
            const size_t begin = p.first.front(), end = p.first.back();
            parallelBlocks(end - begin, 256, [&](size_t i0, size_t i1) {
                for (size_t k = begin + i0; k < begin + i1; k++) {
                    const Arc& A = arcs[k];
                    const double3 w = { -A.ix, -A.iy, -A.iz };
                    for (int way = 0; way < T.ways[1]; way++) {
                        double time = 0;
                        endCost[way][k] = fmaxf(0, (float)T.burn(true, date(to, A.j), w, way, time) - 0.5f * A.uOff);
                        endTime[way][k] = (float)time;
                    }
                }
            });
            for (int way = 0; way < T.ways[1]; way++) for (size_t k = begin; k < end; k++) rest = fminf(rest, endCost[way][k]);
        }
        limit = (float)(T.fuel + kOver) - rest;
        search();
    }
    std::vector<TimetableRoute> best(int count, int each) const;

private:
    static constexpr double kOver = 1.2e-3;                // a draft may take this much too much, Mm/s
    static constexpr float kOff = 0.35f, kMostOff = 0.6e-3f;   // so much of what the dates can be off is taken off every push, up to that
    const TimetableTrip& T;
    std::vector<Station> stations;
    std::vector<Pair> pairs;
    std::vector<Arc> arcs;
    std::vector<float> endCost[kWays], endTime[kWays];     // of the last arcs, by the way from the target's planet to the target
    std::vector<std::vector<std::vector<Step>>> came;      // by slingshots so far, then by planet and date: the flights that come there
    std::vector<std::vector<Step>> last;                   // by slingshots so far: the flights that come to the target
    int from = 0, to = 0;
    double most = 0;
    float rest = 0, limit = 0;

    double date(int s, int i) const { return T.leaveFrom + i * stations[s].step; }

    int station(int planet, bool pass) {
        for (int s = 0; s < (int)stations.size(); s++) if (stations[s].planet == planet) { stations[s].pass = stations[s].pass || pass; return s; }
        Station s; s.planet = planet; s.pass = pass;
        stations.push_back(s);
        return (int)stations.size() - 1;
    }
    void fill(Station& s) {
        const double year = T.period(s.planet);
        // Mercury needs a date every day and a half, Venus every 3 days, Earth every 4, Mars every 6, Jupiter every 17.
        const double steps[] = { 0, 1.5, 3, 4, 6, 17, 34, 50, 60 };
        s.year = (int)lround(year / (steps[s.planet] * kDay)); s.step = year / s.year;
        if (s.planet > 4) s.year = 0;                      // (no time for loops there)
        s.mu = T.gm(s.planet); s.low = T.lowest(s.planet);
        // To the last date from which the target can still be reached. An inner planet is left for an outer one within seven years
        // after the departure window.
        double end = most, a, b;
        if (s.planet != T.to && T.times(s.planet, T.to, kArc, a, b)) end -= a;
        if (T.to > 4 && s.planet <= 4) end = fmin(end, T.leaveTo + 7 * 365.25 * kDay);
        if (!s.pass && s.planet == T.from) end = fmin(end, T.leaveTo + T.lateStart);
        s.count = std::max(1, (int)floor((end - T.leaveFrom) / s.step) + 1);
        s.r.resize(s.count); s.v.resize(s.count);
        for (int i = 0; i < s.count; i++) T.at(s.planet, fmin(T.latest, T.leaveFrom + i * s.step), s.r[i], s.v[i]);
    }
    void addPair(int a, int b, LegKind kind) {
        const Station &A = stations[a], &B = stations[b];
        Pair p; p.a = a; p.b = b; p.kind = kind;
        if (kind == kLoop) { p.lo = 0.7 * A.year * A.step; p.hi = (kLoopYears + 0.35) * A.year * A.step; }
        else if (!T.times(A.planet, B.planet, kind, p.lo, p.hi)) return;
        const int per = (int)floor((p.hi - p.lo) / B.step) + 1;
        const int dates = kind == kLoop || !A.pass ? std::min(A.count, (int)floor((T.leaveTo + T.lateStart - T.leaveFrom) / A.step) + 1) : A.count;
        auto firstDate = [&](int i) { return (int)ceil((i * A.step + p.lo) / B.step - 1e-9); };
        // First all of them side by side, `per` from each date on.
        std::vector<Arc> all((size_t)dates * per);
        const double year = T.period(A.planet);
        parallelBlocks(dates, 4, [&](size_t begin, size_t end) {
            for (size_t i = begin; i < end; i++) for (int e = 0; e < per; e++) {
                Arc& arc = all[i * per + e];
                arc.w = arc.u = kFar; arc.wOff = arc.uOff = 0;
                const int j = arc.j = firstDate((int)i) + e;
                if (j >= B.count) continue;
                const double time = j * B.step - i * A.step;
                double3 out, in;
                if (kind == kLoop) {
                    const double push = T.loop(date(a, (int)i), time, out, in);
                    if (!(push >= 0)) continue;
                    arc.wOff = (float)push;                // (here: what the loop itself costs)
                } else {
                    // Back to the same planet after a whole number of its years: that is a loop, not an arc.
                    if (a == b && fabs(time / year - ::round(time / year)) < 0.07) continue;
                    double3 u1, u2;
                    if (!LambertArc::solve(A.r[i], B.r[j], time, T.muSun, T.pole, u1, u2, kind)) continue;
                    out = u1 - A.v[i]; in = u2 - B.v[j];
                }
                arc.ox = (float)out.x; arc.oy = (float)out.y; arc.oz = (float)out.z; arc.ix = (float)in.x; arc.iy = (float)in.y; arc.iz = (float)in.z;
                arc.w = (float)norm(out); arc.u = (float)norm(in);
            }
        });
        // How much half a step more or less at both ends changes the speeds there.
        if (kind != kLoop) parallelBlocks(dates, 8, [&](size_t begin, size_t end) {
            for (size_t i = begin; i < end; i++) for (int e = 0; e < per; e++) {
                Arc& arc = all[i * per + e];
                if (!(arc.u < kFar)) continue;
                auto other = [&](int di, int dj) -> const Arc* {
                    const int k = (int)i + di;
                    if (k < 0 || k >= dates) return nullptr;
                    const int f = arc.j + dj - all[(size_t)k * per].j;
                    if (f < 0 || f >= per) return nullptr;
                    const Arc& o = all[(size_t)k * per + f];
                    return o.u < kFar ? &o : nullptr;
                };
                float w = 0, u = 0;
                for (int end : { 0, 1 }) {
                    const Arc *x = end ? other(0, -1) : other(-1, 0), *y = end ? other(0, 1) : other(1, 0);
                    if (x && y) { w += 0.25f * fabsf(y->w - x->w); u += 0.25f * fabsf(y->u - x->u); }
                    else if (x || y) { const Arc* z = x ? x : y; w += 0.5f * fabsf(z->w - arc.w); u += 0.5f * fabsf(z->u - arc.u); }
                }
                arc.wOff = fminf(w, kMostOff); arc.uOff = fminf(u, kMostOff);
            }
        });
        // Then without those that do not exist or are of no use.
        auto good = [&](const Arc& arc) { return arc.u < kFar; };
        p.first.assign(dates + 1, arcs.size());
        for (int i = 0; i < dates; i++) p.first[i + 1] = p.first[i] + std::count_if(&all[(size_t)i * per], &all[(size_t)i * per] + per, good);
        arcs.resize(p.first.back());
        parallelBlocks(dates, 16, [&](size_t begin, size_t end) {
            for (size_t i = begin; i < end; i++) std::copy_if(&all[i * per], &all[i * per] + per, arcs.data() + p.first[i], good);
        });
        pairs.push_back(std::move(p));
    }

    // The most that a slingshot turns a flight that is this fast far away, half of it; and its speed at the lowest pass.
    static float halfTurn(const Station& s, float u) { return asinf(1 / (1 + (float)(s.low / s.mu) * u * u)); }
    static float fastAt(const Station& s, float u) { return sqrtf(u * u + (float)(2 * s.mu / s.low)); }
    // The push that joins two speeds u and w (from the planet) with this angle between them, as RoutePlanner's swing().
    static float swing(const Station& s, float u, float turnU, float fastU, float w, float turnW, float fastW, float angle) {
        const float most = turnU + turnW;
        if (angle <= most) {
            const float mean = 0.5f * (u * u + w * w), mu = (float)s.mu, low = (float)s.low;
            const float close = fmaxf(low, fminf(60 * low, mu / mean * (1 / sinf(fmaxf(1e-3f, 0.5f * angle)) - 1)));
            return fabsf(sqrtf(w * w + 2 * mu / close) - sqrtf(u * u + 2 * mu / close));
        }
        const float a = fabsf(fastW - fastU) + 2 * w * sinf(0.5f * (angle - most));
        const float b = sqrtf(fmaxf(0, u * u + w * w - 2 * u * w * cosf(fmaxf(0, angle - 2 * turnU))));
        return fminf(a, b);
    }
    static float angleOf(float cosine) { return acosf(fmaxf(-1, fminf(1, cosine))); }

    // The ways out of a planet into an orbit that comes back after n of its years, for a flight that is this fast far away from
    // it: a circle around the planet's own velocity.
    struct Circle { bool any = false; float speed = 0; double3 at[kSides]; };
    Circle circle(const Station& S, int j, int n, float u) const {
        Circle c;
        const double year = S.year * S.step, a = cbrt(T.muSun * pow(n * year / (2 * kPi), 2)), V = norm(S.v[j]), v2 = T.muSun * (2 / norm(S.r[j]) - 1 / a);
        if (!(v2 > 0)) return c;
        const double v = sqrt(v2), w = fmax((double)u, fabs(v - V)), k = fmax(-1.0, fmin(1.0, (v2 - V * V - w * w) / (2 * V * w)));
        const double3 ahead = unit(S.v[j]), up = unit(cross(S.r[j], S.v[j])), side = cross(up, ahead);
        c.any = true; c.speed = (float)w;
        for (int i = 0; i < kSides; i++) { const double q = 2 * kPi * i / kSides; c.at[i] = w * (k * ahead + sqrt(1 - k * k) * (cos(q) * side + sin(q) * up)); }
        return c;
    }
    // Those flights once around in a loop of n years, seen when they are back. Of all that go the same way at about the same
    // speed the cheapest is enough.
    void addLoops(const Station& S, int back, int n, const std::vector<Coming>& all, std::vector<Coming>& out, bool second) const {
        constexpr int kSpeeds = 300; constexpr float kSpeedStep = 0.1e-3f;
        std::vector<int> place(kSpeeds * kSides, -1);      // in `out`
        for (const Coming& c : all) {
            const Circle C = circle(S, back, n, c.u);
            const int bin = (int)(C.speed / kSpeedStep);
            if (!C.any || bin >= kSpeeds) continue;
            const float turn = halfTurn(S, C.speed), fast = fastAt(S, C.speed), least = c.cost + fmaxf(0, fabsf(fast - c.fast) - c.off);
            if (least >= limit) continue;
            for (int i = 0; i < kSides; i++) {
                int& at = place[bin * kSides + i];
                const float most = at < 0 ? limit : out[at].cost;
                if (least >= most) continue;
                const double3& w = C.at[i];
                const float x = (float)w.x, y = (float)w.y, z = (float)w.z;
                const float push = swing(S, c.u, c.turn, c.fast, C.speed, turn, fast, angleOf((c.x * x + c.y * y + c.z * z) / (c.u * C.speed)));
                const float sum = c.cost + fmaxf(0, push - c.off);
                if (!(sum < most)) continue;
                if (at < 0) { at = (int)out.size(); out.emplace_back(); }
                Before b = c.before;
                (second ? b.n2 : b.n1) = (unsigned char)n;
                out[at] = { x, y, z, C.speed, turn, fast, sum, 0, b };
            }
        }
    }

    void search() {
        // The planets' dates, and which arcs end there.
        struct Node { int s, j; };
        std::vector<Node> nodes;
        for (int s = 0; s < (int)stations.size(); s++) { stations[s].node = (int)nodes.size(); if (stations[s].pass) for (int j = 0; j < stations[s].count; j++) nodes.push_back({ s, j }); }
        std::vector<size_t> into(nodes.size() + 1, 0);
        for (const Pair& p : pairs) if (stations[p.b].pass) for (size_t k = p.first.front(); k < p.first.back(); k++) into[stations[p.b].node + arcs[k].j + 1]++;
        for (size_t k = 0; k < nodes.size(); k++) into[k + 1] += into[k];
        std::vector<int> arriving(into.back());
        { std::vector<size_t> at = into; for (const Pair& p : pairs) if (stations[p.b].pass) for (size_t k = p.first.front(); k < p.first.back(); k++) arriving[at[stations[p.b].node + arcs[k].j]++] = (int)k; }

        // Slingshot by slingshot: the cheapest flight on every arc.
        std::vector<float> cost(arcs.size());
        std::vector<Before> before(arcs.size());
        came.resize(T.most); last.resize(T.most + 1);
        std::vector<std::vector<std::vector<Coming>>> real(T.most);   // the same as `came`
        const auto cheaper = [](const Coming& a, const Coming& b) { return a.cost < b.cost; };
        for (int shots = 0; shots <= T.most; shots++) {
            std::fill(cost.begin(), cost.end(), kFar);
            // From the start.
            for (int way = shots; way < (shots == 0 ? 1 : shots == 1 ? T.ways[0] : 0); way++) for (const Pair& p : pairs) if (p.a == from) {
                const int dates = std::min(p.dates(), (int)floor((T.leaveTo + (way > 1 ? T.lateStart : 0) - T.leaveFrom) / stations[from].step) + 1);
                parallelBlocks(dates, 4, [&](size_t begin, size_t end) {
                    for (size_t i = begin; i < end; i++) for (size_t k = p.first[i]; k < p.first[i + 1]; k++) {
                        const Arc& A = arcs[k];
                        const double t = date(from, (int)i);
                        double time = 0;
                        const float c = (float)T.burn(false, t, { A.ox, A.oy, A.oz }, way, time) + (p.kind == kLoop ? A.wOff : -0.5f * kOff * A.wOff);
                        if (time > 0 && (t - time < T.leaveFrom || t - time > T.leaveTo)) continue;
                        if (c < fminf(limit, cost[k])) { cost[k] = c; before[k] = Before{}; before[k].arc = kStart - way; }
                    }
                });
            }
            // From the arcs and loops before.
            if (shots > 0) parallelBlocks(nodes.size(), 4, [&](size_t begin, size_t end) {
                for (size_t node = begin; node < end; node++) {
                    const auto [s, j] = nodes[node];
                    const Station& S = stations[s];
                    std::vector<Coming> list = real[shots - 1][node];
                    if (S.year) for (int n = 1; n <= kLoopYears; n++) {
                        const int back = j - n * S.year;
                        if (back < 0) break;
                        if (shots >= 2) addLoops(S, back, n, real[shots - 2][S.node + back], list, false);
                        if (shots >= 3) for (int m = 1; n + m <= kLoopYears + 1; m++) {
                            const int start = back - m * S.year;
                            if (start < 0) break;
                            std::vector<Coming> once;
                            addLoops(S, start, m, real[shots - 3][S.node + start], once, false);
                            std::sort(once.begin(), once.end(), cheaper);
                            if (once.size() > 200) once.resize(200);
                            addLoops(S, back, n, once, list, true);
                        }
                    }
                    if (list.empty()) continue;
                    std::sort(list.begin(), list.end(), cheaper);
                    for (const Pair& p : pairs) {
                        if (p.a != s || p.kind == kLoop || j >= p.dates() || (shots == T.most && p.b != to)) continue;
                        for (size_t o = p.first[j]; o < p.first[j + 1]; o++) {
                            const Arc& A = arcs[o];
                            const float turn = halfTurn(S, A.w), fast = fastAt(S, A.w), off = kOff * A.wOff;
                            float least = fminf(limit, cost[o]);
                            const Coming* by = nullptr;
                            for (const Coming& c : list) {
                                if (c.cost >= least) break;
                                const float room = least - c.cost + c.off + off;
                                if (fabsf(fast - c.fast) >= room) continue;
                                const float push = swing(S, c.u, c.turn, c.fast, A.w, turn, fast, angleOf((c.x * A.ox + c.y * A.oy + c.z * A.oz) / (c.u * A.w)));
                                if (push < room) { least = c.cost + fmaxf(0, push - c.off - off); by = &c; }
                            }
                            if (by) { cost[o] = least; before[o] = by->before; }
                        }
                    }
                }
            });
            for (const Pair& p : pairs) if (p.b == to && p.kind != kLoop) for (size_t k = p.first.front(); k < p.first.back(); k++) if (cost[k] < limit) last[shots].push_back({ (int)k, cost[k], before[k] });
            if (shots == T.most) break;
            came[shots].resize(nodes.size()); real[shots].resize(nodes.size());
            parallelBlocks(nodes.size(), 16, [&](size_t begin, size_t end) {
                for (size_t node = begin; node < end; node++) {
                    const Station& S = stations[nodes[node].s];
                    for (size_t i = into[node]; i < into[node + 1]; i++) {
                        const int k = arriving[i];
                        if (!(cost[k] < limit)) continue;
                        const Arc& A = arcs[k];
                        came[shots][node].push_back({ k, cost[k], before[k] });
                        real[shots][node].push_back({ A.ix, A.iy, A.iz, A.u, halfTurn(S, A.u), fastAt(S, A.u), cost[k], kOff * A.uOff, { k, 0, 0 } });
                    }
                }
            });
        }
    }
};

std::vector<TimetableRoute> Table::best(int count, int each) const {
    struct End { float score, over; const Step* step; short shots, way; };
    std::vector<End> ends;
    for (int shots = 0; shots <= T.most; shots++) for (const Step& s : last[shots]) for (int way = 0; way < T.ways[1]; way++) {
        if (shots + (way > 0) < T.least || shots + (way > 0) > T.most) continue;
        const float all = s.cost + endCost[way][s.arc], over = fmaxf(0, all - (float)T.fuel);
        if (over < kOver) ends.push_back({ T.leastFuel ? all : (float)((arcs[s.arc].j * stations[to].step + endTime[way][s.arc]) * (1 + 300 * over)), over, &s, (short)shots, (short)way });
    }
    std::sort(ends.begin(), ends.end(), [](const End& a, const End& b) { return a.score < b.score; });
    auto pairOf = [&](size_t arc) -> const Pair& { size_t q = pairs.size() - 1; while (pairs[q].first.front() > arc) q--; return pairs[q]; };
    // Two routes of one order are the same draft if they are at every planet at about the same time.
    std::vector<TimetableRoute> out, more;                 // more: what is too many of one order, for the places that are left
    auto room = [&](int planet) { return fmin(125 * kDay, fmax(6 * kDay, 0.07 * T.period(planet))); };
    for (const End& E : ends) {
        if ((int)out.size() >= count) break;
        // Back from the last arc to the start.
        TimetableRoute r;
        r.over = E.over; r.ways[1] = E.way;
        std::vector<int> planets{ T.to }; std::vector<double> t; std::vector<LegKind> kinds;   // from the target on; kinds: of the leg before each
        Step step = *E.step;
        for (int shots = E.shots;;) {
            const Pair& p = pairOf(step.arc);
            const int i = (int)(std::upper_bound(p.first.begin(), p.first.end(), (size_t)step.arc) - p.first.begin()) - 1;
            t.push_back(date(p.b, arcs[step.arc].j));
            kinds.push_back(p.kind);
            planets.push_back(stations[p.a].planet);
            double at = date(p.a, i);
            const Before b = step.before;
            if (b.arc < 0) { t.push_back(at); r.ways[0] = kStart - b.arc; break; }
            int node = stations[p.a].node + i;
            for (int n : { (int)b.n2, (int)b.n1 }) if (n) {
                t.push_back(at); kinds.push_back(kLoop); planets.push_back(stations[p.a].planet);
                at -= n * stations[p.a].year * stations[p.a].step; node -= n * stations[p.a].year;
                shots--;
            }
            shots--;
            for (const Step& s : came[shots][node]) if (s.arc == b.arc) { step = s; break; }
        }
        std::reverse(planets.begin(), planets.end()); std::reverse(t.begin(), t.end()); std::reverse(kinds.begin(), kinds.end());
        if (t.back() - t.front() > T.longest) continue;
        int same = 0; bool near = false;
        for (const std::vector<TimetableRoute>* list : { &out, &more }) for (const TimetableRoute& o : *list) {
            if (o.planets != planets || o.ways[0] != r.ways[0] || o.ways[1] != r.ways[1]) continue;
            same++;
            bool all = o.kinds == kinds;
            for (size_t k = 0; all && k < t.size(); k++) all = fabs(t[k] - o.t[k]) < room(planets[k]);
            near = near || all;
        }
        if (near || (same >= each && (int)more.size() >= count)) continue;
        r.planets = planets; r.t = t; r.kinds = kinds;
        (same < each ? out : more).push_back(r);
    }
    for (const TimetableRoute& r : more) if ((int)out.size() < count) out.push_back(r);
    return out;
}

}  // namespace

std::vector<TimetableRoute> timetableRoutes(const TimetableTrip& trip, int count, int each) { return Table(trip).best(count, each); }

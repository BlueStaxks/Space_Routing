// --titan-swarm: unaimed swarms for the Earth-loop Titan route. The route designer gives only the sequence
// and the dates; the swarms sample every direction:
//   A  forward from the parking orbit: departure day t0 +-3 d, the departure v-inf direction over the whole
//      sphere, its size over the push range, the parking plane's turn about it; recorded at td
//   B  Earth-pass closest points: pass day t2 +-3 d, closest-point direction over the whole sphere, pass plane
//      through 360 deg, altitude 300 km to 20,000 km, speed over the whole hyperbolic range; flown backward to
//      td and forward to tm
//   C  closest points on the circular Titan orbit: arrival day tA +-3 d, direction over the whole sphere, plane
//      through 360 deg, speed from circular to circular + the brake limit; flown backward to tm
// Matching: A-B at td by position (the velocity jump is the middle push, at most its limit), B-C at tm by
// position and velocity (x 1e5 s). Zoom levels then resample a smaller box around each of the best triples.
// Flown on the GPU in a reduced gravity set with a coarse step (eta 0.012); the chain closer then works with
// every body.
#include "titan_chain.h"
#include "globals.h"
#include "parallel.h"
#include "solve.h"
#include "titan_swarm_gpu.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>

namespace titan {
namespace {

constexpr double kDay = 86400.0;
// The gap between B and a partner (Mm) that has a middle push above its limit grows by 1e7 s x the excess.
constexpr double kJumpWeight = 1e7;

// Test switches (environment): sizes of the coarse grids and of the search, CPU flights, stop before the closer.
int envInt(const char* name, int normally) { const char* v = getenv(name); return v ? atoi(v) : normally; }

// One path of a swarm. Knobs k: A {t0, lon, lat, vinf, turn}, B {t2, lon, lat, chi, rp, vp}, C {tA, lon, lat, chi, vp}.
struct SwarmPath {
    double k[6] = {};
    St at1{}, at2{};      // A: at td. B: at td and at tm. C: at tm
    bool ok = false;
};
using Swarm = std::vector<SwarmPath>;
constexpr int kKnobsA = 5, kKnobsB = 6, kKnobsC = 5;
constexpr int kBoxA = 243, kBoxB = 729, kBoxC = 243;   // 3 samples per knob

// B's best partners: the A closest at td and the C closest at tm.
struct Triple {
    int b = -1, a = -1, c = -1;
    double gA = 1e300, dvA = 0, gC = 1e300, score = 1e300;   // gaps (Mm), velocity jump at td (Mm/s)
};

// The whole search: grids, flights, matching, zoom levels, converged triples.
class SwarmSearch {
public:
    SwarmSearch(const World& w, const BodySet& bodies, const DesignerSeed& sd, const TitanParams& tp, const std::string& outDir);
    bool run();                                        // false: a flight failed or nothing matched at all
    void saveViewerPaths() const;
    void writeStarts() const;
    int candidates() const { return (int)converged.size(); }
    TitanStart start(int i) const;

private:
    struct Candidate { SwarmPath a, b, c; Triple t; };
    // A box of samples around one triple: its centre and the knob spacings.
    struct Box { SwarmPath cA, cB, cC; double sA[kKnobsA], sB[kKnobsB], sC[kKnobsC]; };
    struct Counts { int okA = 0, okB = 0, okC = 0; double seconds = 0; };

    const World& w;
    const std::string outDir;
    Chain C;
    double earthR, circularT, escapeT;                 // Earth radius; circular and escape speed at the Titan orbit
    double midMax, brakeMax, passMin, vinfLo, vinfHi;  // limits, Mm and Mm/s; A's v-inf range
    double3 saturnAtTm;
    double radius[32] = {};
    bool useGpu = false;
    double eta = 0.012, hMax = 10240;
    long long maxSteps = 400000;

    Swarm A, B, Cs;
    double spA[kKnobsA], spB[kKnobsB], spC[kKnobsC];   // knob spacings of the coarse grids
    std::vector<Candidate> converged;
    Candidate best;                                    // the best triple of all levels
    Swarm keepA[2], keepB[2], keepC[2];                // for the viewer: coarse level, last zoom level
    FILE* levels = nullptr;
    std::chrono::steady_clock::time_point clock0 = std::chrono::steady_clock::now();

    double seconds() const { return std::chrono::duration<double>(std::chrono::steady_clock::now() - clock0).count(); }
    double vinfOf(double push) const {
        const double vp = sqrt(C.muE / C.parkR) + push;
        return sqrt(fmax(0.0, vp * vp - 2 * C.muE / C.parkR));
    }
    St startA(const SwarmPath& p) const {
        Chain c = C; c.t0 = p.k[0];
        const double3 u = dirOf(p.k[1], p.k[2]);
        double x[13] = {}; x[0] = p.k[3] * u.x; x[1] = p.k[3] * u.y; x[2] = p.k[3] * u.z; x[3] = p.k[4];
        return c.departure(x, nullptr);
    }
    St startB(const SwarmPath& p) const { return C.periapsis(kEarth, p.k[0], p.k[1], p.k[2], p.k[3], p.k[4], p.k[5]); }
    St startC(const SwarmPath& p) const { return C.periapsis(kTitan, p.k[0], p.k[1], p.k[2], p.k[3], C.rTitanOrbit, p.k[4]); }
    double jumpExcess(double dv) const { return kJumpWeight * fmax(0.0, dv - midMax); }

    void coarseGrids(const TitanParams& tp);
    bool flyAll(Counts& n);
    std::vector<Triple> matchCoarse() const;
    Triple matchBox(int box) const;
    void clamp(Box& b) const { clampA(b.cA); clampB(b.cB); clampC(b.cC); }
    void clampA(SwarmPath& p) const { p.k[3] = fmax(vinfLo, fmin(vinfHi, p.k[3])); }
    void clampB(SwarmPath& p) const { p.k[4] = fmax(earthR + passMin, p.k[4]); p.k[5] = fmax(p.k[5], sqrt(2 * C.muE / p.k[4]) * 1.00001); }
    void clampC(SwarmPath& p) const { p.k[4] = fmax(escapeT * 1.0001, fmin(circularT + brakeMax, p.k[4])); }
    bool nextBox(int box, const Box& k, Box& next) const;
    void noteConverged(const std::vector<Triple>& found);
    void report(int level, const Counts& n, const std::vector<Triple>& all, const Triple& t);
    void keepForViewer(int slot);
};

// n directions (lon, lat), nearly even over the sphere.
std::vector<std::pair<double, double>> sphere(int n) {
    std::vector<std::pair<double, double>> out;
    const double golden = kPi * (3 - sqrt(5.0));
    for (int i = 0; i < n; i++) {
        double y = 1 - (i + 0.5) * 2.0 / n;
        out.push_back({ fmod(i * golden, 2 * kPi), asin(y) });
    }
    return out;
}

SwarmSearch::SwarmSearch(const World& w, const BodySet& bodies, const DesignerSeed& sd, const TitanParams& tp, const std::string& outDir)
    : w(w), outDir(outDir) {
    C.setOrbits(w, bodies, tp);
    C.t0 = w.timeOf(sd.jdLeave); C.td = w.timeOf(sd.jdMiddle); C.t2 = w.timeOf(sd.jdPass); C.tA = w.timeOf(sd.jdArrive);
    C.tm = 0.5 * (C.t2 + C.tA);
    for (int j = 0; j < NUM_BODIES; j++) radius[j] = bodies.radius[j];
    earthR = bodies.radius[kEarth];
    circularT = sqrt(C.muT / C.rTitanOrbit); escapeT = sqrt(2 * C.muT / C.rTitanOrbit);
    midMax = tp.middleKms * 1e-3; brakeMax = tp.brakeKms * 1e-3; passMin = tp.passMinKm * 1e-3;
    saturnAtTm = C.body(kSaturn, C.tm).r;
    coarseGrids(tp);
}

void SwarmSearch::coarseGrids(const TitanParams& tp) {
    const double pushLo = 3.3e-3, pushHi = tp.pushKms * 1e-3;
    vinfLo = vinfOf(pushLo); vinfHi = vinfOf(pushHi);
    {
        const int nT = 7, nDir = envInt("TS_A_DIR", 600), nV = 6, nTurn = 2;
        const auto dirs = sphere(nDir);
        for (int it = 0; it < nT; it++) for (auto& d : dirs) for (int iv = 0; iv < nV; iv++) for (int iu = 0; iu < nTurn; iu++) {
            SwarmPath p; p.k[0] = C.t0 + (it - nT / 2) * kDay; p.k[1] = d.first; p.k[2] = d.second;
            p.k[3] = vinfOf(pushLo + (pushHi - pushLo) * (iv + 0.5) / nV); p.k[4] = iu * kPi;
            A.push_back(p);
        }
        spA[0] = kDay; spA[1] = spA[2] = sqrt(4 * kPi / nDir); spA[3] = (vinfHi - vinfLo) / nV; spA[4] = kPi;
    }
    {
        const int nT = 5, nDir = envInt("TS_B_DIR", 150), nChi = 8, nV = 5;   // v-inf 2 .. 20 km/s
        const double alts[] = { 0.3, 1.5, 6.0, 20.0 };   // Mm above the surface
        const auto dirs = sphere(nDir);
        for (int it = 0; it < nT; it++) for (auto& d : dirs) for (int ic = 0; ic < nChi; ic++) for (double al : alts) for (int iv = 0; iv < nV; iv++) {
            SwarmPath p; const double rp = earthR + al, vinf = (2.0 + 18.0 * (iv + 0.5) / nV) * 1e-3;
            p.k[0] = C.t2 + (it - nT / 2) * 1.5 * kDay; p.k[1] = d.first; p.k[2] = d.second; p.k[3] = ic * 2 * kPi / nChi;
            p.k[4] = rp; p.k[5] = sqrt(vinf * vinf + 2 * C.muE / rp);
            B.push_back(p);
        }
        spB[0] = 1.5 * kDay; spB[1] = spB[2] = sqrt(4 * kPi / nDir); spB[3] = 2 * kPi / nChi; spB[4] = 3.0; spB[5] = 3.6e-3;
    }
    {
        const int nT = 7, nDir = envInt("TS_C_DIR", 300), nChi = 12, nV = 6;
        const auto dirs = sphere(nDir);
        for (int it = 0; it < nT; it++) for (auto& d : dirs) for (int ic = 0; ic < nChi; ic++) for (int iv = 0; iv < nV; iv++) {
            SwarmPath p;
            p.k[0] = C.tA + (it - nT / 2) * kDay; p.k[1] = d.first; p.k[2] = d.second; p.k[3] = ic * 2 * kPi / nChi;
            p.k[4] = fmax(escapeT * 1.0001, circularT + tp.brakeKms * 1e-3 * (iv + 0.5) / nV);
            Cs.push_back(p);
        }
        spC[0] = kDay; spC[1] = spC[2] = sqrt(4 * kPi / nDir); spC[3] = 2 * kPi / nChi; spC[4] = tp.brakeKms * 1e-3 / nV;
    }
}

// Flies the three swarms to their meeting days, all side by side: A to td, B to td and to tm, C to tm.
bool SwarmSearch::flyAll(Counts& n) {
    const double t0 = seconds();
    struct Group { Swarm& paths; St (SwarmSearch::* start)(const SwarmPath&) const; double tEnd; St SwarmPath::* end; };
    const Group groups[4] = { { A, &SwarmSearch::startA, C.td, &SwarmPath::at1 }, { B, &SwarmSearch::startB, C.td, &SwarmPath::at1 },
                              { B, &SwarmSearch::startB, C.tm, &SwarmPath::at2 }, { Cs, &SwarmSearch::startC, C.tm, &SwarmPath::at1 } };
    size_t from[5] = {};
    for (int g = 0; g < 4; g++) from[g + 1] = from[g] + groups[g].paths.size();
    std::vector<St> s(from[4]);
    std::vector<double> tEnd(from[4]);
    std::vector<int> ok(from[4]);
    for (int g = 0; g < 4; g++)
        parallelBlocks(groups[g].paths.size(), 512, [&](size_t i0, size_t i1) {
            for (size_t i = i0; i < i1; i++) { s[from[g] + i] = (this->*groups[g].start)(groups[g].paths[i]); tEnd[from[g] + i] = groups[g].tEnd; }
        });
    if (!useGpu) parallelFor((int)s.size(), [&](int i) { ok[i] = flyGuarded(*C.F, s[i], tEnd[i], eta, hMax, radius, maxSteps); });
    else if (!tsGpuFly(s, tEnd, ok, eta, hMax, maxSteps)) { printf("  GPU flight failed\n"); return false; }
    for (int g = 0; g < 4; g++)
        for (size_t i = 0; i < groups[g].paths.size(); i++) {
            SwarmPath& p = groups[g].paths[i];
            const bool landed = ok[from[g] + i] != 0;
            p.*groups[g].end = s[from[g] + i];
            p.ok = g == 2 ? p.ok && landed : landed;
        }
    for (auto& p : Cs) p.ok = p.ok && norm(p.at1.r - saturnAtTm) > 3 * 54800.0;   // C must have left Saturn: 3 spheres of influence
    auto count = [](const Swarm& v) { return (int)std::count_if(v.begin(), v.end(), [](const SwarmPath& p) { return p.ok; }); };
    n.okA = count(A); n.okB = count(B); n.okC = count(Cs);
    n.seconds = seconds() - t0;
    return true;
}

// ---------------------------------------------------------------------------------------------
// Matching
// ---------------------------------------------------------------------------------------------
double gap6(const St& a, const St& b) {   // position and 1e5 s x velocity
    const double3 dr = a.r - b.r, dw = 1e5 * (a.v - b.v);
    return sqrt(dot(dr, dr) + dot(dw, dw));
}

// Every B against every A and every C.
std::vector<Triple> SwarmSearch::matchCoarse() const {
    struct End { int i; St s; };                       // only the paths that arrived, close together in memory
    std::vector<End> endA, endC;
    for (int i = 0; i < (int)A.size(); i++) if (A[i].ok) endA.push_back({ i, A[i].at1 });
    for (int i = 0; i < (int)Cs.size(); i++) if (Cs[i].ok) endC.push_back({ i, Cs[i].at1 });
    std::vector<Triple> T(B.size());
    parallelBlocks(B.size(), 256, [&](size_t i0, size_t i1) {
        for (size_t ib = i0; ib < i1; ib++) {
            const SwarmPath& b = B[ib];
            Triple t; t.b = (int)ib;
            if (b.ok) {
                double least = 1e300;
                for (auto& a : endA) {
                    const double g = norm(a.s.r - b.at1.r);
                    if (g >= least) continue;          // the velocity can only add to it
                    const double dv = norm(b.at1.v - a.s.v), s = g + jumpExcess(dv);
                    if (s < least) { least = s; t.a = a.i; t.gA = g; t.dvA = dv; }
                }
                for (auto& c : endC) { const double g = gap6(c.s, b.at2); if (g < t.gC) { t.c = c.i; t.gC = g; } }
                t.score = t.gA + jumpExcess(t.dvA) + t.gC;
            }
            T[ib] = t;
        }
    });
    std::sort(T.begin(), T.end(), [](const Triple& x, const Triple& y) { return x.score < y.score; });
    return T;
}

// The best triple among the samples of one box.
Triple SwarmSearch::matchBox(int box) const {
    Triple t;
    for (int ib = box * kBoxB; ib < (box + 1) * kBoxB; ib++) {
        const SwarmPath& b = B[ib];
        if (!b.ok) continue;
        double least = 1e300, gA = 1e300, dvA = 0, gC = 1e300; int a = -1, c = -1;
        for (int ia = box * kBoxA; ia < (box + 1) * kBoxA; ia++) {
            if (!A[ia].ok) continue;
            const double g = norm(A[ia].at1.r - b.at1.r), dv = norm(b.at1.v - A[ia].at1.v), s = g + jumpExcess(dv);
            if (s < least) { least = s; gA = g; dvA = dv; a = ia; }
        }
        for (int ic = box * kBoxC; ic < (box + 1) * kBoxC; ic++) {
            if (!Cs[ic].ok) continue;
            const double g = gap6(Cs[ic].at1, b.at2);
            if (g < gC) { gC = g; c = ic; }
        }
        if (a >= 0 && c >= 0 && least + gC < t.score) { t.b = ib; t.a = a; t.c = c; t.gA = gA; t.dvA = dvA; t.gC = gC; t.score = least + gC; }
    }
    return t;
}

// ---------------------------------------------------------------------------------------------
// Zoom levels
// ---------------------------------------------------------------------------------------------
// Three samples per knob around the centre c.
void around(const SwarmPath& c, const double* sp, int nk, Swarm& out) {
    int total = 1; for (int i = 0; i < nk; i++) total *= 3;
    for (int m = 0; m < total; m++) {
        SwarmPath p = c; p.ok = false; int mm = m;
        for (int i = 0; i < nk; i++) { const int o = mm % 3 - 1; mm /= 3; p.k[i] += o * sp[i]; }
        out.push_back(p);
    }
}

// Linear model of a box's meeting state (6 values) in its knob offsets (scaled by the spacing).
struct Slopes { double y0[6], J[6][6]; };
bool fitSlopes(const SwarmPath* v, int n, const SwarmPath& c, const double* sp, int nk, St SwarmPath::* end, Slopes& o) {
    const int m = nk + 1;
    std::vector<double> AtA(m * m, 0.0), Aty(m * 6, 0.0);
    int used = 0;
    for (int i = 0; i < n; i++) {
        if (!v[i].ok) continue;
        double row[7]; row[0] = 1; for (int j = 0; j < nk; j++) row[1 + j] = (v[i].k[j] - c.k[j]) / sp[j];
        const St& st = v[i].*end;
        const double y[6] = { st.r.x, st.r.y, st.r.z, 1e5 * st.v.x, 1e5 * st.v.y, 1e5 * st.v.z };
        for (int a = 0; a < m; a++) { for (int b = 0; b < m; b++) AtA[a * m + b] += row[a] * row[b]; for (int q = 0; q < 6; q++) Aty[a * 6 + q] += row[a] * y[q]; }
        used++;
    }
    if (used < 2 * m) return false;
    for (int q = 0; q < 6; q++) {
        std::vector<double> rhs(m), x;
        for (int a = 0; a < m; a++) rhs[a] = Aty[a * 6 + q];
        if (!solveLinear(AtA, rhs, m, x)) return false;
        o.y0[q] = x[0]; for (int j = 0; j < nk; j++) o.J[q][j] = x[1 + j];
    }
    return true;
}

// The samples of a box give the local slopes of the meeting states (least squares, nothing aimed). The next
// box's centre is where those slopes say the gaps close (16 scaled offsets, 9 gaps, least change), with a
// smaller spacing when that point lay inside the sampled box.
bool SwarmSearch::nextBox(int box, const Box& k, Box& n) const {
    Slopes a, bd, bm, c;
    if (!fitSlopes(&A[box * kBoxA], kBoxA, k.cA, k.sA, kKnobsA, &SwarmPath::at1, a) || !fitSlopes(&B[box * kBoxB], kBoxB, k.cB, k.sB, kKnobsB, &SwarmPath::at1, bd) ||
        !fitSlopes(&B[box * kBoxB], kBoxB, k.cB, k.sB, kKnobsB, &SwarmPath::at2, bm) || !fitSlopes(&Cs[box * kBoxC], kBoxC, k.cC, k.sC, kKnobsC, &SwarmPath::at1, c)) return false;
    // Rows: A-B position at td (3), B-C state at tm (6), and while the middle push (the velocity jump
    // at td) is above 97 % of its limit, one row bringing its size down to that.
    double M[10][16] = {}, e[10];
    int nr = 9;
    for (int q = 0; q < 3; q++) { e[q] = a.y0[q] - bd.y0[q]; for (int j = 0; j < 5; j++) M[q][j] = a.J[q][j]; for (int j = 0; j < 6; j++) M[q][5 + j] = -bd.J[q][j]; }
    for (int q = 0; q < 6; q++) { e[3 + q] = bm.y0[q] - c.y0[q]; for (int j = 0; j < 6; j++) M[3 + q][5 + j] = bm.J[q][j]; for (int j = 0; j < 5; j++) M[3 + q][11 + j] = -c.J[q][j]; }
    const double3 jump = make_double3(bd.y0[3] - a.y0[3], bd.y0[4] - a.y0[4], bd.y0[5] - a.y0[5]);   // x 1e5
    const double size = norm(jump), want = 0.97 * midMax * 1e5;
    if (size > want) {
        const double3 u = (1.0 / size) * jump;
        e[9] = size - want;
        for (int j = 0; j < 5; j++) M[9][j] = -(u.x * a.J[3][j] + u.y * a.J[4][j] + u.z * a.J[5][j]);
        for (int j = 0; j < 6; j++) M[9][5 + j] = u.x * bd.J[3][j] + u.y * bd.J[4][j] + u.z * bd.J[5][j];
        nr = 10;
    }
    double u[16], umax = 0;
    if (!leastChange(&M[0][0], nr, 16, e, [](double v, int) { return v; }, [&](std::vector<double>& S) { for (int i = 0; i < nr; i++) S[i * nr + i] *= 1 + 1e-10; }, u)) return false;
    for (int j = 0; j < 16; j++) umax = fmax(umax, fabs(u[j]));
    const double lim = 3.0, f = umax > lim ? lim / umax : 1.0;   // at most 3 spacings from the centre
    n = k;
    for (int j = 0; j < 5; j++) n.cA.k[j] += f * u[j] * k.sA[j];
    for (int j = 0; j < 6; j++) n.cB.k[j] += f * u[5 + j] * k.sB[j];
    for (int j = 0; j < 5; j++) n.cC.k[j] += f * u[11 + j] * k.sC[j];
    clamp(n);
    const double sc = umax <= 1.0 ? 0.25 : umax <= 3.0 ? 0.5 : 1.0;   // inside the box: the slopes hold there
    for (int j = 0; j < 5; j++) { n.sA[j] *= sc; n.sC[j] *= sc; }
    for (int j = 0; j < 6; j++) n.sB[j] *= sc;
    return true;
}

// Converged triples (both gaps under 5000 km, middle push within its limit): distinct when their Earth
// passes are 6 h or 100 km apart. Each is closed by the chain closer; the shortest flight that fits is kept.
void SwarmSearch::noteConverged(const std::vector<Triple>& found) {
    for (auto& t : found) {
        if (t.a < 0 || t.c < 0 || !(t.gA < 5.0 && t.gC < 5.0 && t.dvA <= midMax)) continue;
        const Candidate now{ A[t.a], B[t.b], Cs[t.c], t };
        auto same = std::find_if(converged.begin(), converged.end(), [&](const Candidate& c) {
            return fabs(c.b.k[0] - now.b.k[0]) < 6 * 3600.0 && fabs(c.b.k[4] - now.b.k[4]) < 0.1; });
        if (same == converged.end()) converged.push_back(now);
        else if (t.score < same->t.score) *same = now;
    }
    if (!converged.empty()) printf("    converged distinct triples so far: %zu\n", converged.size());
}

// ---------------------------------------------------------------------------------------------
// The levels
// ---------------------------------------------------------------------------------------------
void SwarmSearch::report(int level, const Counts& n, const std::vector<Triple>& all, const Triple& t) {
    int hitAB = 0, hitBC = 0;
    for (auto& h : all) { if (h.a >= 0 && h.gA < 100.0 && h.dvA <= midMax) hitAB++; if (h.c >= 0 && h.gC < 100.0) hitBC++; }
    const double gpos = t.c >= 0 ? norm(Cs[t.c].at1.r - B[t.b].at2.r) : 0, gvel = t.c >= 0 ? norm(Cs[t.c].at1.v - B[t.b].at2.v) : 0;
    printf("  level %d: A %zu (%d ok), B %zu (%d ok), C %zu (%d ok), flown in %.1f s | hits A-B %d, B-C %d | best: A-B %.0f km (middle push %.3f km/s),"
           " B-C %.0f km (%.0f km, %.3f km/s)\n", level, A.size(), n.okA, B.size(), n.okB, Cs.size(), n.okC, n.seconds, hitAB, hitBC, t.gA * 1e3,
           t.dvA * 1e3, t.gC * 1e3, gpos * 1e3, gvel * 1e3);
    if (levels) fprintf(levels, "%d %zu %d %zu %d %zu %d %d %d %.3f %.6f %.3f\n", level, A.size(), n.okA, B.size(), n.okB, Cs.size(), n.okC, hitAB, hitBC,
                        t.gA * 1e3, t.dvA * 1e3, t.gC * 1e3);
    if (t.a >= 0 && t.c >= 0 && t.score < best.t.score) best = { A[t.a], B[t.b], Cs[t.c], t };
}

// A spread of the paths that arrived.
void SwarmSearch::keepForViewer(int slot) {
    auto spread = [](const Swarm& v, int n) {
        Swarm out;
        std::vector<int> ok; for (int i = 0; i < (int)v.size(); i++) if (v[i].ok) ok.push_back(i);
        for (int j = 0; j < n && !ok.empty(); j++) out.push_back(v[ok[(size_t)((j + 0.5) * ok.size() / n) % ok.size()]]);
        return out;
    };
    keepA[slot] = spread(A, 50); keepB[slot] = spread(B, 40); keepC[slot] = spread(Cs, 50);
}

bool SwarmSearch::run() {
    printf("  leave %s\n  middle push %s\n  Earth pass %s\n  meet %s\n  arrive %s\n", w.dateOf(C.t0).c_str(), w.dateOf(C.td).c_str(), w.dateOf(C.t2).c_str(),
           w.dateOf(C.tm).c_str(), w.dateOf(C.tA).c_str());
    printf("  level 1 (coarse, covering everything): A %zu, B %zu, C %zu paths\n", A.size(), B.size(), Cs.size());
    useGpu = !getenv("TS_CPU") && tsGpuInit(C.F->full, radius, C.F->j2Pole);
    printf("  swarm flights on the %s\n", useGpu ? "GPU (gravity set: Sun 1.5PN, 8 planets, Moon, Titan; Saturn J2)" : "CPU (all 29 bodies, 1.5PN, Saturn J2)");
    levels = fopen((outDir + "titan_swarm_levels.txt").c_str(), "w");
    if (levels) fprintf(levels, "# level, paths A B C (ok), A-B hits (gap < 100,000 km, jump <= limit), B-C hits (6D gap < 100,000 km), best gaps A-B km, jump km/s, B-C km\n");
    const int maxBoxes = envInt("TS_K", 24), maxLevel = envInt("TS_LEVELS", 16), wanted = envInt("TS_CANDS", 4);

    Counts n;
    bool flown = flyAll(n);
    std::vector<Box> boxes;
    if (flown) {
        const std::vector<Triple> T = matchCoarse();
        report(1, n, T, T[0]);
        keepForViewer(0);
        for (auto& t : T) {   // the best triples, each with its own B
            if ((int)boxes.size() >= maxBoxes || t.a < 0 || t.c < 0) break;
            Box k; k.cA = A[t.a]; k.cB = B[t.b]; k.cC = Cs[t.c];
            for (int i = 0; i < 5; i++) { k.sA[i] = spA[i] / 2; k.sC[i] = spC[i] / 2; }
            for (int i = 0; i < 6; i++) k.sB[i] = spB[i] / 2;
            boxes.push_back(k);
        }
    }
    for (int level = 2; flown && level <= maxLevel && !boxes.empty() && candidates() < wanted; level++) {
        A.clear(); B.clear(); Cs.clear();
        for (auto& k : boxes) { around(k.cA, k.sA, kKnobsA, A); around(k.cB, k.sB, kKnobsB, B); around(k.cC, k.sC, kKnobsC, Cs); }
        for (auto& p : A) clampA(p);
        for (auto& p : B) clampB(p);
        for (auto& p : Cs) clampC(p);
        if (!(flown = flyAll(n))) break;
        std::vector<Triple> found(boxes.size());
        std::vector<Box> next(boxes.size());
        std::vector<char> goesOn(boxes.size());
        parallelFor((int)boxes.size(), [&](int i) { found[i] = matchBox(i); goesOn[i] = nextBox(i, boxes[i], next[i]); });
        Triple top;
        for (auto& t : found) if (t.score < top.score) top = t;
        report(level, n, found, top);
        noteConverged(found);
        keepForViewer(1);
        boxes.clear();
        for (size_t i = 0; i < next.size(); i++) if (goesOn[i]) boxes.push_back(next[i]);
    }
    if (levels) fclose(levels);
    if (useGpu) tsGpuFree();
    if (!flown) return false;

    const Triple& t = best.t;
    printf("  swarms done in %.1f min. Best triple before the closer: A-B %.1f km apart at the middle push day (jump %.4f km/s), B-C %.1f km (6D) at %s\n",
           seconds() / 60, t.gA * 1e3, t.dvA * 1e3, t.gC * 1e3, w.dateOf(C.tm).c_str());
    if (t.a < 0) { printf("  no triple\n"); return false; }
    printf("    A: leave %s, push %.4f km/s | B: pass %s at %.1f km, %.3f km/s | C: arrive %s, brake %.4f km/s\n", w.dateOf(best.a.k[0]).c_str(),
           (sqrt(best.a.k[3] * best.a.k[3] + 2 * C.muE / C.parkR) - sqrt(C.muE / C.parkR)) * 1e3, w.dateOf(best.b.k[0]).c_str(), (best.b.k[4] - earthR) * 1e3,
           best.b.k[5] * 1e3, w.dateOf(best.c.k[0]).c_str(), (best.c.k[4] - circularT) * 1e3);
    if (converged.empty()) converged.push_back(best);
    return true;
}

// ---------------------------------------------------------------------------------------------
// Results
// ---------------------------------------------------------------------------------------------
TitanStart SwarmSearch::start(int i) const {
    const Candidate& c = converged[i];
    TitanStart st;
    const double3 u = dirOf(c.a.k[1], c.a.k[2]);
    st.x[0] = c.a.k[3] * u.x; st.x[1] = c.a.k[3] * u.y; st.x[2] = c.a.k[3] * u.z; st.x[3] = c.a.k[4];
    for (int j = 0; j < 5; j++) st.x[4 + j] = c.b.k[1 + j];
    for (int j = 0; j < 4; j++) st.x[9 + j] = c.c.k[1 + j];
    st.t0 = c.a.k[0]; st.td = C.td; st.t2 = c.b.k[0]; st.tm = C.tm; st.tA = c.c.k[0];
    return st;
}

void SwarmSearch::writeStarts() const {
    if (FILE* f = fopen((outDir + "titan_swarm_start.txt").c_str(), "w")) {
        fprintf(f, "# swarm matcher's converged triples (before the chain closer)\nswarm_minutes %.2f\n", seconds() / 60);
        for (int k = 0; k < candidates(); k++) {
            const TitanStart st = start(k); const Candidate& c = converged[k];
            fprintf(f, "cand %d t0 %.6f td %.6f t2 %.6f tm %.6f tA %.6f gapAB_km %.3f jumpAB_kms %.6f gapBC_km %.3f pass_alt_km %.1f\n", k, st.t0, st.td,
                    st.t2, st.tm, st.tA, c.t.gA * 1e3, c.t.dvA * 1e3, c.t.gC * 1e3, (c.b.k[4] - earthR) * 1e3);
        }
        fclose(f);
    }
    for (int k = 0; k < candidates(); k++) {
        const Candidate& c = converged[k];
        printf("  triple %d: A-B %.1f km (middle push %.4f km/s), B-C %.1f km | leave %s | pass %s at %.1f km | arrive %s\n", k, c.t.gA * 1e3, c.t.dvA * 1e3,
               c.t.gC * 1e3, w.dateOf(c.a.k[0]).c_str(), w.dateOf(c.b.k[0]).c_str(), (c.b.k[4] - earthR) * 1e3, w.dateOf(c.c.k[0]).c_str());
    }
}

// Viewer paths (titan_swarm_paths.bin, merged into route_swarm.bin by --titan-timed): the kept paths flown
// again on the CPU with all 29 bodies, points about every 1/1000 of the flight. A and B are drawn as forward
// paths, C as backward ones (by default only when it arrives within a day of the route's arrival, H shows all).
void SwarmSearch::saveViewerPaths() const {
    struct Job { St s; double tEnd; int kind; };
    std::vector<Job> jobs;
    for (int slot = 0; slot < 2; slot++) {
        const int kindAB = slot == 0 ? PATH_FORWARD : PATH_FORWARD_ZOOM, kindC = slot == 0 ? PATH_BACKWARD : PATH_BACKWARD_ZOOM;
        for (auto& p : keepA[slot]) jobs.push_back({ startA(p), C.td, kindAB });
        for (auto& p : keepB[slot]) { jobs.push_back({ startB(p), C.td, kindAB }); jobs.push_back({ startB(p), C.tm, kindAB }); }
        for (auto& p : keepC[slot]) jobs.push_back({ startC(p), C.tm, kindC });
    }
    std::vector<DrawnPath> drawn(jobs.size());
    parallelFor((int)jobs.size(), [&](int i) {
        const Job& j = jobs[i];
        Track t;
        fly(*C.F, j.s, j.tEnd, eta, hMax, &t, fabs(j.tEnd - j.s.t) / 1000.0);
        if (t.size() > SWARM_POINTS - 8) {             // more than the viewer holds: thin it out evenly
            Track d; const double every = (double)t.size() / (SWARM_POINTS - 8);
            for (double k = 0; k < t.size(); k += every) d.push_back(t[(size_t)k]);
            d.push_back(t.back()); t.swap(d);
        }
        drawn[i] = drawnPath(j.kind, t);
    });
    writePaths(outDir + "titan_swarm_paths.bin", drawn);
    printf("  viewer: %zu swarm paths saved (titan_swarm_paths.bin)\n", jobs.size());
}

}  // namespace
}  // namespace titan

int runTitanSwarm(const std::string& seedPath, const std::string& ephPath, const BodySet& bodies, const std::string& outDir, const TitanParams& tp) {
    using namespace titan;
    setvbuf(stdout, nullptr, _IONBF, 0);
    DesignerSeed sd;
    if (!readDesignerSeed(seedPath, sd)) return 1;
    auto w = loadWorld(ephPath, bodies);
    if (!w) return 1;
    printf("Titan swarm search (unaimed). Dates from the route designer (%s):\n", seedPath.c_str());
    SwarmSearch search(*w, bodies, sd, tp, outDir);
    if (!search.run()) return 1;
    search.writeStarts();
    search.saveViewerPaths();
    if (getenv("TS_STOP")) return 0;

    // The chain closer for each converged triple, side by side; the shortest flight that fits the limits goes on.
    const int n = search.candidates();
    std::vector<SeedResult> closed(n);
    std::vector<Log> logs(n, Log(true));
    auto dirOfTriple = [&](int k) { return outDir + "swarm_triple" + std::to_string(k) + "/"; };
    for (int k = 0; k < n; k++) std::filesystem::create_directories(dirOfTriple(k));
    printf("\nChain closer for %d triples side by side (their logs follow when all are done)...\n", n);
    parallelFor(n, [&](int k) {
        const TitanStart st = search.start(k);
        closed[k] = closeSeed(*w, bodies, sd, dirOfTriple(k), tp, &st, false, logs[k]);
    });
    int pick = -1;
    for (int k = 0; k < n; k++) {
        printf("\nChain closer from swarm triple %d (log %srun.log):\n%s", k, dirOfTriple(k).c_str(), logs[k].text.c_str());
        printf("  triple %d: %s, flight %.3f days, arrival %s\n", k, closed[k].fits ? "fits the limits" : "does not fit the limits", closed[k].flight() / 86400,
               w->dateOf(closed[k].end.tA).c_str());
        if (FILE* f = fopen((dirOfTriple(k) + "run.log").c_str(), "w")) { fputs(logs[k].text.c_str(), f); fclose(f); }
        if (closed[k].fits && (pick < 0 || closed[k].flight() < closed[pick].flight())) pick = k;
    }
    if (pick < 0) { printf("\nNo swarm triple closes within the limits.\n"); return 1; }
    printf("\nTriple %d gives the shortest flight. The same, arriving earlier:\n", pick);
    Log log;
    SeedResult best = closeSeed(*w, bodies, sd, outDir, tp, &closed[pick].end, true, log);
    if (!best.fits || best.flight() > closed[pick].flight()) {   // nothing better: the triple as it was
        std::filesystem::copy_file(dirOfTriple(pick) + "titan_seed.txt", outDir + "titan_seed.txt", std::filesystem::copy_options::overwrite_existing);
        best = closed[pick];
    }
    printf("\nSwarm search: flight %.3f days, arrival %s (from triple %d; titan_seed.txt)\n", best.flight() / 86400, w->dateOf(best.end.tA).c_str(), pick);
    return 0;
}

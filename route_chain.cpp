#include "route_chain.h"
#include "long_flight.h"
#include "parallel.h"
#include "solve.h"
#include "two_body.h"
#include <algorithm>
#include <cmath>

using titan::Log;
using titan::World;
using Vec = std::vector<double>;

namespace {

constexpr double kDay = 86400;
constexpr double kDiff = 0.05;                 // steps of the differences, in usual changes
constexpr double kClosed = 0.05, kNearly = 5;  // km: closed; and close enough where no step brings it down (the check flight takes it from there)
constexpr double kFunnel = 30;                 // the shortest flight is looked for no further than this over the limits (m/s, km, h)
constexpr double kFirstPart = 0.02;            // a deep-space push keeps this part of the leg away from its ends
constexpr double kBigMoon = 1e-6;              // GM, Mm^3/s^2 (the Moon 4.9e-6, Triton 1.4e-6, Rhea 0.15e-6)
constexpr double kKept = 0.1;                  // limits are kept: together no more than this over them (they have `margin` to spare)
constexpr double kWidest = 60;                 // the widest trust radius, in usual changes
constexpr int kMiddle = 1;                      // the pushes on the way, among State::limits
constexpr int kMaxArcSteps = 5000;             // a try that is left on an orbit around a planet is given up

// The size of a push, rounded off where it is about nothing: p^2 / sqrt(p^2 + e^2), so that its derivatives exist at 0.
struct Rounded {
    double value, slope, bend;                 // the size; d/dp divided by p; and (d2/dp2 - slope) / p^2
    Rounded(double p2, double e) {
        const double q2 = p2 + e * e, q = sqrt(q2);
        value = p2 / q; slope = (p2 + 2 * e * e) / (q2 * q); bend = -(p2 + 4 * e * e) / (q2 * q2 * q);
    }
};

// Which way the unknowns can go: orthonormal rows Q (NY x NY), of which the first NJ span the derivatives of the joints
// (J = R Q, R lower triangular), so that the others keep the joints closed.
struct Directions {
    int NJ, NY;
    Vec Q, R;
    bool ok = true;
    Directions(const Vec& J, int NJ, int NY) : NJ(NJ), NY(NY), Q((size_t)NY * NY, 0.0), R((size_t)NJ * NJ, 0.0) {
        for (int i = 0; i < NY && ok; i++) {
            Vec v(NY, 0.0);
            if (i < NJ) std::copy(&J[(size_t)i * NY], &J[(size_t)i * NY] + NY, v.begin());
            else {                                         // the unknown least covered so far
                int jb = 0; double left = -1;
                for (int j = 0; j < NY; j++) {
                    double s = 1; for (int k = 0; k < i; k++) s -= Q[k * NY + j] * Q[k * NY + j];
                    if (s > left) { left = s; jb = j; }
                }
                v[jb] = 1;
            }
            for (int pass = 0; pass < 3; pass++) for (int k = 0; k < i; k++) {
                double s = 0; for (int j = 0; j < NY; j++) s += Q[k * NY + j] * v[j];
                if (i < NJ) R[i * NJ + k] += s;
                for (int j = 0; j < NY; j++) v[j] -= s * Q[k * NY + j];
            }
            double n = 0; for (double a : v) n += a * a;
            n = sqrt(n);
            ok = n > 0;
            if (i < NJ) R[i * NJ + i] = n;
            for (int j = 0; j < NY; j++) Q[i * NY + j] = v[j] / n;
        }
    }
    // The least change that takes r away from the joints.
    Vec closing(const Vec& r) const {
        Vec z(NJ), u(NY, 0.0);
        for (int i = 0; i < NJ; i++) { double s = -r[i]; for (int k = 0; k < i; k++) s -= R[i * NJ + k] * z[k]; z[i] = s / R[i * NJ + i]; }
        for (int i = 0; i < NJ; i++) for (int j = 0; j < NY; j++) u[j] += z[i] * Q[i * NY + j];
        return u;
    }
    // The joints' multipliers that go with a slope g.
    Vec balance(const Vec& g) const {
        Vec lam(NJ, 0.0);
        for (int i = NJ - 1; i >= 0; i--) {
            double s = 0; for (int j = 0; j < NY; j++) s -= Q[i * NY + j] * g[j];
            for (int k = i + 1; k < NJ; k++) s -= R[k * NJ + i] * lam[k];
            lam[i] = s / R[i * NJ + i];
        }
        return lam;
    }
};

// What limits are worth (goal per unit): the multipliers, not below 0, with which their rows in G (NH x n) balance the
// slope g as well as they can. Only of those with held > 0.
Vec worthOf(int n, int NH, const Vec& g, const Vec& G, const Vec& held) {
    std::vector<int> act; for (int i = 0; i < NH; i++) if (held[i] > 0) act.push_back(i);
    Vec m(NH, 0.0);
    while (!act.empty()) {
        const int k = (int)act.size();
        Vec A((size_t)k * k, 0.0), y(k, 0.0), x;
        for (int i = 0; i < k; i++) for (int a = 0; a < n; a++) {
            const double Gi = G[(size_t)act[i] * n + a];
            y[i] -= Gi * g[a];
            for (int j = 0; j < k; j++) A[i * k + j] += Gi * G[(size_t)act[j] * n + a];
        }
        for (int i = 0; i < k; i++) A[i * k + i] *= 1 + 1e-10;
        if (!solveLinear(A, y, k, x)) break;
        const int least = (int)(std::min_element(x.begin(), x.end()) - x.begin());
        if (x[least] < 0) { act.erase(act.begin() + least); continue; }
        for (int i = 0; i < k; i++) m[act[i]] = x[i];
        break;
    }
    return m;
}

// The speed far from a body that a flight at (r, v) from it goes to (after) or came from. Zero if it is bound.
double3 farSpeed(double3 r, double3 v, double mu, bool after) {
    const double w2 = dot(v, v) - 2 * mu / norm(r);
    if (!(w2 > 0)) return { 0, 0, 0 };
    const double3 h = cross(r, v), ev = (1 / mu) * cross(v, h) - unit(r);
    const double e = norm(ev);
    const double3 p = (1 / e) * ev, q = cross(unit(h), p);
    return sqrt(w2) * ((after ? -1 / e : 1 / e) * p + sqrt(fmax(0.0, 1 - 1 / (e * e))) * q);
}

}  // namespace

// ---------------------------------------------------------------------------------------------
// The flights
// ---------------------------------------------------------------------------------------------
double RouteChain::State::miss() const { return joints.empty() ? 0 : rms(joints.data(), (int)joints.size()); }
double RouteChain::State::over() const { double s = 0; for (double a : limits) s += fmax(0.0, a); return s; }

ShipState RouteChain::shipAt(int node, const double* u) const {
    const Axes& a = axes[node];
    const double cl = cos(u[kLon]), sl = sin(u[kLon]), cb = cos(u[kLat]), sb = sin(u[kLat]), ct = cos(u[kTurn]), st = sin(u[kTurn]);
    const double3 p = (cb * cl) * a.x + (cb * sl) * a.y + sb * a.z;
    const double3 east = (-sl) * a.x + cl * a.y, up = (-sb * cl) * a.x + (-sb * sl) * a.y + cb * a.z;
    const double3 q = ct * east + st * up;
    const ShipState B = force->body(body[node], u[kTime]);
    ShipState s;
    s.t = u[kTime];
    if (isEnd(node)) {                          // half a burn before (after) the low point of the orbit
        const bool start = node == 0;
        const double low = start ? trip.fromLow : trip.toLow, speed = start ? trip.startSpeed() : trip.targetSpeed();
        double3 r, v;
        keplerStep(low * p, speed * q, (start ? -0.5 : 0.5) * u[kPush] / trip.acc, trip.gm(body[node]), r, v);
        s.r = B.r + r; s.v = B.v + v;
    } else {
        s.r = B.r + u[kLow] * p; s.v = B.v + u[kSpeed] * q;
    }
    return s;
}

double RouteChain::burnAt(int node, const double* u, Engine& e) const {
    const double dv = isEnd(node) ? u[kPush] : u[kExtra];
    e = Engine{}; e.acc = trip.acc; e.body = body[node]; e.sgn = (node == legs()) != (dv < 0) ? -1 : 1;
    return fabs(dv) / trip.acc;
}

ShipState RouteChain::arc(int node, const double* u, bool forward, double tEnd) const {
    Engine e;
    const double dur = burnAt(node, u, e) * (isEnd(node) ? 1 : 0.5);
    LongFlight f(*force, shipAt(node, u), tolerance);
    f.burn(e, forward ? dur : -dur);
    const bool there = f.coast(tEnd, kMaxArcSteps);
    ShipState s = f.state();
    if (!there) { s.t = tEnd; s.r.x = NAN; }
    return s;
}

RouteChain::State RouteChain::fly(const Vec& y) const {
    State s;
    s.y = y;
    s.ahead.resize(legs()); s.back.resize(legs());
    parallelFor(2 * legs(), [&](int k) {
        const int leg = k / 2, node = leg + k % 2;
        (k % 2 ? s.back : s.ahead)[leg] = arc(node, &y[at(node)], k % 2 == 0, pushTime(y, leg));
    });
    sum(s);
    return s;
}

void RouteChain::sum(State& s) const {
    const Vec& y = s.y;
    const int n = legs();
    s.joints.clear();
    s.middle = 0;
    for (int k = 0; k < n; k++) { const double3 d = 1e3 * (s.ahead[k].r - s.back[k].r); s.joints.insert(s.joints.end(), { d.x, d.y, d.z }); }
    for (int k = 0; k < n; k++) {
        const double3 W = middlePush(s, k), u = 1e7 * W;
        if (noPush[k]) s.joints.insert(s.joints.end(), { u.x, u.y, u.z }); else s.middle += Rounded(dot(W, W), smooth).value;
    }
    for (int k = 1; k < n; k++) {
        const double extra = y[at(k) + kExtra];
        if (noPush[n + k - 1]) s.joints.push_back(1e7 * extra); else s.middle += Rounded(extra * extra, smooth).value;
    }
    s.push = y[kPush]; s.brake = y[at(n) + kPush];
    s.flight = y[at(n)] - y[0];
    s.limits = { 1e6 * (s.push - trip.maxPush) + margin, 1e6 * (s.middle - trip.maxMiddle) + margin, 1e6 * (s.brake - trip.maxBrake) + margin,
                 (trip.leaveFrom - y[0]) / 3600, (y[0] - trip.leaveTo) / 3600, (y[at(n)] - trip.latest) / 3600, -1e6 * s.push, -1e6 * s.brake };
    for (int k = 1; k < n; k++) s.limits.push_back(1e3 * (trip.lowestPass(body[k]) - y[at(k) + kLow]) + margin);
    for (int k = 0; k < n; k++) { s.limits.push_back(100 * (kFirstPart - y[partAt(k)])); s.limits.push_back(100 * (y[partAt(k)] - 1 + kFirstPart)); }
}

// Where in the joints the pushes that are held at 0 stand (-1: not held).
std::vector<int> RouteChain::heldRows() const {
    std::vector<int> rows(noPush.size(), -1);
    int row = 3 * legs();
    for (int i = 0; i < (int)noPush.size(); i++) if (noPush[i]) { rows[i] = row; row += i < legs() ? 3 : 1; }
    return rows;
}

// ---------------------------------------------------------------------------------------------
// From a plan to unknowns
// ---------------------------------------------------------------------------------------------
BodySum calmForce(const World& w, const Trip& trip) {
    std::vector<int> moons;
    for (int b = 0; b < NUM_BODIES; b++) if (isMoon(b) && b != trip.from && b != trip.to) moons.push_back(b);
    return w.force->without(moons);
}

RouteChain::RouteChain(const World& w, const Trip& trip, const Plan& plan, const BodySum& force) : w(w), trip(trip), force(&force) {
    int n = 0;
    const int N = (int)plan.nodes.size();
    for (int k = 0; k < N; k++) {
        const PlanNode& p = plan.nodes[k];
        body.push_back(p.body);
        axes.push_back({ p.place, p.flight, cross(p.place, p.flight) });
        offset.push_back(n);
        n += k == 0 || k == N - 1 ? kPush + 1 : kExtra + 1;
    }
    offset.push_back(n);
    noPush.assign(2 * legs() - 1, 0);
    Vec y(size(), 0.0);
    for (int k = 0; k < N; k++) {
        const PlanNode& p = plan.nodes[k];
        double* u = &y[at(k)];
        u[kTime] = p.t;
        if (isEnd(k)) {
            u[kPush] = titan::timedPush(trip.gm(p.body), p.low, fabs(p.after - p.before), trip.acc);
            u[kTime] += (k == 0 ? -0.5 : 0.5) * u[kPush] / trip.acc;
        } else {
            u[kLow] = p.low; u[kSpeed] = 0.5 * (p.before + p.after); u[kExtra] = p.after - p.before;
        }
    }
    for (int k = 0; k < legs(); k++) {
        const double a = y[at(k)], b = y[at(k + 1)];
        y[partAt(k)] = fmin(1 - 2 * kFirstPart, fmax(2 * kFirstPart, (plan.middleT[k] - a) / (b - a)));
    }
    now.y = y;
    setSizes();
    // The burns take time: the same speed far out as the plan's instant push gives.
    for (int k : { 0, legs() }) {
        const PlanNode& p = plan.nodes[k];
        aimEnd(k, farSpeed(p.low * p.place, (k == 0 ? p.after : p.before) * p.flight, trip.gm(p.body), k == 0));
    }
    now = fly(now.y);
}

void RouteChain::setForce(const BodySum& f) {
    force = &f;
    setSizes();
    now = fly(now.y);
}

// Turns and resizes the burn at the start or the target until the flight goes to (comes from) the speed `far`.
void RouteChain::aimEnd(int node, double3 far) {
    const int unknown[3] = { kLon, kLat, kPush };
    double* u = &now.y[at(node)];
    auto miss = [&](const double* own, double* r) {
        Engine e;
        const double dur = burnAt(node, own, e);
        LongFlight f(*force, shipAt(node, own), tolerance);
        f.burn(e, node == 0 ? dur : -dur);
        const ShipState B = force->body(body[node], f.state().t);
        const double3 d = farSpeed(f.state().r - B.r, f.state().v - B.v, trip.gm(body[node]), node == 0) - far;
        r[0] = d.x; r[1] = d.y; r[2] = d.z;
        return norm(d);
    };
    double r[3], m = miss(u, r);
    for (int it = 0; it < 20 && m > 1e-9; it++) {
        double J[9];
        for (int j = 0; j < 3; j++) {
            double a[8], ra[3];
            std::copy(u, u + own(node), a);
            const double h = 1e-3 * sizes[at(node) + unknown[j]];
            a[unknown[j]] += h;
            miss(a, ra);
            for (int i = 0; i < 3; i++) J[3 * i + j] = (ra[i] - r[i]) / h;
        }
        Vec dx;
        if (!solveLinear(Vec(J, J + 9), { -r[0], -r[1], -r[2] }, 3, dx)) return;
        bool better = false;
        for (double part = 1; part > 1e-3 && !better; part *= 0.5) {
            double a[8], ra[3];
            std::copy(u, u + own(node), a);
            for (int j = 0; j < 3; j++) a[unknown[j]] += part * dx[j];
            const double ma = a[kPush] > 0 ? miss(a, ra) : 1e300;
            if (ma < m) { m = ma; better = true; std::copy(a, a + own(node), u); std::copy(ra, ra + 3, r); }
        }
        if (!better) return;
    }
}

void RouteChain::setSizes() {
    const Vec& y = now.y;
    sizes.assign(size(), 0.0);
    for (int k = 0; k <= legs(); k++) {
        // Time turns the picture: at most 0.03 rad of the body's orbit or of a big moon's near it, and little of the
        // legs beside it.
        const int b = body[k];
        auto turning = [&](int j) {
            const ShipState B = force->body(j, y[at(k)]), C = force->body(parentOf(j), y[at(k)]);
            return 0.03 * norm(B.r - C.r) / norm(B.v - C.v);
        };
        double t = fmin(kDay, turning(b));
        for (int m = kLastPlanet + 1; m < NUM_BODIES; m++) if (planetOf(m) == planetOf(b) && force->c.gm[m] > kBigMoon) t = fmin(t, turning(m));
        if (k > 0) t = fmin(t, 0.02 * fabs(y[at(k)] - y[at(k - 1)]));
        if (k < legs()) t = fmin(t, 0.02 * fabs(y[at(k + 1)] - y[at(k)]));
        double* s = &sizes[at(k)];
        s[kTime] = t; s[kLon] = s[kLat] = s[kTurn] = 0.01;
        if (isEnd(k)) s[kPush] = 1e-5;
        else { s[kLow] = 0.01 * trip.lowestPass(b); s[kSpeed] = s[kExtra] = 1e-5; }
    }
    for (int k = 0; k < legs(); k++) sizes[partAt(k)] = 0.01;
}

void RouteChain::recentre() {
    for (int k = 0; k <= legs(); k++) {
        double* u = &now.y[at(k)];
        const Axes a = axes[k];
        const double cl = cos(u[kLon]), sl = sin(u[kLon]), cb = cos(u[kLat]), sb = sin(u[kLat]), ct = cos(u[kTurn]), st = sin(u[kTurn]);
        const double3 p = unit((cb * cl) * a.x + (cb * sl) * a.y + sb * a.z);
        const double3 east = (-sl) * a.x + cl * a.y, up = (-sb * cl) * a.x + (-sb * sl) * a.y + cb * a.z;
        double3 q = ct * east + st * up;
        q = unit(q - dot(q, p) * p);
        axes[k] = { p, q, cross(p, q) };
        u[kLon] = u[kLat] = u[kTurn] = 0;
    }
}

// ---------------------------------------------------------------------------------------------
// Derivatives, by scaled unknowns (in usual changes)
// ---------------------------------------------------------------------------------------------
// An arc's end as a function of its body's unknowns (m) and of its end time.
struct RouteChain::ArcShape {
    int m = 0;
    double3 v{}, acc{}, jerk{};                // at the end: speed, acceleration and how that changes
    std::vector<double3> r1, v1, a1;           // place, speed and acceleration by every unknown
    std::vector<double3> r2, v2;               // place and speed by pairs of them (m x m)
};
struct RouteChain::Shape {
    Vec J;                                     // joints, then limits: (NJ + NH) x NY
    std::vector<ArcShape> arcs;                // ahead and back, leg by leg
    std::vector<Vec> tau;                      // per leg: the push time by its unknowns (body, next body, part)
};

RouteChain::Shape RouteChain::shapeOf(const State& s, bool second) const {
    const Vec& y = s.y;
    const int n = legs(), NY = size(), NJ = (int)s.joints.size(), NH = (int)s.limits.size();
    const std::vector<int> held = heldRows();
    Shape d;
    d.arcs.resize(2 * n);
    struct Job { int arc, i, j; double sign; };   // j < 0: one unknown moves
    struct End { double3 r, v, a; };
    std::vector<Job> jobs;
    std::vector<int> first(2 * n);
    for (int a = 0; a < 2 * n; a++) {
        const int m = own(a / 2 + a % 2);
        d.arcs[a].m = m;
        first[a] = (int)jobs.size();
        for (int i = 0; i < m; i++) { jobs.push_back({ a, i, -1, 1.0 }); jobs.push_back({ a, i, -1, -1.0 }); }
        if (second) for (int i = 0; i < m; i++) for (int j = 0; j < i; j++) jobs.push_back({ a, i, j, 1.0 });
    }
    std::vector<BodiesAt> bodies(n);
    for (int k = 0; k < n; k++) force->sample(pushTime(y, k), bodies[k]);
    std::vector<End> ends(jobs.size());
    parallelFor((int)jobs.size(), [&](int q) {
        const Job& b = jobs[q];
        const int leg = b.arc / 2, node = leg + b.arc % 2;
        double u[8];
        std::copy(&y[at(node)], &y[at(node)] + own(node), u);
        u[b.i] += b.sign * kDiff * sizes[at(node) + b.i];
        if (b.j >= 0) u[b.j] += kDiff * sizes[at(node) + b.j];
        const ShipState e = arc(node, u, b.arc % 2 == 0, pushTime(y, leg));
        ends[q] = { e.r, e.v, second ? force->accel(bodies[leg], e.r, e.v) : double3{ 0, 0, 0 } };
    });
    for (int a = 0; a < 2 * n; a++) {
        ArcShape& A = d.arcs[a];
        const int m = A.m, leg = a / 2;
        const ShipState& e = a % 2 ? s.back[leg] : s.ahead[leg];
        const End* E = &ends[first[a]];
        A.v = e.v; A.acc = force->accel(bodies[leg], e.r, e.v);
        A.r1.resize(m); A.v1.resize(m); A.a1.resize(m);
        for (int i = 0; i < m; i++) {
            const End &p = E[2 * i], &q = E[2 * i + 1];
            const double h = 1 / (2 * kDiff);
            A.r1[i] = h * (p.r - q.r); A.v1[i] = h * (p.v - q.v); A.a1[i] = h * (p.a - q.a);
        }
        if (!second) continue;
        const double h2 = 1 / (kDiff * kDiff);
        A.r2.resize(m * m); A.v2.resize(m * m);
        int q = 2 * m;
        for (int i = 0; i < m; i++) {
            A.r2[i * m + i] = h2 * ((E[2 * i].r - e.r) + (E[2 * i + 1].r - e.r));
            A.v2[i * m + i] = h2 * ((E[2 * i].v - e.v) + (E[2 * i + 1].v - e.v));
            for (int j = 0; j < i; j++, q++) {
                A.r2[i * m + j] = A.r2[j * m + i] = h2 * ((E[q].r - E[2 * i].r) - (E[2 * j].r - e.r));
                A.v2[i * m + j] = A.v2[j * m + i] = h2 * ((E[q].v - E[2 * i].v) - (E[2 * j].v - e.v));
            }
        }
        const double dt = 1e-4 * fabs(y[at(leg + 1)] - y[at(leg)]);
        auto pullAt = [&](double t) { LongFlight f(*force, e, tolerance); f.coast(t, kMaxArcSteps); return f.pull(); };
        A.jerk = (1 / (2 * dt)) * (pullAt(e.t + dt) - pullAt(e.t - dt));
    }

    d.J.assign((size_t)(NJ + NH) * NY, 0.0);
    d.tau.resize(n);
    auto J = [&](int row, int col) -> double& { return d.J[(size_t)row * NY + col]; };
    const int iMiddle = NJ + kMiddle;
    for (int k = 0; k < n; k++) {
        const int ma = own(k), mb = own(k + 1), a0 = at(k), b0 = at(k + 1), f = partAt(k);
        const double part = y[f], T = y[b0] - y[a0];
        Vec& tau = d.tau[k];
        tau.assign(ma + mb + 1, 0.0);
        tau[kTime] = (1 - part) * sizes[a0]; tau[ma + kTime] = part * sizes[b0]; tau[ma + mb] = T * sizes[f];
        const ArcShape &A = d.arcs[2 * k], &B = d.arcs[2 * k + 1];
        const double3 W = middlePush(s, k);
        const Rounded push(dot(W, W), smooth);
        for (int z = 0; z < ma + mb + 1; z++) {
            double3 r = tau[z] * (A.v - B.v), v = tau[z] * (B.acc - A.acc);
            if (z < ma) { r += A.r1[z]; v -= A.v1[z]; }
            else if (z < ma + mb) { r -= B.r1[z - ma]; v += B.v1[z - ma]; }
            const int col = z < ma ? a0 + z : z < ma + mb ? b0 + z - ma : f;
            J(3 * k, col) += 1e3 * r.x; J(3 * k + 1, col) += 1e3 * r.y; J(3 * k + 2, col) += 1e3 * r.z;
            if (const int h = held[k]; h < 0) J(iMiddle, col) += 1e6 * push.slope * dot(W, v);
            else { J(h, col) += 1e7 * v.x; J(h + 1, col) += 1e7 * v.y; J(h + 2, col) += 1e7 * v.z; }
        }
        if (k == 0) continue;
        const double extra = y[a0 + kExtra], size = sizes[a0 + kExtra];
        if (const int h = held[n + k - 1]; h < 0) J(iMiddle, a0 + kExtra) += 1e6 * Rounded(extra * extra, smooth).slope * extra * size;
        else J(h, a0 + kExtra) = 1e7 * size;
    }
    const int e = at(n);
    J(NJ, kPush) = 1e6 * sizes[kPush]; J(NJ + 2, e + kPush) = 1e6 * sizes[e + kPush];
    J(NJ + 3, 0) = -sizes[0] / 3600; J(NJ + 4, 0) = sizes[0] / 3600; J(NJ + 5, e) = sizes[e] / 3600;
    J(NJ + 6, kPush) = -1e6 * sizes[kPush]; J(NJ + 7, e + kPush) = -1e6 * sizes[e + kPush];
    int row = NJ + 8;
    for (int k = 1; k < n; k++) J(row++, at(k) + kLow) = -1e3 * sizes[at(k) + kLow];
    for (int k = 0; k < n; k++) { J(row++, partAt(k)) = -100 * sizes[partAt(k)]; J(row++, partAt(k)) = 100 * sizes[partAt(k)]; }
    return d;
}

// The second derivatives (NY x NY) of the joints, weighted with lam, plus those of the sum of the pushes on the way
// (m/s), weighted with onMiddle. Everything else is linear.
Vec RouteChain::curvature(const State& s, const Shape& d, const Vec& lam, double onMiddle) const {
    const Vec& y = s.y;
    const int n = legs(), NY = size();
    const std::vector<int> held = heldRows();
    Vec H((size_t)NY * NY, 0.0);
    for (int k = 0; k < n; k++) {
        const int ma = own(k), mb = own(k + 1), a0 = at(k), b0 = at(k + 1), f = partAt(k), nz = ma + mb + 1;
        const ArcShape &A = d.arcs[2 * k], &B = d.arcs[2 * k + 1];
        const Vec& tau = d.tau[k];
        auto weights = [&](int row, double unit) { return row < 0 ? double3{ 0, 0, 0 } : unit * make_double3(lam[row], lam[row + 1], lam[row + 2]); };
        const double3 W = middlePush(s, k), L = weights(3 * k, 1e3), V = weights(held[k], 1e7);
        const double onPush = held[k] < 0 ? 1e6 * onMiddle : 0;
        const Rounded push(dot(W, W), smooth);
        std::vector<double3> dW(nz);
        for (int z = 0; z < nz; z++) {
            dW[z] = tau[z] * (B.acc - A.acc);
            if (z < ma) dW[z] -= A.v1[z]; else if (z < ma + mb) dW[z] += B.v1[z - ma];
        }
        auto col = [&](int z) { return z < ma ? a0 + z : z < ma + mb ? b0 + z - ma : f; };
        for (int i = 0; i < nz; i++) for (int j = 0; j <= i; j++) {
            double tt = 0;                     // the push time by both
            if (i == nz - 1 && j == kTime) tt = -sizes[a0] * sizes[f];
            if (i == nz - 1 && j == ma + kTime) tt = sizes[b0] * sizes[f];
            double3 r = (tau[i] * tau[j]) * (A.acc - B.acc) + tt * (A.v - B.v);
            double3 v = (tau[i] * tau[j]) * (B.jerk - A.jerk) + tt * (B.acc - A.acc);
            if (i < ma) { r += tau[j] * A.v1[i]; v -= tau[j] * A.a1[i]; } else if (i < ma + mb) { r -= tau[j] * B.v1[i - ma]; v += tau[j] * B.a1[i - ma]; }
            if (j < ma) { r += tau[i] * A.v1[j]; v -= tau[i] * A.a1[j]; } else if (j < ma + mb) { r -= tau[i] * B.v1[j - ma]; v += tau[i] * B.a1[j - ma]; }
            if (i < ma) { r += A.r2[i * ma + j]; v -= A.v2[i * ma + j]; }
            else if (i < ma + mb && j >= ma) { r -= B.r2[(i - ma) * mb + j - ma]; v += B.v2[(i - ma) * mb + j - ma]; }
            const double bend = push.slope * (dot(dW[i], dW[j]) + dot(W, v)) + push.bend * dot(W, dW[i]) * dot(W, dW[j]);
            const double h = dot(L, r) + dot(V, v) + onPush * bend;
            H[(size_t)col(i) * NY + col(j)] += h;
            if (i != j) H[(size_t)col(j) * NY + col(i)] += h;
        }
        if (k > 0 && held[n + k - 1] < 0) {
            const int e = a0 + kExtra;
            const Rounded r(y[e] * y[e], smooth);
            H[(size_t)e * NY + e] += 1e6 * onMiddle * (r.slope + r.bend * y[e] * y[e]) * sizes[e] * sizes[e];
        }
    }
    return H;
}

// ---------------------------------------------------------------------------------------------
// Closing the joints
// ---------------------------------------------------------------------------------------------
// Newton with the least scaled change, on the joints and on the limits in `held`, which are brought to 0.
// near: derivatives at a state close to s, used as long as they bring the misses down fast.
bool RouteChain::closeFrom(State& s, const Shape* near, const std::vector<int>& held, int maxIt, Log* log) const {
    const int NY = size(), NJ = (int)s.joints.size(), NR = NJ + (int)held.size();
    auto misses = [&](const State& q) { Vec r = q.joints; for (int i : held) r.push_back(q.limits[i]); return r; };
    auto overHeld = [&](const State& q) { double m = 0; for (int i : held) m = fmax(m, fabs(q.limits[i])); return m; };
    for (int it = 0; it < maxIt; it++) {
        const double m0 = s.miss();
        if (log) (*log)("    joints %2d: %.6g km rms, push %.3f, on the way %.3f, brake %.3f km/s\n", it, m0, 1e3 * s.push, 1e3 * s.middle, 1e3 * s.brake);
        if (!std::isfinite(m0)) return false;
        if (m0 < kClosed && overHeld(s) < 0.01) return true;
        Shape here;
        if (!near) here = shapeOf(s, false);
        const Vec& from = (near ? near : &here)->J;
        // Every condition in units of the change that meets it.
        Vec J((size_t)NR * NY), r = misses(s), unitOf(NR), du(NY);
        for (int i = 0; i < NR; i++) {
            const double* row = &from[(size_t)(i < NJ ? i : NJ + held[i - NJ]) * NY];
            double n = 0; for (int j = 0; j < NY; j++) n += row[j] * row[j];
            unitOf[i] = 1 / sqrt(fmax(n, 1e-30));
            for (int j = 0; j < NY; j++) J[(size_t)i * NY + j] = unitOf[i] * row[j];
            r[i] *= unitOf[i];
        }
        if (!leastChange(J.data(), NR, NY, r.data(), [](double a, int) { return a; },
                         [&](Vec& A) { for (int i = 0; i < NR; i++) A[i * NR + i] += 1e-12; }, du.data())) return false;
        double longest = 0;
        for (double a : du) longest = fmax(longest, fabs(a));
        const double most = longest > 20 ? 20 / longest : 1;
        auto moved = [&](double part) { Vec y = s.y; for (int j = 0; j < NY; j++) y[j] += part * most * du[j] * sizes[j]; return y; };
        auto sane = [&](const Vec& y) {
            for (int k = 0; k < legs(); k++) if (!(y[at(k + 1)] > y[at(k)]) || !(y[partAt(k)] > 0.2 * kFirstPart) || !(y[partAt(k)] < 1 - 0.2 * kFirstPart)) return false;
            for (int k = 1; k < legs(); k++) if (!(y[at(k) + kLow] > 0.9 * trip.radius(body[k])) || !(y[at(k) + kSpeed] > 0)) return false;
            return y[kPush] >= 0 && y[at(legs()) + kPush] >= 0;
        };
        auto far = [&](const State& q) { Vec m = misses(q); double n = 0; for (int i = 0; i < NR; i++) n += pow(m[i] * unitOf[i], 2); return sqrt(n); };
        const double f0 = far(s);
        if (near) {
            const Vec y = moved(1);
            State q;
            if (sane(y) && (q = fly(y), far(q) < 0.2 * f0)) s = std::move(q); else { near = nullptr; it--; }
            continue;
        }
        std::vector<State> tries(10);
        const int k = firstThatPasses((int)tries.size(), 2, [&](int k) {
            const Vec y = moved(ldexp(1.0, -k));
            if (!sane(y)) return false;
            tries[k] = fly(y);
            return far(tries[k]) < f0;
        });
        if (k < 0) return m0 < kNearly && overHeld(s) < 0.05;
        s = std::move(tries[k]);
    }
    return s.miss() < kNearly && overHeld(s) < 0.05;
}

bool RouteChain::close(Log* log) {
    recentre();
    State s = fly(now.y);
    const bool ok = closeFrom(s, nullptr, {}, 60, log);
    now = std::move(s);
    recentre();
    setSizes();
    return ok;
}

bool RouteChain::solveRoughly(Log* log) { return close(log) && shorten(2, 12, log); }

bool RouteChain::solveFinely(const BodySum& all, Log* log) {
    const BodySum* calm = force;
    const double last = margin;
    // At the very tip of what the limits allow, a m/s that the moons take can cost days, or the route. So it is first solved
    // without them and with some room to the limits, and with more room where that is not enough.
    for (double room : { 0.5, 3.0, 10.0 }) {
        margin = fmax(last, fmin(room, 0.05e6 * trip.maxMiddle));
        for (int round = 0; round < 4 && (choosePushes(0.8 * smooth, log) || round == 0); round++) {
            smooth = 10e-6;
            if (!close(log) || !shorten(2, 60, log)) continue;
            smooth = 0.5e-6;
            shorten(1, 60, log);
        }
        const std::vector<Axes> calmAxes = axes;
        const State calmNow = now;
        const std::vector<char> calmPushes = noPush;
        // Then with all bodies and up to the limits.
        margin = last;
        smooth = 0.5e-6;
        setForce(all);
        bool fits = false;
        for (int round = 0; round < 3 && close(log); round++) {
            fits = shorten(1, 30, log);
            if (!choosePushes(0.8 * smooth, log) && fits) break;
        }
        if (fits) {
            for (int k = 1; k < legs(); k++) if (noPush[legs() + k - 1]) now.y[at(k) + kExtra] = 0;
            tolerance = 1e-9;
            return close(log) && now.over() < kKept;
        }
        axes = calmAxes; now = calmNow; noPush = calmPushes;
        force = calm;
        setSizes();
    }
    return false;
}

// Derivatives of the goal: the flight time (h), or the pushes on the way (m/s).
Vec RouteChain::goalSlope(const Shape& d, int NJ, bool leastPush) const {
    const int NY = size();
    if (leastPush) return Vec(&d.J[(size_t)(NJ + kMiddle) * NY], &d.J[(size_t)(NJ + kMiddle) * NY] + NY);
    Vec c(NY, 0.0);
    c[at(legs())] = sizes[at(legs())] / 3600; c[0] = -sizes[0] / 3600;
    return c;
}

// With the rounding, a push that is not worth having ends below about 0.8 times its size instead of at 0. Those are held
// at 0, and one that turns out to be worth more than it costs is let go again. True if that changes something.
bool RouteChain::choosePushes(double small, Log* log) {
    const int n = legs(), NY = size(), NJ = (int)now.joints.size(), NT = NY - NJ, NH = (int)now.limits.size();
    const std::vector<int> held = heldRows();
    // What the joints are worth here (hours of flight per unit), and 1 m/s of the pushes on the way. While these are over
    // their limit: in m/s of them.
    Vec price; double cost = 0;
    if (std::find(noPush.begin(), noPush.end(), 1) != noPush.end()) {
        const Shape d = shapeOf(now, false);
        const Directions dir(d.J, NJ, NY);
        const bool leastPush = now.limits[kMiddle] > kKept;
        const double* Z = &dir.Q[(size_t)NJ * NY];
        Vec c = goalSlope(d, NJ, leastPush), g(NT, 0.0), G((size_t)NH * NT, 0.0), near(NH, 0.0);
        for (int a = 0; a < NT; a++) for (int j = 0; j < NY; j++) g[a] += Z[a * NY + j] * c[j];
        for (int i = 0; i < NH; i++) for (int a = 0; a < NT; a++) for (int j = 0; j < NY; j++) G[(size_t)i * NT + a] += d.J[(size_t)(NJ + i) * NY + j] * Z[a * NY + j];
        for (int i = 0; i < NH; i++) near[i] = now.limits[i] > -0.5 && !(leastPush && i == kMiddle);
        const Vec mu = worthOf(NT, NH, g, G, near);
        for (int i = 0; i < NH; i++) for (int j = 0; j < NY; j++) c[j] += mu[i] * d.J[(size_t)(NJ + i) * NY + j];
        price = dir.balance(c);
        cost = mu[kMiddle] + (leastPush ? 1 : 0);
    }
    bool changed = false;
    for (int i = 0; i < (int)noPush.size(); i++) {
        const bool deep = i < n, was = noPush[i] != 0;
        double size = 0, worth = 0;                        // m/s, and what 1 m/s would bring
        if (!was) size = 1e6 * (deep ? norm(middlePush(now, i)) : fabs(now.y[at(i - n + 1) + kExtra]));
        else for (int j = 0; j < (deep ? 3 : 1); j++) worth = hypot(worth, 10 * price[held[i] + j]);
        const bool hold = was ? worth < 1.01 * cost + 1e-4 : size < 1e6 * small;
        if (log) (*log)("    push %s %d: %s %.4g m/s, worth %.4g, costs %.4g per m/s%s\n", deep ? "on leg" : "at slingshot", deep ? i + 1 : i - n + 1, was ? "held," : "free,", size, worth, cost,
                        hold == was ? "" : hold ? ": hold it" : ": let it go");
        if (hold != was) { noPush[i] = hold; changed = true; }
    }
    if (changed) sum(now);
    return changed;
}

// ---------------------------------------------------------------------------------------------
// The shortest flight within the limits
// ---------------------------------------------------------------------------------------------
bool RouteChain::shorten(double enough, int maxSteps, Log* log) {
    // Pushes on the way that are over their limit: first the least of them nearby.
    sum(now);                                              // (the rounding may have changed)
    if (now.limits[kMiddle] > kKept && !improve(true, 0.5, 40, log)) return false;
    return improve(false, enough, maxSteps, log);
}

// Newton steps on "goal + multipliers x (joints, limits)", as in shortest.h: each step is
//     least  T' u + 1/2 u' (H + rho) u    over the directions u that keep the joints closed
//     with   every limit, taken as linear, kept
// rho keeps the step inside a trust radius. The joints are then closed again, and the step is kept if the goal plus a
// penalty on what is over a limit went down. The goal: the flight time (h), or with leastPush the pushes on the way
// (m/s), until they are within their limit.
bool RouteChain::improve(bool leastPush, double enough, int maxSteps, Log* log) {
    recentre();
    now = fly(now.y);
    const int NY = size(), NJ = (int)now.joints.size(), NT = NY - NJ;
    const int NH = (int)now.limits.size();
    auto goal = [&](const State& s) { return leastPush ? s.limits[kMiddle] : s.flight / 3600; };
    auto over = [&](const State& s) { return s.over() - (leastPush ? fmax(0.0, s.limits[kMiddle]) : 0); };   // of the limits that are not the goal
    Vec penalty(NH, 0.0), mu(NH, 0.0);
    double radius = 1, before = 1e300, overThen = 1e300, goalThen = 1e300;
    int slow = 0;
    // Whether to go on after a stall: with fresh penalties, unless it stalls again without having got anywhere.
    auto freshStart = [&] {
        const double out = over(now), h = goal(now);
        const bool kept = out < kKept, gotOn = kept ? overThen >= kKept || goalThen - h > 2 * enough : out < 0.8 * overThen;
        overThen = out; goalThen = h;
        std::fill(penalty.begin(), penalty.end(), 0.0); std::fill(mu.begin(), mu.end(), 0.0);
        radius = 1; slow = 0; before = 1e300;
        return gotOn;
    };
    for (int it = 0; it < maxSteps && !(leastPush && now.over() < 0.5 * kKept); it++) {
        recentre();
        const State p = now;
        const Shape d = shapeOf(p, true);
        const Vec& J = d.J;
        const Vec c = goalSlope(d, NJ, leastPush);
        const Directions dir(J, NJ, NY);
        if (!dir.ok) { if (log) (*log)("    the joints cannot be moved apart\n"); return false; }
        const double* Z = &dir.Q[(size_t)NJ * NY];         // NT free directions
        const Vec& h = p.limits;
        const Vec un = dir.closing(p.joints);
        // The joints' multipliers that go with the limits' (mu, last step).
        Vec g0 = c;
        for (int i = 0; i < NH; i++) if (mu[i] != 0) for (int j = 0; j < NY; j++) g0[j] += mu[i] * J[(size_t)(NJ + i) * NY + j];
        const Vec lam = dir.balance(g0);
        const Vec full = curvature(p, d, lam, mu[kMiddle] + (leastPush ? 1 : 0));
        Vec H((size_t)NT * NT, 0.0), g(NT, 0.0), G((size_t)NH * NT, 0.0), b(NH);
        for (int a = 0; a < NT; a++) {
            Vec Hz(NY, 0.0);
            for (int i = 0; i < NY; i++) for (int j = 0; j < NY; j++) Hz[i] += full[(size_t)i * NY + j] * Z[a * NY + j];
            for (int e = 0; e < NT; e++) for (int i = 0; i < NY; i++) H[a * NT + e] += Hz[i] * Z[e * NY + i];
            for (int j = 0; j < NY; j++) g[a] += Z[a * NY + j] * c[j];
        }
        for (int a = 0; a < NT; a++) for (int e = 0; e < a; e++) H[a * NT + e] = H[e * NT + a] = 0.5 * (H[a * NT + e] + H[e * NT + a]);
        for (int i = 0; i < NH; i++) {
            if (leastPush && i == kMiddle) { b[i] = 1e9; continue; }   // (its row in G stays 0)
            b[i] = -h[i];
            for (int j = 0; j < NY; j++) b[i] -= J[(size_t)(NJ + i) * NY + j] * un[j];
            for (int a = 0; a < NT; a++) for (int j = 0; j < NY; j++) G[(size_t)i * NT + a] += J[(size_t)(NJ + i) * NY + j] * Z[a * NY + j];
        }
        // The least rho whose step stays inside rad.
        auto stepTo = [&](const Vec& bp, double rad, Vec& w, Vec& m) {
            double lo = 0, hi = 0;                         // too long at lo, fits at hi
            for (int k = 0; k < 60; k++) {
                const double rho = k == 0 ? 0 : hi == 0 ? fmax(1e-6, 10 * lo) : sqrt(fmax(lo, 1e-7) * hi);
                Vec M = H, w1, m1; for (int a = 0; a < NT; a++) M[a * NT + a] += rho;
                double n = 1e300;
                if (convexQP(NT, M, g, NH, G, bp, w1, m1)) { n = 0; for (double a : w1) n += a * a; n = sqrt(n); }
                if (n <= rad) { w = w1; m = m1; hi = rho; if (k == 0 || n > 0.8 * rad) break; }
                else { lo = fmax(rho, 1e-7); if (rho > 1e9) break; }
                if (hi > 0 && hi - lo < 0.01 * hi) break;
            }
            return !w.empty();
        };
        // A limit that is far exceeded cannot be met inside the trust radius: then a part of the way.
        auto step = [&](const Vec& b0, double rad, Vec& w, Vec& m) {
            for (double part : { 1.0, 0.5, 0.25, 0.12, 0.06, 0.03, 0.01, 0.003, 0.001, 0.0 }) {
                Vec bp = b0; for (int i = 0; i < NH; i++) if (h[i] > 0) bp[i] += (1 - part) * h[i];
                if (stepTo(bp, rad, w, m)) return true;
            }
            return false;
        };
        struct Try { State p; Vec m; double gain = 0, reach = 1; };   // reach: how much longer the step could be without the trust radius
        std::vector<Try> tries(6);                         // radius x 1, 0.3, 0.09 ...
        const int k = firstThatPasses((int)tries.size(), 2, [&](int k) {
            Try& t = tries[k];
            Vec w;
            const double rad = radius * pow(0.3, k);
            if (!step(b, rad, w, t.m)) return false;
            double length = 0; for (double a : w) length += a * a;
            t.reach = k == 0 && sqrt(length) > 0.7 * rad ? kWidest / rad : 1;
            t.m = worthOf(NT, NH, g, G, t.m);              // (the step's own multipliers grow without end when it is kept short)
            double planned = 0;                            // what the step should leave over the limits
            for (int i = 0; i < NH; i++) { double a = -b[i]; for (int j = 0; j < NT; j++) a += G[(size_t)i * NT + j] * w[j]; planned += fmax(0.0, a); }
            Vec y = p.y;
            for (int j = 0; j < NY; j++) { double u = un[j]; for (int a = 0; a < NT; a++) u += w[a] * Z[a * NY + j]; y[j] += u * sizes[j]; }
            const State open = fly(y);
            const double out = over(p);
            // Back onto the joints, and onto the limits that hold the step or are crossed: they bend.
            std::vector<int> held;
            for (int i = 0; i < NH; i++) if (t.m[i] > 0) held.push_back(i);
            bool shut = false;
            for (int round = 0; round < 4 && !shut; round++) {
                t.p = open;
                if (!closeFrom(t.p, &d, held, 12, nullptr)) break;
                shut = true;
                for (int i = 0; i < NH; i++) if (t.p.limits[i] > 0.05 && !(leastPush && i == kMiddle)) { held.push_back(i); shut = false; }
            }
            if (!shut) {                                   // while still far over the limits: the joints alone
                t.p = open;
                if (out < 0.1 || !closeFrom(t.p, &d, {}, 12, nullptr)) return false;
            }
            t.gain = goal(p) - goal(t.p);
            for (int i = 0; i < NH; i++) if (!(leastPush && i == kMiddle)) t.gain += (fmax(penalty[i], 2 * t.m[i]) + 1e-3) * (fmax(0.0, h[i]) - fmax(0.0, t.p.limits[i]));
            const double less = out - over(t.p);
            if (out > kFunnel) return less > 0.25 * (out - planned) && less > 1e-3 * out;   // first of all: back to the limits
            return over(t.p) < kFunnel && t.gain > 0;
        });
        if (k < 0) {
            if (log) (*log)("    %2d: no shorter step\n", it);
            if (freshStart()) continue;
            break;
        }
        Try& t = tries[k];
        for (int i = 0; i < NH; i++) penalty[i] = fmax(2 * t.m[i], 0.5 * penalty[i]);
        mu = t.m;
        now = std::move(t.p);
        radius = k == 0 ? fmin(3 * radius, kWidest) : radius * pow(0.3, k);
        if (log) {
            (*log)("    %2d: flight %.4f d, gain %.3g h, radius %.2g, push %.4f, on the way %.4f, brake %.4f km/s; over: %.3g; held by", it, now.flight / kDay,
                   t.gain, radius, 1e3 * now.push, 1e3 * now.middle, 1e3 * now.brake, now.over());
            for (int i = 0; i < NH; i++) if (mu[i] > 0) (*log)(" %d", i);
            (*log)("\n");
        }
        slow = t.gain * t.reach < enough && over(now) < kKept ? slow + 1 : 0;
        bool stalled = slow >= 2;
        if (it % 5 == 4) {
            const double out = over(now);
            stalled = stalled || (out > 1 && before > 1 && out > 0.95 * before);
            before = out;
        }
        if (stalled && !freshStart()) break;
    }
    recentre();
    return now.over() < kKept;
}

// ---------------------------------------------------------------------------------------------
// Quadratic program (Goldfarb and Idnani 1983), small and dense
// ---------------------------------------------------------------------------------------------
bool convexQP(int n, const Vec& M, const Vec& g, int m, const Vec& G, const Vec& b, Vec& w, Vec& mult) {
    Vec L = M;                                             // Cholesky: positive definite?
    for (int i = 0; i < n; i++) {
        for (int k = 0; k < i; k++) L[i * n + i] -= L[i * n + k] * L[i * n + k];
        if (!(L[i * n + i] > 0)) return false;
        L[i * n + i] = sqrt(L[i * n + i]);
        for (int r = i + 1; r < n; r++) {
            for (int k = 0; k < i; k++) L[r * n + i] -= L[r * n + k] * L[i * n + k];
            L[r * n + i] /= L[i * n + i];
        }
    }
    auto forward = [&](const double* a, double* x) {       // L x = a
        for (int i = 0; i < n; i++) { double s = a[i]; for (int k = 0; k < i; k++) s -= L[i * n + k] * x[k]; x[i] = s / L[i * n + i]; }
    };
    // In x = L'w the unlimited least is at -L^-1 g, and limit i is D_i x <= b_i.
    Vec x(n), D((size_t)m * n), len(m, 0.0);
    forward(g.data(), x.data());
    for (double& a : x) a = -a;
    for (int i = 0; i < m; i++) {
        forward(&G[(size_t)i * n], &D[(size_t)i * n]);
        for (int j = 0; j < n; j++) len[i] += D[(size_t)i * n + j] * D[(size_t)i * n + j];
    }
    auto beyond = [&](int i) { double s = -b[i]; for (int j = 0; j < n; j++) s += D[(size_t)i * n + j] * x[j]; return s; };
    std::vector<int> act;                                  // the limits that hold it, with their multipliers u
    Vec u, q, T;                                           // their rows: D_a = T q with orthonormal q
    auto settle = [&] {                                    // after a change of act; x is put exactly onto them (it can come from very far)
        const int k = (int)act.size();
        q.assign((size_t)k * n, 0.0); T.assign((size_t)k * k, 0.0);
        for (int a = 0; a < k; a++) {
            double* qa = &q[(size_t)a * n];
            std::copy(&D[(size_t)act[a] * n], &D[(size_t)act[a] * n] + n, qa);
            for (int pass = 0; pass < 2; pass++) for (int e = 0; e < a; e++) {
                double c = 0; for (int j = 0; j < n; j++) c += qa[j] * q[(size_t)e * n + j];
                T[a * k + e] += c; for (int j = 0; j < n; j++) qa[j] -= c * q[(size_t)e * n + j];
            }
            double c = 0; for (int j = 0; j < n; j++) c += qa[j] * qa[j];
            T[a * k + a] = sqrt(c);
            if (!(c > 0)) return false;
            for (int j = 0; j < n; j++) qa[j] /= T[a * k + a];
            const double off = beyond(act[a]) / T[a * k + a];
            for (int j = 0; j < n; j++) x[j] -= off * qa[j];
        }
        return true;
    };
    for (int round = 0; round < 50 * (m + n); round++) {
        int p = -1; double worst = 0;
        for (int i = 0; i < m; i++) {
            if (std::find(act.begin(), act.end(), i) != act.end()) continue;
            const double s = beyond(i);
            if (s <= 1e-9 * (1 + fabs(b[i]))) continue;
            const double far = len[i] > 0 ? s / sqrt(len[i]) : 1e300;
            if (far > worst) { worst = far; p = i; }
        }
        if (p < 0) {
            w.assign(n, 0.0); mult.assign(m, 0.0);
            for (int i = n - 1; i >= 0; i--) { double s = x[i]; for (int k = i + 1; k < n; k++) s -= L[k * n + i] * w[k]; w[i] = s / L[i * n + i]; }
            for (size_t a = 0; a < act.size(); a++) mult[act[a]] = u[a];
            return true;
        }
        double up = 0;
        for (;;) {
            // D_p = the rows of act times r, plus z square to all of them.
            const int k = (int)act.size();
            Vec z(&D[(size_t)p * n], &D[(size_t)p * n] + n), s(k, 0.0), r(k, 0.0);
            for (int pass = 0; pass < 2; pass++) for (int a = 0; a < k; a++) {
                double c = 0; for (int j = 0; j < n; j++) c += z[j] * q[(size_t)a * n + j];
                s[a] += c; for (int j = 0; j < n; j++) z[j] -= c * q[(size_t)a * n + j];
            }
            for (int a = k - 1; a >= 0; a--) { double c = s[a]; for (int e = a + 1; e < k; e++) c -= T[e * k + a] * r[e]; r[a] = c / T[a * k + a]; }
            double zz = 0; for (double a : z) zz += a * a;
            double t1 = 1e300, t2 = 1e300; int out = -1;
            for (int a = 0; a < k; a++) if (r[a] > 1e-14 && u[a] / r[a] < t1) { t1 = u[a] / r[a]; out = a; }
            if (zz > 1e-14 * len[p]) t2 = beyond(p) / zz;
            const double t = fmin(t1, t2);
            if (t >= 1e300) return false;                  // the limits contradict each other
            for (int a = 0; a < k; a++) u[a] -= t * r[a];
            up += t;
            if (t2 < 1e300) for (int j = 0; j < n; j++) x[j] -= t * z[j];
            const bool full = t2 <= t1;
            if (full) { act.push_back(p); u.push_back(up); }
            else { act.erase(act.begin() + out); u.erase(u.begin() + out); }
            if (!settle()) return false;
            if (full) break;
        }
    }
    return false;
}

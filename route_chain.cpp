#include "route_chain.h"
#include "long_flight.h"
#include "parallel.h"
#include "solve.h"
#include "text.h"
#include "two_body.h"
#include <algorithm>
#include <cmath>

using route::Log;
using route::Track;
using route::World;
using Vec = std::vector<double>;

namespace {

constexpr double kDay = 86400;
constexpr double kDiff = 0.002;                // steps of the differences, in usual changes
constexpr double kClosed = 0.05, kNearly = 5;  // km: closed; and close enough where no step brings it down (the check flight takes it from there)
constexpr double kFar = 1e5;                   // km: a plan is this far off in full physics: see followPlan()
constexpr double kFunnel = 30;                 // the earliest arrival is looked for no further than this over the limits (m/s, km, h)
constexpr double kFirstPart = 0.02;            // a deep-space push keeps this part of the leg away from its ends
constexpr double kBetweenBurns = 60;           // and at least so long, s, between it and the burns there
constexpr double kBigMoon = 1e-6;              // GM, Mm^3/s^2 (the Moon 4.9e-6, Triton 1.4e-6, Rhea 0.15e-6)
constexpr double kKept = 0.1;                  // limits are kept: together no more than this over them (they have `margin` to spare)
constexpr double kWidest = 60;                 // the widest trust radius, in usual changes
constexpr int kTotal = 0;                       // the fuel (push, pushes on the way and brake together), among State::limits

// The size of a push, rounded off where it is about nothing: p^2 / sqrt(p^2 + e^2), so that its derivatives exist at 0.
struct Rounded {
    double value, slope, bend;                 // the size; d/dp divided by p; and (d2/dp2 - slope) / p^2
    Rounded(double p2, double e) {
        const double q2 = p2 + e * e, q = sqrt(q2);
        value = p2 / q; slope = (p2 + 2 * e * e) / (q2 * q); bend = -(p2 + 4 * e * e) / (q2 * q2 * q);
    }
};

// The first one alone, because it mostly passes and keeps all cores busy by itself; then two at a time.
int firstOrNext(int n, const std::function<bool(int)>& attempt) {
    if (attempt(0)) return 0;
    const int k = firstThatPasses(n - 1, 2, [&](int i) { return attempt(i + 1); });
    return k < 0 ? -1 : k + 1;
}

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

// The step of a trust region: least g'w + 1/2 w'Hw with G w <= b (m rows) and |w| <= rad, where H may bend down. False if
// no such w keeps the limits. mult: the limits' multipliers.
bool boundedStep(int n, const Vec& H, const Vec& g, int m, const Vec& G, const Vec& b, double rad, Vec& w, Vec& mult) {
    auto times = [n](const Vec& A, const Vec& x) { Vec y(n, 0.0); for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) y[i] += A[(size_t)i * n + j] * x[j]; return y; };
    auto inner = [n](const double* x, const double* y) { double s = 0; for (int j = 0; j < n; j++) s += x[j] * y[j]; return s; };
    auto length = [&](const Vec& x) { return sqrt(inner(x.data(), x.data())); };
    auto model = [&](const Vec& x) { return inner(g.data(), x.data()) + 0.5 * inner(x.data(), times(H, x).data()); };
    // The least rho >= 0 with which H + rho bends up everywhere and the step stays inside rad.
    auto solve = [&](const Vec& H, const Vec& g, Vec& w, Vec& mult) {
        double lo = 0, hi = 0;                             // too long at lo, fits at hi
        for (int k = 0; k < 60; k++) {
            const double rho = k == 0 ? 0 : hi == 0 ? fmax(1e-6, 10 * lo) : sqrt(fmax(lo, 1e-7) * hi);
            Vec M = H, w1, m1; for (int a = 0; a < n; a++) M[(size_t)a * n + a] += rho;
            const double len = convexQP(n, M, g, m, G, b, w1, m1) ? length(w1) : 1e300;
            if (len <= rad) { w = w1; mult = m1; hi = rho; if (k == 0 || len > 0.8 * rad) break; }
            else { lo = fmax(rho, 1e-7); if (rho > 1e9) break; }
            if (hi > 0 && hi - lo < 0.01 * hi) break;
        }
        return hi;
    };
    double rho = solve(H, g, w, mult);
    if (w.empty()) return false;
    if (rho == 0 || length(w) > 0.7 * rad) return true;

    // rho is there because H bends down somewhere, not because of the radius. Across the limits that hold the step that does
    // not matter: H may be stiffened there, as the step ends on them.
    std::vector<Vec> on; Vec place;                        // those limits' directions, orthonormal, and where the step meets them
    for (int i = 0; i < m; i++) if (mult[i] > 0) {
        Vec a(&G[(size_t)i * n], &G[(size_t)i * n] + n);
        const double full = length(a);
        for (int pass = 0; pass < 2; pass++) for (const Vec& o : on) { const double s = inner(o.data(), a.data()); for (int j = 0; j < n; j++) a[j] -= s * o[j]; }
        const double left = length(a);
        if (!(left > 1e-8 * full)) continue;
        for (double& x : a) x /= left;
        place.push_back(inner(a.data(), w.data())); on.push_back(a);
    }
    if (!on.empty()) {
        double most = 0; for (double a : H) most = fmax(most, fabs(a));
        const double stiff = 100 * n * most;
        Vec H2 = H, g2 = g, w2, m2;
        for (size_t k = 0; k < on.size(); k++) for (int i = 0; i < n; i++) {
            g2[i] -= stiff * place[k] * on[k][i];
            for (int j = 0; j < n; j++) H2[(size_t)i * n + j] += stiff * on[k][i] * on[k][j];
        }
        const double rho2 = solve(H2, g2, w2, m2);
        if (!w2.empty() && model(w2) < model(w)) { w = w2; mult = m2; rho = rho2; }
        if (rho == 0 || length(w) > 0.7 * rad) return true;
    }

    // Else H bends down along the limits, and g does not show it: from the step on along that direction to the radius.
    auto along = [&](Vec& x) { for (int pass = 0; pass < 2; pass++) for (const Vec& o : on) { const double s = inner(o.data(), x.data()); for (int j = 0; j < n; j++) x[j] -= s * o[j]; } };
    Vec P(H);                                              // H along the limits, + rho
    for (int i = 0; i < n; i++) { Vec row(&P[(size_t)i * n], &P[(size_t)i * n] + n); along(row); std::copy(row.begin(), row.end(), &P[(size_t)i * n]); }
    for (int j = 0; j < n; j++) { Vec col(n); for (int i = 0; i < n; i++) col[i] = P[(size_t)i * n + j]; along(col); for (int i = 0; i < n; i++) P[(size_t)i * n + j] = col[i]; }
    for (int i = 0; i < n; i++) P[(size_t)i * n + i] += rho;
    Vec z(n);
    for (int j = 0; j < n; j++) z[j] = (j % 2 ? -1.0 : 1.0) / (1 + j);
    for (int it = 0; it < 12; it++) {
        along(z);
        const double len = length(z);
        if (!(len > 0)) return true;
        for (double& x : z) x /= len;
        Vec x;
        if (it < 11 && !solveLinear(P, z, n, x)) return true;
        if (it < 11) z = x;
    }
    if (inner(z.data(), times(H, z).data()) > 0) return true;
    const double wz = inner(w.data(), z.data()), root = sqrt(fmax(0.0, wz * wz + rad * rad - inner(w.data(), w.data())));
    const Vec from = w;
    for (double t : { root - wz, -root - wz }) {
        for (int i = 0; i < m; i++) if (!(mult[i] > 0)) {  // as far as the other limits let it
            const double s = inner(&G[(size_t)i * n], z.data()), left = fmax(0.0, b[i] - inner(&G[(size_t)i * n], from.data()));
            if (s * t > left) t = left / s;
        }
        Vec x = from;
        for (int j = 0; j < n; j++) x[j] += t * z[j];
        if (model(x) < model(w)) w = x;
    }
    return true;
}

// A flattened body's potential in the direction p from it is -GM/r (1 + k/r^2). This is k (0: a round body).
double flattening(const BodySum& F, int body, double3 p) {
    const BodySum::Flat& f = F.flat[body];
    const double s = dot(p, f.pole);
    return 0.5 * f.J2 * f.R * f.R * (1 - 3 * s * s);
}
// The speed at the low point of an orbit: energy and turning speed are the same at both ends, or it stays at one distance.
double lowSpeed(double mu, double k, double low, double high) {
    if (high - low < 1e-6 * low) return sqrt(mu / low * (1 + 3 * k / (low * low)));
    auto well = [&](double r) { return mu / r * (1 + k / (r * r)); };
    return sqrt(2 * (well(low) - well(high)) / (1 - low * low / (high * high)));
}
// Coasts around a body alone for some minutes.
void alongOrbit(const BodySum& F, int body, double mu, double dt, double3& r, double3& v) {
    const BodySum::Flat& f = F.flat[body];
    if (f.J2 == 0) { double3 r1, v1; if (keplerStep(r, v, dt, mu, r1, v1)) { r = r1; v = v1; } return; }
    auto pull = [&](double3 x) { const double d = norm(x); return (-mu / (d * d * d)) * x + oblateJ2Accel(x, f.pole, mu, f.J2, f.R); };
    constexpr int steps = 16;
    const double h = dt / steps;
    for (int i = 0; i < steps; i++) {
        const double3 v1 = v, a1 = pull(r), v2 = v + 0.5 * h * a1, a2 = pull(r + 0.5 * h * v1), v3 = v + 0.5 * h * a2, a3 = pull(r + 0.5 * h * v2),
                      v4 = v + h * a3, a4 = pull(r + h * v3);
        r += h / 6 * (v1 + 2 * v2 + 2 * v3 + v4); v += h / 6 * (a1 + 2 * a2 + 2 * a3 + a4);
    }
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
        const bool target = node > 0;
        const double mu = trip.gm(body[node]), low = target ? trip.toLow : trip.fromLow, high = target ? trip.toHigh : trip.fromHigh;
        double3 r = (low + fit[target].low) * p, v = (lowSpeed(mu, flattening(*force, body[node], p), low, high) + fit[target].speed) * q;
        const double half = 0.5 * u[kPush];
        alongOrbit(*force, body[node], mu, target ? trip.ship.timeFor(given[node] - half, half) : -trip.ship.timeFor(given[node], half), r, v);
        s.r = B.r + r; s.v = B.v + v;
    } else {
        s.r = B.r + u[kLow] * p; s.v = B.v + u[kSpeed] * q;
    }
    return s;
}

RouteChain::Burn RouteChain::burnAt(int node, const double* u, double more) const {
    const double push = isEnd(node) ? u[kPush] : u[kExtra], dv = fabs(push), begin = given[node] + more - (node == legs() ? dv : 0);
    Burn b;
    if (node == 0) b.after = trip.ship.timeFor(begin, dv);
    else if (node == legs()) b.before = trip.ship.timeFor(begin, dv);
    else { b.before = trip.ship.timeFor(begin, 0.5 * dv); b.after = trip.ship.timeFor(begin + 0.5 * dv, 0.5 * dv); }
    b.e = trip.ship.burnFrom(begin, u[kTime] - b.before);
    b.e.body = body[node]; b.e.sgn = (node == legs()) != (push < 0) ? -1 : 1;
    return b;
}

ShipState RouteChain::arc(const BodySum& pull, int node, const double* u, bool forward, double tEnd, LongFlight::Steps& steps) const {
    const Burn b = burnAt(node, u);
    const double dur = forward ? b.after : -b.before;
    LongFlight f(pull, shipAt(node, u), tolerance);
    if (!steps.coast.empty()) { f.burnAndCoast(b.e, dur, tEnd, steps); return f.state(); }
    const bool there = f.burnAndCoast(b.e, dur, tEnd, kMaxArcSteps, steps);
    ShipState s = f.state();
    if (!there) { s.t = tEnd; s.r.x = NAN; }
    return s;
}

RouteChain::State RouteChain::fly(const Vec& y) const {
    State s;
    s.y = y;
    s.ahead.resize(legs()); s.back.resize(legs()); s.steps.resize(2 * legs());
    parallelFor(2 * legs(), [&](int k) {
        const int leg = k / 2, node = leg + k % 2;
        (k % 2 ? s.back : s.ahead)[leg] = arc(*force, node, &y[at(node)], k % 2 == 0, pushTime(y, leg), s.steps[k]);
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
    s.flight = y[at(n)] - y[0]; s.arrival = y[at(n)];
    s.limits = { 1e6 * (s.total() + spare - trip.maxTotal) + margin,
                 (trip.leaveFrom - y[0]) / 3600, (y[0] - trip.leaveTo) / 3600, (y[at(n)] - latest) / 3600, -1e6 * s.push, -1e6 * s.brake };
    for (int k = 1; k < n; k++) s.limits.push_back(1e3 * (lowest(k) - y[at(k) + kLow]) + margin);
    for (int k = 0; k < n; k++) { s.limits.push_back(100 * (kFirstPart - y[partAt(k)])); s.limits.push_back(100 * (y[partAt(k)] - 1 + kFirstPart)); }
    // One burn after the other (minutes). Without this a leg could go back in time, and the arrival would seem the earlier for it.
    for (int k = 0; k < n; k++) {
        const double push = pushTime(y, k);
        s.limits.push_back((y[at(k)] + busy[k].atBegin - push) / 60); s.limits.push_back((push + busy[k].atEnd - y[at(k + 1)]) / 60);
    }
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
BodySum calmForce(const World& w, const Trip& trip, const std::vector<int>& route) {
    std::vector<int> moons;
    auto in = [](const std::vector<int>& some, int b) { return std::find(some.begin(), some.end(), b) != some.end(); };
    for (int b = 0; b < NUM_BODIES; b++) if (isMoon(b) && b != trip.from && b != trip.to && !in(trip.passBodies, b) && !in(route, b)) moons.push_back(b);
    return w.force->without(moons);
}

RouteChain::RouteChain(const World& w, const Trip& trip, const Plan& plan, const BodySum& force)
    : w(w), trip(trip), force(&force), calm(&force), latest(trip.latest) {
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
    smooth = fmin(smooth, trip.maxTotal / 280);            // (with little fuel, small pushes for less than they cost mislead)
    noPush.assign(2 * legs() - 1, 0);
    given.assign(N, 0.0);
    busy.assign(legs(), {});
    Vec y(size(), 0.0);
    for (int k = 0; k < N; k++) {
        const PlanNode& p = plan.nodes[k];
        double* u = &y[at(k)];
        u[kTime] = p.t;
        if (isEnd(k)) {
            u[kPush] = trip.timed(k > 0, fabs(p.after - p.before));
            const double half = 0.5 * u[kPush];
            if (k > 0) given[k] = trip.maxTotal;
            u[kTime] += k == 0 ? -trip.ship.timeFor(0, half) : trip.ship.timeFor(given[k] - half, half);
        } else {
            double before = p.before, after = p.after;
            if ((k == 1 && plan.wide[0]) || (k == N - 2 && plan.wide[1])) {   // (a loop's length hangs on every m/s there)
                const double more = 2 * trip.gm(p.body) * flattening(force, p.body, p.place) / (p.low * p.low * p.low);
                before = sqrt(before * before + more); after = sqrt(after * after + more);
            }
            u[kLow] = p.low; u[kSpeed] = 0.5 * (before + after); u[kExtra] = after - before;
        }
        if (k > 0 && k < N - 1) given[k] = given[k - 1] + (k == 1 ? y[kPush] : fabs(y[at(k - 1) + kExtra])) + norm(plan.middle[k - 1]);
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
        const double3 r = p.low * p.place, v = (k == 0 ? p.after : p.before) * p.flight;
        aimEnd(k, p.body == trip.centre ? halfWay(k, p.t, r, v) : farSpeed(r, v, trip.gm(p.body), k == 0));
    }
    now = fly(now.y);
    if (now.miss() > kFar) followPlan(plan);
}

// The plan's arcs take the planets for points. What that is off grows along a slow leg to millions of km at its push, too far
// for close(). So first every body on its own: its unknowns change until the flight to it and the one from it go through the
// places of those pushes. A wide loop may turn around the planet, only the distance of its push and the height above the moon's
// orbit count: the moon's flight then goes to where that push is.
void RouteChain::followPlan(const Plan& plan) {
    const int n = legs();
    Vec y = now.y, when(n);
    std::vector<double3> where(n);
    for (int k = 0; k < n; k++) {
        const ShipState& p = plan.middleAt[k];
        double3 r, v;
        when[k] = pushTime(y, k);
        if (!keplerStep(p.r, when[k] < p.t ? p.v : p.v + plan.middle[k], when[k] - p.t, trip.gm(trip.centre), r, v)) r = p.r;
        where[k] = force->body(trip.centre, when[k]).r + r;
    }
    auto onLoop = [&](int leg) { return plan.wide[leg > 0] && (leg == 0 || leg == n - 1); };
    auto follow = [&](int k) {
        const int m = own(k), first = k > 0 ? 0 : 1, last = k < n ? 1 : 0;
        const double* size = &sizes[at(k)];
        struct Try { Vec u, r; double3 at[2]{}; LongFlight::Steps steps[2]; double far = 1e300; };
        auto flown = [&](Vec u, const LongFlight::Steps* same) {
            Try q;
            for (int side = first; side <= last; side++) {   // 0: the flight to it, 1: the one from it
                const int leg = k - 1 + side;
                if (same) q.steps[side] = same[side];
                q.at[side] = arc(*force, k, u.data(), side == 1, when[leg], q.steps[side]).r;
                const double3 d = 1e3 * (q.at[side] - where[leg]);
                if (onLoop(leg) && !isEnd(k)) {
                    const int moon = body[leg == 0 ? 0 : n];
                    const ShipState P = force->body(body[k], when[leg]), M = force->body(moon, when[leg]);
                    q.r.insert(q.r.end(), { 1e3 * (norm(q.at[side] - P.r) - norm(where[leg] - P.r)), dot(d, unit(cross(M.r - P.r, M.v - P.v))) });
                } else q.r.insert(q.r.end(), { d.x, d.y, d.z });
            }
            q.far = rms(q.r.data(), (int)q.r.size());
            q.u = std::move(u);
            return q;
        };
        Try best = flown(Vec(&now.y[at(k)], &now.y[at(k)] + m), nullptr);
        const int NR = (int)best.r.size();
        for (int it = 0; it < 40 && best.far > 100; it++) {
            Vec J((size_t)NR * m), du(m);
            for (int j = 0; j < m; j++) {
                Vec a = best.u, b = best.u;
                a[j] += kDiff * size[j]; b[j] -= kDiff * size[j];
                const Vec ra = flown(a, best.steps).r, rb = flown(b, best.steps).r;
                for (int i = 0; i < NR; i++) J[(size_t)i * m + j] = (ra[i] - rb[i]) / (2 * kDiff);
            }
            if (!leastChange(J.data(), NR, m, best.r.data(), [](double a, int) { return a; }, [](Vec&) {}, du.data())) break;
            double longest = 0;
            for (double a : du) longest = fmax(longest, fabs(a));
            Try next;
            for (double part = longest > 20 ? 20 / longest : 1; part > 1e-3 && !(next.far < best.far); part *= 0.5) {
                Vec u = best.u;
                for (int j = 0; j < m; j++) u[j] += part * du[j] * size[j];
                if (isEnd(k) ? u[kPush] >= 0 : u[kLow] > 0.9 * trip.radius(body[k]) && u[kSpeed] > 0) next = flown(u, nullptr);
            }
            if (!(next.far < best.far)) break;
            best = std::move(next);
        }
        std::copy(best.u.begin(), best.u.end(), &y[at(k)]);
        for (int side = first; side <= last; side++) if (onLoop(k - 1 + side) && !isEnd(k)) where[k - 1 + side] = best.at[side];
    };
    auto later = [&](int k) { return (k == 0 && plan.wide[0]) || (k == n && plan.wide[1]); };
    parallelFor(n + 1, [&](int k) { if (!later(k)) follow(k); });
    for (int k : { 0, n }) if (later(k)) follow(k);
    for (int k = 0; k < n; k++) {
        const double a = y[at(k)], b = y[at(k + 1)];
        y[partAt(k)] = (when[k] - a) / (b - a);
        if (!(b > a) || !(y[partAt(k)] > kFirstPart) || !(y[partAt(k)] < 1 - kFirstPart)) return;
    }
    const State s = fly(y);
    if (s.miss() < now.miss()) now = s;
}

// The last leg from the moon's planet to the moon (the first one back): its push is far outside the moon's orbit then, but still
// near the planet. (Else it is a loop around the Sun.)
bool RouteChain::wideLoop(bool target) const {
    const int k = target ? legs() - 1 - rounds[1] : rounds[0], moon = body[target ? legs() : 0];
    if (k < 0 || k >= legs() || !isMoon(moon) || body[target ? k : k + 1] != parentOf(moon) || trip.aroundPlanet()) return false;
    const double t = pushTime(now.y, k);
    const double3 P = force->body(parentOf(moon), t).r;
    const double far = norm(now.ahead[k].r - P);
    return far > 1.3 * norm(force->body(moon, t).r - P) && far < 0.4 * trip.hill(parentOf(moon), norm(P - force->body(trip.centre, t).r));
}

std::string RouteChain::name() const {
    std::string s;
    const int n = legs();
    auto times = [](int rounds, const char* what) { return rounds ? fmt(" (%s %s)", rounds > 1 ? "three" : "two", what) : std::string(); };
    for (int k = 0; k <= n; k++) {
        if ((k > 0 && k <= rounds[0]) || (k < n && k >= n - rounds[1])) continue;
        s += (k > 0 ? ", " : "") + std::string(kBodyNames[body[k]]) + (k == 0 ? times(rounds[0], "burns") : k == n ? times(rounds[1], "burns") : "");
        if ((k == rounds[0] + 1 && wideLoop(false)) || (k == n - rounds[1] - 1 && wideLoop(true))) s += kWideLoop;
    }
    return s;
}

bool RouteChain::addPass(const Track& track, int passed) {
    const int n = legs();
    if (passed == body[0] || passed == body[n]) return false;
    const Vec was = now.y;
    const double mu = trip.gm(passed);
    double least = 1e300, t = 0;
    double3 r{}, v{};
    for (const ShipState& s : track) {
        if (s.t <= was[at(0)] || s.t >= was[at(n)]) continue;
        const ShipState B = force->body(passed, s.t);
        const double far = norm(s.r - B.r);
        if (far < least) { least = far; t = s.t; r = s.r - B.r; v = s.v - B.v; }
    }
    const double fast2 = dot(v, v) - 2 * mu / fmax(least, 1e-9);   // of the speed far out
    if (least > 100 * trip.lowestPass(passed) || !(fast2 > 0)) return false;
    int k = 0;
    while (k < n - 1 && was[at(k + 1)] < t) k++;
    // The closest point of the flight past it, or the lowest one allowed there.
    const double3 h = cross(r, v), e = (1 / mu) * cross(v, h) - unit(r), place = unit(e), flight = unit(cross(h, place));
    const double low = fmax(dot(h, h) / mu / (1 + norm(e)), trip.lowestPass(passed));
    t -= dot(r, v) / dot(v, v);
    insertPass(k, passed, { place, flight, cross(place, flight) }, { t, 0, 0, 0, low, sqrt(fast2 + 2 * mu / low), 0 });
    noPush[legs() + k] = 1;
    visit();
    now = fly(now.y);
    weigh();
    return true;
}

// A round between two pushes at the start (two brakes at the target) may be as low as the start (target) orbit itself.
double RouteChain::lowest(int node) const {
    const double low = trip.lowestPass(body[node]);
    return node <= rounds[0] ? fmin(low, trip.fromLow) : node >= legs() - rounds[1] ? fmin(low, trip.toLow) : low;
}

bool RouteChain::splitPush(bool target, double part) {
    recentre();
    const int node = target ? legs() : 0, b = body[node], parent = parentOf(b);
    double* end = &now.y[at(node)];
    const double mu = trip.gm(b), push = end[kPush];
    auto half = [&](double dv) { return target ? -trip.ship.timeFor(given[node] - 0.5 * dv, 0.5 * dv) : trip.ship.timeFor(0, 0.5 * dv); };
    // The low point and the speed there in the orbit itself.
    const ShipState S = shipAt(node, end), B = force->body(b, S.t);
    const double tLow = S.t + half(push);
    double3 r = S.r - B.r, v = S.v - B.v;
    alongOrbit(*force, b, mu, tLow - S.t, r, v);
    // The round between goes up to a tenth of the way to where the body's gravity ends, at most.
    const double low = norm(r), v0 = norm(v), highest = 0.1 * norm(B.r - force->body(parent, S.t).r) * cbrt(mu / (3 * trip.gm(parent)));
    const double v1 = fmin(v0 + part * push, sqrt(2 * mu * highest / (low * (low + highest)))), here = v1 - v0, rest = push - here;
    if (here < 0.05 * push || rest < 0.05 * push) return false;
    const double axis = 1 / (2 / low - v1 * v1 / mu), round = 2 * kPi * sqrt(axis * axis * axis / mu);
    rounds[target]++;
    const double lowThen = fmax(low, fmin(trip.lowestPass(b), target ? trip.toLow : trip.fromLow)), v2 = sqrt(v1 * v1 + 2 * mu / lowThen - 2 * mu / low);
    end[kTime] = tLow + (target ? round : -round) - half(here);
    end[kPush] = here;
    insertPass(target ? node - 1 : 0, b, axes[node], { tLow, 0, 0, 0, lowThen, v2 + 0.5 * rest, target ? -rest : rest });
    now = fly(now.y);
    weigh();
    return true;
}

double RouteChain::turnOf(int moon, double t) const {
    const ShipState M = force->body(moon, t), P = force->body(parentOf(moon), t);
    const double mu = trip.gm(moon) + trip.gm(parentOf(moon));
    const double3 v = M.v - P.v;
    const double axis = 1 / (2 / norm(M.r - P.r) - dot(v, v) / mu);
    return 2 * kPi * sqrt(axis * axis * axis / mu);
}

int RouteChain::moonAt(bool target) const {
    const int n = legs(), end = target ? n : 0, next = target ? n - rounds[1] - 1 : rounds[0] + 1;
    if (isMoon(body[end])) return body[end];
    return next > 0 && next < n && isMoon(body[next]) && parentOf(body[next]) == body[end] ? body[next] : -1;
}

bool RouteChain::shiftEnd(bool target, int turns) {
    const int n = legs(), way = target ? -1 : 1, end = target ? n : 0, moon = moonAt(target);
    if (moon < 0) return false;
    int last = end + way * rounds[target];                 // what moves: the rounds there, and the pass of the moon, or of its planet
    if (last + way > 0 && last + way < n && (body[last + way] == moon || body[last + way] == parentOf(moon))) last += way;
    const double shift = turns * turnOf(moon, now.y[at(end)]);
    for (int k = end; k != last + way; k += way) now.y[at(k)] += shift;
    now = fly(now.y);
    weigh();
    return true;
}

void RouteChain::insertPass(int k, int passed, const Axes& there, const Vec& own) {
    const int n = legs();
    const Vec was = now.y;
    // The leg k is now two: its push stays where it was, and the other one has none.
    const double a = was[at(k)], b = was[at(k + 1)], push = pushTime(was, k), t = own[kTime];
    const bool before = push < t;
    auto inside = [](double part) { return fmin(1 - 2 * kFirstPart, fmax(2 * kFirstPart, part)); };
    Vec y(was.begin(), was.begin() + at(k + 1)), parts(was.begin() + partAt(0), was.end());
    y.insert(y.end(), own.begin(), own.end());
    y.insert(y.end(), was.begin() + at(k + 1), was.begin() + partAt(0));
    parts[k] = before ? inside((push - a) / (t - a)) : 0.5;
    parts.insert(parts.begin() + k + 1, before ? 0.5 : inside((push - t) / (b - t)));
    y.insert(y.end(), parts.begin(), parts.end());
    noPush.insert(noPush.begin() + n + k, 0);
    noPush.insert(noPush.begin() + (before ? k + 1 : k), 1);
    given.insert(given.begin() + k + 1, given[k]);
    body.insert(body.begin() + k + 1, passed);
    axes.insert(axes.begin() + k + 1, there);
    busy.assign(legs(), {});
    offset.clear();
    int first = 0;
    for (int i = 0; i <= legs(); i++) { offset.push_back(first); first += isEnd(i) ? kPush + 1 : kExtra + 1; }
    offset.push_back(first);
    now.y = y;
    tolerance = 1e-7;
    setSizes();
}

void RouteChain::visit() {
    ownCalm = std::make_shared<const BodySum>(calmForce(w, trip, body));
    calm = ownCalm.get();
}

void RouteChain::setForce(const BodySum& f) {
    force = &f;
    setSizes();
    now = fly(now.y);
}

// The start orbit's last (the target orbit's first) high point and the low point before (after) it, flown. False if there
// are none.
bool RouteChain::flownOrbit(int node, double& low, double& high) const {
    const int b = body[node];
    const double mu = trip.gm(b), a = node > 0 ? 0.5 * (trip.toLow + trip.toHigh) : 0.5 * (trip.fromLow + trip.fromHigh);
    const double half = (node > 0 ? kPi : -kPi) * sqrt(a * a * a / mu);
    LongFlight f(*force, shipAt(node, &now.y[at(node)]), 1e-9);
    for (double* r : { &high, &low }) {
        // Half an orbit on, then to where the distance does not change any more.
        if (!f.coast(f.state().t + half, kMaxArcSteps)) return false;
        double off = 1e300;
        for (int i = 0; i < 20 && fabs(off) > 1e-3; i++) {
            const ShipState s = f.state(), B = force->body(b, s.t);
            const double3 d = s.r - B.r, v = s.v - B.v;
            *r = norm(d);
            const double most = 0.2 * fabs(half);
            off = fmax(-most, fmin(most, -dot(d, v) / (dot(v, v) - mu / *r)));
            if (!std::isfinite(off) || !f.coast(s.t + off, kMaxArcSteps)) return false;
        }
        if (fabs(off) > 1e-3) return false;
    }
    return true;
}

// How uneven the first round of a round target orbit is: by how much it is higher on average than asked for, and by how much
// it is higher half a round after the brake than right after it (both in parts of its size).
bool RouteChain::flownRound(double* off) const {
    const int b = body.back();
    const double low = trip.toLow, quarter = 0.5 * kPi * sqrt(low * low * low / trip.gm(b));
    LongFlight f(*force, shipAt(legs(), &now.y[at(legs())]), 1e-9);
    double r[4];
    for (int k = 0; k < 4; k++) {
        if (k > 0 && !f.coast(f.state().t + quarter, kMaxArcSteps)) return false;
        r[k] = norm(f.state().r - force->body(b, f.state().t).r);
    }
    off[0] = 0.25 * (r[0] + r[1] + r[2] + r[3]) / low - 1; off[1] = (r[2] - r[0]) / low;
    return std::isfinite(off[0] + off[1]);
}

double RouteChain::weigh() {
    double most = 0, before = now.y[kPush];
    const int n = legs();
    auto pushOn = [&](int leg) { return noPush[leg] ? 0 : norm(middlePush(now, leg)); };   // (where it is held at 0: what is left there is no push)
    for (int k = 1; k <= n; k++) {
        before += pushOn(k - 1);
        // More than all the fuel is no route yet: it ends with empty tanks.
        const double is = k < n ? before : fmin(before + now.y[at(n) + kPush], trip.maxTotal);
        most = fmax(most, fabs(is - given[k]));
        if (k < n) { given[k] = is; before += fabs(now.y[at(k) + kExtra]); continue; }
        // The way to the target stays as it is: the brake makes up for the change.
        const double3 far = farOut(n, &now.y[at(n)]);
        given[n] = is;
        if (dot(far, far) > 0) aimEnd(n, far);
    }
    double burned = now.y[kPush];
    for (int k = 0; k < n; k++) {
        const double push = pushOn(k), half = trip.ship.middleOf(burned, push);
        busy[k].atBegin = burnAt(k, &now.y[at(k)]).after + half + kBetweenBurns;
        busy[k].atEnd = burnAt(k + 1, &now.y[at(k + 1)]).before + trip.ship.timeFor(burned, push) - half + kBetweenBurns;
        burned += push + (k + 1 < n ? fabs(now.y[at(k + 1) + kExtra]) : 0);
    }
    return most;
}

void RouteChain::fitOrbits(Log* log) {
    for (int k = 0; k < 2; k++) {
        const bool round = trip.isRound(k > 0);
        if (round && k == 0) continue;                     // (nobody asks how even it was)
        const int node = k ? legs() : 0;
        const double low = k ? trip.toLow : trip.fromLow, high = k ? trip.toHigh : trip.fromHigh, speed = k ? trip.targetSpeed() : trip.startSpeed();
        // Newton on the low point and the speed there, until the flown orbit has both points. A round one is as even as it can be:
        // the pull of a planet close by would make 50 km of it at Io.
        auto miss = [&](const OrbitFit& e, double* r) {
            const OrbitFit was = fit[k];
            fit[k] = e;
            double lo, hi;
            const bool ok = round ? flownRound(r) : flownOrbit(node, lo, hi);
            fit[k] = was;
            if (!ok) return 1e300;
            if (!round) { r[0] = lo / low - 1; r[1] = hi / high - 1; }
            return hypot(r[0], r[1]);
        };
        OrbitFit o = fit[k];
        double r[2], m = miss(o, r);
        for (int it = 0; it < 12 && m > 1e-8 && m < 1; it++) {
            const double h[2] = { 1e-5 * low, 1e-6 * speed };
            double x[2], z[2];
            if (miss({ o.low + h[0], o.speed }, x) > 1 || miss({ o.low, o.speed + h[1] }, z) > 1) break;
            const double a = (x[0] - r[0]) / h[0], c = (x[1] - r[1]) / h[0], e = (z[0] - r[0]) / h[1], g = (z[1] - r[1]) / h[1], det = a * g - e * c;
            const double dLow = -(g * r[0] - e * r[1]) / det, dSpeed = -(a * r[1] - c * r[0]) / det;
            bool better = false;
            for (double part = 1; part > 0.02 && !better; part *= 0.5) {
                const OrbitFit t{ o.low + part * dLow, o.speed + part * dSpeed };
                double q[2];
                const double n = miss(t, q);
                if (n < m) { better = true; o = t; m = n; r[0] = q[0]; r[1] = q[1]; }
            }
            if (!better) break;
        }
        // The way to the orbit stays as it is: the burn makes up for the change.
        const double3 far = farOut(node, &now.y[at(node)]);
        fit[k] = m < 1e-4 ? o : OrbitFit{};                // (no such orbit holds here: the check tells)
        if (dot(far, far) > 0) aimEnd(node, far);
        if (log) (*log)("    %s orbit: low point %+.3f km, speed %+.3f m/s, missed by %.2g\n", k ? "target" : "start", 1e3 * fit[k].low, 1e6 * fit[k].speed, m);
    }
}

// Where a flight that is at (r, v) from the trip's centre at time t is (after the start, before the target) when the leg's
// push comes, divided by the leg's time until then. An orbit around the centre is left into another one, so there is no
// speed far out to aim by; this serves the same way.
double3 RouteChain::halfWay(int node, double t, double3 r, double3 v) const {
    const double push = pushTime(now.y, node == 0 ? 0 : legs() - 1);
    double3 at, speed;
    if (!keplerStep(r, v, push - t, trip.gm(trip.centre), at, speed)) return { 0, 0, 0 };
    return (1 / fabs(push - now.y[this->at(node)])) * at;
}

// The speed far from the start that its burn leads to, or far from the target before the brake. At the trip's centre: halfWay.
double3 RouteChain::farOut(int node, const double* own) const {
    const Burn b = burnAt(node, own);
    LongFlight f(*force, shipAt(node, own), tolerance);
    f.burn(b.e, node == 0 ? b.after : -b.before);
    const ShipState B = force->body(body[node], f.state().t);
    if (body[node] == trip.centre) return halfWay(node, f.state().t, f.state().r - B.r, f.state().v - B.v);
    return farSpeed(f.state().r - B.r, f.state().v - B.v, trip.gm(body[node]), node == 0);
}

// Turns and resizes the burn at the start or the target until the flight goes to (comes from) the speed `far`.
void RouteChain::aimEnd(int node, double3 far) {
    const int unknown[3] = { kLon, kLat, kPush };
    double* u = &now.y[at(node)];
    auto miss = [&](const double* own, double* r) {
        const double3 d = farOut(node, own) - far;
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

RouteChain::Shape RouteChain::shapeOf(const State& s, Slopes what, bool exact) const {
    const Vec& y = s.y;
    const int n = legs(), NY = size(), NJ = (int)s.joints.size(), NH = (int)s.limits.size();
    const std::vector<int> held = heldRows();
    const bool second = what == kSecond, oneSided = what == kOneSided;
    Shape d;
    d.arcs.resize(2 * n);
    // The flights that the others are compared with.
    const BodySum& pull = exact ? *force : *calm;
    std::vector<ShipState> middle(2 * n);
    std::vector<LongFlight::Steps> same = s.steps;
    for (int a = 0; a < 2 * n; a++) middle[a] = a % 2 ? s.back[a / 2] : s.ahead[a / 2];
    if (&pull != force) parallelFor(2 * n, [&](int a) {
        const int node = a / 2 + a % 2;
        same[a] = {};
        middle[a] = arc(pull, node, &y[at(node)], a % 2 == 0, pushTime(y, a / 2), same[a]);
    });
    struct Job { int arc, i, j; double sign; };   // the unknown i moves, and with it j if that is not -1
    struct End { double3 r, v, a; };
    std::vector<Job> jobs;
    std::vector<int> first(2 * n);
    for (int a = 0; a < 2 * n; a++) {
        const int m = own(a / 2 + a % 2);
        d.arcs[a].m = m;
        first[a] = (int)jobs.size();
        for (int i = 0; i < m; i++) { jobs.push_back({ a, i, -1, 1.0 }); if (!oneSided) jobs.push_back({ a, i, -1, -1.0 }); }
        if (second) for (int i = 0; i < m; i++) for (int j = 0; j < i; j++) { jobs.push_back({ a, i, j, 1.0 }); jobs.push_back({ a, i, j, -1.0 }); }
    }
    std::vector<BodiesAt> bodies(n);
    for (int k = 0; k < n; k++) force->sample(pushTime(y, k), bodies[k]);
    // The step of a difference. The closest distance of a slingshot moves by no more than what changes the ship's energy like the
    // step of the speed there: after a slow loop of months around the planet a km of it is a million km.
    auto step = [&](int node, int i) {
        if (isEnd(node) || i != kLow) return kDiff;
        const double* u = &y[at(node)];
        return kDiff * fmin(1, sizes[at(node) + kSpeed] * u[kSpeed] * u[kLow] * u[kLow] / (trip.gm(body[node]) * sizes[at(node) + kLow]));
    };
    std::vector<End> ends(jobs.size());
    parallelFor((int)jobs.size(), [&](int q) {
        const Job& b = jobs[q];
        const int leg = b.arc / 2, node = leg + b.arc % 2;
        double u[8];
        std::copy(&y[at(node)], &y[at(node)] + own(node), u);
        u[b.i] += b.sign * step(node, b.i) * sizes[at(node) + b.i];
        if (b.j >= 0) u[b.j] += b.sign * step(node, b.j) * sizes[at(node) + b.j];
        const ShipState e = arc(pull, node, u, b.arc % 2 == 0, pushTime(y, leg), same[b.arc]);
        ends[q] = { e.r, e.v, second ? pull.accel(bodies[leg], e.r, e.v) : double3{ 0, 0, 0 } };
    });
    for (int a = 0; a < 2 * n; a++) {
        ArcShape& A = d.arcs[a];
        const int m = A.m, leg = a / 2;
        const ShipState& e = middle[a];
        const End* E = &ends[first[a]];
        A.v = e.v; A.acc = pull.accel(bodies[leg], e.r, e.v);
        A.r1.resize(m); A.v1.resize(m); A.a1.resize(m);
        for (int i = 0; i < m; i++) {
            const double hi = step(leg + a % 2, i);
            if (oneSided) { A.r1[i] = (1 / hi) * (E[i].r - e.r); A.v1[i] = (1 / hi) * (E[i].v - e.v); continue; }
            const End &p = E[2 * i], &q = E[2 * i + 1];
            const double h = 1 / (2 * hi);
            A.r1[i] = h * (p.r - q.r); A.v1[i] = h * (p.v - q.v); A.a1[i] = h * (p.a - q.a);
        }
        if (!second) continue;
        // How much the ends of a move and its opposite are on one side; for two unknowns, less what each does alone.
        A.r2.resize(m * m); A.v2.resize(m * m);
        auto bentR = [&](int q) { return (E[q].r - e.r) + (E[q + 1].r - e.r); };
        auto bentV = [&](int q) { return (E[q].v - e.v) + (E[q + 1].v - e.v); };
        int q = 2 * m;
        for (int i = 0; i < m; i++) {
            const double hi = step(leg + a % 2, i);
            A.r2[i * m + i] = (1 / (hi * hi)) * bentR(2 * i);
            A.v2[i * m + i] = (1 / (hi * hi)) * bentV(2 * i);
            for (int j = 0; j < i; j++, q += 2) {
                const double h2 = 0.5 / (hi * step(leg + a % 2, j));
                A.r2[i * m + j] = A.r2[j * m + i] = h2 * (bentR(q) - bentR(2 * i) - bentR(2 * j));
                A.v2[i * m + j] = A.v2[j * m + i] = h2 * (bentV(q) - bentV(2 * i) - bentV(2 * j));
            }
        }
        const double dt = 1e-4 * fabs(y[at(leg + 1)] - y[at(leg)]);
        auto pullAt = [&](double t) { LongFlight f(pull, e, tolerance); f.coast(t, kMaxArcSteps); return f.pull(); };
        A.jerk = (1 / (2 * dt)) * (pullAt(e.t + dt) - pullAt(e.t - dt));
    }

    d.J.assign((size_t)(NJ + NH) * NY, 0.0);
    d.tau.resize(n);
    auto J = [&](int row, int col) -> double& { return d.J[(size_t)row * NY + col]; };
    const int iTotal = NJ + kTotal;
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
            if (const int h = held[k]; h < 0) J(iTotal, col) += 1e6 * push.slope * dot(W, v);
            else { J(h, col) += 1e7 * v.x; J(h + 1, col) += 1e7 * v.y; J(h + 2, col) += 1e7 * v.z; }
        }
        if (k == 0) continue;
        const double extra = y[a0 + kExtra], size = sizes[a0 + kExtra];
        if (const int h = held[n + k - 1]; h < 0) J(iTotal, a0 + kExtra) += 1e6 * Rounded(extra * extra, smooth).slope * extra * size;
        else J(h, a0 + kExtra) = 1e7 * size;
    }
    const int e = at(n);
    J(iTotal, kPush) += 1e6 * sizes[kPush]; J(iTotal, e + kPush) += 1e6 * sizes[e + kPush];
    J(NJ + 1, 0) = -sizes[0] / 3600; J(NJ + 2, 0) = sizes[0] / 3600; J(NJ + 3, e) = sizes[e] / 3600;
    J(NJ + 4, kPush) = -1e6 * sizes[kPush]; J(NJ + 5, e + kPush) = -1e6 * sizes[e + kPush];
    int row = NJ + 6;
    for (int k = 1; k < n; k++) J(row++, at(k) + kLow) = -1e3 * sizes[at(k) + kLow];
    for (int k = 0; k < n; k++) { J(row++, partAt(k)) = -100 * sizes[partAt(k)]; J(row++, partAt(k)) = 100 * sizes[partAt(k)]; }
    for (int k = 0; k < n; k++, row += 2) {
        const double onA = d.tau[k][kTime] / 60, onB = d.tau[k][own(k) + kTime] / 60, onPart = d.tau[k].back() / 60;
        J(row, at(k)) = sizes[at(k)] / 60 - onA; J(row, at(k + 1)) = -onB; J(row, partAt(k)) = -onPart;
        J(row + 1, at(k)) = onA; J(row + 1, at(k + 1)) = onB - sizes[at(k + 1)] / 60; J(row + 1, partAt(k)) = onPart;
    }
    return d;
}

// The second derivatives (NY x NY) of the joints, weighted with lam, of the limits on the time between burns, weighted with
// mu, and of the sum of the pushes on the way (m/s), weighted with onMiddle. Everything else is linear.
Vec RouteChain::curvature(const State& s, const Shape& d, const Vec& lam, const Vec& mu, double onMiddle) const {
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
        const double onTime = (mu[mu.size() - 2 * (n - k) + 1] - mu[mu.size() - 2 * (n - k)]) / 60;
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
            const double h = dot(L, r) + dot(V, v) + onPush * bend + onTime * tt;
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
// near: derivatives at a state close to s. They, and later its own ones, are used as long as they bring the misses down fast.
bool RouteChain::closeFrom(State& s, const Shape* near, const std::vector<int>& held, int maxIt, Log* log) const {
    const int NY = size(), NJ = (int)s.joints.size(), NR = NJ + (int)held.size();
    auto misses = [&](const State& q) { Vec r = q.joints; for (int i : held) r.push_back(q.limits[i]); return r; };
    auto overHeld = [&](const State& q) { double m = 0; for (int i : held) m = fmax(m, fabs(q.limits[i])); return m; };
    Shape here;
    bool exact = force == calm;
    for (int it = 0; it < maxIt; it++) {
        const double m0 = s.miss();
        if (log) (*log)("    joints %2d: %.6g km rms, push %.3f, on the way %.3f, brake %.3f km/s\n", it, m0, 1e3 * s.push, 1e3 * s.middle, 1e3 * s.brake);
        if (!std::isfinite(m0)) return false;
        if (m0 < kClosed && overHeld(s) < 0.01) return true;
        if (!near) here = shapeOf(s, kOneSided, exact);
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
            double f = 1e300;
            if (sane(y)) { q = fly(y); f = far(q); }
            if (!(f < 0.2 * f0)) { near = nullptr; it--; }
            if (f < 0.5 * f0) s = std::move(q);
            continue;
        }
        std::vector<State> tries(10);
        const int k = firstOrNext((int)tries.size(), [&](int k) {
            const Vec y = moved(ldexp(1.0, -k));
            if (!sane(y)) return false;
            tries[k] = fly(y);
            return far(tries[k]) < f0;
        });
        if (k < 0 && !exact) { exact = true; continue; }
        if (k < 0) return m0 < kNearly && overHeld(s) < 0.05;
        s = std::move(tries[k]);
        near = &here;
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

bool RouteChain::solveRoughly(double keep, Log* log) {
    kept = keep;
    spare += kept;
    if (kept > 0) smooth = fmin(smooth, 10e-6);
    weigh();
    fitOrbits(log);
    return close(log) && (arriveSooner(2 * grain(), 12, log) || (giveBack() && arriveSooner(2 * grain(), 12, log)));
}

bool RouteChain::calmDown() {
    setForce(*calm);
    weigh();
    return close();
}

bool RouteChain::solveChange(const BodySum& all) {
    change = true;
    if (force != calm) setForce(*calm);
    const bool fits = solveFinely(all);
    change = false;
    return fits;
}

bool RouteChain::solveFinely(const BodySum& all, Log* log) {
    const double last = margin;
    // At the very tip of what the limits allow, a m/s that the moons take can cost days, or the route. So it is first solved
    // without them and with some room to the limits, and with more room where that is not enough.
    for (double room : { 0.5, 3.0, 10.0 }) {
        margin = room;
        bool lacksFuel = false, hopeful = false;
        double least = 1e30;                               // that it took too much so far, m/s
        const std::vector<Axes> roughAxes = axes;
        const State rough = now;
        for (int round = 0; round < (change ? 10 : 4); round++) {
            if (!choosePushes(0.8 * smooth, log) && round > 0 && !(change && lacksFuel)) break;
            smooth = 10e-6;
            weigh();
            fitOrbits(log);
            bool joined = close(log), fits = joined && arriveSooner(2 * grain(), 60, log);
            if (!fits && round == 0) {                     // too much at once: the small pushes stay, and shrink on the way
                axes = roughAxes; now = rough;
                noPush.assign(noPush.size(), 0);
                setSizes();
                weigh();
                fitOrbits(log);
                joined = close(log);
                fits = joined && (arriveSooner(2 * grain(), 60, log) || (giveBack() && arriveSooner(2 * grain(), 60, log)));
            }
            const double over = now.limits[kTotal];
            lacksFuel = joined && !fits && over > kKept;
            hopeful = fits || (lacksFuel && over < 10);
            if (change && lacksFuel && over > 0.9 * least) break;
            if (lacksFuel) least = fmin(least, over);
            if (!fits) continue;
            smooth = 0.5e-6;
            arriveSooner(grain(), 60, log);
            if (change) break;
        }
        if (change && !hopeful) return false;
        const std::vector<Axes> calmAxes = axes;
        const State calmNow = now;
        const std::vector<char> calmPushes = noPush;
        // Then with all bodies and up to the limits.
        margin = last;
        smooth = 0.5e-6;
        setForce(all);
        bool fits = false;
        for (int round = 0; round < 4; round++) {
            weigh();
            fitOrbits(log);
            if (!close(log)) break;
            fits = arriveSooner(grain(), 30, log) || (giveBack() && arriveSooner(grain(), 30, log));
            const bool other = choosePushes(0.8 * smooth, log);
            if (!other && fits && (weigh() < 1e-6 || (change && round > 0))) break;   // (1 m/s before a burn changes what it loses by some cm/s)
        }
        if (fits) {
            for (int k = 1; k < legs(); k++) if (noPush[legs() + k - 1]) now.y[at(k) + kExtra] = 0;
            // Where a leg needs no push, the check flight still corrects its aim there: not in the last minutes of the leg.
            for (int k = 0; k < legs(); k++) if (noPush[k] && fabs(now.y[partAt(k)] - 0.5) > 0.3) now.y[partAt(k)] = 0.5;
            if (!finish(log)) return false;
            // From here on there is a route. What was kept of the fuel brings the arrival forward, bit by bit, as far as that goes.
            const double left = kept;
            kept = 0;
            for (double part : { 0.5, 0.25, 0.15, 0.1 }) if (left > 0 && !spareFuel(-part * left, log)) break;
            return true;
        }
        axes = calmAxes; now = calmNow; noPush = calmPushes;
        force = calm;
        setSizes();
        if (lacksFuel) return false;                       // more room asks for even more
    }
    return false;
}

// Finer arcs, the orbits and the ship's mass once more, on the limits that hold the route.
bool RouteChain::finish(Log* log) {
    std::vector<int> held;
    for (int i = 0; i < (int)now.limits.size(); i++) if (now.limits[i] > -0.05) held.push_back(i);
    tolerance = 1e-9;
    for (int round = 0; round < 4 && (weigh() > 1e-9 || round == 0); round++) {
        fitOrbits(log);
        recentre();
        State s = fly(now.y);
        if (closeFrom(s, nullptr, held, 30, log)) now = std::move(s);
    }
    // Where that does not close on the limits, the joints alone do, some m/s over the fuel. Then the least fuel nearby: to
    // look for an earlier arrival again would move the route on, and with it what the orbits and the ship's mass ask for.
    for (int round = 0; round < 5 && close(log) && now.over() >= kKept && improve(true, 0.5, 40, log); round++) { weigh(); fitOrbits(log); }
    return close(log) && (now.over() < kKept || giveBack());
}

bool RouteChain::giveBack() {
    const double lacks = 1e-6 * (now.limits[kTotal] + 0.5);
    if (now.limits[kTotal] <= kKept || lacks > kept) return false;
    kept -= lacks; spare -= lacks;
    sum(now);
    return now.over() < kKept;
}

bool RouteChain::spareFuel(double more, Log* log) {
    const std::vector<Axes> wasAxes = axes;
    const State was = now;
    const std::vector<double> wasGiven = given;
    const std::vector<Busy> wasBusy = busy;
    const OrbitFit wasFit[2] = { fit[0], fit[1] };
    spare += more;
    sum(now);
    tolerance = 1e-7;
    if (close(log) && arriveSooner(grain(), 30, log) && finish(log)) return true;
    spare -= more;
    axes = wasAxes; now = was; given = wasGiven; busy = wasBusy; fit[0] = wasFit[0]; fit[1] = wasFit[1];
    setSizes();
    return false;
}

// Derivatives of the goal: the arrival (h), or the fuel (m/s).
Vec RouteChain::goalSlope(const Shape& d, int NJ, bool leastFuel) const {
    const int NY = size();
    if (leastFuel) return Vec(&d.J[(size_t)(NJ + kTotal) * NY], &d.J[(size_t)(NJ + kTotal) * NY] + NY);
    Vec c(NY, 0.0);
    c[at(legs())] = sizes[at(legs())] / 3600;
    return c;
}

// With the rounding, a push that is not worth having ends below about 0.8 times its size instead of at 0. Those are held
// at 0, and one that turns out to be worth more than it costs is let go again. True if that changes something.
bool RouteChain::choosePushes(double small, Log* log) {
    const int n = legs(), NY = size(), NJ = (int)now.joints.size(), NT = NY - NJ, NH = (int)now.limits.size();
    const std::vector<int> held = heldRows();
    // What the joints are worth here (hours of the arrival per unit), and 1 m/s of fuel. While the route takes too much of that:
    // in m/s of it.
    Vec price; double cost = 0;
    if (std::find(noPush.begin(), noPush.end(), 1) != noPush.end()) {
        const Shape d = shapeOf(now, kFirst, false);
        const Directions dir(d.J, NJ, NY);
        const bool leastFuel = now.limits[kTotal] > kKept;
        const double* Z = &dir.Q[(size_t)NJ * NY];
        Vec c = goalSlope(d, NJ, leastFuel), g(NT, 0.0), G((size_t)NH * NT, 0.0), near(NH, 0.0);
        for (int a = 0; a < NT; a++) for (int j = 0; j < NY; j++) g[a] += Z[a * NY + j] * c[j];
        for (int i = 0; i < NH; i++) for (int a = 0; a < NT; a++) for (int j = 0; j < NY; j++) G[(size_t)i * NT + a] += d.J[(size_t)(NJ + i) * NY + j] * Z[a * NY + j];
        for (int i = 0; i < NH; i++) near[i] = now.limits[i] > -0.5 && !(leastFuel && i == kTotal);
        const Vec mu = worthOf(NT, NH, g, G, near);
        for (int i = 0; i < NH; i++) for (int j = 0; j < NY; j++) c[j] += mu[i] * d.J[(size_t)(NJ + i) * NY + j];
        price = dir.balance(c);
        cost = mu[kTotal] + (leastFuel ? 1 : 0);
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
// The earliest arrival within the limits
// ---------------------------------------------------------------------------------------------
bool RouteChain::arriveSooner(double enough, int maxSteps, Log* log) {
    // More fuel than there is: first the least nearby.
    sum(now);                                              // (the rounding may have changed)
    if (now.limits[kTotal] > kKept && !improve(true, 0.5, 40, log)) return false;
    return improve(false, enough, maxSteps, log);
}

// Newton steps on "goal + multipliers x (joints, limits)": each step is
//     least  T' u + 1/2 u' H u    over the directions u that keep the joints closed
//     with   every limit, taken as linear, kept, inside a trust radius
// The joints are then closed again, and the step is kept if the goal plus a penalty on what is over a limit went down.
// The goal: the arrival (h after the departure window opens), or with leastFuel the fuel (m/s), until it is within its limit.
bool RouteChain::improve(bool leastFuel, double enough, int maxSteps, Log* log) {
    recentre();
    now = fly(now.y);
    const int NY = size(), NJ = (int)now.joints.size(), NT = NY - NJ;
    const int NH = (int)now.limits.size();
    auto goal = [&](const State& s) { return leastFuel ? s.limits[kTotal] : (s.arrival - trip.leaveFrom) / 3600; };
    auto over = [&](const State& s) { return s.over() - (leastFuel ? fmax(0.0, s.limits[kTotal]) : 0); };   // of the limits that are not the goal
    Vec penalty(NH, 0.0), mu(NH, 0.0);
    double radius = 1, before = 1e300, overThen = 1e300, goalThen = 1e300;
    int slow = 0, crept = 0;
    bool exact = force == calm;
    // What a step should bring. For the last m/s of fuel a part of what is still missing.
    auto worthwhile = [&] { return leastFuel ? fmin(enough, 0.1 * fmax(kKept, now.limits[kTotal])) : enough; };
    // Whether to go on after a stall: with fresh penalties, unless it stalls again without having got anywhere.
    auto freshStart = [&] {
        const double out = over(now), h = goal(now);
        const bool kept = out < kKept, gotOn = kept ? overThen >= kKept || goalThen - h > 2 * worthwhile() : out < 0.8 * overThen;
        overThen = out; goalThen = h;
        std::fill(penalty.begin(), penalty.end(), 0.0); std::fill(mu.begin(), mu.end(), 0.0);
        radius = 1; slow = crept = 0; before = 1e300;
        return gotOn;
    };
    for (int it = 0; it < maxSteps && !(leastFuel && now.over() < 0.5 * kKept); it++) {
        recentre();
        const State p = now;
        const Shape d = shapeOf(p, kSecond, exact);
        const Vec& J = d.J;
        const Vec c = goalSlope(d, NJ, leastFuel);
        const Directions dir(J, NJ, NY);
        if (!dir.ok) { if (log) (*log)("    the joints cannot be moved apart\n"); return false; }
        const double* Z = &dir.Q[(size_t)NJ * NY];         // NT free directions
        const Vec& h = p.limits;
        const Vec un = dir.closing(p.joints);
        Vec H((size_t)NT * NT, 0.0), g(NT, 0.0), G((size_t)NH * NT, 0.0), b(NH);
        for (int a = 0; a < NT; a++) for (int j = 0; j < NY; j++) g[a] += Z[a * NY + j] * c[j];
        for (int i = 0; i < NH; i++) {
            if (leastFuel && i == kTotal) { b[i] = 1e9; continue; }   // (its row in G stays 0)
            b[i] = -h[i];
            for (int j = 0; j < NY; j++) b[i] -= J[(size_t)(NJ + i) * NY + j] * un[j];
            for (int a = 0; a < NT; a++) for (int j = 0; j < NY; j++) G[(size_t)i * NT + a] += J[(size_t)(NJ + i) * NY + j] * Z[a * NY + j];
        }
        // The multipliers here of the limits that hold the route, and the joints' that go with them. (Those of the last step
        // are not good enough: the joints' follow them a hundredfold.)
        for (int i = 0; i < NH; i++) if (h[i] > -0.05 && !(leastFuel && i == kTotal)) mu[i] = fmax(mu[i], 1e-9);
        mu = worthOf(NT, NH, g, G, mu);
        if (!leastFuel && h[kTotal] > -0.05 && mu[kTotal] > 0) fuelWorth = mu[kTotal];
        Vec g0 = c;
        for (int i = 0; i < NH; i++) if (mu[i] != 0) for (int j = 0; j < NY; j++) g0[j] += mu[i] * J[(size_t)(NJ + i) * NY + j];
        const Vec lam = dir.balance(g0);
        const Vec full = curvature(p, d, lam, mu, mu[kTotal] + (leastFuel ? 1 : 0));
        for (int a = 0; a < NT; a++) {
            Vec Hz(NY, 0.0);
            for (int i = 0; i < NY; i++) for (int j = 0; j < NY; j++) Hz[i] += full[(size_t)i * NY + j] * Z[a * NY + j];
            for (int e = 0; e < NT; e++) for (int i = 0; i < NY; i++) H[a * NT + e] += Hz[i] * Z[e * NY + i];
        }
        for (int a = 0; a < NT; a++) for (int e = 0; e < a; e++) H[a * NT + e] = H[e * NT + a] = 0.5 * (H[a * NT + e] + H[e * NT + a]);
        // Where on its leg a push that is held at 0 stands changes nothing, so it stays there.
        for (int k = 0; k < legs(); k++) if (noPush[k]) for (int a = 0; a < NT; a++) for (int e = 0; e < NT; e++) H[a * NT + e] += Z[a * NY + partAt(k)] * Z[e * NY + partAt(k)];
        // A limit that is far exceeded cannot be met inside the trust radius: then a part of the way.
        auto step = [&](const Vec& b0, double rad, Vec& w, Vec& m) {
            for (double part : { 1.0, 0.5, 0.25, 0.12, 0.06, 0.03, 0.01, 0.003, 0.001, 0.0 }) {
                Vec bp = b0; for (int i = 0; i < NH; i++) if (h[i] > 0) bp[i] += (1 - part) * h[i];
                if (boundedStep(NT, H, g, NH, G, bp, rad, w, m)) return true;
            }
            return false;
        };
        struct Try { State p; Vec m; double gain = 0, reach = 1; };   // reach: how much longer the step could be without the trust radius
        std::vector<Try> tries(6);                         // radius x 1, 0.3, 0.09 ...
        const int k = firstOrNext((int)tries.size(), [&](int k) {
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
            t.p = open;
            for (int round = 0; round < 4 && !shut; round++) {
                if (!closeFrom(t.p, &d, held, 12, nullptr)) break;
                shut = true;
                for (int i = 0; i < NH; i++) if (t.p.limits[i] > 0.05 && !(leastFuel && i == kTotal)) { held.push_back(i); shut = false; }
            }
            if (!shut) {                                   // while still far over the limits: the joints alone
                t.p = open;
                if (out < 0.1 || !closeFrom(t.p, &d, {}, 12, nullptr)) return false;
            }
            t.gain = goal(p) - goal(t.p);
            for (int i = 0; i < NH; i++) if (!(leastFuel && i == kTotal)) t.gain += (fmax(penalty[i], 2 * t.m[i]) + 1e-3) * (fmax(0.0, h[i]) - fmax(0.0, t.p.limits[i]));
            const double less = out - over(t.p);
            if (out > kFunnel) return less > 0.25 * (out - planned) && less > 1e-3 * out;   // first of all: back to the limits
            return over(t.p) < kFunnel && t.gain > 0;
        });
        if (k < 0) {
            if (log) (*log)("    %2d: no better step\n", it);
            if (!exact) { exact = true; continue; }
            if (freshStart()) continue;
            break;
        }
        Try& t = tries[k];
        for (int i = 0; i < NH; i++) penalty[i] = fmax(2 * t.m[i], 0.5 * penalty[i]);
        mu = t.m;
        now = std::move(t.p);
        radius = k == 0 ? fmin(3 * radius, kWidest) : radius * pow(0.3, k);
        if (log) {
            (*log)("    %2d: arrives %.4f d after the window opens, flight %.4f d, gain %.3g h, radius %.2g, push %.4f, on the way %.4f, brake %.4f km/s; over: %.3g; held by", it, (now.arrival - trip.leaveFrom) / kDay, now.flight / kDay,
                   t.gain, radius, 1e3 * now.push, 1e3 * now.middle, 1e3 * now.brake, now.over());
            for (int i = 0; i < NH; i++) if (mu[i] > 0) (*log)(" %d", i);
            (*log)("\n");
        }
        const bool kept = over(now) < kKept;
        slow = kept && t.gain * t.reach < worthwhile() ? slow + 1 : 0;
        crept = kept && t.gain < 0.2 * worthwhile() ? crept + 1 : 0;
        bool stalled = slow >= 2 || crept >= 5;            // (crept: there may be more to gain, but only bit by bit)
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

#pragma once
// The shortest flight that keeps the limits, for a chain of arcs with its joints closed: the instant chain
// (titan_seed.cpp) and the timed one (titan_timed.cpp).
//
// Newton steps on "flight time + multipliers x (joints, limits)". In scaled unknowns u = y / size, each step
//     least  T' u + 1/2 u' (H + rho) u    over the directions u that keep the joints closed
//     with   every limit, taken as linear, kept
// where T is the flight time (h) and H the curvature of the limits and joints, by differences of their
// derivatives. rho keeps the step inside a trust radius. The joints are then closed again by the chain's own
// Newton, and the step is kept if T plus a penalty on what is over a limit went down.
//
// Chain:  NY unknowns, NJ joints, NH limits; iStart, iEnd: which unknowns are the start and the end time (s)
//   State                a try: double y[NY] and what the chain keeps with it
//   size(j)              typical change of unknown j
//   joints(p)            the NJ joint misses
//   limits(p)            the NH values that must not be above 0 (RouteLimits)
//   derivatives(p, J)    (NJ + NH) x NY, row by row
//   moved(p, y)          the state at other unknowns, joints left open
//   close(p, near)       moves p until its joints are closed; false if they do not close. near: the
//                        derivatives at a state near p, or null
#include "parallel.h"
#include "solve.h"
#include "titan_flight.h"
#include "titan_seed.h"
#include <algorithm>
#include <cmath>
#include <vector>

namespace titan {

// The route's limits as values that must not be above 0 (m/s, km, h).
struct RouteLimits {
    static constexpr int N = 7;
    double push, middle, brake, passAlt;    // Mm/s, Mm above the ground
    double from, to, latest;                // departure window and latest arrival, s since frame 0
    RouteLimits(const World& w, const TitanParams& tp);
    void over(double p, double m, double b, double alt, double tStart, double tEnd, double* h) const {
        h[0] = 1e6 * (p - push); h[1] = 1e6 * (m - middle); h[2] = 1e6 * (b - brake); h[3] = 1e3 * (passAlt - alt);
        h[4] = (from - tStart) / 3600; h[5] = (tStart - to) / 3600; h[6] = (tEnd - latest) / 3600;
    }
};
// The sum of what is over (0: every limit is kept).
inline double excess(const double* h) { double s = 0; for (int i = 0; i < RouteLimits::N; i++) s += fmax(0.0, h[i]); return s; }

// min g'w + 1/2 w'Mw with G w <= b (m rows, few): tries every set of limits that could hold it. False if M is
// not positive definite or no set works. mult: the limits' multipliers.
bool smallQP(int n, const std::vector<double>& M, const std::vector<double>& g, int m, const std::vector<double>& G,
             const std::vector<double>& b, std::vector<double>& w, std::vector<double>& mult);

// Moves p to the shortest flight near it. It stalls when the limits are kept and two steps in a row gain less
// than `enough` hours, or when they stay over (by more than 1 in total) and hardly come down. A rough start can cause that too: it leaves
// penalties so high that only tiny steps pass. So it goes on with fresh ones, and ends when it stalls again
// without having got anywhere. The caller checks the limits: what cannot be met stays over.
template <class Chain>
void shortenFlight(const Chain& C, typename Chain::State& p, double enough, int maxIt, Log* log) {
    constexpr int NY = Chain::NY, NJ = Chain::NJ, NH = Chain::NH, NT = NY - NJ;
    using State = typename Chain::State;
    using Vec = std::vector<double>;
    auto hours = [](const State& q) { return (q.y[Chain::iEnd] - q.y[Chain::iStart]) / 3600; };
    Vec c(NY, 0);                                          // derivatives of the flight time
    c[Chain::iEnd] = C.size(Chain::iEnd) / 3600; c[Chain::iStart] = -C.size(Chain::iStart) / 3600;
    auto derivatives = [&](const State& q) { Vec J((NJ + NH) * NY); C.derivatives(q, J.data()); return J; };
    auto scaled = [&](Vec J) {
        for (int i = 0; i < NJ + NH; i++) for (int j = 0; j < NY; j++) J[i * NY + j] *= C.size(j);
        return J;
    };
    double penalty[NH] = {}, radius = 1;
    Vec mu(NH, 0);
    int slow = 0;
    double before = 1e300;                                 // over the limits, 5 steps ago
    double overThen = 1e300, hoursThen = 1e300;            // at the last fresh start
    // Whether to go on after a stall.
    auto freshStart = [&] {
        const double over = excess(C.limits(p)), now = hours(p);
        const bool kept = over < 0.05, gotOn = kept ? overThen >= 0.05 || hoursThen - now > 2 * enough : over < 0.8 * overThen;
        overThen = over; hoursThen = now;
        std::fill(penalty, penalty + NH, 0.0); std::fill(mu.begin(), mu.end(), 0.0);
        radius = 1; slow = 0; before = 1e300;
        return gotOn;
    };
    for (int it = 0; it < maxIt; it++) {
        const Vec here = derivatives(p), J = scaled(here);
        // Orthonormal rows: the first NJ span the joints' derivatives (J = R Q), the others keep the joints closed.
        Vec Q(NY * NY, 0), R(NJ * NJ, 0);
        for (int i = 0; i < NY; i++) {
            Vec v(NY, 0);
            if (i < NJ) std::copy(&J[i * NY], &J[i * NY] + NY, v.begin());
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
            if (!(n > 0)) return;
            if (i < NJ) R[i * NJ + i] = n;
            for (int j = 0; j < NY; j++) Q[i * NY + j] = v[j] / n;
        }
        const double* Z = &Q[NJ * NY];                     // NT free directions
        const double *r = C.joints(p), *h = C.limits(p);
        Vec un(NY, 0);                                     // the change that closes the joints
        {
            Vec z(NJ);
            for (int i = 0; i < NJ; i++) { double s = -r[i]; for (int k = 0; k < i; k++) s -= R[i * NJ + k] * z[k]; z[i] = s / R[i * NJ + i]; }
            for (int i = 0; i < NJ; i++) for (int j = 0; j < NY; j++) un[j] += z[i] * Q[i * NY + j];
        }
        // Curvature with the multipliers of the limits (mu, last step) and of the joints (from mu).
        auto gradient = [&](const Vec& JJ, const Vec& lam) {
            Vec g = c;
            for (int j = 0; j < NY; j++) {
                for (int i = 0; i < NJ; i++) g[j] += lam[i] * JJ[i * NY + j];
                for (int i = 0; i < NH; i++) g[j] += mu[i] * JJ[(NJ + i) * NY + j];
            }
            return g;
        };
        Vec lam(NJ, 0);
        const Vec g0 = gradient(J, lam);
        for (int i = NJ - 1; i >= 0; i--) {
            double s = 0; for (int j = 0; j < NY; j++) s -= Q[i * NY + j] * g0[j];
            for (int k = i + 1; k < NJ; k++) s -= R[k * NJ + i] * lam[k];
            lam[i] = s / R[i * NJ + i];
        }
        const Vec gp = gradient(J, lam);
        Vec H(NT * NT, 0);
        const double dh = 0.01;
        parallelFor(NT, [&](int a) {
            Vec y(NY); for (int j = 0; j < NY; j++) y[j] = p.y[j] + dh * Z[a * NY + j] * C.size(j);
            const Vec ga = gradient(scaled(derivatives(C.moved(p, y.data()))), lam);
            for (int d = 0; d < NT; d++) for (int j = 0; j < NY; j++) H[a * NT + d] += (ga[j] - gp[j]) / dh * Z[d * NY + j];
        });
        for (int a = 0; a < NT; a++) for (int d = 0; d < a; d++) H[a * NT + d] = H[d * NT + a] = 0.5 * (H[a * NT + d] + H[d * NT + a]);
        Vec g(NT, 0), G(NH * NT, 0), b(NH);
        for (int a = 0; a < NT; a++) for (int j = 0; j < NY; j++) g[a] += Z[a * NY + j] * c[j];
        for (int i = 0; i < NH; i++) {
            b[i] = -h[i];
            for (int j = 0; j < NY; j++) b[i] -= J[(NJ + i) * NY + j] * un[j];
            for (int a = 0; a < NT; a++) for (int j = 0; j < NY; j++) G[i * NT + a] += J[(NJ + i) * NY + j] * Z[a * NY + j];
        }
        // The least rho whose step stays inside rad.
        auto stepTo = [&](const Vec& bp, double rad, Vec& w, Vec& m) {
            double lo = 0, hi = 0;                         // too long at lo, fits at hi
            for (int k = 0; k < 60; k++) {
                const double rho = k == 0 ? 0 : hi == 0 ? fmax(1e-6, 10 * lo) : sqrt(fmax(lo, 1e-7) * hi);
                Vec M = H, w1, m1; for (int a = 0; a < NT; a++) M[a * NT + a] += rho;
                double n = 1e300;
                if (smallQP(NT, M, g, NH, G, bp, w1, m1)) { n = 0; for (double a : w1) n += a * a; n = sqrt(n); }
                if (n <= rad) { w = w1; m = m1; hi = rho; if (k == 0 || n > 0.8 * rad) break; }
                else { lo = fmax(rho, 1e-7); if (rho > 1e9) break; }
            }
            return !w.empty();
        };
        // A limit that is far exceeded cannot be met inside the trust radius: then a part of the way.
        auto step = [&](const Vec& b0, double rad, Vec& w, Vec& m) {
            for (double part : { 1.0, 0.5, 0.25, 0.1, 0.03, 0.0 }) {
                Vec bp = b0; for (int i = 0; i < NH; i++) if (h[i] > 0) bp[i] += (1 - part) * h[i];
                if (stepTo(bp, rad, w, m)) return true;
            }
            return false;
        };
        struct Try { State p; Vec m; double gain = 0; };
        std::vector<Try> tries(8);                         // radius x 1, 0.3, 0.09 ...
        const int k = firstThatPasses((int)tries.size(), 2, [&](int k) {
            Try& t = tries[k];
            Vec bend(NH, 0);                               // how far the limits are from linear over this step
            for (int pass = 0; pass < 3; pass++) {
                Try q; Vec w, bb(NH);
                for (int i = 0; i < NH; i++) bb[i] = b[i] - bend[i];
                if (!step(bb, radius * pow(0.3, k), w, q.m)) break;
                q.p = p;
                for (int j = 0; j < NY; j++) { double u = un[j]; for (int a = 0; a < NT; a++) u += w[a] * Z[a * NY + j]; q.p.y[j] += u * C.size(j); }
                if (!C.close(q.p, here.data())) break;
                const double* h1 = C.limits(q.p);
                q.gain = hours(p) - hours(q.p);
                for (int i = 0; i < NH; i++) {
                    q.gain += (fmax(penalty[i], 2 * q.m[i]) + 1e-3) * (fmax(0.0, h[i]) - fmax(0.0, h1[i]));
                    bend[i] = h1[i] + b[i]; for (int a = 0; a < NT; a++) bend[i] -= G[i * NT + a] * w[a];
                }
                if (pass == 0 || q.gain > t.gain) t = std::move(q); else break;
            }
            return t.gain > 0;
        });
        if (k < 0) {
            if (log) (*log)("    %2d: no shorter step\n", it);
            if (freshStart()) continue;
            break;
        }
        Try& t = tries[k];
        for (int i = 0; i < NH; i++) penalty[i] = fmax(2 * t.m[i], 0.5 * penalty[i]);
        mu = t.m;
        p = std::move(t.p);
        radius = k == 0 ? fmin(3 * radius, 60) : radius * pow(0.3, k);
        if (log) {
            const double* h1 = C.limits(p);
            (*log)("    %2d: flight %.4f d, gain %.3g h, radius %.2g, over/under the limits:", it, hours(p) / 24, t.gain, radius);
            for (int i = 0; i < NH; i++) (*log)(" %+.3g%s", h1[i], mu[i] > 0 ? "*" : "");
            (*log)("\n");
        }
        slow = t.gain < enough && excess(C.limits(p)) < 0.05 ? slow + 1 : 0;
        bool stalled = slow >= 2;
        if (it % 5 == 4) {
            const double now = excess(C.limits(p));
            stalled = stalled || (now > 1 && before > 1 && now > 0.95 * before);
            before = now;
        }
        if (stalled && !freshStart()) break;
    }
}

}  // namespace titan

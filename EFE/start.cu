// The start of a world. Gravity cannot be set freely: the first moment must already obey Einstein's constraint
// equations. For things at rest or moving, that is one equation for the conformal factor psi:
//   lap psi = -A^2 / (8 psi^7) - 2 pi rho psi^5
// psi = (what each thing would give alone, known exactly) + u, and u is found here in double precision by letting
// a damped wave settle (Rueter et al. 2018). The wave's speed goes with the spacing, so all levels settle together.
// For gas, E = psi^8 rho is what is given: with rho itself given, the equation could have two answers or none.
#include "world.h"
#include "evolve.h"
#include "gpu.h"
#include <algorithm>

namespace {

constexpr int kThreads = BN * BN, kMax = 16;

struct Ball {                     // a star, as the GPU needs it
    double at[3], P[3], J[3];     // place, momentum, spin
    double near, size, step, mass, lapse, K, G, turn, pressure;    // size and step: of the star alone
    const StarPoint* points;
    int count;
};

struct Things {
    int holes = 0, wormholes = 0, stars = 0, disks = 0;
    Hole hole[kMax];
    Wormhole wormhole[kMax];
    Ball star[kMax];
    PlacedDisk disk[kMax];
    double scalarSign = 0;
};

struct Local {                    // the known part at one point
    double psi, lapPsi;           // sum of the single solutions, and its Laplacian
    double psiHoles;              // of the black holes only: sets the first lapse
    double A[6], A2;              // extrinsic curvature psi^2 K_ij of moving and spinning holes
    double phi, grad2;            // scalar field and the square of its flat gradient
    double lapse;                 // of the stars
    double E, S[3];               // the gas: psi^8 * energy density, psi^6 * momentum density
    const Ball* in;               // the star this place is in
    Gas<double> disk;             // or the gas of a disk
};

// Density, pressure and energy density in a star, from the log of the enthalpy.
__device__ __forceinline__ void insideStar(const Ball& b, double H, double& rho, double& p, double& e) {
    rho = pow(expm1(H) * (b.G - 1) / (b.G * b.K), 1 / (b.G - 1));
    p = b.K * pow(rho, b.G);
    e = rho + p / (b.G - 1);
}

// A star's own table at the distance s from its middle.
__device__ __forceinline__ StarPoint starAt(const Ball& b, double s) {
    if (s >= b.size) { StarPoint p = b.points[b.count - 1]; p.psi = 1 + 0.5 * b.mass / s; p.H = 0; return p; }
    const int n = min((int)(s / b.step), b.count - 2);
    const double t = s / b.step - n, t2 = t * t, t3 = t2 * t;
    const StarPoint &a = b.points[n], &c = b.points[n + 1];
    const auto curve = [&](double f, double df, double g, double dg) { return (2 * t3 - 3 * t2 + 1) * f + (t3 - 2 * t2 + t) * b.step * df + (3 * t2 - 2 * t3) * g + (t3 - t2) * b.step * dg; };
    const auto line = [&](double f, double g) { return f + t * (g - f); };
    return { curve(a.psi, a.dPsi, c.psi, c.dPsi), 0, fmax(curve(a.H, a.dH, c.H, c.dH), 0.0), 0, line(a.along, c.along), line(a.out, c.out),
             line(a.Q, c.Q), line(a.C, c.C), line(a.N, c.N) };
}

// The star's own part. Its momentum and its spin give Bowen's solution for a ball (Bowen 1979); outside only the total counts.
__device__ __noinline__ void addStar(const Ball& b, double x, double y, double z, Local& q) {
    const double d[3] = { x - b.at[0], y - b.at[1], z - b.at[2] };
    const double r = fmax(sqrt(dot3(d, d)), 1e-9 * b.size), i = 1 / r, n2 = b.near * b.near, s = r * n2;
    const double l[3] = { d[0] * i, d[1] * i, d[2] * i };
    const StarPoint p = starAt(b, s);
    q.psi += b.near * (p.psi - 1);
    q.lapse *= s < b.size ? b.lapse * exp(-p.H) : (2 * s - b.mass) / (2 * s + b.mass);
    const double Pl = dot3(b.P, l), Jl[3] = { b.J[1] * l[2] - b.J[2] * l[1], b.J[2] * l[0] - b.J[0] * l[2], b.J[0] * l[1] - b.J[1] * l[0] };
    const double c1 = 1.5 * p.Q * i * i, c2 = 3 * p.C / (n2 * n2) * i * i * i * i, c3 = 3 * p.N * i * i * i;
    for (int a = 0; a < 3; a++) for (int c = a; c < 3; c++) {
        const double one = a == c ? 1 : 0, both = b.P[a] * l[c] + b.P[c] * l[a];
        q.A[sym(a, c)] += c1 * (both - (one - l[a] * l[c]) * Pl) + c2 * (both + (one - 5 * l[a] * l[c]) * Pl) + c3 * (l[a] * Jl[c] + l[c] * Jl[a]);
    }
    if (!(p.H > 0)) return;
    double rho, pr, e;
    insideStar(b, p.H, rho, pr, e);
    const double psi2 = p.psi * p.psi, psi4 = psi2 * psi2, n4 = n2 * n2, w = n4 * n2 * psi4 * psi2 * (e + pr), turn = r * b.turn * n4 * psi4 * exp(p.H);
    q.lapPsi -= 2 * kPi * n4 * b.near * psi4 * p.psi * e;
    // S_i = (e + p) L^2 v_i gives the Lorentz factor L
    double S2 = 0;
    for (int a = 0; a < 3; a++) { const double S = w * (b.P[a] * p.along + Pl * l[a] * p.out + Jl[a] * turn); q.S[a] += S; S2 += S * S; }
    const double all4 = n4 * psi4, x2 = S2 / (all4 * all4 * all4 * all4) / sq(e + pr);          // (S / (e + p))^2, S^2 = S_i S_i / psi^4
    q.E += all4 * all4 * ((e + pr) * 0.5 * (1 + sqrt(1 + 4 * x2)) - pr);
    q.in = &b;
}

__device__ __forceinline__ void known(const Things& t, double x, double y, double z, Local& q) {
    q.psi = q.psiHoles = q.lapse = 1;
    q.lapPsi = q.phi = q.E = 0;
    q.in = nullptr;
    q.disk.rho = 0;
    for (double& a : q.A) a = 0;
    for (double& a : q.S) a = 0;
    for (int n = 0; n < t.stars; n++) addStar(t.star[n], x, y, z, q);
    for (int n = 0; n < t.holes; n++) {
        const Hole& h = t.hole[n];
        const double d[3] = { x - h.at.x, y - h.at.y, z - h.at.z };
        const double r = sqrt(dot3(d, d)), i = 1 / r;
        const double e[3] = { d[0] * i, d[1] * i, d[2] * i };
        q.psi += 0.5 * h.mass * i;
        q.psiHoles += 0.5 * h.mass * i;
        const double P[3] = { h.momentum.x, h.momentum.y, h.momentum.z }, S[3] = { h.spin.x, h.spin.y, h.spin.z };
        const double Pe = dot3(P, e);
        const double Se[3] = { S[1] * e[2] - S[2] * e[1], S[2] * e[0] - S[0] * e[2], S[0] * e[1] - S[1] * e[0] };
        for (int a = 0; a < 3; a++) for (int b = a; b < 3; b++)
            q.A[sym(a, b)] += 1.5 * i * i * (P[a] * e[b] + P[b] * e[a] - ((a == b ? 1.0 : 0.0) - e[a] * e[b]) * Pe)
                            + 3 * i * i * i * (Se[a] * e[b] + Se[b] * e[a]);
    }
    for (int n = 0; n < t.disks; n++) {
        const Gas<double> g = gasOfDisk(t.disk[n], x, y, z);
        if (!(g.rho > 0)) continue;
        const double w = g.rho + t.disk[n].G / (t.disk[n].G - 1) * g.p, p4 = sq(sq(q.psiHoles));
        q.disk = g;
        q.E += p4 * p4 * (w * (1 + dot3(g.u, g.u)) - g.p);
    }
    double g[3] = { 0, 0, 0 };
    for (int n = 0; n < t.wormholes; n++) {
        const Wormhole& w = t.wormhole[n];
        const double d[3] = { x - w.at.x, y - w.at.y, z - w.at.z };
        const double r = sqrt(dot3(d, d)), a = w.throat, p = sqrt(1 + a * a / (4 * r * r));
        q.psi += p - 1;
        q.lapPsi += a * a / (4 * r * r * r * r * p * p * p);
        // phi = (atan(l / a) - pi / 2) / sqrt(4 pi), l = r - a^2 / 4r the proper distance from the throat
        const double c = (1 + w.push) / sqrt(4 * kPi);
        q.phi += c * (atan((r - a * a / (4 * r)) / a) - 0.5 * kPi);
        const double s = c * a / (r * r + 0.25 * a * a) / r;
        for (int m = 0; m < 3; m++) g[m] += s * d[m];
    }
    q.grad2 = dot3(g, g);
    q.A2 = contract(q.A, q.A);
}

__device__ __forceinline__ double lap1(const double* c, int s) {
    return (16 * ((c[s] - c[0]) + (c[-s] - c[0])) - ((c[2 * s] - c[0]) + (c[-2 * s] - c[0]))) / 12;
}

// Without this ripple filter waves would build up where cubes of different size meet.
__device__ __forceinline__ double filter(const double* c) {
    double sum = 0;
    for (int s : { SX, SY, SZ }) sum += ((c[3 * s] - c[0]) + (c[-3 * s] - c[0])) - 6 * ((c[2 * s] - c[0]) + (c[-2 * s] - c[0])) + 15 * ((c[s] - c[0]) + (c[-s] - c[0]));
    return sum * (0.3 / 64);
}

// What stays the same while u settles: psi's known part, its Laplacian, A^2, the scalar field's gradient squared, the gas.
// And u's first guess: where spin or momentum is strong, the value that balances A^2. From 0 it would overshoot and run away.
__global__ void fixedKernel(double* fixed, double* u, size_t dvs, const int* active, const BlockInfo* info, const Things* things) {
    const int slot = active[blockIdx.x / BN], i = threadIdx.x % BN, j = threadIdx.x / BN, k = blockIdx.x % BN;
    const BlockInfo& b = info[slot];
    Local q;
    const double x = b.x0[0] + i * b.dx, y = b.x0[1] + j * b.dx, z = b.x0[2] + k * b.dx;
    known(*things, x, y, z, q);
    double near2 = 1e30;
    for (int n = 0; n < things->holes; n++) near2 = fmin(near2, sq(x - things->hole[n].at.x) + sq(y - things->hole[n].at.y) + sq(z - things->hole[n].at.z));
    if (things->holes) u[(size_t)slot * BP3 + at(i, j, k)] = fmax(pow(q.A2 / 8 * near2, 0.125) - q.psi, 0.0);
    double* f = fixed + (size_t)slot * BN3 + i + BN * (j + BN * k);
    f[0] = q.psi; f[dvs] = q.lapPsi; f[2 * dvs] = q.A2 / 8; f[3 * dvs] = things->scalarSign * kPi * q.grad2;
    if (things->stars + things->disks) f[4 * dvs] = 2 * kPi * q.E;
}

// data: u, then its rate. One stage of the damped wave; residual (if asked for): the largest |equation| * dx^2 per cube
__global__ void settleKernel(const double* data, double* change, size_t vs, size_t dvs, const int* active, const BlockInfo* info,
                             const double* fixed, bool gas, double keep, double speed, double damping, double* residual) {
    const int n = blockIdx.x / BN, slot = active[n], i = threadIdx.x % BN, j = threadIdx.x / BN, k = blockIdx.x % BN;
    const BlockInfo& b = info[slot];
    const double* u = data + (size_t)slot * BP3 + at(i, j, k);
    const double* v = u + vs;
    double du, dv;
    const size_t n0 = (size_t)slot * BN3 + i + BN * (j + BN * k);
    if (const int e = edgesOf(b, i, j, k)) {
        const double x = b.x0[0] + i * b.dx, y = b.x0[1] + j * b.dx, z = b.x0[2] + k * b.dx, r = sqrt(x * x + y * y + z * z);
        const auto out = [&](const double* c) {
            return -speed / r * (x * edgeSlope<double>(c, SX, e & 1, e & 2) + y * edgeSlope<double>(c, SY, e & 4, e & 8) + z * edgeSlope<double>(c, SZ, e & 16, e & 32) + c[0] * b.dx);
        };
        du = out(u);
        dv = out(v);
    } else {
        const double* f = fixed + n0;
        const double psi = f[0] + u[0], p2 = psi * psi, p4 = p2 * p2;
        const double source = f[dvs] + f[2 * dvs] / (p4 * p2 * psi) + f[3 * dvs] * psi + (gas ? f[4 * dvs] / (p2 * psi) : 0.0);
        const double eq = lap1(u, SX) + lap1(u, SY) + lap1(u, SZ) + b.dx * b.dx * source;
        du = v[0] - damping * u[0] + filter(u);
        dv = speed * speed * eq + filter(v);
        if (residual) atomicMax((unsigned long long*)&residual[n], (unsigned long long)__double_as_longlong(fabs(eq)));   // of positive numbers the larger has the larger bits
    }
    double* c = change + n0;
    c[0] = keep * c[0] + du;
    c[dvs] = keep * c[dvs] + dv;
}

__global__ void settleApply(double* data, const double* change, size_t vs, size_t dvs, const int* active, double weight) {
    const int slot = active[blockIdx.x / BN], i = threadIdx.x % BN, j = threadIdx.x / BN, k = blockIdx.x % BN;
    double* u = data + (size_t)slot * BP3 + at(i, j, k);
    const double* c = change + (size_t)slot * BN3 + i + BN * (j + BN * k);
    u[0] += weight * c[0];
    u[vs] += weight * c[dvs];
}

// Density, velocity and pressure of a star's gas from its energy and momentum, with the star's own law for the pressure.
__device__ __noinline__ Gas<double> gasFrom(const Ball& b, double E, const double S[3], double psi) {
    const double p4 = sq(psi * psi), S2 = dot3(S, S) / p4, K = b.pressure * b.K;
    double rho = E, p = 0, e = E;
    for (int n = 0; n < 60; n++) {
        e = E - S2 / (E + p);
        for (int k = 0; k < 8; k++) {                                  // rho + K rho^G / (G - 1) = e
            const double q = K * pow(rho, b.G - 1);
            rho = fmax(rho - (rho + q * rho / (b.G - 1) - e) / (1 + q * b.G / (b.G - 1)), 1e-3 * rho);
        }
        const double next = K * pow(rho, b.G);
        const bool done = fabs(next - p) <= 1e-14 * next;
        p = next;
        if (done) break;
    }
    const double L = sqrt((E + p) / (e + p)), k = 1 / (psi * psi * (e + p) * L);
    return { rho, { k * S[0], k * S[1], k * S[2] }, p };
}

__global__ void writeStart(real* U, size_t vs, int nv, int gasAt, const double* u, const int* active, const BlockInfo* info, const Things* things) {
    const int slot = active[blockIdx.x / BN], i = threadIdx.x % BN, j = threadIdx.x / BN, k = blockIdx.x % BN;
    const BlockInfo& b = info[slot];
    const size_t c = (size_t)slot * BP3 + at(i, j, k);
    Local q;
    known(*things, b.x0[0] + i * b.dx, b.x0[1] + j * b.dx, b.x0[2] + k * b.dx, q);
    const double psi = q.psi + u[c], W = 1 / (psi * psi), a = q.psiHoles + u[c];
    for (int v = 0; v < nv; v++) U[v * vs + c] = 0;
    U[vW * vs + c] = (real)(W - 1);
    U[vAlpha * vs + c] = (real)(things->holes ? q.lapse / (a * a) - 1 : q.lapse - 1);
    for (int s = 0; s < 6; s++) U[(vA + s) * vs + c] = (real)(W * W * W * q.A[s]);
    if (gasAt >= NV_SCALAR) U[vPhi * vs + c] = (real)q.phi;
    if (gasAt < nv && (q.in || q.disk.rho > 0)) {
        const double i2 = W, i6 = i2 * i2 * i2, S[3] = { q.S[0] * i6, q.S[1] * i6, q.S[2] * i6 };
        const Gas<double> g = q.in ? gasFrom(*q.in, q.E * i6 * i2, S, psi) : q.disk;
        const double out[kGas] = { g.rho, g.u[0], g.u[1], g.u[2], g.p };
        for (int v = 0; v < kGas; v++) U[(gasAt + v) * vs + c] = (real)out[v];
    }
}

} // namespace

Lamp orbitingLamp(double distance, double mass, const Vec& axis, double degrees, double radius, double kelvin) {
    double n[3] = { axis.x, axis.y, axis.z };
    const double l = sqrt(dot3(n, n));
    for (double& a : n) a /= l;
    // two directions in the orbit's plane: as near to the x axis as possible, and a quarter turn on
    double a[3] = { 1 - n[0] * n[0], -n[0] * n[1], -n[0] * n[2] };
    if (dot3(a, a) < 1e-6) { a[0] = -n[1] * n[0]; a[1] = 1 - n[1] * n[1]; a[2] = -n[1] * n[2]; }
    const double k = 1 / sqrt(dot3(a, a));
    for (double& c : a) c *= k;
    const double b[3] = { n[1] * a[2] - n[2] * a[1], n[2] * a[0] - n[0] * a[2], n[0] * a[1] - n[1] * a[0] };
    // the orbit of Schwarzschild's hole, whose distances are measured by area: R = r (1 + M / 2r)^2
    const double R = distance * sq(1 + 0.5 * mass / distance);
    if (R < 6 * mass) fprintf(stderr, "Warning: closer than 6 M (here %.2f) no orbit is stable; the lamp will fall in or fly off.\n", R / mass);
    const double v = R > 3 * mass ? sqrt(mass / (R - 2 * mass)) : 0.9, c = cos(degrees * kPi / 180), s = sin(degrees * kPi / 180);
    Lamp lamp;
    lamp.at = { distance * (c * a[0] + s * b[0]), distance * (c * a[1] + s * b[1]), distance * (c * a[2] + s * b[2]) };
    lamp.velocity = { v * (c * b[0] - s * a[0]), v * (c * b[1] - s * a[1]), v * (c * b[2] - s * a[2]) };
    lamp.radius = radius;
    lamp.kelvin = kelvin;
    return lamp;
}

std::vector<PlacedStar> placeStars(const World& w) {
    std::vector<PlacedStar> all(w.stars.size());
    for (size_t n = 0; n < all.size(); n++) all[n].model = makeStar(w.stars[n].mass, w.stars[n].radius, w.physics.gasG);
    const auto apart = [](const Vec& a, const Vec& b) { return sqrt(sq(a.x - b.x) + sq(a.y - b.y) + sq(a.z - b.z)); };
    for (int again = 0; again < 100; again++) {                  // each depends a little on the others
        std::vector<double> near(all.size(), 1);
        for (size_t n = 0; n < all.size(); n++) {
            const Vec& at = w.stars[n].at;
            for (const Hole& h : w.holes) near[n] += 0.5 * h.mass / apart(at, h.at);
            for (const Wormhole& h : w.wormholes) near[n] += sqrt(1 + 0.25 * sq(h.throat / apart(at, h.at))) - 1;
            for (size_t k = 0; k < all.size(); k++) if (k != n) near[n] += 0.5 * w.stars[k].mass / apart(at, w.stars[k].at) / all[k].near;
        }
        for (size_t n = 0; n < all.size(); n++) all[n].near = near[n];
    }
    for (size_t n = 0; n < all.size(); n++) {
        PlacedStar& s = all[n];
        s.size = s.model.size / sq(s.near);
        while (s.level < w.grid.maxLevel && w.grid.spacing(s.level) > s.size / w.starPoints) s.level++;
        const Vec& at = w.stars[n].at;
        if (std::max({ fabs(at.x), fabs(at.y), fabs(at.z) }) + s.size > 0.9 * w.grid.halfWidth) { fprintf(stderr, "A star reaches over the edge of the world.\n"); exit(1); }
        const double points = s.size / w.grid.spacing(s.level);
        if (points < w.starPoints)
            fprintf(stderr, "WARNING: a star gets only %.0f points from its middle to its surface, not %.0f. Raise maxLevel by %d (and if there are holes, halve detail as often).\n",
                    points, w.starPoints, (int)std::ceil(std::log2(w.starPoints / points)));
        for (size_t k = 0; k < n; k++) if (apart(w.stars[n].at, w.stars[k].at) < s.size + all[k].size) { fprintf(stderr, "Two stars overlap at the start.\n"); exit(1); }
        for (const Hole& h : w.holes) if (apart(w.stars[n].at, h.at) < s.size + 0.5 * h.mass) { fprintf(stderr, "A star and a black hole overlap at the start.\n"); exit(1); }
        for (const Wormhole& h : w.wormholes) if (apart(w.stars[n].at, h.at) < s.size + h.throat) { fprintf(stderr, "A star and a wormhole overlap at the start.\n"); exit(1); }
    }
    return all;
}

std::vector<PlacedDisk> placeDisks(const World& w) {
    std::vector<PlacedDisk> all;
    const auto stop = [](const char* why) { fprintf(stderr, "%s\n", why); exit(1); };
    for (const Disk& s : w.disks) {
        if (s.hole < 0 || s.hole >= (int)w.holes.size()) stop("A disk needs a black hole to circle.");
        const Hole& h = w.holes[s.hole];
        const double M = h.mass, R = s.densest * M, G = w.physics.gasG, size = sqrt(sq(s.axis.x) + sq(s.axis.y) + sq(s.axis.z));
        const auto onGrid = [&](double area) { return 0.5 * (area - M + sqrt(area * (area - 2 * M))); };
        // On a round orbit at the inner edge gas needs less angular momentum than at the densest place. Else it falls in.
        const auto round = [](double r) { return r * sqrt(r) / (r - 2); };
        if (!(s.inner > 4 && s.densest > 6 && s.densest > s.inner && round(s.inner) < round(s.densest)))
            stop("There is no such disk: its densest place must be farther out than 6 times the hole's mass, and its inner edge not so close that the gas there falls in. Move one of them out.");
        PlacedDisk d{ { h.at.x, h.at.y, h.at.z }, { s.axis.x / size, s.axis.y / size, s.axis.z / size }, M, sqrt(M) * R * sqrt(R) / (R - 2 * M), 0, onGrid(s.inner * M), 1, G, 0, 0, 0, 0 };
        const double lapse2 = 1 - 2 / s.inner, k = 1 / lapse2 - sq(d.turn / (s.inner * M));
        if (!(k > 1)) stop("This disk would reach to the end of the world: move its inner edge out, or its densest place in.");
        d.edge = -0.5 * log(k);
        // the mass if K were 1, on a cut through the ring
        PlacedDisk one = d;
        for (int a = 0; a < 3; a++) one.at[a] = 0, one.axis[a] = a == 2;
        double sum = 0;
        const double step = 0.02 * M;
        for (double x = d.inner + 0.5 * step; x < w.grid.halfWidth; x += step) {
            bool any = false;
            for (double z = 0.5 * step; z < w.grid.halfWidth; z += step) {
                const Gas<double> g = gasOfDisk(one, x, 0, z);
                if (!(g.rho > 0)) break;
                any = true;
                d.reach = std::max(d.reach, sqrt(x * x + z * z));
                d.tall = std::max(d.tall, z + step);
                d.densest = std::max(d.densest, g.rho);
                sum += 4 * kPi * x * step * step * g.rho * sqrt(1 + dot3(g.u, g.u)) * pow(1 + 0.5 * M / sqrt(x * x + z * z), 6);
            }
            if (!any && sum > 0) break;
        }
        if (!(sum > 0 && s.mass > 0)) stop("This disk is too thin.");
        if (d.reach > 0.8 * w.grid.halfWidth) stop("This disk is larger than the world.");
        d.densest *= s.mass * M / sum;
        d.K = pow(sum / (s.mass * M), G - 1);
        while (d.level < w.grid.maxLevel && w.grid.spacing(d.level) > (onGrid(R) - d.inner) / w.diskPoints) d.level++;
        const double points = (onGrid(R) - d.inner) / w.grid.spacing(d.level);
        if (points < w.diskPoints)
            fprintf(stderr, "WARNING: a disk gets only %.0f points from its middle to its inner edge, not %.0f. Raise maxLevel by %d and halve detail as often.\n",
                    points, w.diskPoints, (int)std::ceil(std::log2(w.diskPoints / points)));
        all.push_back(d);
    }
    return all;
}

// The smallest hole gets the finest level. One twice as large is seen just as well one level coarser.
static int levelFor(const World& w, double size) {
    double small = 1e30;
    for (const Hole& h : w.holes) small = std::min(small, h.mass);
    for (const Wormhole& h : w.wormholes) small = std::min(small, h.throat / 3);
    return std::max(w.grid.maxLevel - (int)(std::log2(size / small) + 1e-9), 0);
}

// A hole of bare mass m starts with its horizon at m/2 and settles to about m in these coordinates.
Centre holeCentre(const World& w, const double at[3], double mass) { return { { at[0], at[1], at[2] }, w.detail * mass, levelFor(w, mass) }; }

std::vector<Centre> detailCentres(const World& w, const std::vector<PlacedStar>& stars) {
    std::vector<Centre> c;
    for (const Hole& h : w.holes) { const double at[3] = { h.at.x, h.at.y, h.at.z }; c.push_back(holeCentre(w, at, h.mass)); }
    for (const Wormhole& h : w.wormholes) c.push_back({ { h.at.x, h.at.y, h.at.z }, w.detail * 0.5 * h.throat, levelFor(w, h.throat / 3) });
    for (size_t n = 0; n < stars.size(); n++) c.push_back({ { w.stars[n].at.x, w.stars[n].at.y, w.stars[n].at.z }, 1.15 * stars[n].size, stars[n].level });
    return c;
}

DetailRule detailRule(const std::vector<Centre>& centres) {
    return [centres](const double c[3], double half, int level, bool splitNow) {
        for (const Centre& p : centres) {
            if (level >= p.level) continue;
            double d2 = 0;
            for (int a = 0; a < 3; a++) { const double d = std::max(0.0, std::fabs(c[a] - p.at[a]) - half); d2 += d * d; }
            const double reach = p.radius * (double)(1 << (p.level - 1 - level)) * (splitNow ? 1.1 : 1.0);
            if (d2 < reach * reach) return true;
        }
        return false;
    };
}

StartReport makeStart(Grid& grid, const World& w, const std::vector<PlacedStar>& stars, const std::vector<PlacedDisk>& disks) {
    if (std::max({ w.holes.size(), w.wormholes.size(), stars.size(), disks.size() }) > kMax) { fprintf(stderr, "At most %d things of a kind.\n", kMax); exit(1); }
    if (w.physics.lambda != 0 || w.physics.scalarMass != 0) { fprintf(stderr, "lambda and scalarMass must be 0: the start cannot be solved with them yet.\n"); exit(1); }
    Things t;
    t.holes = (int)w.holes.size();
    t.wormholes = (int)w.wormholes.size();
    std::copy(w.holes.begin(), w.holes.end(), t.hole);
    std::copy(w.wormholes.begin(), w.wormholes.end(), t.wormhole);
    t.scalarSign = w.physics.scalarSign;
    t.stars = (int)stars.size();
    t.disks = (int)disks.size();
    std::copy(disks.begin(), disks.end(), t.disk);
    const bool gas = t.stars + t.disks > 0;
    std::vector<StarPoint*> tables;
    for (int n = 0; n < t.stars; n++) {
        const Star& s = w.stars[n];
        const StarModel& m = stars[n].model;
        const double v[3] = { s.velocity.x, s.velocity.y, s.velocity.z }, v2 = dot3(v, v);
        if (v2 >= 1) { fprintf(stderr, "A star cannot move as fast as light.\n"); exit(1); }
        const double k = m.mass / sqrt(1 - v2) * sq(stars[n].near);
        tables.push_back(gpuNew<StarPoint>(m.points.size()));
        gpuPut(tables.back(), m.points);
        t.star[n] = { { s.at.x, s.at.y, s.at.z }, { k * v[0], k * v[1], k * v[2] }, { s.spin.x, s.spin.y, s.spin.z },
                      stars[n].near, m.size, m.step, m.mass, m.lapse, m.K, m.G, m.turn, s.pressure, tables.back(), (int)m.points.size() };
    }
    Things* dThings = gpuNew<Things>(1);
    gpuPut(dThings, &t, 1);
    const size_t vs = grid.stride(), dvs = grid.changeStride();
    const int blocks = grid.blockCount(), groups = blocks * BN;
    double* data = gpuNew<double>(2 * vs);
    double* change = gpuNew<double>(2 * dvs);
    double* fixed = gpuNew<double>((gas ? 5 : 4) * dvs);
    double* dRes = gpuNew<double>(blocks);
    GPU(cudaMemset(data, 0, 2 * vs * sizeof(double)));
    GPU(cudaMemset(change, 0, 2 * dvs * sizeof(double)));
    fixedKernel<<<groups, kThreads>>>(fixed, data, dvs, grid.dActive, grid.dInfo, dThings);

    const double speed = 0.6;                   // spacings per step
    const double across = 0.25 * grid.shape.rootBlocks * BN * (grid.finestLevel() + 2) / speed;    // steps from the middle to the edge
    const double damping = kPi / across;
    // At a hole's own centre u is not smooth, and the equation is not met there; it does not matter outside.
    std::vector<char> hasCentre(blocks, 0);
    for (int n = 0; n < blocks; n++) {
        const BlockInfo& b = grid.infos[grid.active[n]];
        for (const Centre& c : detailCentres(w)) {
            bool in = true;
            for (int a = 0; a < 3; a++) in = in && c.at[a] > b.x0[a] - 3 * b.dx && c.at[a] < b.x0[a] + (BN + 2) * b.dx;
            if (in) hasCentre[n] = 1;
        }
    }
    std::vector<double> res(blocks);
    StartReport report{ 0, 0, 0 };
    double best = 1e300;
    int bestAt = 0;
    for (int step = 0; step <= 40000; step++) {
        const bool look = step % 200 == 0;
        for (int s = 0; s < 5; s++) {
            grid.fillGhosts(data, 2);
            if (look && s == 0) GPU(cudaMemset(dRes, 0, blocks * sizeof(double)));
            settleKernel<<<groups, kThreads>>>(data, change, vs, dvs, grid.dActive, grid.dInfo, fixed, gas, kKeep[s], speed, damping, look && s == 0 ? dRes : nullptr);
            if (look && s == 0) {
                gpuGet(res.data(), dRes, blocks);
                report.residual = 0;
                for (int n = 0; n < blocks; n++) if (!(res[n] <= report.residual) && !hasCentre[n]) report.residual = res[n];
                report.steps = step;
            }
            settleApply<<<groups, kThreads>>>(data, change, vs, dvs, grid.dActive, kAdd[s]);
        }
        if (look) {
            if (!std::isfinite(report.residual)) break;
            if (step > 0 && report.residual < 0.8 * best) { best = report.residual; bestAt = step; }     // (at first it still grows)
            if (report.residual < 1e-9 || step - bestAt > 2 * across) break;      // good enough for a float grid, or as good as it gets
        }
    }
    if (!(report.residual < 1e-3)) { fprintf(stderr, "The start could not be solved: the things may be too close or too strong.\n"); exit(1); }
    grid.fillGhosts(data, 2);
    writeStart<<<groups, kThreads>>>(grid.U, vs, grid.variables, grid.gasAt, data, grid.dActive, grid.dInfo, dThings);
    tidy(grid);
    GPU(cudaDeviceSynchronize());

    // The mass seen from far away: psi -> 1 + M / 2r. u ~ c / r at the edge.
    double local[3];
    const double far[3] = { 0.8 * grid.shape.halfWidth, 0.03 * grid.shape.halfWidth, 0.05 * grid.shape.halfWidth };
    const int slot = grid.locate(far, local);
    double u = 0;
    const int i = (int)local[0], j = (int)local[1], k = (int)local[2];
    gpuGet(&u, data + (size_t)slot * BP3 + at(i, j, k), 1);
    const BlockInfo& b = grid.infos[slot];
    const double r = sqrt(sq(b.x0[0] + i * b.dx) + sq(b.x0[1] + j * b.dx) + sq(b.x0[2] + k * b.dx));
    report.adm = 2 * u * r;
    for (const Hole& h : w.holes) report.adm += h.mass;
    for (const PlacedStar& s : stars) report.adm += s.model.mass / s.near;
    for (StarPoint* p : tables) GPU(cudaFree(p));
    GPU(cudaFree(data)); GPU(cudaFree(change)); GPU(cudaFree(fixed)); GPU(cudaFree(dRes)); GPU(cudaFree(dThings));
    return report;
}

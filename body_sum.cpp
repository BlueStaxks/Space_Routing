#include "body_sum.h"
#include "force_model.cuh"
#include "parallel.h"
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <immintrin.h>
#include <cmath>

// No fused multiply-add: the scalar code this must match has none.
#pragma fp_contract(off)

namespace {

// One SIMD register of doubles. W1 is plain scalar code, for processors without AVX2.
struct W1 {
    static constexpr int N = 1;
    double v;
    static W1 load(const double* p) { return { *p }; }
    static W1 all(double x) { return { x }; }
    void store(double* p) const { *p = v; }
    static W1 root(W1 a) { return { std::sqrt(a.v) }; }
    static W1 least(W1 a, W1 b) { return { a.v < b.v ? a.v : b.v }; }
    static W1 keepIf(W1 a, W1 flag) { return { flag.v != 0.0 ? a.v : 0.0 }; }   // a where flag is set, else +0
    static void done() {}
};
inline W1 operator+(W1 a, W1 b) { return { a.v + b.v }; }
inline W1 operator-(W1 a, W1 b) { return { a.v - b.v }; }
inline W1 operator*(W1 a, W1 b) { return { a.v * b.v }; }
inline W1 operator/(W1 a, W1 b) { return { a.v / b.v }; }

struct W4 {
    static constexpr int N = 4;
    __m256d v;
    static W4 load(const double* p) { return { _mm256_loadu_pd(p) }; }
    static W4 all(double x) { return { _mm256_set1_pd(x) }; }
    void store(double* p) const { _mm256_storeu_pd(p, v); }
    static W4 root(W4 a) { return { _mm256_sqrt_pd(a.v) }; }
    static W4 least(W4 a, W4 b) { return { _mm256_min_pd(a.v, b.v) }; }
    static W4 keepIf(W4 a, W4 flag) { return { _mm256_and_pd(a.v, _mm256_cmp_pd(flag.v, _mm256_setzero_pd(), _CMP_NEQ_OQ)) }; }
    static void done() { _mm256_zeroupper(); }
};
inline W4 operator+(W4 a, W4 b) { return { _mm256_add_pd(a.v, b.v) }; }
inline W4 operator-(W4 a, W4 b) { return { _mm256_sub_pd(a.v, b.v) }; }
inline W4 operator*(W4 a, W4 b) { return { _mm256_mul_pd(a.v, b.v) }; }
inline W4 operator/(W4 a, W4 b) { return { _mm256_div_pd(a.v, b.v) }; }

struct W8 {
    static constexpr int N = 8;
    __m512d v;
    static W8 load(const double* p) { return { _mm512_loadu_pd(p) }; }
    static W8 all(double x) { return { _mm512_set1_pd(x) }; }
    void store(double* p) const { _mm512_storeu_pd(p, v); }
    static W8 root(W8 a) { return { _mm512_sqrt_pd(a.v) }; }
    static W8 least(W8 a, W8 b) { return { _mm512_min_pd(a.v, b.v) }; }
    static W8 keepIf(W8 a, W8 flag) { return { _mm512_maskz_mov_pd(_mm512_cmp_pd_mask(flag.v, _mm512_setzero_pd(), _CMP_NEQ_OQ), a.v) }; }
    static void done() { _mm256_zeroupper(); }
};
inline W8 operator+(W8 a, W8 b) { return { _mm512_add_pd(a.v, b.v) }; }
inline W8 operator-(W8 a, W8 b) { return { _mm512_sub_pd(a.v, b.v) }; }
inline W8 operator*(W8 a, W8 b) { return { _mm512_mul_pd(a.v, b.v) }; }
inline W8 operator/(W8 a, W8 b) { return { _mm512_div_pd(a.v, b.v) }; }

// Position and velocity of W::N bodies at stored frame i (one coordinate): fullFrameState.
template <class W> struct FrameRows {
    const double *a, *b, *c;   // the rows its velocity needs
    int kind;                  // 0 inside, 1 first frame, 2 last frame
    W half;                    // 0.5 / dt
    FrameRows(const BodySum& B, int i) {
        const int row = 3 * B.slots;
        const double* f = B.frame(i);
        half = W::all(0.5 / B.dt);
        if (i == 0) { kind = 1; a = f + row; b = f; c = f + 2 * row; }
        else if (i == B.numFrames - 1) { kind = 2; a = f; b = f - row; c = f - 2 * row; }
        else { kind = 0; a = f + row; b = f; c = f - row; }
    }
    W pos(int k) const { return W::load((kind == 2 ? a : b) + k); }
    W vel(int k) const {
        if (kind == 0) return half * (W::load(a + k) - W::load(c + k));
        if (kind == 1) return half * (W::all(4.0) * W::load(a + k) - W::all(3.0) * W::load(b + k) - W::load(c + k));
        return half * (W::all(3.0) * W::load(a + k) - W::all(4.0) * W::load(b + k) + W::load(c + k));
    }
};

// fullSample for every body.
template <class W> void sampleAll(const BodySum& B, double t, BodiesAt& out) {
    int i; double f;
    frameOf(t, B.dt, B.full.before, B.numFrames, i, f);
    const int slots = B.slots;
    double* P[3] = { out.px, out.py, out.pz };
    double* V[3] = { out.vx, out.vy, out.vz };
    const FrameRows<W> f0(B, i);
    if (f == 0.0) {
        for (int ax = 0; ax < 3; ax++)
            for (int j = 0; j < slots; j += W::N) {
                f0.pos(ax * slots + j).store(P[ax] + j);
                f0.vel(ax * slots + j).store(V[ax] + j);
            }
        W::done();
        return;
    }
    const FrameRows<W> f1(B, i + 1);
    // hermite(): the weights are the same for every body.
    const double h = B.dt, s2 = f * f, s3 = s2 * f;
    const W h00 = W::all(2 * s3 - 3 * s2 + 1), h10 = W::all((s3 - 2 * s2 + f) * h), h01 = W::all(-2 * s3 + 3 * s2), h11 = W::all((s3 - s2) * h);
    const W d00 = W::all((6 * s2 - 6 * f) / h), d10 = W::all(3 * s2 - 4 * f + 1), d01 = W::all((-6 * s2 + 6 * f) / h), d11 = W::all(3 * s2 - 2 * f);
    for (int ax = 0; ax < 3; ax++)
        for (int j = 0; j < slots; j += W::N) {
            const int k = ax * slots + j;
            const W p0 = f0.pos(k), v0 = f0.vel(k), p1 = f1.pos(k), v1 = f1.vel(k);
            (h00 * p0 + h10 * v0 + h01 * p1 + h11 * v1).store(P[ax] + j);
            (d00 * p0 + d10 * v0 + d01 * p1 + d11 * v1).store(V[ax] + j);
        }
    W::done();
}

// calculateRelativisticAccel for every body and oblateJ2Accel for the flattened ones, then the sum in body order.
template <class W> double3 accelAll(const BodySum& B, const BodiesAt& b, double3 r1, double3 v1, double* tau2) {
    const double c2 = C_SPEED * C_SPEED;
    const W X = W::all(r1.x), Y = W::all(r1.y), Z = W::all(r1.z), VX = W::all(v1.x), VY = W::all(v1.y), VZ = W::all(v1.z);
    const W C2 = W::all(c2), one = W::all(1.0), four = W::all(4.0), three = W::all(3.0), soft = W::all(1e-6), LT0 = W::all(2.0 * G_CONST / c2);
    alignas(64) double ax[kBodySlots], ay[kBodySlots], az[kBodySlots], jx[kBodySlots], jy[kBodySlots], jz[kBodySlots];
    W least = W::all(1e300);
    for (int j = 0; j < B.slots; j += W::N) {
        const W x = X - W::load(b.px + j), y = Y - W::load(b.py + j), z = Z - W::load(b.pz + j);
        const W u = VX - W::load(b.vx + j), v = VY - W::load(b.vy + j), w = VZ - W::load(b.vz + j);
        const W gm = W::load(B.c.gm + j);
        const W rr = x * x + y * y + z * z;
        const W distSqr = rr + soft;
        const W invDist = one / W::root(distSqr);
        const W dist = distSqr * invDist;
        const W invDist3 = invDist * invDist * invDist;
        const W M = W::load(B.c.negGm + j) * invDist3;
        const W K = gm * invDist3 / C2;
        const W A = W::load(B.c.fourGm + j) / dist - (u * u + v * v + w * w);
        const W Q = four * (x * u + y * v + z * w);
        const W sx = W::load(B.c.sx + j), sy = W::load(B.c.sy + j), sz = W::load(B.c.sz + j), spin = W::load(B.c.hasSpin + j);
        const W LT = LT0 * invDist3;
        const W L1 = LT * three * (x * sx + y * sy + z * sz) / distSqr;
        (M * x + K * (A * x + Q * u) + W::keepIf(L1 * (y * w - z * v), spin) + W::keepIf(LT * (v * sz - w * sy), spin)).store(ax + j);
        (M * y + K * (A * y + Q * v) + W::keepIf(L1 * (z * u - x * w), spin) + W::keepIf(LT * (w * sx - u * sz), spin)).store(ay + j);
        (M * z + K * (A * z + Q * w) + W::keepIf(L1 * (x * v - y * u), spin) + W::keepIf(LT * (u * sy - v * sx), spin)).store(az + j);
        if (tau2) least = W::least(least, rr * W::root(rr) / gm);
        if (j < B.flatEnd) {
            const W kx = W::load(B.c.kx + j), ky = W::load(B.c.ky + j), kz = W::load(B.c.kz + j);
            const W up = x * kx + y * ky + z * kz;
            const W f = W::load(B.c.flat + j) / (rr * rr * W::root(rr)), g = W::all(5.0) * up * up / rr - one, h = W::all(2.0) * up;
            (f * (g * x - h * kx)).store(jx + j);
            (f * (g * y - h * ky)).store(jy + j);
            (f * (g * z - h * kz)).store(jz + j);
        }
    }
    if (tau2) {
        alignas(64) double m[W::N];
        least.store(m);
        double t = 1e300;
        for (int k = 0; k < W::N; k++) t = fmin(t, m[k]);
        *tau2 = t;
    }
    W::done();
    double3 a = make_double3(0, 0, 0);
    for (int j = 0; j < B.numBodies; j++) {
        a.x += ax[j]; a.y += ay[j]; a.z += az[j];
        if (B.c.flat[j] != 0) { a.x += jx[j]; a.y += jy[j]; a.z += jz[j]; }
    }
    return a;
}

}  // namespace

int BodySum::bestLevel() {
    static const int level = IsProcessorFeaturePresent(PF_AVX512F_INSTRUCTIONS_AVAILABLE) ? 2
                           : IsProcessorFeaturePresent(PF_AVX2_INSTRUCTIONS_AVAILABLE) ? 1 : 0;
    return level;
}

// Empty slots: no mass, and so far away that they never set the step.
static const double kFarAway = 1e30, kNoMass = 1e-30;

void BodySum::setMass(int j, double gm) {
    c.gm[j] = gm; c.negGm[j] = -gm; c.fourGm[j] = 4.0 * gm;
    c.flat[j] = 1.5 * flat[j].J2 * gm * flat[j].R * flat[j].R;
}

// Everything but the table: the sizes are known, mass and spin have numBodies entries.
void BodySum::setUp(const double* mass, const double3* spin, int level) {
    slots = (numBodies + 7) / 8 * 8;
    for (int j = 0; j < kBodySlots; j++) {
        setMass(j, j < numBodies ? G_CONST * mass[j] : kNoMass);
        if (j < numBodies) {
            c.sx[j] = spin[j].x; c.sy[j] = spin[j].y; c.sz[j] = spin[j].z;
            c.hasSpin[j] = (spin[j].x != 0.0 || spin[j].y != 0.0 || spin[j].z != 0.0) ? 1.0 : 0.0;
        }
    }
    table.reset(new Eight[(size_t)numFrames * 3 * (slots / 8)]);
    if (level == 2) { sampleFn = sampleAll<W8>; accelFn = accelAll<W8>; }
    else if (level == 1) { sampleFn = sampleAll<W4>; accelFn = accelAll<W4>; }
    else { sampleFn = sampleAll<W1>; accelFn = accelAll<W1>; }
}

// positionOf(j, i): body j at frame i.
template <class PositionOf> static void fillTable(const BodySum& B, const PositionOf& positionOf) {
    parallelBlocks(B.numFrames, 4096, [&](size_t from, size_t to) {
        for (int j = 0; j < B.slots; j++)
            for (size_t i = from; i < to; i++) {
                double* f = const_cast<double*>(B.frame((int)i));
                const double3 q = j < B.numBodies ? positionOf(j, i) : make_double3(kFarAway, kFarAway, kFarAway);
                f[j] = q.x; f[B.slots + j] = q.y; f[2 * B.slots + j] = q.z;
            }
    });
}

BodySum::BodySum(const FullEphem& E, int flags, int level) : full(E), numBodies(E.numBodies), numFrames(E.numFrames), dt(E.dt) {
    for (int k = 0; k < kFlattened; k++) if (isFlat(flags, k)) {
        const Flattened f = flattened(k);
        const double3 pole = (1 / sqrt(dot(E.spin[f.body], E.spin[f.body]))) * E.spin[f.body];
        flat[f.body] = { f.J2, f.R, pole };
        c.kx[f.body] = pole.x; c.ky[f.body] = pole.y; c.kz[f.body] = pole.z;
        flatEnd = f.body + 1;
    }
    setUp(E.mass, E.spin, level);
    fillTable(*this, [&](int j, size_t i) { return E.pos[(size_t)j * E.numFrames + i]; });
}

BodySum::BodySum(const double* mass, const double3* spin, int bodies, int level) : full{}, numBodies(bodies) {
    setUp(mass, spin, level);
}

BodySum BodySum::without(const std::vector<int>& bodies) const {
    BodySum b = *this;
    for (int j : bodies) b.setMass(j, kNoMass);
    return b;
}

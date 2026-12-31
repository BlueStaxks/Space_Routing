#pragma once
// Reads the shape of space and time from a film, at any place and moment, on the graphics card.
#include "film.h"
#include "path.h"

struct FilmGpu {                  // one frame in GPU memory
    const FilmCube* cubes;
    const uint16_t* samples;
    const int* tree;
    const Body* bodies;
    const int* gasOf;             // [cube][kGasWays]; null: no gas in this frame
    const FilmGas* gas;
    const uint16_t* gasSamples;
};

struct FilmView {                 // what a kernel needs of the film
    const FilmGpu* frames = nullptr;
    int count = 0, bodies = 0, holes = 0, stars = 0, root = 0;
    float first = 0, interval = 1;     // time of frame 0, counted from the camera's moment
    float origin = 0, cubeSize = 1;
    float edge = 1;                    // beyond this distance from the middle space counts as flat
    float stride = 1.4f, turn = 0.2f;  // a step crosses this many of the film's spacings at most, and changes the momentum by this share at most
    float eye = 1, spots = 0;          // see Camera
    float gasG = 0;                    // 0: no gas in this world
    float dense = 0, thick = 0;        // g/cm^3 per unit of density; optical thickness per unit of density and M
    bool startLapse = false;           // frame 0 here is the start of a run with black holes (see spaceAt)
};

struct Space : SpaceOf<float> { float spacing; };     // spacing: distance of the film's points there

// The cube of a frame that holds x, or -1 outside the world.
__device__ __forceinline__ int cubeAt(const FilmView& v, const FilmGpu& f, const float x[3]) {
    float p[3];
    int c[3];
    for (int a = 0; a < 3; a++) {
        p[a] = (x[a] - v.origin) / v.cubeSize;
        if (!(p[a] >= 0 && p[a] < v.root)) return -1;
        c[a] = (int)p[a];
        p[a] -= c[a];
    }
    int e = f.tree[c[0] + v.root * (c[1] + v.root * c[2])];
    while (e < 0) {
        int child = 0;
        for (int a = 0; a < 3; a++) { p[a] *= 2; if (p[a] >= 1) { p[a] -= 1; child |= 1 << a; } }
        e = f.tree[v.root * v.root * v.root + 8 * (-1 - e) + child];
    }
    return e;
}

__device__ __forceinline__ void cubic(float t, float w[4], float d[4]) {
    w[0] = -t * (t - 1) * (t - 2) * (1.0f / 6); w[1] = (t + 1) * (t - 1) * (t - 2) * 0.5f;
    w[2] = -(t + 1) * t * (t - 2) * 0.5f;       w[3] = (t + 1) * t * (t - 1) * (1.0f / 6);
    d[0] = -(3 * t * t - 6 * t + 2) * (1.0f / 6); d[1] = (3 * t * t - 4 * t - 1) * 0.5f;
    d[2] = -(3 * t * t - 2 * t - 2) * 0.5f;       d[3] = (3 * t * t - 1) * (1.0f / 6);
}

// Adds weight * (the frame's 11 fields and their slopes at x).
__device__ __forceinline__ void addFrame(const FilmGpu& f, int cube, const float x[3], float weight, float value[11], float slope[3][11], float& spacing) {
    const FilmCube& c = f.cubes[cube];
    float w[3][4], d[3][4];
    int i[3];
    const float is = 1 / c.spacing;
    for (int a = 0; a < 3; a++) {
        const float u = (x[a] - c.x0[a]) * is;
        i[a] = u < 0 ? 0 : u >= FP - 3 ? FP - 4 : (int)u;
        cubic(u - i[a], w[a], d[a]);
    }
    float s[11], sx[11], sy[11], sz[11];
    for (int q = 0; q < 11; q++) s[q] = sx[q] = sy[q] = sz[q] = 0;
    const uint2* base = (const uint2*)(f.samples + (size_t)cube * FP3 * kFilmFields);
    for (int k = 0; k < 4; k++) for (int j = 0; j < 4; j++) {
        const uint2* row = base + 3 * (i[0] + FP * ((i[1] + j) + FP * (i[2] + k)));
        const float ww = w[1][j] * w[2][k], dw = d[1][j] * w[2][k], wd = w[1][j] * d[2][k];
        float a[11], b[11];
        for (int q = 0; q < 11; q++) a[q] = b[q] = 0;
        for (int n = 0; n < 4; n++) for (int r = 0; r < 3; r++) {
            const uint2 g = row[3 * n + r];
            const float e[4] = { (float)(g.x & 0xffff), (float)(g.x >> 16), (float)(g.y & 0xffff), (float)(g.y >> 16) };
            for (int m = 0; m < 4; m++) if (4 * r + m < 11) { a[4 * r + m] += w[0][n] * e[m]; b[4 * r + m] += d[0][n] * e[m]; }
        }
        for (int q = 0; q < 11; q++) { s[q] += ww * a[q]; sx[q] += ww * b[q]; sy[q] += dw * a[q]; sz[q] += wd * a[q]; }
    }
    for (int q = 0; q < 11; q++) {
        const float k = weight * c.step[q];
        value[q] += weight * c.lo[q] + k * s[q];
        slope[0][q] += k * is * sx[q]; slope[1][q] += k * is * sy[q]; slope[2][q] += k * is * sz[q];
    }
    spacing = fminf(spacing, c.spacing);
}

// The metric at time t (from the camera's moment) and place x. False outside the world.
// (Not inline: that is as fast, and compiles in a tenth of the time.)
__device__ __noinline__ bool spaceAt(const FilmView& v, float t, const float x[3], Space& s) {
    float ft = (t - v.first) / v.interval;
    ft = ft < 0 ? 0 : ft > v.count - 1 ? v.count - 1 : ft;       // before the film's start: its first moment, frozen
    const int n0 = min((int)ft, max(v.count - 2, 0));
    const float w1 = ft - n0;
    float value[11], slope[3][11];
    for (int q = 0; q < 11; q++) value[q] = slope[0][q] = slope[1][q] = slope[2][q] = 0;
    s.spacing = 1e30f;
    for (int m = 0; m < 2; m++) {
        const float w = m ? w1 : 1 - w1;
        if (w <= 0) continue;
        const FilmGpu& f = v.frames[n0 + m];
        const int cube = cubeAt(v, f, x);
        if (cube < 0) return false;
        addFrame(f, cube, x, w, value, slope, s.spacing);
    }
    s.alpha = 1 + value[0];
    s.W = fmaxf(1 + value[4], 1e-5f);
    for (int i = 0; i < 3; i++) s.beta[i] = value[1 + i];
    for (int i = 0; i < 6; i++) s.h[i] = value[5 + i] + ((i == 0 || i == 3 || i == 5) ? 1.0f : 0.0f);
    for (int a = 0; a < 3; a++) {
        s.dAlpha[a] = slope[a][0];
        s.dW[a] = slope[a][4];
        for (int i = 0; i < 3; i++) s.dBeta[a][i] = slope[a][1 + i];
        for (int i = 0; i < 6; i++) s.dh[a][i] = slope[a][5 + i];
    }
    if (v.startLapse && t < v.first) {
        // Before the start all stands still. But a run starts with the lapse 1 / psi^2, because it is good for running on; around a
        // hole at rest it is 2 / psi - 1. With the wrong one light would bend too little there, and the shadow would look too small.
        const float q = sqrtf(fmaxf(s.alpha, 1e-6f)), a = 2 * q - 1;
        for (float& d : s.dAlpha) d = a > 1e-3f ? d / q : 0;
        s.alpha = fmaxf(a, 1e-3f);
    }
    return true;
}

// The gas at time t and place x, seen in one of two ways (see film.h). First comes its thickness, or for a cloud the logarithm of rho / the thinnest
// that counts. If this is not above 0, x is outside of the gas. False: none near.
// Then comes for a disk pressure / rho^G, and for a star's gas its heat: pressure / rho less that of cold gas as thick as this, which hardly changes
// with depth in the thin gas on top of a star. For these two, least is the thickness of the thinnest that counts, and cold is pressure / rho^G of the
// star's cold gas, or 0 for a disk. Last comes the velocity u (3).
__device__ __noinline__ bool gasAt(const FilmView& v, float t, const float x[3], int way, float g[kGasFields], float cold = 0, float least = 0) {
    float ft = (t - v.first) / v.interval, inside = 0, missing = 0, deep = 0;
    ft = ft < 0 ? 0 : ft > v.count - 1 ? v.count - 1 : ft;
    const int n0 = min((int)ft, max(v.count - 2, 0));
    const float w1 = ft - n0;
    // Between two frames the gas in and around a star moves along with it, up to 2 times its radius from its middle and less and less
    // beyond 1.3 times. Between two stars: with both. Mixing the frames at one place would show a fast star too long.
    float move[3] = { 0, 0, 0 }, sum = 0, most = 0;
    const Body *b0 = v.frames[n0].bodies, *b1 = v.frames[min(n0 + 1, v.count - 1)].bodies;
    for (int n = v.holes - v.stars; n < v.holes; n++) {
        float far = 0;
        for (int a = 0; a < 3; a++) far += sq(x[a] - (1 - w1) * b0[n].at[a] - w1 * b1[n].at[a]);
        const float near = 2 - sqrtf(far) / b0[n].u[1];
        if (!(near > 0)) continue;
        for (int a = 0; a < 3; a++) move[a] += near * near * (b1[n].at[a] - b0[n].at[a]);
        sum += near * near;
        most = fmaxf(most, near);
    }
    if (sum > 0) for (float& a : move) a *= fminf(1, most / 0.7f) / sum;
    bool any = false;
    for (int q = 0; q < kGasFields; q++) g[q] = 0;
    for (int m = 0; m < 2; m++) {
        const float w = m ? w1 : 1 - w1;
        const FilmGpu& f = v.frames[min(n0 + m, v.count - 1)];
        if (w <= 0) continue;
        const float y[3] = { x[0] + (m - w1) * move[0], x[1] + (m - w1) * move[1], x[2] + (m - w1) * move[2] };
        const int cube = f.gasOf ? cubeAt(v, f, y) : -1, e = cube < 0 ? -1 : f.gasOf[kGasWays * cube + way];
        if (e < 0) { missing = w; continue; }
        any = true;
        const FilmCube& c = f.cubes[cube];
        const FilmGas& gas = f.gas[e];
        deep = way ? 7 : gas.lo[0] + 65535 * gas.step[0];                 // 7: the film keeps no less than exp(-7) of the thinnest (see film.cu)
        const bool calm = !way && f.gasOf[kGasWays * cube + 1] < 0;       // no clouds: nothing has touched a star yet, and what heat it has comes from the grid
        constexpr int N = kGasPoints;
        float a[3];
        int i[3];
        for (int d = 0; d < 3; d++) {
            const float u = 2 * (y[d] - c.x0[d]) / c.spacing;
            i[d] = u < 0 ? 0 : u >= N - 2 ? N - 2 : (int)u;
            a[d] = u - i[d];
        }
        for (int n = 0; n < 8; n++) {
            const float ww = w * ((n & 1) ? a[0] : 1 - a[0]) * ((n & 2) ? a[1] : 1 - a[1]) * ((n & 4) ? a[2] : 1 - a[2]);
            const uint16_t* s = f.gasSamples + kGasFields * (((size_t)e * N + i[2] + (n >> 2)) * N * N + (i[1] + ((n >> 1) & 1)) * N + i[0] + (n & 1));
            const auto kept = [&](int q) { return gas.lo[q] + gas.step[q] * s[q]; };
            const float first = kept(0), thick = ww * (way ? first : first * first * first);
            g[0] += thick;
            if (!(thick > 0)) continue;                                   // pressure and velocity: only from the points in the gas
            inside += thick;
            const float full = way ? least * expf((v.gasG - 1) * first) : first * first * first + least;       // the whole thickness
            const float K = way ? expf(kept(1)) / fmaxf(full, 1e-30f) : sq(sq(kept(1)));
            g[1] += thick * (cold > 0 ? (calm ? 0 : (K - cold) * full) : K);
            for (int q = 2; q < kGasFields; q++) g[q] += thick * kept(q);
        }
    }
    if (inside > 0) for (int q = 1; q < kGasFields; q++) g[q] /= inside;
    if (any) g[0] -= missing * (way ? deep : deep * deep * deep);         // nothing here in one of the two frames: x was, or will be, well outside
    return any;
}

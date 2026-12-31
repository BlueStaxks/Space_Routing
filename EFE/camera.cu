#include "camera.h"
#include "gpu.h"
#include "light.cuh"
#include <algorithm>
#include <cuda_fp16.h>
#include <cmath>
#include <map>
#define STB_IMAGE_WRITE_IMPLEMENTATION
#define STB_IMAGE_WRITE_STATIC
#include <stb_image_write.h>

namespace {

constexpr int kGoing = LightTracer::kGoing, kSky = LightTracer::kSky, kOtherSide = LightTracer::kOtherSide,
              kSwallowed = LightTracer::kSwallowed, kLampHit = LightTracer::kLampHit, kLost = LightTracer::kLost, kGasHit = LightTracer::kGasHit;
constexpr int kSkyRows = 512, kSkyColumns = 1024;      // cells of equal size on the sky, to find stars quickly
constexpr double kSkyWhite = 45;                         // white is this much brighter than the mean of the sky
constexpr int kMapRows = 64, kMapColumns = 128;        // the same, coarse: the light of all stars in each
constexpr int kRound = 24, kBatch = 1 << 18, kMostSteps = 6000;
constexpr float kDark = 100, kDarkGas = 1e4f;          // light that has lost this much of its frequency is black. Gas can have more than 10 million K
constexpr int kFirstStep = 4;                          // a rough picture follows at first every 4th ray along and down
constexpr int kLevels = 1280;                          // steps of brightness, 16 per doubling, to find the exposure

struct Ray {
    float x[3], p[3], t;          // place, covariant momentum, time from the camera's moment (runs backwards)
    float light[3];               // caught so far
    float clear;                  // how much of the light from farther on gets through the gas before it
    float shift;                  // frequency at the camera / frequency at the source
    int status, steps;
};

struct SkyView {
    const FarStar* stars;
    const int* cellStart;         // kSkyRows * kSkyColumns + 1
    const float3* map;            // kMapRows * kMapColumns: light * solid angle of the stars there
    float mean[3];                // average light of the whole sky
    float kelvin;                 // the temperature most of it comes from
    // A picture of the sky instead of stars: the light in units of the brightness that becomes white, and log2 of the temperature that has its colour
    cudaTextureObject_t picture;
    cudaMipmappedArray_t pixels;
    float turn;                   // in rounds
};

struct Eye {                      // the camera in grid coordinates at its moment
    float at[3], forward[3], right[3], up[3];      // unit vectors in the curved space there, index up
    float h[6], W;
    float velocity[3];            // along right, up, forward
    float halfWidth, halfHeight;  // tangent of half the field
};

__device__ __forceinline__ void glow(const float* table, float kelvin, float out[3]) {
    const float n = 64 * log2f(kelvin * (1.0f / 500));
    if (n <= 0) { out[0] = out[1] = out[2] = 0; return; }        // below 500 K nothing is visible
    const int i = min((int)n, kGlowSteps - 2);
    const float w = fminf(n - i, 1), more = exp2f(fmaxf(n - (kGlowSteps - 1), 0) * (1.0f / 64));
    // between two table entries the brightness goes along a power of the temperature; far above, just with the temperature
    for (int c = 0; c < 3; c++) out[c] = more * powf(fmaxf(table[3 * i + c], 1e-30f), 1 - w) * powf(fmaxf(table[3 * i + 3 + c], 1e-30f), w);
}

// Light that arrives at the camera from direction d (unit, along right / up / forward) with frequency 1: its place and momentum.
__device__ __forceinline__ void startRay(const Eye& e, const float d[3], Ray& r) {
    // the light moves along -d. Seen by the observer at rest on the grid: a boost by the camera's velocity V.
    const float V2 = dot3(e.velocity, e.velocity);
    float n[3] = { -d[0], -d[1], -d[2] };
    if (V2 > 0) {
        const float G = 1 / sqrtf(1 - V2), Vn = dot3(e.velocity, n);
        for (int a = 0; a < 3; a++) n[a] = n[a] + ((G - 1) * Vn / V2 + G) * e.velocity[a];      // its length is the frequency for that observer
    }
    float up[3];
    for (int a = 0; a < 3; a++) up[a] = n[0] * e.right[a] + n[1] * e.up[a] + n[2] * e.forward[a];
    mul(e.h, up, r.p);
    for (int a = 0; a < 3; a++) { r.p[a] /= e.W * e.W; r.x[a] = e.at[a]; r.light[a] = 0; }
    r.t = 0;
    r.clear = 1;
    r.shift = 0;
    r.status = kGoing;
    r.steps = 0;
}

__global__ void startPicture(Ray* rays, const Eye* eye, int columns, int rows, int firstRow, float sx, float sy) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= columns * rows) return;
    // rays go through the corners of the pixels
    const float a = ((n % columns) * sx - 1) * eye->halfWidth, b = (1 - (firstRow + n / columns) * sy) * eye->halfHeight;
    const float k = 1 / sqrtf(1 + a * a + b * b), d[3] = { a * k, b * k, k };
    startRay(*eye, d, rays[n]);
}

__global__ void startDirections(Ray* rays, const Eye* eye, const float3* directions, int count) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= count) return;
    // directions in grid coordinates: turned into the camera's own axes
    const float v[3] = { directions[n].x, directions[n].y, directions[n].z };
    float low[3];
    mul(eye->h, v, low);
    float d[3] = { dot3(low, eye->right), dot3(low, eye->up), dot3(low, eye->forward) };
    const float k = 1 / sqrtf(dot3(d, d));
    for (float& c : d) c *= k;
    startRay(*eye, d, rays[n]);
}

struct LampHere { float at[3], velocity[3], u[3], size, kelvin; };

// A lamp at a moment, on a smooth curve through the film's frames. False: it is gone.
__device__ __forceinline__ bool lampAt(const FilmView& v, int lamp, float when, LampHere& l) {
    const float all = (when - v.first) / v.interval, inFilm = fminf(fmaxf(all, 0), v.count - 1);
    const int f0 = min((int)inFilm, max(v.count - 2, 0)), f1 = min(f0 + 1, v.count - 1);
    const Body &A = v.frames[f0].bodies[lamp], &B = v.frames[f1].bodies[lamp];
    if (A.size <= 0 || B.size <= 0) return false;
    const float q = inFilm - f0, q2 = q * q, q3 = q2 * q, T = v.interval;
    const float moves = all == inFilm && v.count > 1 ? 1 : 0;            // before the film begins everything stands still
    for (int a = 0; a < 3; a++) {
        l.at[a] = (2 * q3 - 3 * q2 + 1) * A.at[a] + (q3 - 2 * q2 + q) * T * A.velocity[a] + (3 * q2 - 2 * q3) * B.at[a] + (q3 - q2) * T * B.velocity[a];
        l.velocity[a] = moves * (6 * (q2 - q) / T * (A.at[a] - B.at[a]) + (3 * q2 - 4 * q + 1) * A.velocity[a] + (3 * q2 - 2 * q) * B.velocity[a]);
        l.u[a] = (1 - q) * A.u[a] + q * B.u[a];
    }
    l.size = A.size;
    l.kelvin = A.kelvin;
    return true;
}

// The place at share z of a step from a to b, whose rates at the two ends are known. go: its change per unit of z.
__device__ __forceinline__ void curve(const float a[3], const float da[3], const float b[3], const float db[3], float dt, float z, float at[3], float go[3]) {
    const float z2 = z * z, z3 = z2 * z;
    for (int c = 0; c < 3; c++) {
        at[c] = a[c] + (3 * z2 - 2 * z3) * (b[c] - a[c]) + dt * ((z3 - 2 * z2 + z) * da[c] + (z3 - z2) * db[c]);
        go[c] = 6 * (z - z2) * (b[c] - a[c]) + dt * ((3 * z2 - 4 * z + 1) * da[c] + (3 * z2 - 2 * z) * db[c]);
    }
}

// The temperature of gas from its density (g/cm^3) and its pressure / (density c^2): both the gas and the light in it press.
//   heat = k T / (0.6 proton masses c^2) + a T^4 / (3 density c^2)
__device__ __forceinline__ float kelvinOf(float density, float heat) {
    if (!(heat > 0) || !(density > 0)) return 0;
    const float light = 7.726e8f * powf(heat, 0.25f) * powf(density, 0.25f), b = 1.531e-13f * light / heat;     // y = T / light:  y^4 + b y = 1
    float y = fminf(1, 1 / b);
    for (int n = 0; n < 6; n++) { const float y3 = y * y * y; y -= (y3 * y + b * y - 1) / (4 * y3 + b); }
    return y * light;
}

// Smooth noise around 0, up to about 1, with details of size 1 and smaller.
__device__ __forceinline__ float dice(int x, int y, int z) {
    unsigned h = (unsigned)x * 374761393u + (unsigned)y * 668265263u + (unsigned)z * 2147483647u;
    h = (h ^ (h >> 13)) * 1274126177u;
    h ^= h >> 16;
    return (h & 0xffffff) * (2.0f / 0xffffff) - 1;
}
__device__ __noinline__ float noise(float x, float y, float z) {
    float sum = 0, size = 0.55f;
    for (int octave = 0; octave < 4; octave++) {
        const float fx = floorf(x), fy = floorf(y), fz = floorf(z);
        const auto soft = [](float t) { return t * t * t * (t * (6 * t - 15) + 10); };
        const float a = soft(x - fx), b = soft(y - fy), c = soft(z - fz);
        for (int n = 0; n < 8; n++) sum += size * ((n & 1) ? a : 1 - a) * ((n & 2) ? b : 1 - b) * ((n & 4) ? c : 1 - c) * dice((int)fx + (n & 1), (int)fy + ((n >> 1) & 1), (int)fz + (n >> 2));
        const float t = 0.8f * x - 0.6f * z;                    // turned a little, so that the grid of dice does not show
        z = 2.03f * (0.6f * x + 0.8f * z) + 7.3f; x = 2.03f * t + 3.1f; y = 2.03f * y + 5.7f;
        size *= 0.55f;
    }
    return sum;
}

// How warm the surface of star `me` is at c, compared with its mean. Its strong magnetic field leads the heat from inside to the surface: where it
// stands upright, at two poles, the crust is warmer, in between cooler, and all of it in patches. (X-ray telescopes see such warm regions turn
// with the stars.) The stars here do not spin, so the pattern keeps its direction. When two stars run into each other it is stirred away.
__device__ __noinline__ float warmPlaces(const FilmView& film, float t, int me, const float c[3]) {
    // between two frames the stars move on evenly, as in gasAt
    const float ft = fminf(fmaxf((t - film.first) / film.interval, 0), film.count - 1);
    const int n0 = min((int)ft, max(film.count - 2, 0));
    const Body *b0 = film.frames[n0].bodies, *b1 = film.frames[min(n0 + 1, film.count - 1)].bodies;
    const auto place = [&](int n, int a) { return b0[n].at[a] + (ft - n0) * (b1[n].at[a] - b0[n].at[a]); };
    float still = 1, d[3];
    for (int n = film.holes - film.stars; n < film.holes; n++) if (n != me) {
        float far = 0;
        for (int a = 0; a < 3; a++) far += sq(place(n, a) - place(me, a));
        const float q = fminf(fmaxf((sqrtf(far) / (b0[me].u[1] + b0[n].u[1]) - 0.35f) / 0.6f, 0), 1);
        still = fminf(still, q * q * (3 - 2 * q));
    }
    if (!(still > 0)) return 1;
    for (int a = 0; a < 3; a++) d[a] = c[a] - place(me, a);
    const float k = 1 / sqrtf(fmaxf(dot3(d, d), 1e-12f));
    for (float& a : d) a *= k;
    const float side = me & 1 ? -1.0f : 1.0f, pole[3] = { 0.55f * side, -0.62f, 0.56f }, z = dot3(d, pole);
    const float patches = noise(4 * d[0] + 11 * me, 4 * d[1], 4 * d[2]);
    const float warm = 0.3f * exp2f(-16 * (1 - z)) + 0.25f * exp2f(-22 * (1 + z)) - 0.02f + 0.1f * patches;
    return fmaxf(1 + still * film.spots * warm, 0.3f);
}

// The skin of hot gas, in sizes of the star or disk: as deep as the calculation knows anything about the gas, at best.
constexpr float kSkin = 1.0f / 64;

// Gas, seen in one of the two ways (see film.h), on a step of a ray, from the share a of the step to b; its first number goes from A to B there.
// It swallows light from behind and adds its own. True: nothing from farther on gets through.
__device__ __noinline__ bool shineThrough(const FilmView& film, Ray& r, int way, float a, float b, float A, float B, const float v1[3], const float a1[3],
                                          const float x[3], const float p[3], const float v4[3], const float a4[3], float dt, const float* glowTable) {
    float m = 1 / (film.gasG - 1), c[3], q[3], y[3], unused[3], mid[kGasFields];
    const float z = 0.5f * (a + b), t = r.t + z * dt;    // the middle: all but the first number is as it is there
    Space s;
    curve(r.x, v1, x, v4, dt, z, c, unused);
    curve(r.p, a1, p, a4, dt, z, q, unused);
    if (!spaceAt(film, t, c, s)) return false;

    // Whose gas it is: that of the star or disk that is nearest for its size (as in Simulation::frame; there for the middle of the cube). A disk
    // glows by its own heat. A star's cold gas has the temperature of its surface, and only what shocks have heated glows by its own heat too: not
    // for the little heat that the grid itself makes (unreal).
    int whose = -1;
    float cold = 0, kelvin = 0, unreal = 0, below = 0, thinnest = 0, nearest = 1e30f, nearestCube = 1e30f;                  // ...Cube: for the middle of the cube
    const FilmGpu& f = film.frames[min(max((int)((t - film.first) / film.interval), 0), film.count - 1)];
    const FilmCube& cube = f.cubes[max(cubeAt(film, f, c), 0)];
    for (int n = 0; n < film.holes; n++) {
        const Body& body = f.bodies[n];
        if (!(body.thinnest > 0)) continue;
        float far = 0, farCube = 0;
        for (int d = 0; d < 3; d++) { far += sq(c[d] - body.at[d]); farCube += sq(cube.x0[d] + 0.25f * BN * cube.spacing - body.at[d]); }
        far = farForSize(far / sq(body.u[1]), body.u[0] > 0);
        farCube = farForSize(farCube / sq(body.u[1]), body.u[0] > 0);
        if (far < nearest) { nearest = far; whose = n; cold = body.u[0]; unreal = body.u[2]; kelvin = body.kelvin; below = kSkin * body.u[1]; }
        if (farCube < nearestCube) { nearestCube = farCube; thinnest = body.thinnest; }
    }
    const float least = powf(thinnest, 1 / m);           // the thickness, rho^(G - 1), of the thinnest gas that counts
    const bool in = gasAt(film, t, c, way, mid, cold, least) && mid[0] > 0;
    if (!in) {
        // Not a straight line, and no gas in the middle: then as at the end that is in the gas. To go on without this part would show the
        // light of the hot gas deep inside.
        const float end = B > 0 ? b : a;
        curve(r.x, v1, x, v4, dt, end, y, unused);
        gasAt(film, r.t + end * dt, y, way, mid, cold, least);
    }
    float hu[6], up[3];
    const float* u = mid + 2;
    inverse3(s.h, hu);
    mul(hu, q, up);
    const float P = s.W * sqrtf(dot3(q, up)), L = sqrtf(1 + quad(s.h, u, u)), there = L * P - s.W * dot3(u, q);       // frequency for the gas; 1 at the camera

    // The density is thickness^m. The thickness goes in a straight line from A to B (the film left out the least that counts); or for a cloud the
    // logarithm of the density does. So the optical thickness of this part is known, and where in it the light comes from: around the depth where
    // on average it can just get out.
    const bool surface = A <= 1e-3f * (way ? 1 : B);     // (a look may fall just inside)
    if (!way) { A += least; B += least; }
    const float C = film.thick * there * s.alpha * fabsf(dt) / P * (b - a) * (way ? thinnest : 1), D = B - A;         // optical thickness per density
    const auto sum = [&](float n) { return way ? expf(n) : powf(n, m + 1) / (m + 1); };                               // of the density along the first number
    const bool even = fabsf(D) < 0.01f * (A + B);
    const float depth = C * (even ? (way ? expf(0.5f * (A + B)) : powf(0.5f * (A + B), m)) : (sum(B) - sum(A)) / D), gone = -expm1f(-depth);
    if (!(depth > 1e-9f)) return false;
    const float from = depth < 0.01f ? 0.5f * depth : 1 - depth * expf(-depth) / gone, at = fmaxf(sum(A) + from / C * D, 0);
    const float place = even ? 0.5f * (A + B) : way ? logf(at) : powf(at * (m + 1), 1 / (m + 1));
    const float thick = way ? least * expf(place / m) : place;                                                         // rho^(G - 1) there
    float heat = fmaxf(mid[1] - unreal, 0);                                                                            // see gasAt
    const auto warmth = [&](float n) { return kelvinOf(film.dense * powf(n, m), cold > 0 ? heat : heat * n); };        // the temperature at thickness n
    float hot = warmth(thick), rim = 1;
    const bool skin = depth > 3 && surface && kelvin > 0;
    if (skin || (hot > 0 && r.clear * gone > 1e-3f)) {
        // d thickness along the light, as the gas sees it. Outside, the film says nothing about it: then it goes on in a straight line.
        const auto grown = [&](float n) { return way ? least * expf(n / m) : n; };                                     // the thickness for the first number
        float slope[3], other[kGasFields], e = 0.5f * s.spacing;
        for (int d = 0; d < 3; d++) {
            float n[2];
            for (int k = 0; k < 2; k++) {
                for (int a = 0; a < 3; a++) y[a] = c[a];
                y[d] += k ? e : -e;
                gasAt(film, t, y, way, other);
                n[k] = other[0];
            }
            slope[d] = grown(n[1]) - grown(n[0]);
            if (in && (n[0] > 0) != (n[1] > 0)) slope[d] = n[1] > 0 ? 2 * (grown(n[1]) - grown(mid[0])) : 2 * (grown(mid[0]) - grown(n[0]));
        }
        float su[3];
        mul(hu, slope, su);
        const float inTime = -s.W / L * dot3(u, slope), size = sqrtf(fmaxf(s.W * s.W * dot3(slope, su) - inTime * inTime, 0));
        const float cosine = fminf(fabsf(P * inTime + s.W * s.W * dot3(slope, up)) / (there * size), 1);
        // Light that leaves a surface at a slant comes from higher, cooler layers: T^4 goes with 3/4 (cosine + 2/3) (Eddington).
        if (skin) rim = 0.75f * (cosine + 2.0f / 3);
        // The skin of hot gas is as warm as the heat that seeps out through it from below makes it: from so far `below` the surface T^4 falls
        // outwards in a straight line of optical depth. Where little is swallowed on the way there is no skin.
        const float inner = fmaxf(least + size / s.W * below / s.spacing, thick);                                      // the thickness down there
        // The heat of a star's gas can change with depth. For its skin the heat a little below counts, not that at the place where this ray happens to end.
        const float steep = sqrtf(dot3(slope, slope));
        if (in && cold > 0 && steep > 0) {
            const float go = fminf(fmaxf(2 * below - (grown(mid[0]) - grown(0)) * s.spacing / steep, 0), 0.75f * s.spacing) / steep;
            for (int a = 0; a < 3; a++) y[a] = c[a] + go * slope[a];
            if (gasAt(film, t, y, way, other, cold, least) && other[0] > 0) heat = fmaxf(other[1] - unreal, 0);
        }
        if ((hot > 0 || heat > 0) && inner > least) {
            const float down = film.thick * below / s.W * (powf(inner, m + 1) - powf(least, m + 1)) / ((m + 1) * (inner - least));       // how deep that is
            const float here = fminf(cosine * (from - logf(r.clear)), down);                                           // how deep the light comes from
            const float own4 = sq(sq(1e-6f * hot)), skin4 = sq(sq(1e-6f * warmth(inner))) * (here + 2.0f / 3) / (down + 2.0f / 3);
            hot = 1e6f * sqrtf(sqrtf(expf(-down) * own4 - expm1f(-down) * skin4));
        }
    }
    if (skin && film.spots > 0) kelvin *= warmPlaces(film, t, whose, c);
    const float T4 = sq(sq(1e-6f * hot)) + sq(sq(1e-6f * kelvin)) * rim;                  // in millions of K: the fourth power gets large
    float shine[3];
    glow(glowTable, 1e6f * sqrtf(sqrtf(T4)) / (there * film.eye), shine);
    for (int n = 0; n < 3; n++) r.light[n] += r.clear * gone * shine[n];
    r.clear *= 1 - gone;
    if (r.clear > 1e-3f) return false;
    for (int n = 0; n < 3; n++) { r.x[n] = c[n]; r.p[n] = q[n]; }
    r.t = t;
    r.shift = 1 / there;
    return true;
}

// All gas on one step of a ray, from r to (x, p), up to the share `end` of the step. True: nothing from farther on gets through.
__device__ __noinline__ bool throughGas(const FilmView& film, Ray& r, const float v1[3], const float a1[3], const float x[3], const float p[3], const float v4[3], const float a4[3],
                                        float dt, float end, const float* glowTable) {
    constexpr int kParts = 5;
    const int ways = film.stars > 0 ? kGasWays : 1;
    float now[kGasWays][kGasFields], next[kGasWays][kGasFields], z0 = 0, c[3], q[3], unused[3];
    bool any = false;
    for (int w = 0; w < ways; w++) any = gasAt(film, r.t, r.x, w, now[w]) || any;
    for (int w = 0; w < ways && !any; w++) any = gasAt(film, r.t + dt, x, w, next[w]);
    if (!any) return false;
    for (int part = 1; part <= kParts; part++) {
        const float z1 = end * part / kParts;
        struct { float a, b, A, B; } piece[kGasWays];                      // gas from the share a of the step to b, its thickness from A to B
        curve(r.x, v1, x, v4, dt, z1, q, unused);
        for (int w = 0; w < ways; w++) {
            gasAt(film, r.t + z1 * dt, q, w, next[w]);
            float a = z0, b = z1, A = now[w][0], B = next[w][0], mid[kGasFields];
            if (!(A > 0) && !(B > 0)) a = 2;
            else if (!(A > 0) || !(B > 0)) {                               // a surface: find it
                float in = A > 0 ? a : b, out = A > 0 ? b : a, fin = A > 0 ? A : B, fout = A > 0 ? B : A;
                for (int n = 0; n < 4; n++) {
                    const float z = out + (in - out) * fminf(fmaxf(fout / (fout - fin), 0.1f), 0.9f);
                    curve(r.x, v1, x, v4, dt, z, c, unused);
                    gasAt(film, r.t + z * dt, c, w, mid);
                    if (mid[0] > 0) { in = z; fin = mid[0]; } else { out = z; fout = mid[0]; }
                }
                const float z = out + (in - out) * fout / (fout - fin);
                if (A > 0) { b = z; B = 0; } else { a = z; A = 0; }
            }
            piece[w] = { a, b, A, B };
        }
        for (int n = 0; n < ways; n++) {                                   // what lies in front comes first
            const int w = ways > 1 && piece[1].a < piece[0].a ? 1 - n : n;
            if (piece[w].a < 2 && shineThrough(film, r, w, piece[w].a, piece[w].b, piece[w].A, piece[w].B, v1, a1, x, p, v4, a4, dt, glowTable)) return true;
        }
        for (int w = 0; w < ways; w++) now[w][0] = next[w][0];
        z0 = z1;
    }
    return false;
}

// Follows up to kRound steps of every ray in the list.
__global__ void trace(FilmView film, Ray* rays, const int* list, int count, int* next, int* nextCount, const float* glowTable) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= count) return;
    Ray r = rays[list[n]];
    Space s;
    float v1[3], a1[3];
    int through = 0;                                      // the wormhole that it went through
    if (!spaceAt(film, r.t, r.x, s)) r.status = kSky;
    for (int it = 0; it < kRound && r.status == kGoing; it++) {
        const float P = pathRhs(s, r.p, 0.0f, v1, a1);
        // Where did the path come from? Ends that can be told from here:
        if (!(P < 1e30f)) { r.status = kLost; break; }
        if (P > (film.gasG > 0 ? kDarkGas : kDark)) { r.status = kSwallowed; break; }
        if (++r.steps > kMostSteps) { r.status = kLost; break; }
        const float speed = sqrtf(dot3(v1, v1)), pp = sqrtf(dot3(r.p, r.p)), pull = sqrtf(dot3(a1, a1));
        const float dt = -fminf(film.stride * s.spacing / fmaxf(speed, 1e-6f), film.turn * pp / fmaxf(pull, 1e-20f));
        float x[3], p[3], v2[3], a2[3], v3[3], a3[3], v4[3], a4[3];
        bool in = true;
        for (int a = 0; a < 3; a++) { x[a] = r.x[a] + 0.5f * dt * v1[a]; p[a] = r.p[a] + 0.5f * dt * a1[a]; }
        in = spaceAt(film, r.t + 0.5f * dt, x, s);
        if (in) {
            pathRhs(s, p, 0.0f, v2, a2);
            for (int a = 0; a < 3; a++) { x[a] = r.x[a] + 0.5f * dt * v2[a]; p[a] = r.p[a] + 0.5f * dt * a2[a]; }
            in = spaceAt(film, r.t + 0.5f * dt, x, s);
        }
        if (in) {
            pathRhs(s, p, 0.0f, v3, a3);
            for (int a = 0; a < 3; a++) { x[a] = r.x[a] + dt * v3[a]; p[a] = r.p[a] + dt * a3[a]; }
            in = spaceAt(film, r.t + dt, x, s);
        }
        if (!in) { r.status = kSky; break; }
        pathRhs(s, p, 0.0f, v4, a4);
        for (int a = 0; a < 3; a++) {
            x[a] = r.x[a] + dt * (1.0f / 6) * (v1[a] + 2 * (v2[a] + v3[a]) + v4[a]);
            p[a] = r.p[a] + dt * (1.0f / 6) * (a1[a] + 2 * (a2[a] + a3[a]) + a4[a]);
        }
        const float t = r.t + dt;
        if (!spaceAt(film, t, x, s)) { r.status = kSky; break; }

        // Did the path run through a lamp on this step?
        float first = 2;
        int hit = -1;
        if (film.bodies > film.holes) {
            float bend = 0;                               // how far the path leaves the straight line between the step's ends
            for (int a = 0; a < 3; a++) bend += sq(v4[a] - v1[a]);
            bend = 0.125f * fabsf(dt) * sqrtf(bend);
            for (int m = film.holes; m < film.bodies; m++) {
                LampHere l;
                float d0[3], e[3], c[3], dc[3];
                if (!lampAt(film, m, r.t, l)) continue;
                for (int a = 0; a < 3; a++) d0[a] = r.x[a] - l.at[a];
                if (!lampAt(film, m, t, l)) continue;
                for (int a = 0; a < 3; a++) e[a] = x[a] - l.at[a] - d0[a];
                float z = fminf(fmaxf(-dot3(d0, e) / fmaxf(dot3(e, e), 1e-20f), 0), 1), away = 0;
                for (int a = 0; a < 3; a++) away += sq(d0[a] + z * e[a]);
                if (away > sq(1.5f * l.size + bend)) continue;
                // Close to it: from the nearest place on, with the true directions there and the exact shape of space.
                Space here;
                curve(r.x, v1, x, v4, dt, z, c, dc);
                if (!lampAt(film, m, r.t + z * dt, l) || !spaceAt(film, r.t + z * dt, c, here)) continue;
                for (int a = 0; a < 3; a++) { c[a] -= l.at[a]; dc[a] -= dt * l.velocity[a]; }
                // distance in the lamp's own rest frame: gamma_ij + u_i u_j. So a fast lamp is seen shortened, as it must be.
                const float iW2 = 1 / (here.W * here.W);
                const auto product = [&](const float a[3], const float b[3]) { return quad(here.h, a, b) * iW2 + dot3(l.u, a) * dot3(l.u, b); };
                const float qa = product(dc, dc), qb = product(c, dc), qc = product(c, c) - l.size * l.size, disc = qb * qb - qa * qc;
                if (!(disc >= 0) || !(qa > 0)) continue;
                z -= (qb + sqrtf(disc)) / qa;
                const bool inside = product(d0, d0) < l.size * l.size;       // it slipped through between two steps
                if (z <= 1 && (z > -0.05f || inside) && z < first) { first = z; hit = m; }
            }
        }
        if (film.gasG > 0 && throughGas(film, r, v1, a1, x, p, v4, a4, dt, hit >= 0 ? fmaxf(first, 0) : 1, glowTable)) { r.status = kGasHit; break; }
        if (hit >= 0) {
            LampHere l;
            float q[3], hu[6], c[3], unused[3];
            first = fmaxf(first, 0);
            curve(r.x, v1, x, v4, dt, first, c, unused);
            curve(r.p, a1, p, a4, dt, first, q, unused);
            r.t += first * dt;
            spaceAt(film, r.t, c, s);
            lampAt(film, hit, r.t, l);
            for (int a = 0; a < 3; a++) { r.x[a] = c[a]; r.p[a] = q[a]; }
            inverse3(s.h, hu);
            mul(hu, q, c);
            const float W2 = s.W * s.W, there = sqrtf(W2 * dot3(q, c)), w = sqrtf(1 + W2 * quad(hu, l.u, l.u));
            r.shift = 1 / (w * there - W2 * dot3(c, l.u));            // its frequency on the lamp's surface was 1 / shift
            float g[3];
            glow(glowTable, l.kelvin * r.shift / film.eye, g);
            for (int a = 0; a < 3; a++) r.light[a] += r.clear * g[a];
            r.status = kLampHit;
            break;
        }
        for (int a = 0; a < 3; a++) { r.x[a] = x[a]; r.p[a] = p[a]; }
        r.t = t;
        if (dot3(x, x) > film.edge * film.edge && dot3(x, v4) < 0) { r.status = kSky; break; }      // far out and, backwards in time, on its way out
        // Through a wormhole: the other universe lies folded up around the hole's middle. Beyond 3 throat radii on that
        // side the grid's points are too far apart, and the resting wormhole's exact shape takes over.
        for (int m = 0; m < film.holes; m++) {
            const Body& b = film.frames[0].bodies[m];
            LampHere l;
            if (b.size < 0 && t < film.first) {               // before the film begins its first moment stands still, and a hole is as black as ever
                for (int a = 0; a < 3; a++) l.at[a] = b.at[a];
            } else if (!(b.size > 0) || !lampAt(film, m, t, l)) continue;
            const float d[3] = { x[0] - l.at[0], x[1] - l.at[1], x[2] - l.at[2] }, rr = sqrtf(dot3(d, d));
            if (b.size < 0) { if (rr < -b.size) r.status = kSwallowed; }
            else if (rr < 0.5f * b.size && rr > 3 * b.size * s.W) { r.status = kOtherSide; through = m; }
        }
    }
    if (r.status == kSky) {
        // the frequency far away, and the direction the light came from
        const float P = pathRhs(s, r.p, 0.0f, v1, a1);
        r.shift = 1 / (s.alpha * P - dot3(s.beta, r.p));
        const float k = -1 / sqrtf(dot3(v1, v1));
        for (int a = 0; a < 3; a++) r.p[a] = v1[a] * k;
    } else if (r.status == kOtherSide) {
        const Body& b = film.frames[0].bodies[through];
        LampHere l;
        lampAt(film, through, r.t, l);
        float hu[6], e[3], d[3];
        r.shift = 1 / pathRhs(s, r.p, 0.0f, v1, a1);
        inverse3(s.h, hu);
        mul(hu, r.p, e);
        for (int a = 0; a < 3; a++) d[a] = r.x[a] - l.at[a];
        const float rr = sqrtf(dot3(d, d)), ke = -1 / sqrtf(dot3(e, e));
        for (int a = 0; a < 3; a++) { d[a] /= rr; e[a] *= ke; }       // d: from the middle; e: where the light came from
        const float along = dot3(d, e), side = sqrtf(fmaxf(1 - along * along, 0));
        // unfolded (X = C x / |x|^2) "inward" becomes "outward". From there on the angle still grows by a known integral
        const float a2 = b.size * b.size, X = 0.25f * a2 / rr, R = X + 0.25f * a2 / X, far = X - 0.25f * a2 / X, bb = R * side;
        const float at4[4] = { 0.06943184f, 0.33000948f, 0.66999052f, 0.93056816f }, w4[4] = { 0.17392742f, 0.32607258f, 0.32607258f, 0.17392742f };
        float turn = 0;
        for (int g = 0; g < 4; g++) { const float q = at4[g] / far, q2 = q * q; turn += w4[g] / far * bb / sqrtf((1 + a2 * q2) * fmaxf(1 + (a2 - bb * bb) * q2, 1e-6f)); }
        for (int a = 0; a < 3; a++) {
            const float across = side > 1e-6f ? (e[a] - along * d[a]) / side : 0;
            r.p[a] = cosf(turn) * d[a] + sinf(turn) * across;
        }
    }
    rays[list[n]] = r;
    if (r.status == kGoing) next[atomicAdd(nextCount, 1)] = list[n];
}

// To follow only as many rays as a picture needs: the points at distances of `step` in the grid of rays are known. Of those halfway between them
// the ones where nothing sudden happens are filled in, the others go on the list.
__global__ void fillIn(Ray* rays, int columns, int rows, int step, int* list, int* count) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= columns * rows) return;
    const int x = n % columns, y = n / columns, half = step / 2;
    const auto known = [&](int a, int last) { return a % step == 0 || a == last; };
    if ((x % half && x != columns - 1) || (y % half && y != rows - 1) || (known(x, columns - 1) && known(y, rows - 1))) return;
    const int x0 = x / step * step, y0 = y / step * step, x1 = min(x0 + step, columns - 1), y1 = min(y0 + step, rows - 1);
    const Ray* c[4] = { rays + y0 * columns + x0, rays + y0 * columns + x1, rays + y1 * columns + x0, rays + y1 * columns + x1 };
    bool smooth = x1 == x0 + step && y1 == y0 + step && (c[0]->status == kSky || c[0]->status == kOtherSide || c[0]->status == kSwallowed || c[0]->status == kGasHit);
    for (int q = 1; q < 4; q++) smooth = smooth && c[q]->status == c[0]->status;
    const bool sky = c[0]->status == kSky || c[0]->status == kOtherSide;
    for (int q = 0; q < 8 && smooth; q++) {                             // how much the lines through the cell's corners bend there
        const int px = q & 1 ? x1 : x0, py = q & 2 ? y1 : y0, dx = q & 4 ? 0 : step, dy = q & 4 ? step : 0;
        if (px - dx < 0 || py - dy < 0 || px + dx >= columns || py + dy >= rows) continue;
        const Ray &a = rays[(py - dy) * columns + px - dx], &b = rays[py * columns + px], &d = rays[(py + dy) * columns + px + dx];
        if (a.status != b.status || d.status != b.status) { smooth = false; break; }
        const float most = fmaxf(b.light[0], fmaxf(b.light[1], b.light[2]));
        for (int k = 0; k < 3; k++) smooth = smooth && fabsf(a.light[k] - 2 * b.light[k] + d.light[k]) <= 0.16f * most;
        smooth = smooth && fabsf(a.clear - 2 * b.clear + d.clear) < 0.1f;
        if (!sky) continue;
        float bend = 0, go = 0;
        for (int k = 0; k < 3; k++) { bend += sq(a.p[k] - 2 * b.p[k] + d.p[k]); go += sq(0.5f * (d.p[k] - a.p[k])); }
        // wrong by less than a third of a pixel, or by less than anybody can see on the sky
        smooth = smooth && (bend < go * sq(2.6f / step) || bend < sq(5e-3f)) && fabsf(a.shift - 2 * b.shift + d.shift) < 0.05f * b.shift;
    }
    if (!smooth) { list[atomicAdd(count, 1)] = n; return; }
    Ray& r = rays[n];
    const float u = (x - x0) / (float)step, v = (y - y0) / (float)step, w[4] = { (1 - u) * (1 - v), u * (1 - v), (1 - u) * v, u * v };
    r.status = c[0]->status;
    r.clear = r.shift = 0;
    for (int k = 0; k < 3; k++) r.light[k] = r.p[k] = 0;
    for (int q = 0; q < 4; q++) {
        r.clear += w[q] * c[q]->clear;
        r.shift += w[q] * c[q]->shift;
        for (int k = 0; k < 3; k++) { r.light[k] += w[q] * c[q]->light[k]; r.p[k] += w[q] * c[q]->p[k]; }
    }
    if (sky) { const float k = 1 / sqrtf(fmaxf(dot3(r.p, r.p), 1e-12f)); for (float& a : r.p) a *= k; }
}

__global__ void everyStep(int* list, int* count, int columns, int rows, int step) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= columns * rows) return;
    const int x = n % columns, y = n / columns;
    if ((x % step == 0 || x == columns - 1) && (y % step == 0 || y == rows - 1)) list[atomicAdd(count, 1)] = n;
}

__device__ __forceinline__ float3 cross3(float3 a, float3 b) { return make_float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x); }
__device__ __forceinline__ float dotf(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }

__device__ __forceinline__ float3 minus3(float3 a, float3 b) { return make_float3(a.x - b.x, a.y - b.y, a.z - b.z); }

// Is d inside the triangle a b c of sky (m: its middle)? Worked out from the corners' differences to d, which are exact. The corners
// can be so close together that their own products would be all rounding, and a star would be in two triangles or in none.
__device__ __forceinline__ bool inTriangle(float3 a, float3 b, float3 c, float3 m, float3 d) {
    const float3 p = minus3(a, d), q = minus3(b, d), r = minus3(c, d);
    const float s0 = dotf(cross3(p, q), d), s1 = dotf(cross3(q, r), d), s2 = dotf(cross3(r, p), d);
    return ((s0 >= 0 && s1 >= 0 && s2 >= 0) || (s0 <= 0 && s1 <= 0 && s2 <= 0)) && dotf(m, d) > 0;
}

// Light of the far stars inside a triangle of sky, given to half a pixel. A star is a point, so what counts is its
// whole light divided by the piece of sky the triangle covers: bending gathers or thins it by exactly this.
__device__ void starsIn(const SkyView& sky, const float* glowTable, float3 a, float3 b, float3 c, float shift, float out[3]) {
    const float3 nn = cross3(minus3(b, a), minus3(c, a));
    const float area = 0.5f * sqrtf(dotf(nn, nn));                    // solid angle, small triangles
    float3 m = make_float3(a.x + b.x + c.x, a.y + b.y + c.y, a.z + b.z + c.z);
    const float ml = sqrtf(dotf(m, m));
    if (ml < 1e-6f) return;
    m = make_float3(m.x / ml, m.y / ml, m.z / ml);
    const float3 ma = minus3(a, m), mb = minus3(b, m), mc = minus3(c, m);
    const float far2 = fmaxf(dotf(ma, ma), fmaxf(dotf(mb, mb), dotf(mc, mc))), cosReach = 1 - 0.5f * far2;
    float sum[3] = { 0, 0, 0 };
    if (cosReach < 0.995f) {
        // Beside a shadow a single pixel can hold half the sky. Then the stars count by the light of their part of the sky.
        const float cell = 12.5663706f / (kMapRows * kMapColumns);
        int found = 0;
        if (cosReach > 0.3f) for (int row = 0; row < kMapRows; row++) {
            const float z = (row + 0.5f) * (2.0f / kMapRows) - 1, q = sqrtf(1 - z * z);
            if (z * m.z + q * sqrtf(fmaxf(1 - m.z * m.z, 0)) < cosReach) continue;      // this row is too far away
            for (int col = 0; col < kMapColumns; col++) {
                const float f = (col + 0.5f) * (6.2831853f / kMapColumns);
                if (!inTriangle(a, b, c, m, make_float3(q * cosf(f), q * sinf(f), z))) continue;
                const float3 l = sky.map[row * kMapColumns + col];
                sum[0] += l.x; sum[1] += l.y; sum[2] += l.z;
                found++;
            }
        }
        if (!found) for (int k = 0; k < 3; k++) sum[k] = sky.mean[k];
        else for (float& v : sum) v /= found * cell;
        float white[3], shifted[3];
        glow(glowTable, sky.kelvin, white);
        glow(glowTable, sky.kelvin * shift, shifted);
        for (int k = 0; k < 3; k++) out[k] += 0.5f * sum[k] * shifted[k] / white[k];
        return;
    }
    if (sky.picture) {
        // the mean of the picture over the piece of sky that this pixel sees
        const float q2 = fmaxf(m.x * m.x + m.y * m.y, 1e-8f), kv = -0.31830989f / sqrtf(q2), ku = -0.15915494f / q2;
        const float3 e = minus3(b, a), f = minus3(c, a);
        const float4 l = tex2DGrad<float4>(sky.picture, 0.5f - atan2f(m.y, m.x) * 0.15915494f + sky.turn, acosf(fminf(fmaxf(m.z, -1), 1)) * 0.31830989f,
                                           make_float2(ku * (m.x * e.y - m.y * e.x), kv * e.z), make_float2(ku * (m.x * f.y - m.y * f.x), kv * f.z));
        const float kelvin = exp2f(l.w);
        float white[3], shifted[3];
        glow(glowTable, kelvin, white);
        glow(glowTable, kelvin * shift, shifted);
        const float seen[3] = { l.x, l.y, l.z };
        for (int k = 0; k < 3; k++) out[k] += 0.5f * seen[k] * shifted[k] / fmaxf(white[k], 1e-20f);
        return;
    }
    const float reach = sqrtf(far2) * 1.01f + 1e-6f;
    const float lat = asinf(fminf(fmaxf(m.z, -1), 1));
    const float z0 = lat - reach < -1.5707f ? -1 : sinf(lat - reach), z1 = lat + reach > 1.5707f ? 1 : sinf(lat + reach);
    const int r0 = max((int)((z0 + 1) * 0.5f * kSkyRows), 0), r1 = min((int)((z1 + 1) * 0.5f * kSkyRows), kSkyRows - 1);
    const float cl = cosf(lat), sr = sinf(reach);
    const bool allRound = cl <= sr || lat - reach < -1.5707f || lat + reach > 1.5707f;
    const float mid = atan2f(m.y, m.x), half = allRound ? 3.14159265f : asinf(sr / cl);
    const int c0 = (int)floorf((mid - half) * (kSkyColumns / 6.2831853f)), c1 = allRound ? c0 + kSkyColumns - 1 : (int)floorf((mid + half) * (kSkyColumns / 6.2831853f));
    for (int row = r0; row <= r1; row++) for (int col = c0; col <= c1; col++) {
        const int cell = row * kSkyColumns + (((col % kSkyColumns) + kSkyColumns) % kSkyColumns);
        for (int n = sky.cellStart[cell]; n < sky.cellStart[cell + 1]; n++) {
            const FarStar& star = sky.stars[n];
            if (!inTriangle(a, b, c, m, make_float3(star.dir[0], star.dir[1], star.dir[2]))) continue;
            float g[3];
            glow(glowTable, star.kelvin * shift, g);
            // a star cannot look brighter than its own surface, however much it is magnified
            const float share = fminf(star.solidAngle / fmaxf(area, 1e-20f), 1.0f);
            for (int k = 0; k < 3; k++) sum[k] += share * g[k];
        }
    }
    for (int k = 0; k < 3; k++) out[k] += 0.5f * sum[k];
}

// Adds up what the four rays at the corners of each pixel (or part of a pixel) caught. levels: how many lit ones have which
// brightness; those with gas in them come second. out: 6 numbers per pixel. The last three are for light with an exposure of its own (1: white):
// that of the skies, if this one is a picture. thereWhite: what is white in the other sky then.
__global__ void develop(const Ray* rays, int columns, int width, int count, SkyView here, SkyView there, float thereWhite, const float* glowTable, float* out, int* ends, int* levels) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= count) return;
    const int x = n % width, y = n / width, first = y * columns + x;
    const Ray* c[4] = { rays + first, rays + first + 1, rays + first + columns, rays + first + columns + 1 };
    float light[6] = { 0, 0, 0, 0, 0, 0 };
    for (int q = 0; q < 4; q++) for (int k = 0; k < 3; k++) light[k] += 0.25f * c[q]->light[k];
    // two triangles of sky; one that touches a shadow, a lamp or another sky counts only the corners it has
    const int tri[2][3] = { { 0, 1, 2 }, { 1, 3, 2 } };
    for (int t = 0; t < 2; t++) {
        const Ray *a = c[tri[t][0]], *b = c[tri[t][1]], *d = c[tri[t][2]];
        if (a->status != b->status || a->status != d->status || (a->status != kSky && a->status != kOtherSide)) continue;
        float far[3] = { 0, 0, 0 };
        starsIn(a->status == kSky ? here : there, glowTable, make_float3(a->p[0], a->p[1], a->p[2]), make_float3(b->p[0], b->p[1], b->p[2]),
                make_float3(d->p[0], d->p[1], d->p[2]), (a->shift + b->shift + d->shift) * (1.0f / 3), far);
        const float clear = (a->clear + b->clear + d->clear) * (1.0f / 3) / (here.picture && a->status == kOtherSide ? thereWhite : 1);
        for (int k = 0; k < 3; k++) light[(here.picture ? 3 : 0) + k] += clear * far[k];
    }
    for (int k = 0; k < 6; k++) out[6 * n + k] = light[k];
    atomicAdd(&ends[c[0]->status], 1);
    const float top = fmaxf(light[0], fmaxf(light[1], light[2]));
    if (top > 0) atomicAdd(&levels[(c[0]->clear < 0.99f ? kLevels : 0) + min(max((int)(16 * (log2f(top) + 44)), 0), kLevels - 1)], 1);
}

// The parts of each pixel together.
__global__ void gather(const float* parts, int fine, int width, int count, float* out) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= count) return;
    const int x = n % width, y = n / width;
    float light[6] = { 0, 0, 0, 0, 0, 0 };
    for (int j = 0; j < fine; j++) for (int i = 0; i < fine; i++) for (int k = 0; k < 6; k++) light[k] += parts[6 * ((size_t)(y * fine + j) * width * fine + x * fine + i) + k];
    for (int k = 0; k < 6; k++) out[6 * n + k] = light[k] / (fine * fine);
}

// A lens scatters a little of the light around bright things: the picture, 4 times smaller, spread out along (dx, dy) by a bell curve of this width.
// Hot gas differs a thousandfold in brightness, and all of it has to fit into a picture: this brings bright and dark closer together, as eyes do.
__device__ __forceinline__ void fitIn(float c[3]) {
    const float most = fmaxf(c[0], fmaxf(c[1], c[2])), k = most > 0 ? powf(most, -0.36f) : 0, grey = 0.2126f * c[0] + 0.7152f * c[1] + 0.0722f * c[2];
    for (int n = 0; n < 3; n++) c[n] = fmaxf(grey + 1.3f * (c[n] - grey), 0) * k;                 // (it takes colour away: this gives it back)
}

__global__ void smaller(const float* light, int width, int height, float white, int w, int h, float4* out) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= w * h) return;
    float c[3] = { 0, 0, 0 };
    for (int q = 0; q < 16; q++) {
        const float* l = light + 6 * ((size_t)min(4 * (n / w) + q / 4, height - 1) * width + min(4 * (n % w) + q % 4, width - 1));
        float own[3] = { fminf(l[0] / white, 100), fminf(l[1] / white, 100), fminf(l[2] / white, 100) };
        fitIn(own);
        for (int k = 0; k < 3; k++) c[k] += own[k] / 16;
    }
    out[n] = make_float4(c[0], c[1], c[2], 0);
}
__global__ void spread(const float4* in, int w, int h, float sigma, int dx, int dy, float share, bool add, float4* out) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= w * h) return;
    const int x = n % w, y = n / w, far = (int)ceilf(3 * sigma);
    float c[3] = { 0, 0, 0 }, all = 0;
    for (int k = -far; k <= far; k++) {
        const float g = expf(-0.5f * k * k / (sigma * sigma));
        all += g;
        const int a = x + k * dx, b = y + k * dy;
        if (a < 0 || b < 0 || a >= w || b >= h) continue;
        const float4 l = in[b * w + a];
        c[0] += g * l.x; c[1] += g * l.y; c[2] += g * l.z;
    }
    const float s = share / all;
    if (add) { out[n].x += s * c[0]; out[n].y += s * c[1]; out[n].z += s * c[2]; }
    else out[n] = make_float4(s * c[0], s * c[1], s * c[2], 0);
}

// The picture as a camera gives it. A lens spreads every point over a little more than one pixel, and some light farther (glare, see above). Very bright
// light saturates softly and turns white, as on a photo. deep: the picture shows hot gas, whose brightness differs a thousandfold: all of it has to fit.
__global__ void print(const float* light, int width, int height, float white, float skyWhite, bool deep, const float4* glare, int gw, int gh, uchar4* out) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= width * height) return;
    const int x = n % width, y = n / width;
    float c[3] = { 0, 0, 0 }, sky[3] = { 0, 0, 0 };
    for (int b = -1; b <= 1; b++) for (int a = -1; a <= 1; a++) {
        const int q = min(max(x + a, 0), width - 1) + width * min(max(y + b, 0), height - 1);
        const float w = (a ? 0.16f : 0.68f) * (b ? 0.16f : 0.68f);
        for (int k = 0; k < 3; k++) { c[k] += w * light[6 * q + k] / white; sky[k] += w * light[6 * q + 3 + k] / skyWhite; }
    }
    if (deep) fitIn(c);
    if (glare) {
        const float gx = fminf(fmaxf((x + 0.5f) / 4 - 0.5f, 0), gw - 1.001f), gy = fminf(fmaxf((y + 0.5f) / 4 - 0.5f, 0), gh - 1.001f);
        const int i = (int)gx, j = (int)gy;
        for (int q = 0; q < 4; q++) {
            const float w = ((q & 1) ? gx - i : 1 - gx + i) * ((q & 2) ? gy - j : 1 - gy + j);
            const float4 l = glare[min(j + (q >> 1), gh - 1) * gw + min(i + (q & 1), gw - 1)];
            c[0] += w * l.x; c[1] += w * l.y; c[2] += w * l.z;
        }
    }
    for (int k = 0; k < 3; k++) c[k] += sky[k];
    const float top = fmaxf(c[0], fmaxf(c[1], c[2])), k = top > 0 ? (1 - expf(-1.6f * top)) / (0.7981f * top) : 0;
    unsigned char o[3];
    for (int q = 0; q < 3; q++) {
        const float own = (1 - expf(-1.6f * c[q])) / 0.7981f, v = fminf(deep ? 0.35f * c[q] * k + 0.65f * own : c[q] * k, 1);
        o[q] = (unsigned char)(255 * (v <= 0.0031308f ? 12.92f * v : 1.055f * powf(v, 1 / 2.4f) - 0.055f) + 0.5f);
    }
    out[n] = make_uchar4(o[0], o[1], o[2], 255);
}

__global__ void metricHere(FilmView v, const float* x, Space* out, int* good) {
    const float p[3] = { x[0], x[1], x[2] };
    *good = spaceAt(v, 0, p, *out) ? 1 : 0;
}

__global__ void countUp(int* list, int n) { const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) list[i] = i; }

int groups(int n) { return (n + 255) / 256; }

// Stars sorted into cells of equal size on the sky.
SkyView putSky(std::vector<FarStar> stars) {
    const auto cell = [](const FarStar& s, int rows, int columns) {
        const int row = std::min(std::max((int)((s.dir[2] + 1) * 0.5f * rows), 0), rows - 1);
        const int col = (int)std::floor(std::atan2(s.dir[1], s.dir[0]) * (columns / 6.2831853f));
        return row * columns + ((col % columns) + columns) % columns;
    };
    const auto fine = [&](const FarStar& s) { return cell(s, kSkyRows, kSkyColumns); };
    std::stable_sort(stars.begin(), stars.end(), [&](const FarStar& a, const FarStar& b) { return fine(a) < fine(b); });
    std::vector<int> start(kSkyRows * kSkyColumns + 1, 0);
    for (const FarStar& s : stars) start[fine(s) + 1]++;
    for (size_t n = 1; n < start.size(); n++) start[n] += start[n - 1];

    SkyView v{};
    const std::vector<float> table = makeGlowTable();
    std::vector<float3> map(kMapRows * kMapColumns, make_float3(0, 0, 0));
    double mean[3] = { 0, 0, 0 }, all = 1e-30, heat = 5000 * all;
    for (const FarStar& s : stars) {
        const int n = 3 * (int)std::min(std::max(64 * std::log2(s.kelvin / 500.0), 0.0), kGlowSteps - 1.0);
        float3& m = map[cell(s, kMapRows, kMapColumns)];
        m.x += table[n] * s.solidAngle; m.y += table[n + 1] * s.solidAngle; m.z += table[n + 2] * s.solidAngle;
        for (int k = 0; k < 3; k++) mean[k] += table[n + k] * s.solidAngle / (4 * kPi);
        const double bright = (0.21 * table[n] + 0.72 * table[n + 1] + 0.07 * table[n + 2]) * s.solidAngle;
        all += bright;
        heat += bright * s.kelvin;
    }
    v.kelvin = (float)(heat / all);
    for (int k = 0; k < 3; k++) v.mean[k] = (float)mean[k];
    FarStar* d = gpuNew<FarStar>(std::max<size_t>(stars.size(), 1));
    int* c = gpuNew<int>(start.size());
    float3* l = gpuNew<float3>(map.size());
    gpuPut(d, stars);
    gpuPut(c, start);
    gpuPut(l, map);
    v.stars = d;
    v.cellStart = c;
    v.map = l;
    return v;
}

// A picture of the sky on the graphics card, with smaller and smaller copies of it for pixels that see much of it.
SkyView putPicture(const SkyPicture& s) {
    SkyView v = putSky({});
    const std::vector<float> table = makeGlowTable();
    std::vector<float> blueToRed;                                       // by step of the glow table: it only grows with the temperature
    const int coldest = 64 * 2, hottest = 64 * 6;                       // 2000 to 32000 K: no star is redder or bluer
    for (int n = coldest; n <= hottest; n++) blueToRed.push_back(table[3 * n + 2] / table[3 * n]);
    int w = s.width, h = s.height;
    std::vector<float4> all((size_t)w * h);
    std::vector<float3> map(kMapRows * kMapColumns, make_float3(0, 0, 0));
    double mean[3] = { 0, 0, 0 }, bright = 1e-30, heat = 5000 * bright;
    for (int y = 0; y < h; y++) {
        const double z = cos(kPi * (y + 0.5) / h), size = 2 * kPi / w * (cos(kPi * y / h) - cos(kPi * (y + 1) / h));       // solid angle of a pixel
        const int row = std::min((int)((z + 1) / 2 * kMapRows), kMapRows - 1);
        for (int x = 0; x < w; x++) {
            const float* l = &s.light[3 * ((size_t)y * w + x)];
            const float ratio = l[0] > 0 ? l[2] / l[0] : 1;
            const int n = coldest + (int)std::min<size_t>(std::lower_bound(blueToRed.begin(), blueToRed.end(), ratio) - blueToRed.begin(), blueToRed.size() - 1);
            all[(size_t)y * w + x] = make_float4(l[0], l[1], l[2], (float)(log2(500.0) + n / 64.0));
            const double azimuth = 0.5 - (x + 0.5) / w + s.turn / 360;                    // in rounds
            float3& m = map[row * kMapColumns + std::min((int)((azimuth - floor(azimuth)) * kMapColumns), kMapColumns - 1)];
            m.x += (float)(l[0] * size); m.y += (float)(l[1] * size); m.z += (float)(l[2] * size);
            for (int k = 0; k < 3; k++) mean[k] += l[k] * size / (4 * kPi);
            const double g = (0.21 * l[0] + 0.72 * l[1] + 0.07 * l[2]) * size;
            heat += g * 500 * exp2(n / 64.0);
            bright += g;
        }
    }
    const double top = std::max({ mean[0], mean[1], mean[2], 1e-30 }), unit = s.brightness / (2 * kSkyWhite * top);
    for (float3& m : map) { m.x *= (float)unit; m.y *= (float)unit; m.z *= (float)unit; }
    gpuPut(const_cast<float3*>(v.map), map);
    for (int k = 0; k < 3; k++) v.mean[k] = (float)(mean[k] * unit);
    v.kelvin = (float)(heat / bright);
    v.turn = (float)(s.turn / 360);

    const auto limited = [&](float x) { return (float)std::min(x * unit, 65000.0); };
    const cudaChannelFormatDesc format = cudaCreateChannelDescHalf4();
    const int levels = 1 + (int)log2((double)std::max(w, h));
    GPU(cudaMallocMipmappedArray(&v.pixels, &format, make_cudaExtent(w, h, 0), levels));
    for (int level = 0;; level++) {
        std::vector<__half> small;
        small.reserve(4 * all.size());
        for (const float4& a : all) for (float x : { limited(a.x), limited(a.y), limited(a.z), a.w }) small.push_back(__float2half(x));
        cudaArray_t to;
        GPU(cudaGetMipmappedArrayLevel(&to, v.pixels, level));
        GPU(cudaMemcpy2DToArray(to, 0, 0, small.data(), w * 4 * sizeof(__half), w * 4 * sizeof(__half), h, cudaMemcpyHostToDevice));
        if (level + 1 == levels) break;
        const int w2 = std::max(w / 2, 1), h2 = std::max(h / 2, 1);
        std::vector<float4> next((size_t)w2 * h2);
        for (int y = 0; y < h2; y++) for (int x = 0; x < w2; x++) {
            float4 sum = make_float4(0, 0, 0, 0);
            for (int q = 0; q < 4; q++) {
                const float4& a = all[(size_t)std::min(2 * y + q / 2, h - 1) * w + std::min(2 * x + q % 2, w - 1)];
                sum.x += a.x / 4; sum.y += a.y / 4; sum.z += a.z / 4; sum.w += a.w / 4;
            }
            next[(size_t)y * w2 + x] = sum;
        }
        all.swap(next);
        w = w2;
        h = h2;
    }
    cudaResourceDesc what{};
    what.resType = cudaResourceTypeMipmappedArray;
    what.res.mipmap.mipmap = v.pixels;
    cudaTextureDesc how{};
    how.addressMode[0] = cudaAddressModeWrap;
    how.addressMode[1] = cudaAddressModeClamp;
    how.filterMode = how.mipmapFilterMode = cudaFilterModeLinear;
    how.readMode = cudaReadModeElementType;
    how.normalizedCoords = 1;
    how.maxAnisotropy = 16;
    how.maxMipmapLevelClamp = (float)(levels - 1);
    GPU(cudaCreateTextureObject(&v.picture, &what, &how, nullptr));
    return v;
}

void release(const void* p) { if (p) GPU(cudaFree(const_cast<void*>(p))); }

} // namespace

FilmSource sourceOf(const FilmReader& file, double apart) {
    const int every = std::max((int)(apart / file.header.interval + 0.01), 1);
    FilmSource s{ file.header, (file.count() + every - 1) / every, file.count() ? file.timeOf(0) : 0, [&file, every](int n) { return file.read(n * every); } };
    s.header.interval *= every;
    return s;
}
FilmSource sourceOf(const FilmHeader& header, const std::vector<Frame>& frames) {
    return { header, (int)frames.size(), frames.empty() ? 0 : frames[0].time, [&frames](int n) { return frames[n]; } };
}

struct LightTracer::Inside {
    struct Held { FilmGpu gpu; size_t bytes; };
    FilmSource film;
    std::map<int, Held> held;                       // frame number: always a gapless row of frames
    float* dGlow = nullptr;
    SkyView here{}, there{};
    double starWhite = 0;                           // an exposure that shows a starry sky well: it stays the same when a lamp passes by
    double lastTime = 0;                            // of the last picture
    double gasWhite = 0;                            // one that shows the gas well; it follows slowly
    FilmGpu* dFrames = nullptr;
    int framesRoom = 0;
    Ray* rays = nullptr;
    int *listA = nullptr, *listB = nullptr, *counter = nullptr, *dLevels = nullptr;
    int raysRoom = 0, pixelsRoom = 0;
    float *dParts = nullptr, *dLight = nullptr;
    uchar4* dPrint = nullptr;
    float4* dGlare = nullptr;
    Eye* dEye = nullptr;

    void drop(std::map<int, Held>::iterator h) {
        const FilmGpu& g = h->second.gpu;
        for (const void* p : { (const void*)g.cubes, (const void*)g.samples, (const void*)g.tree, (const void*)g.bodies, (const void*)g.gasOf, (const void*)g.gas, (const void*)g.gasSamples }) release(p);
        held.erase(h);
    }
    Held load(int n);
    FilmView view(double time);
    void room(int n);
    double ownEye = 0;                              // what Camera::eye = 0 means for this film
    bool eye(const FilmView& v, const Camera& c, Eye& e);
    bool run(const FilmView& v, int n, const std::function<bool()>& goOn = nullptr, bool listed = false);       // listed: the rays are those in listA
};

LightTracer::Inside::Held LightTracer::Inside::load(int n) {
    const Frame f = film.read(n);
    FilmCube* c = gpuNew<FilmCube>(f.cubes.size());
    uint16_t* s = gpuNew<uint16_t>(f.samples.size());
    int* t = gpuNew<int>(f.tree.size());
    Body* b = gpuNew<Body>(std::max<size_t>(f.bodies.size(), 1));
    gpuPut(c, f.cubes);
    gpuPut(s, f.samples);
    gpuPut(t, f.tree);
    gpuPut(b, f.bodies);
    int* of = nullptr;
    FilmGas* g = nullptr;
    uint16_t* gs = nullptr;
    if (!f.gas.empty()) {
        gpuPut(of = gpuNew<int>(f.gasOf.size()), f.gasOf);
        gpuPut(g = gpuNew<FilmGas>(f.gas.size()), f.gas);
        gpuPut(gs = gpuNew<uint16_t>(f.gasSamples.size()), f.gasSamples);
    }
    return { { c, s, t, b, of, g, gs }, f.cubes.size() * sizeof(FilmCube) + f.samples.size() * 2 + f.tree.size() * 4 + f.bodies.size() * sizeof(Body)
             + f.gasOf.size() * 4 + f.gas.size() * sizeof(FilmGas) + f.gasSamples.size() * 2 };
}

double LightTracer::prepare(double time, double back) {
    const FilmSource& film = in->film;
    if (!film.count) { fprintf(stderr, "The film is empty.\n"); exit(1); }
    const double at = (time - film.first) / film.header.interval;
    const int last = std::min(std::max((int)std::floor(at) + 1, 0), film.count - 1);
    const int first = std::min(std::max((int)std::floor(at - back / film.header.interval), 0), last);
    auto& held = in->held;
    while (!held.empty() && held.rbegin()->first > last) in->drop(std::prev(held.end()));
    // a gap between what is here and what is needed: start again
    if (!held.empty() && held.rbegin()->first < first) while (!held.empty()) in->drop(held.begin());
    const auto enough = [&](size_t bytes) {
        for (;;) {
            size_t freeBytes = 0, all = 0;
            GPU(cudaMemGetInfo(&freeBytes, &all));
            if (freeBytes > bytes + ((size_t)3 << 29)) return true;               // 1.5 GiB stay free
            if (held.empty() || held.begin()->first >= first) return false;      // nothing here that is not needed
            in->drop(held.begin());
        }
    };
    if (held.empty()) held[last] = in->load(last);                               // without any frame there is nothing to see
    size_t bytes = held.rbegin()->second.bytes;
    for (int n = held.rbegin()->first + 1; n <= last; n++) {                      // newer ones; if there is no room, instead of the oldest
        while (!enough(bytes) && held.size() > 1) in->drop(held.begin());
        const auto h = in->load(n);
        bytes = h.bytes;
        held[n] = h;
    }
    for (int n = held.begin()->first - 1; n >= first && enough(bytes); n--) held[n] = in->load(n);  // older ones
    return time - (film.first + held.begin()->first * film.header.interval);
}

void LightTracer::forget() { while (!in->held.empty()) in->drop(in->held.begin()); }

FilmView LightTracer::Inside::view(double time) {
    if ((int)held.size() > framesRoom) {
        release(dFrames);
        framesRoom = (int)held.size() + 64;
        dFrames = gpuNew<FilmGpu>(framesRoom);
    }
    std::vector<FilmGpu> f;
    for (const auto& h : held) f.push_back(h.second.gpu);
    gpuPut(dFrames, f);
    FilmView v;
    v.frames = dFrames;
    v.count = (int)held.size();
    v.bodies = film.header.bodies;
    v.holes = film.header.holes;
    v.stars = film.header.stars;
    v.gasG = (float)film.header.gasG;
    if (film.header.gasG > 0) {
        // 1 M = 1.4766 km per Sun; density 1 = c^6 / G^3 M^2. Free electrons stop light: 0.34 cm^2 per gram.
        const double suns = film.header.suns, dense = 6.1758e17 / (suns * suns);
        v.dense = (float)dense;
        v.thick = (float)(0.34 * dense * 1.4766e5 * suns);
    }
    v.root = film.header.rootBlocks;
    v.first = (float)(film.first + held.begin()->first * film.header.interval - time);
    v.interval = (float)film.header.interval;
    v.startLapse = film.header.startLapse && held.begin()->first == 0;
    v.origin = (float)film.header.origin;
    v.cubeSize = (float)film.header.cubeSize;
    v.edge = (float)(0.45 * film.header.cubeSize * film.header.rootBlocks);
    return v;
}

void LightTracer::Inside::room(int n) {
    if (n <= raysRoom) return;
    release(rays); release(listA); release(listB); release(dParts);
    raysRoom = n;
    rays = gpuNew<Ray>(n);
    dParts = gpuNew<float>(6 * (size_t)n);
    listA = gpuNew<int>(n);
    listB = gpuNew<int>(n);
}

// The camera's own axes: at right angles in the curved space where it stands. False: nobody could stand still there.
bool LightTracer::Inside::eye(const FilmView& v, const Camera& c, Eye& e) {
    const float x[3] = { (float)c.at.x, (float)c.at.y, (float)c.at.z };
    float* dx = gpuNew<float>(3);
    Space* ds = gpuNew<Space>(1);
    gpuPut(dx, x, 3);
    metricHere<<<1, 1>>>(v, dx, ds, counter);
    Space s;
    int good;
    gpuGet(&s, ds, 1);
    gpuGet(&good, counter, 1);
    release(dx); release(ds);
    if (!good) return false;
    float f[3] = { (float)(c.look.x - c.at.x), (float)(c.look.y - c.at.y), (float)(c.look.z - c.at.z) }, u[3] = { (float)c.up.x, (float)c.up.y, (float)c.up.z };
    const float iW2 = 1 / (s.W * s.W);
    const auto product = [&](const float a[3], const float b[3]) { return quad(s.h, a, b) * iW2; };
    const auto unit = [&](float a[3]) { const float k = 1 / sqrtf(product(a, a)); for (int n = 0; n < 3; n++) a[n] *= k; };
    unit(f);
    unit(u);
    if (fabsf(product(f, u)) > 0.99999f) { const float x = u[0]; u[0] = u[1]; u[1] = u[2]; u[2] = x; }     // it looks straight along `up`: take another
    float r[3] = { f[1] * u[2] - f[2] * u[1], f[2] * u[0] - f[0] * u[2], f[0] * u[1] - f[1] * u[0] };
    float k = product(r, f);
    for (int n = 0; n < 3; n++) r[n] -= k * f[n];
    unit(r);
    const float ku = product(u, f), kr = product(u, r);
    for (int n = 0; n < 3; n++) u[n] -= ku * f[n] + kr * r[n];
    unit(u);
    for (int n = 0; n < 3; n++) { e.at[n] = x[n]; e.forward[n] = f[n]; e.right[n] = r[n]; e.up[n] = u[n]; }
    std::copy(s.h, s.h + 6, e.h);
    e.W = s.W;
    // Its speed for an observer at rest in space there. Near a hole space itself flows inward (beta): to stay where it is
    // the camera must move against that.
    const float V[3] = { ((float)c.velocity.x + s.beta[0]) / s.alpha, ((float)c.velocity.y + s.beta[1]) / s.alpha, ((float)c.velocity.z + s.beta[2]) / s.alpha };
    if (!(product(V, V) < 0.9999f)) return false;                // it would have to move faster than light: too close to a hole
    e.velocity[0] = product(V, r); e.velocity[1] = product(V, u); e.velocity[2] = product(V, f);
    e.halfWidth = (float)tan(0.5 * c.field * kPi / 180);
    e.halfHeight = e.halfWidth * c.height / c.width;
    return true;
}

bool LightTracer::Inside::run(const FilmView& v, int n, const std::function<bool()>& goOn, bool listed) {
    if (!listed) countUp<<<groups(n), 256>>>(listA, n);
    int left = n;
    while (left) {
        GPU(cudaMemset(counter, 0, sizeof(int)));
        // in batches, so that no single call holds the graphics card for long
        for (int a = 0; a < left; a += kBatch) {
            const int m = std::min(kBatch, left - a);
            trace<<<groups(m), 256>>>(v, rays, listA + a, m, listB, counter, dGlow);
        }
        gpuGet(&left, counter, 1);
        std::swap(listA, listB);
        if (goOn && !goOn()) return false;
    }
    return true;
}

LightTracer::LightTracer(const FilmSource& film, const std::vector<FarStar>& stars, const std::vector<FarStar>& otherSide, const SkyPicture& sky) : in(new Inside) {
    in->film = film;
    const std::vector<float> table = makeGlowTable();
    in->dGlow = gpuNew<float>(table.size());
    gpuPut(in->dGlow, table);
    in->here = sky.light.empty() ? putSky(stars) : putPicture(sky);
    in->there = putSky(otherSide);
    const float* mean = in->here.picture ? in->there.mean : in->here.mean;
    in->starWhite = kSkyWhite * std::max({ mean[0], mean[1], mean[2] });
    in->counter = gpuNew<int>(16);
    in->dLevels = gpuNew<int>(2 * kLevels);
    in->dEye = gpuNew<Eye>(1);
}

LightTracer::~LightTracer() {
    forget();
    for (const SkyView& s : { in->here, in->there }) { release(s.stars); release(s.cellStart); release(s.map); }
    if (in->here.picture) { GPU(cudaDestroyTextureObject(in->here.picture)); GPU(cudaFreeMipmappedArray(in->here.pixels)); }
    for (const void* p : { (const void*)in->dGlow, (const void*)in->counter, (const void*)in->dLevels, (const void*)in->dEye, (const void*)in->rays, (const void*)in->listA,
                           (const void*)in->listB, (const void*)in->dFrames, (const void*)in->dParts, (const void*)in->dLight, (const void*)in->dPrint, (const void*)in->dGlare }) release(p);
    delete in;
}

Picture LightTracer::take(const Camera& camera, double time, bool keepLight, const std::function<bool()>& goOn) {
    if (in->held.empty()) prepare(time, 0);
    FilmView v = in->view(time);
    v.stride = camera.rough ? 3.5f : 2.0f;
    v.turn = camera.rough ? 0.5f : 0.3f;
    if (!(camera.eye > 0) && !(in->ownEye > 0)) {
        // The surface of the hottest star shall look like 5600 K. A disk is as warm as it is: then its brightest places like 5500 K.
        in->ownEye = 1;
        double hottest = 0;
        bool disk = false;
        const Frame start = in->film.read(0);
        for (int n = 0; n < in->film.header.holes; n++) if (start.bodies[n].thinnest > 0) {
            hottest = std::max<double>(hottest, start.bodies[n].kelvin);
            disk = disk || !(start.bodies[n].kelvin > 0);
        }
        if (hottest > 0) in->ownEye = std::max(hottest / 5600, 1.0);
        else if (disk) {
            Camera quick = camera;
            quick.width = 192; quick.height = 108; quick.fine = 1; quick.eye = 1; quick.exposure = 0; quick.brighter = 1;
            in->gasWhite = 0;
            const Picture look = take(quick, time);
            if (!(in->gasWhite > 0)) in->ownEye = 0;                              // no gas in sight: next time
            else in->ownEye = std::max(in->gasWhite * 130 / 5500, 1.0);           // so hot, brightness goes with the temperature: in the blue 1 for 130 K
            in->gasWhite = 0;
            v = in->view(time);
            v.stride = camera.rough ? 3.5f : 2.0f;
            v.turn = camera.rough ? 0.5f : 0.3f;
        }
    }
    v.spots = (float)camera.spots;
    v.eye = (float)(camera.eye > 0 ? camera.eye : std::max(in->ownEye, 1.0));
    const int fine = std::max(camera.fine, 1), across = camera.width * fine, down = camera.height * fine, pixels = camera.width * camera.height;
    if (pixels > in->pixelsRoom) {
        release(in->dLight); release(in->dPrint);
        in->pixelsRoom = pixels;
        in->dLight = gpuNew<float>(6 * (size_t)pixels);
        in->dPrint = gpuNew<uchar4>(pixels);
        release(in->dGlare);
        in->dGlare = gpuNew<float4>(3 * ((size_t)pixels / 4 + 16));
    }
    Picture p;
    Eye e;
    if (!in->eye(v, camera, e)) { p.impossible = true; return p; }
    gpuPut(in->dEye, &e, 1);
    p.width = camera.width;
    p.height = camera.height;
    GPU(cudaMemset(in->dLevels, 0, 2 * kLevels * sizeof(int)));
    // in strips, so that the rays of a large picture fit into the memory
    const int strip = std::min(std::max((1 << 22) / (across + 1) / fine, 1), camera.height);
    for (int y = 0; y < camera.height; y += strip) {
        const int height = std::min(strip, camera.height - y), n = (across + 1) * (height * fine + 1), parts = across * height * fine;
        in->room(n);
        startPicture<<<groups(n), 256>>>(in->rays, in->dEye, across + 1, height * fine + 1, y * fine, 2.0f / across, 2.0f / down);
        if (camera.rough) {
            const int rows = height * fine + 1;
            const int firstStep = v.bodies > v.holes ? kFirstStep / 2 : kFirstStep;          // lamps can be small
            for (int step = 2 * firstStep; step > 1; step /= 2) {
                GPU(cudaMemset(in->counter, 0, sizeof(int)));
                if (step > firstStep) everyStep<<<groups(n), 256>>>(in->listA, in->counter, across + 1, rows, firstStep);
                else fillIn<<<groups(n), 256>>>(in->rays, across + 1, rows, step, in->listA, in->counter);
                int needed;
                gpuGet(&needed, in->counter, 1);
                if (!in->run(v, needed, goOn, true)) return {};
                p.followed += needed;
            }
        } else if (!in->run(v, n, goOn)) return {};
        else p.followed += n;
        GPU(cudaMemset(in->counter, 0, 16 * sizeof(int)));
        develop<<<groups(parts), 256>>>(in->rays, across + 1, across, parts, in->here, in->there, (float)std::max(in->starWhite, 1e-30), in->dGlow, in->dParts, in->counter, in->dLevels);
        gather<<<groups(camera.width * height), 256>>>(in->dParts, fine, camera.width, camera.width * height, in->dLight + 6 * (size_t)y * camera.width);
        int ends[16];
        gpuGet(ends, in->counter, 16);
        p.toSky += ends[kSky]; p.toOtherSide += ends[kOtherSide]; p.toLamp += ends[kLampHit]; p.toGas += ends[kGasHit]; p.swallowed += ends[kSwallowed]; p.lost += ends[kLost];
    }
    p.whiteAt = camera.exposure > 0 ? camera.exposure : in->starWhite;
    if (!(camera.exposure > 0)) {
        // white is where only 1 of 50 of the lit places is brighter
        std::vector<int> levels(2 * kLevels);
        gpuGet(levels.data(), in->dLevels, levels.size());
        const auto white = [&](int from, int least) {
            int lit = 0, above = 0, at = kLevels - 1;
            for (int n = 0; n < kLevels; n++) lit += levels[from + n];
            while (at > 0 && (above += levels[from + at]) < lit / 50 + 1) at--;
            return lit > least ? exp2((at + 0.5) / 16 - 44) : 0;
        };
        if (fabs(time - in->lastTime) > 5) in->gasWhite = 0;                      // after a jump in time: at once
        const double gas = white(kLevels, pixels * fine * fine / 500);
        in->gasWhite = !(gas > 0) ? 0 : in->gasWhite > 0 ? in->gasWhite * pow(gas / in->gasWhite, 0.15) : gas;
        p.whiteAt = std::max(p.whiteAt, in->gasWhite);
        // Gas that falls into a hole goes out: it shall not be made brighter and brighter. (The sky, if it is a picture, has its own exposure.)
        if (in->film.header.gasG > 0 && in->here.picture) p.whiteAt = std::max(p.whiteAt, 0.05);
        if (!(p.whiteAt > 0)) p.whiteAt = white(0, 0);
        if (!(p.whiteAt > 0)) p.whiteAt = 1;
    }
    in->lastTime = time;
    p.whiteAt /= camera.brighter;
    const bool deep = in->film.header.gasG > 0;
    const int gw = (p.width + 3) / 4, gh = (p.height + 3) / 4, small = gw * gh;
    float4 *start = in->dGlare, *half = start + small, *glare = half + small;
    if (deep && camera.glare > 0) {
        smaller<<<groups(small), 256>>>(in->dLight, p.width, p.height, (float)p.whiteAt, gw, gh, start);
        const float wide[3] = { 0.004f, 0.018f, 0.07f }, share[3] = { 0.12f, 0.06f, 0.03f };                 // in heights of the picture; of the light
        for (int n = 0; n < 3; n++) {
            const float sigma = fmaxf(wide[n] * gh, 0.6f);
            spread<<<groups(small), 256>>>(start, gw, gh, sigma, 1, 0, 1.0f, false, half);
            spread<<<groups(small), 256>>>(half, gw, gh, sigma, 0, 1, (float)camera.glare * share[n], n > 0, glare);
        }
    }
    print<<<groups(pixels), 256>>>(in->dLight, p.width, p.height, (float)p.whiteAt, (float)(1 / camera.brighter), deep, deep && camera.glare > 0 ? glare : nullptr, gw, gh, in->dPrint);
    p.rgba.resize(4 * (size_t)pixels);
    gpuGet((uchar4*)p.rgba.data(), in->dPrint, pixels);
    if (keepLight) {
        std::vector<float> both(6 * (size_t)pixels);
        gpuGet(both.data(), in->dLight, both.size());
        for (size_t n = 0; n < both.size(); n++) (n % 6 < 3 ? p.light : p.sky).push_back(both[n]);
    }
    return p;
}

std::vector<LightTracer::PathEnd> LightTracer::follow(const Vec& from, double time, const std::vector<Vec>& directions) {
    if (in->held.empty()) prepare(time, 0);
    const FilmView v = in->view(time);
    const int n = (int)directions.size();
    in->room(n);
    Camera c;
    c.at = from;
    c.look = { from.x + 1, from.y, from.z };
    Eye e;
    if (!in->eye(v, c, e)) { fprintf(stderr, "No light can be caught there.\n"); exit(1); }
    gpuPut(in->dEye, &e, 1);
    std::vector<float3> d;
    for (const Vec& w : directions) d.push_back(make_float3((float)w.x, (float)w.y, (float)w.z));
    float3* dd = gpuNew<float3>(n);
    gpuPut(dd, d);
    startDirections<<<groups(n), 256>>>(in->rays, in->dEye, dd, n);
    in->run(v, n);
    std::vector<Ray> r(n);
    gpuGet(r.data(), in->rays, n);
    release(dd);
    std::vector<PathEnd> out;
    for (const Ray& q : r) out.push_back({ q.status, q.steps, { q.p[0], q.p[1], q.p[2] }, { q.x[0], q.x[1], q.x[2] }, q.shift, -q.t });
    return out;
}

void savePicture(const std::string& path, const Picture& p) {
    if (!stbi_write_png(path.c_str(), p.width, p.height, 4, p.rgba.data(), 4 * p.width)) { fprintf(stderr, "Cannot write %s\n", path.c_str()); exit(1); }
}

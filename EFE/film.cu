#include "film.h"
#include "flow.h"
#include "gpu.h"
#include <functional>

namespace {

constexpr int kVars[kFilmFields] = { vAlpha, vBeta, vBeta + 1, vBeta + 2, vW, vH, vH + 1, vH + 2, vH + 3, vH + 4, vH + 5, -1 };

// The smallest and the largest of the threads' numbers, into lo[0] and hi[0].
__device__ __forceinline__ void ends(float a, float b, float* lo, float* hi) {
    const int t = threadIdx.x;
    lo[t] = a; hi[t] = b;
    __syncthreads();
    for (int w = 128; w; w >>= 1) {
        if (t < w) { lo[t] = fminf(lo[t], lo[t + w]); hi[t] = fmaxf(hi[t], hi[t + w]); }
        __syncthreads();
    }
}

__global__ void captureKernel(const real* U, size_t vs, const int* active, const BlockInfo* info, const int* vars, FilmCube* cubes, uint16_t* samples) {
    // one group per cube and field
    const int n = blockIdx.x / kFilmFields, q = blockIdx.x % kFilmFields, slot = active[n], v = vars[q];
    __shared__ float lo[256], hi[256];
    const auto value = [&](int s) {
        const int i = 2 * (s % FP) - 2, j = 2 * ((s / FP) % FP) - 2, k = 2 * (s / (FP * FP)) - 2;
        return v < 0 ? 0.0f : (float)U[v * vs + (size_t)slot * BP3 + at(i, j, k)];
    };
    float a = 1e30f, b = -1e30f;
    for (int s = threadIdx.x; s < FP3; s += 256) { const float f = value(s); a = fminf(a, f); b = fmaxf(b, f); }
    ends(a, b, lo, hi);
    const float base = lo[0], step = (hi[0] - lo[0]) * (1.0f / 65535);
    if (threadIdx.x == 0) {
        cubes[n].lo[q] = base;
        cubes[n].step[q] = step;
        if (q == 0) {
            for (int c = 0; c < 3; c++) cubes[n].x0[c] = (float)info[slot].x0[c];
            cubes[n].spacing = (float)(2 * info[slot].dx);
        }
    }
    const float up = step > 0 ? 1 / step : 0;
    for (int s = threadIdx.x; s < FP3; s += 256)
        samples[((size_t)n * FP3 + s) * kFilmFields + q] = (uint16_t)fminf(65535, fmaxf(0, (value(s) - base) * up + 0.5f));
}

// The calculation cannot keep an edge that is sharper than its points. Around gas that moves there is always a fray: false thin gas, too hot,
// with a wrong speed, that thins out to a third or less from point to point. It must not be seen.
constexpr float kFrayed = 0.2f;     // gas with less than this share of the density of the cold gas beside it belongs to the fray. (For G below 5/3
                                    // 0.34 of its thickness: more would cut into the real edge)

// The gas at one of the film's points, in both ways (see film.h).
__device__ void gasPoint(const real* c, size_t vs, int i, int j, int k, float power, const GasLimits& limits, float out[kGasWays][kGasFields]) {
    const auto inside = [&](int x, int y, int z) { return min(min(i + x, j + y), k + z) >= -NG && max(max(i + x, j + y), k + z) < BN + NG; };
    const auto thick = [&](float rho) { return rho > 0 ? powf(rho, power) : 0.0f; };
    const auto cold = [&](const real* q) {
        const float rho = q[0] > limits.thinnest ? (float)q[0] : 0.0f, a = thick(rho);
        return (float)q[4 * vs] > limits.hot * a * rho ? 0.0f : a;
    };
    for (int n = 0; n < kGasWays * kGasFields; n++) out[0][n] = 0;
    const float own = fmaxf((float)c[0], 0), frayed = powf(kFrayed, fmaxf(power, 2.0f / 3));

    // A cloud
    out[1][0] = logf(fmaxf(own / limits.thinnest, 1e-3f));
    if (out[1][0] > 0) {
        out[1][1] = logf(fmaxf((float)(c[4 * vs] / c[0]), 1e-30f));
        for (int n = 0; n < 3; n++) out[1][2 + n] = (float)c[(1 + n) * vs];
    }

    // A body. Where there is no cold gas, or only fray, the thickness goes on in a straight line from the gas beside it. It can end above 0
    // in the fray: then the speed is that of the gas beside it, and so is the pressure / rho^G of a disk or the heat of a star (see gasAt).
    float most = 0;                                               // the thickest cold gas around
    for (int z = -3; z <= 3; z++) for (int y = -3; y <= 3; y++) for (int x = -3; x <= 3; x++)
        if (x * x + y * y + z * z <= 10 && inside(x, y, z)) most = fmaxf(most, cold(c + x * SX + y * SY + z * SZ));
    const float here = cold(c);
    if (here > 0 && here > frayed * most) {
        out[0][0] = here - thick(limits.thinnest);
        out[0][1] = (float)(c[4 * vs] / c[0]) / here;
        for (int n = 0; n < 3; n++) out[0][2 + n] = (float)c[(1 + n) * vs];
        return;
    }
    if (!(most > 0)) { out[0][0] = -thick(limits.thinnest); return; }
    float sum = 0, heat = 0, speed[3] = { 0, 0, 0 };
    int found = 0;
    for (int d = 0; d < 27; d++) {
        const int x = d % 3 - 1, y = d / 3 % 3 - 1, z = d / 9 - 1, s = x * SX + y * SY + z * SZ;
        if (d == 13) continue;
        for (int m = 1; m < 3 && inside((m + 1) * x, (m + 1) * y, (m + 1) * z); m++) {
            const float a = cold(c + m * s), b = cold(c + (m + 1) * s);
            if (!(a > frayed * most)) continue;
            if (b > a) {
                const real* q = c + m * s;
                const float v = a - m * (b - a);
                sum += own > limits.thinnest ? v : fminf(v, 0);
                heat += limits.cold > 0 ? (float)(q[4 * vs] / q[0]) - limits.cold * a : (float)(q[4 * vs] / q[0]) / a;
                for (int n = 0; n < 3; n++) speed[n] += (float)q[(1 + n) * vs];
                found++;
            }
            break;
        }
    }
    out[0][0] = (found ? sum / found : -most) - thick(limits.thinnest);
    if (!(out[0][0] > 0)) return;
    out[0][1] = limits.cold > 0 ? limits.cold + heat / found / (out[0][0] + thick(limits.thinnest)) : heat / found;
    for (int n = 0; n < 3; n++) out[0][2 + n] = speed[n] / found;
}

// The film's points of some cubes: [cube][kGasWays][points^3][kGasFields], as they are kept. used: which ways a cube needs.
__global__ void gasLook(const real* U, size_t vs, const int* list, int cubes, const BlockInfo* info, float power, const GasLimits* limits, bool clouds, float* all, int* used) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x, cube = n / kGasCount, s = n % kGasCount;
    if (cube >= cubes) return;
    int i = s % kGasPoints, j = s / kGasPoints % kGasPoints, k = s / (kGasPoints * kGasPoints);
    // A point on a face belongs to two cubes: both take it from the one that begins there. Else the surface would have a step.
    const int x = i == BN, y = j == BN, z = k == BN, slot = list[cube], nb = info[slot].nb[direction(x, y, z)];
    if (nb >= 0) { i -= BN * x; j -= BN * y; k -= BN * z; }
    float out[kGasWays][kGasFields];
    gasPoint(U + (size_t)(nb >= 0 ? nb : slot) * BP3 + at(i, j, k), vs, i, j, k, power, limits[cube], out);
    if (out[0][0] > 0) used[kGasWays * cube] = 1;
    if (clouds && out[1][0] > 0) used[kGasWays * cube + 1] = 1;
    for (int w = 0; w < kGasWays; w++) {
        float* to = all + ((size_t)(kGasWays * cube + w) * kGasCount + s) * kGasFields;
        for (int q = 0; q < kGasFields; q++) to[q] = out[w][q];
        if (w == 0) { to[0] = cbrtf(to[0]); to[1] = sqrtf(sqrtf(fmaxf(to[1], 0))); }
    }
}

__global__ void gasKeep(const float* all, const int* list, FilmGas* gas, uint16_t* samples) {
    // one group per entry and field
    const int n = blockIdx.x / kGasFields, q = blockIdx.x % kGasFields, t = threadIdx.x;
    const float* in = all + (size_t)list[n] * kGasCount * kGasFields;
    __shared__ float lo[256], hi[256];
    float a = 1e30f, b = -1e30f;
    for (int s = t; s < kGasCount; s += 256) if (q == 0 || in[s * kGasFields] > 0) { a = fminf(a, in[s * kGasFields + q]); b = fmaxf(b, in[s * kGasFields + q]); }
    ends(a, b, lo, hi);
    const float base = lo[0], step = fmaxf(hi[0] - base, 0.0f) * (1.0f / 65535), up = step > 0 ? 1 / step : 0;
    if (t == 0) { gas[n].lo[q] = base; gas[n].step[q] = step; }
    // rounding must not turn "outside" into gas
    for (int s = t; s < kGasCount; s += 256)
        samples[((size_t)n * kGasCount + s) * kGasFields + q] = (uint16_t)fminf(65535, fmaxf(0, (in[s * kGasFields + q] - base) * up + (q == 0 && in[s * kGasFields] <= 0 ? -0.01f : 0.5f)));
}

template <class T> void put(FILE* f, const T* p, size_t n) {
    if (fwrite(p, sizeof(T), n, f) != n) { fprintf(stderr, "The film could not be written: is the disk full?\n"); exit(1); }
}
template <class T> bool get(FILE* f, T* p, size_t n) { return fread(p, sizeof(T), n, f) == n; }

struct FrameHead { double time; int cubes, tree, bodies, gas; };
long long frameBytes(const FrameHead& h) {
    return (long long)sizeof(FrameHead) + (long long)h.cubes * (sizeof(FilmCube) + (long long)FP3 * kFilmFields * sizeof(uint16_t))
         + (long long)h.tree * sizeof(int) + (long long)h.bodies * sizeof(Body)
         + (h.gas ? (long long)h.cubes * kGasWays * sizeof(int) + (long long)h.gas * (sizeof(FilmGas) + (long long)kGasCount * kGasFields * sizeof(uint16_t)) : 0);
}

} // namespace

FilmHeader filmHeader(const Grid& grid, double interval) {
    FilmHeader h;
    h.cubeSize = BN * grid.shape.spacing(0);
    h.origin = grid.shape.origin();
    h.rootBlocks = grid.shape.rootBlocks;
    h.interval = interval;
    return h;
}

Frame capture(const Grid& grid, double time, double gasG, bool clouds, const std::vector<GasLimits>& limits) {
    Frame f;
    f.time = time;
    const int n = grid.blockCount(), R = grid.shape.rootBlocks;
    FilmCube* dCubes = gpuNew<FilmCube>(n);
    uint16_t* dSamples = gpuNew<uint16_t>((size_t)n * FP3 * kFilmFields);
    int* dVars = gpuNew<int>(kFilmFields);
    gpuPut(dVars, kVars, kFilmFields);
    captureKernel<<<n * kFilmFields, 256>>>(grid.U, grid.stride(), grid.dActive, grid.dInfo, dVars, dCubes, dSamples);
    f.cubes.resize(n);
    f.samples.resize((size_t)n * FP3 * kFilmFields);
    gpuGet(f.cubes.data(), dCubes, n);
    gpuGet(f.samples.data(), dSamples, f.samples.size());
    for (void* p : { (void*)dCubes, (void*)dSamples, (void*)dVars }) GPU(cudaFree(p));

    if (grid.gasAt < grid.variables) {
        const std::vector<CubeState> states = cubeStates(grid);
        std::vector<int> with;                                               // the cubes that have gas
        for (int a = 0; a < n; a++) if (states[grid.active[a]].densest > limits[a].thinnest) with.push_back(a);
        f.gasOf.assign((size_t)n * kGasWays, -1);
        constexpr int kAtOnce = 256;                                         // cubes: more would take too much memory
        int *dList = gpuNew<int>(kGasWays * kAtOnce), *dUsed = gpuNew<int>(kGasWays * kAtOnce);
        GasLimits* dLimits = gpuNew<GasLimits>(kAtOnce);
        float* dAll = gpuNew<float>((size_t)kAtOnce * kGasWays * kGasCount * kGasFields);
        FilmGas* dGas = gpuNew<FilmGas>(kGasWays * kAtOnce);
        uint16_t* dOut = gpuNew<uint16_t>((size_t)kAtOnce * kGasWays * kGasCount * kGasFields);
        for (size_t first = 0; first < with.size(); first += kAtOnce) {
            const int cubes = (int)std::min<size_t>(kAtOnce, with.size() - first);
            std::vector<int> list(cubes), used(kGasWays * cubes, 0), need;
            std::vector<GasLimits> own(cubes);
            for (int c = 0; c < cubes; c++) { list[c] = grid.active[with[first + c]]; own[c] = limits[with[first + c]]; }
            gpuPut(dList, list);
            gpuPut(dLimits, own);
            gpuPut(dUsed, used);
            gasLook<<<(cubes * kGasCount + 255) / 256, 256>>>(grid.U + grid.gasAt * grid.stride(), grid.stride(), dList, cubes, grid.dInfo, (float)(gasG - 1), dLimits, clouds, dAll, dUsed);
            gpuGet(used.data(), dUsed, used.size());
            const size_t before = f.gas.size();
            for (int m = 0; m < kGasWays * cubes; m++) if (used[m]) { f.gasOf[(size_t)with[first + m / kGasWays] * kGasWays + m % kGasWays] = (int)(before + need.size()); need.push_back(m); }
            if (need.empty()) continue;
            gpuPut(dList, need);
            gasKeep<<<(unsigned)need.size() * kGasFields, 256>>>(dAll, dList, dGas, dOut);
            f.gas.resize(before + need.size());
            f.gasSamples.resize(f.gas.size() * kGasCount * kGasFields);
            gpuGet(f.gas.data() + before, dGas, need.size());
            gpuGet(f.gasSamples.data() + before * kGasCount * kGasFields, dOut, need.size() * kGasCount * kGasFields);
        }
        for (void* p : { (void*)dList, (void*)dUsed, (void*)dLimits, (void*)dAll, (void*)dGas, (void*)dOut }) GPU(cudaFree(p));
        if (f.gas.empty()) f.gasOf.clear();
    }

    // the tree, from the cubes' keys
    std::unordered_map<uint64_t, int> leaf;
    for (int a = 0; a < n; a++) leaf[grid.keys[grid.active[a]].pack()] = a;
    f.tree.assign((size_t)R * R * R, 0);
    int splits = 0;
    std::function<int(BlockKey)> visit = [&](BlockKey b) -> int {
        const auto it = leaf.find(b.pack());
        if (it != leaf.end()) return it->second;
        const int me = splits++;
        const size_t at = f.tree.size();
        f.tree.resize(at + 8);
        for (int c = 0; c < 8; c++) {
            const int e = visit(childOf(b, c));
            f.tree[at + c] = e;
        }
        return -1 - me;
    };
    for (int z = 0; z < R; z++) for (int y = 0; y < R; y++) for (int x = 0; x < R; x++) { const int e = visit({ 0, x, y, z }); f.tree[x + R * (y + R * z)] = e; }
    return f;
}

FilmWriter::FilmWriter(const std::string& path, const FilmHeader& h) {
    f = fopen(path.c_str(), "wb");
    if (!f) { fprintf(stderr, "Cannot write %s\n", path.c_str()); exit(1); }
    put(f, &h, 1);
}
FilmWriter::~FilmWriter() { if (f) fclose(f); }

void FilmWriter::add(const Frame& r) {
    const FrameHead h{ r.time, (int)r.cubes.size(), (int)r.tree.size(), (int)r.bodies.size(), (int)r.gas.size() };
    put(f, &h, 1);
    put(f, r.cubes.data(), r.cubes.size());
    put(f, r.samples.data(), r.samples.size());
    put(f, r.tree.data(), r.tree.size());
    put(f, r.bodies.data(), r.bodies.size());
    if (h.gas) { put(f, r.gasOf.data(), r.gasOf.size()); put(f, r.gas.data(), r.gas.size()); put(f, r.gasSamples.data(), r.gasSamples.size()); }
    fflush(f);
    gigabytes += frameBytes(h) * 1e-9;
}

FilmReader::FilmReader(const std::string& path) {
    f = fopen(path.c_str(), "rb");
    FilmHeader none;
    if (!f || !get(f, &header, 1) || memcmp(header.mark, none.mark, 7)) { fprintf(stderr, "%s is not a film of this program.\n", path.c_str()); exit(1); }
    if (header.mark[7] != none.mark[7]) { fprintf(stderr, "%s was made by another version of this program. Make it again with s.mode = RunMode::SIM.\n", path.c_str()); exit(1); }
    _fseeki64(f, 0, SEEK_END);
    const long long size = _ftelli64(f);
    long long at = sizeof(FilmHeader);
    FrameHead h;
    // a film whose run was stopped in the middle of a frame is used up to the frame before
    while (at + (long long)sizeof(FrameHead) <= size && !_fseeki64(f, at, SEEK_SET) && get(f, &h, 1) && h.cubes > 0 && at + frameBytes(h) <= size) {
        place.push_back(at);
        times.push_back(h.time);
        at += frameBytes(h);
    }
}
FilmReader::~FilmReader() { if (f) fclose(f); }

Frame FilmReader::read(int n) const {
    Frame r;
    FrameHead h;
    bool ok = !_fseeki64(f, place[n], SEEK_SET) && get(f, &h, 1);
    if (ok) {
        r.time = h.time;
        r.cubes.resize(h.cubes);
        r.samples.resize((size_t)h.cubes * FP3 * kFilmFields);
        r.tree.resize(h.tree);
        r.bodies.resize(h.bodies);
        ok = get(f, r.cubes.data(), r.cubes.size()) && get(f, r.samples.data(), r.samples.size()) && get(f, r.tree.data(), r.tree.size()) && get(f, r.bodies.data(), r.bodies.size());
        if (ok && h.gas) {
            r.gasOf.resize((size_t)h.cubes * kGasWays);
            r.gas.resize(h.gas);
            r.gasSamples.resize((size_t)h.gas * kGasCount * kGasFields);
            ok = get(f, r.gasOf.data(), r.gasOf.size()) && get(f, r.gas.data(), r.gas.size()) && get(f, r.gasSamples.data(), r.gasSamples.size());
        }
    }
    if (!ok) { fprintf(stderr, "The film could not be read at frame %d.\n", n); exit(1); }
    return r;
}

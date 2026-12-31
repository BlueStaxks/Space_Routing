#include "grid.h"
#include "gpu.h"
#include "interpolate.h"
#include <algorithm>

namespace {

constexpr int kGhosts = BP3 - BN3;           // copies around one cube
constexpr int kThreads = 256;

HD int groups(size_t n) { return (int)((n + kThreads - 1) / kThreads); }

// A point of the coarser cube and which half steps to go from it, in one number.
constexpr int kMiddleShift = 29;

__device__ __forceinline__ void unpackGhost(int g, int& i, int& j, int& k) {
    i = (g & 31) - NG; j = ((g >> 5) & 31) - NG; k = ((g >> 10) & 31) - NG;
}
__device__ __forceinline__ int side(int i) { return i < 0 ? -1 : i >= BN ? 1 : 0; }

// Copies from cubes of the same size, and from finer cubes (every second point of theirs is a point of ours).
template <class T>
__global__ void copyGhosts(T* U, size_t vs, int nv, int blocks, const int* active, const BlockInfo* info, const int* finer, const int* ghost) {
    const int n = blockIdx.x * kThreads + threadIdx.x, a = n / kGhosts;
    if (a >= blocks) return;
    int i, j, k;
    unpackGhost(ghost[n % kGhosts], i, j, k);
    const int slot = active[a], dx = side(i), dy = side(j), dz = side(k);
    const int nb = info[slot].nb[direction(dx, dy, dz)];
    if (nb == BlockInfo::kOutside || nb == BlockInfo::kCoarser) return;
    i -= BN * dx; j -= BN * dy; k -= BN * dz;
    size_t from;
    if (nb >= 0) from = (size_t)nb * BP3 + at(i, j, k);
    else {
        const int child = (2 * i) / BN + 2 * ((2 * j) / BN) + 4 * ((2 * k) / BN);
        const int s = finer[8 * (BlockInfo::kFiner - nb) + child];
        from = (size_t)s * BP3 + at((2 * i) % BN, (2 * j) % BN, (2 * k) % BN);
    }
    const size_t to = (size_t)slot * BP3 + at(i + BN * dx, j + BN * dy, k + BN * dz);
    for (int v = 0; v < nv; v++) U[v * vs + to] = U[v * vs + from];
}

// Copies from coarser cubes, worked out between their points.
template <class T>
__global__ void coarserGhosts(T* U, size_t vs, int nv, int gasAt, T gasG, int count, const FinePair* pairs, const BlockInfo* info) {
    const int n = blockIdx.x * kThreads + threadIdx.x;
    if (n >= count) return;
    const FinePair p = pairs[n];
    const uint32_t from = p.from & ((1u << kMiddleShift) - 1);
    const int middle = (int)(p.from >> kMiddleShift);
    for (int v = 0; v < gasAt; v++) U[v * vs + p.to] = betweenPoints(U + v * vs + from, middle);
    if (gasAt < nv) {
        const int c = from % BP3, last = BN + NG - 1, *nb = info[from / BP3].nb;       // where the coarser cube ends, finer ones may follow
        const int own = (c % BP == last && nb[direction(1, 0, 0)] <= BlockInfo::kFiner ? 1 : 0) | (c / BP % BP == last && nb[direction(0, 1, 0)] <= BlockInfo::kFiner ? 2 : 0)
                      | (c / (BP * BP) == last && nb[direction(0, 0, 1)] <= BlockInfo::kFiner ? 4 : 0);
        betweenGas(U + gasAt * vs + from, vs, middle, gasG, own, U + gasAt * vs + p.to, vs);
    }
}

// Beyond the world's edge: distance * field goes on in a straight line. There is no gas.
template <class T>
__global__ void edgeGhosts(T* U, size_t vs, int nv, int gasAt, int blocks, const int* edge, const BlockInfo* info, const int* ghost) {
    const int n = blockIdx.x * kThreads + threadIdx.x, a = n / kGhosts;
    if (a >= blocks) return;
    int i, j, k;
    unpackGhost(ghost[n % kGhosts], i, j, k);
    const int slot = edge[a];
    const BlockInfo& b = info[slot];
    const int ci = (i < 0 && (b.edge & 1)) ? 0 : (i >= BN && (b.edge & 2)) ? BN - 1 : i;
    const int cj = (j < 0 && (b.edge & 4)) ? 0 : (j >= BN && (b.edge & 8)) ? BN - 1 : j;
    const int ck = (k < 0 && (b.edge & 16)) ? 0 : (k >= BN && (b.edge & 32)) ? BN - 1 : k;
    if (ci == i && cj == j && ck == k) return;
    // the next point inward from the edge, along the axes that lead out of the world
    const int ni = ci + (i < ci) - (i > ci), nj = cj + (j < cj) - (j > cj), nk = ck + (k < ck) - (k > ck);
    const auto distance = [&](int a, int b2, int c) { return sqrt(sq(b.x0[0] + a * b.dx) + sq(b.x0[1] + b2 * b.dx) + sq(b.x0[2] + c * b.dx)); };
    const double rg = distance(i, j, k);
    const int out = max(max(abs(i - ci), abs(j - cj)), abs(k - ck));
    const T f = (T)((1 + out) * distance(ci, cj, ck) / rg), g = (T)(out * distance(ni, nj, nk) / rg);
    const size_t base = (size_t)slot * BP3;
    for (int v = 0; v < gasAt; v++) U[v * vs + base + at(i, j, k)] = f * U[v * vs + base + at(ci, cj, ck)] - g * U[v * vs + base + at(ni, nj, nk)];
    for (int v = gasAt; v < nv; v++) U[v * vs + base + at(i, j, k)] = 0;
}

struct Move { int to, from[8], octant; };    // octant >= 0: one eighth of from[0], made finer; -1: from 8 finer cubes

__global__ void moveBlocks(real* U, real* rest, size_t vs, size_t dvs, int nv, int gasAt, real gasG, const Move* moves) {
    const int n = blockIdx.x * kThreads + threadIdx.x;
    const Move& m = moves[n / BN3];
    const int c = n % BN3, i = c % BN, j = (c / BN) % BN, k = c / (BN * BN);
    const size_t to = (size_t)m.to * BP3 + at(i, j, k);
    for (int v = 0; v < nv; v++) rest[v * dvs + (size_t)m.to * BN3 + c] = 0;
    if (m.octant >= 0) {
        const int h = BN / 2;
        const size_t from = (size_t)m.from[0] * BP3 + at((m.octant & 1) * h + i / 2, ((m.octant >> 1) & 1) * h + j / 2, (m.octant >> 2) * h + k / 2);
        const int middle = (i & 1) + 2 * (j & 1) + 4 * (k & 1);
        for (int v = 0; v < gasAt; v++) U[v * vs + to] = betweenPoints(U + v * vs + from, middle);
        if (gasAt < nv) betweenGas(U + gasAt * vs + from, vs, middle, gasG, 0, U + gasAt * vs + to, vs);
    } else {
        const int child = (2 * i) / BN + 2 * ((2 * j) / BN) + 4 * ((2 * k) / BN);
        const size_t from = (size_t)m.from[child] * BP3 + at((2 * i) % BN, (2 * j) % BN, (2 * k) % BN);
        for (int v = 0; v < nv; v++) U[v * vs + to] = U[v * vs + from];
    }
}

BlockKey unpack(uint64_t p) { return { (int)(p >> 57), (int)((p >> 38) & 0x7ffff), (int)((p >> 19) & 0x7ffff), (int)(p & 0x7ffff) }; }

} // namespace

Grid::Grid(const GridShape& s, int nv, int blocks, int gas, double G) : shape(s), variables(nv), maxBlocks(blocks), gasAt(gas < 0 ? nv : gas), gasG(G) {
    if (blocks > (int)((1ull << kMiddleShift) / BP3)) { fprintf(stderr, "Grid: at most %d cubes\n", (int)((1ull << kMiddleShift) / BP3)); exit(1); }
    U = gpuNew<real>(stride() * nv);
    dU = gpuNew<real>(changeStride() * nv);
    GPU(cudaMemset(U, 0, stride() * nv * sizeof(real)));
    rest = gpuNew<real>(changeStride() * nv);
    GPU(cudaMemset(dU, 0, changeStride() * nv * sizeof(real)));
    GPU(cudaMemset(rest, 0, changeStride() * nv * sizeof(real)));
    if (gasAt < nv) {
        C = gpuNew<real>(changeStride() * (nv - gasAt));
        GPU(cudaMemset(C, 0, changeStride() * (nv - gasAt) * sizeof(real)));
        heat = gpuNew<real>(2 * changeStride());
        dGas = gpuNew<int>(maxBlocks);
    }
    dInfo = gpuNew<BlockInfo>(maxBlocks);
    dActive = gpuNew<int>(maxBlocks);
    dEdge = gpuNew<int>(maxBlocks);
    dGhost = gpuNew<int>(kGhosts);
    std::vector<int> ghost;
    for (int k = -NG; k < BN + NG; k++) for (int j = -NG; j < BN + NG; j++) for (int i = -NG; i < BN + NG; i++)
        if (i < 0 || i >= BN || j < 0 || j >= BN || k < 0 || k >= BN) ghost.push_back((i + NG) | ((j + NG) << 5) | ((k + NG) << 10));
    gpuPut(dGhost, ghost);
    keys.resize(maxBlocks);
    infos.resize(maxBlocks);
    for (int n = maxBlocks - 1; n >= 0; n--) freeSlots.push_back(n);
    origin = shape.origin();
}

Grid::~Grid() {
    for (void* p : { (void*)U, (void*)dU, (void*)rest, (void*)C, (void*)heat, (void*)dGas, (void*)dInfo, (void*)dActive, (void*)dEdge, (void*)dGhost, (void*)dFiner, (void*)dPairs }) if (p) cudaFree(p);
}

int Grid::locate(const double x[3], double local[3]) const {
    BlockKey b{ 0, 0, 0, 0 };
    double p[3];
    const double dx0 = shape.spacing(0);
    for (int a = 0; a < 3; a++) {
        p[a] = (x[a] - origin) / dx0;
        if (!(p[a] >= 0 && p[a] <= shape.rootBlocks * BN - 1)) return -1;
    }
    for (;; b.level++) {
        const double s = (double)(1 << b.level);
        b.x = (int)(p[0] * s) / BN; b.y = (int)(p[1] * s) / BN; b.z = (int)(p[2] * s) / BN;
        const auto it = slotOf.find(b.pack());
        if (it != slotOf.end()) {
            local[0] = p[0] * s - b.x * BN; local[1] = p[1] * s - b.y * BN; local[2] = p[2] * s - b.z * BN;
            return it->second;
        }
        if (b.level > shape.maxLevel) return -1;
    }
}

BlockKey Grid::keyAt(const double x[3], int level) const {
    const double size = BN * shape.spacing(level);
    return { level, (int)std::floor((x[0] - origin) / size), (int)std::floor((x[1] - origin) / size), (int)std::floor((x[2] - origin) / size) };
}

bool Grid::arrange(const DetailRule& rule, bool* tooMany) {
    const bool first = active.empty();
    std::unordered_set<uint64_t> next;
    std::function<void(BlockKey)> visit = [&](BlockKey b) {
        if (b.level >= shape.maxLevel) return;
        const double half = 0.5 * BN * shape.spacing(b.level);
        const double c[3] = { origin + (2 * b.x + 1) * half, origin + (2 * b.y + 1) * half, origin + (2 * b.z + 1) * half };
        const bool was = inner.count(b.pack()) > 0;
        bool split = rule(c, half, b.level, was);
        if (!first) {       // at most one level finer or coarser at a time
            if (split && !was && !slotOf.count(b.pack())) split = false;
            if (!split && was) for (int n = 0; n < 8; n++) if (inner.count(childOf(b, n).pack())) split = true;
        }
        if (!split) return;
        next.insert(b.pack());
        for (int n = 0; n < 8; n++) visit(childOf(b, n));
    };
    const int R = shape.rootBlocks;
    for (int z = 0; z < R; z++) for (int y = 0; y < R; y++) for (int x = 0; x < R; x++) visit({ 0, x, y, z });

    // A split cube needs neighbours of its own size all around, so that its parts have neighbours at most one level coarser.
    for (int level = shape.maxLevel; level > 0; level--) {
        std::vector<BlockKey> here;
        for (uint64_t p : next) if (unpack(p).level == level) here.push_back(unpack(p));
        const int size = R << level;
        for (const BlockKey& b : here)
            for (int dz = -1; dz <= 1; dz++) for (int dy = -1; dy <= 1; dy++) for (int dx = -1; dx <= 1; dx++) {
                BlockKey n{ level, b.x + dx, b.y + dy, b.z + dz };
                if (n.x < 0 || n.y < 0 || n.z < 0 || n.x >= size || n.y >= size || n.z >= size) continue;
                while (n.level > 0) { n = parentOf(n); if (!next.insert(n.pack()).second) break; }
            }
    }
    if (!first && next == inner) return false;

    std::vector<BlockKey> leaves;
    std::function<void(BlockKey)> collect = [&](BlockKey b) {
        if (!next.count(b.pack())) { leaves.push_back(b); return; }
        for (int n = 0; n < 8; n++) collect(childOf(b, n));
    };
    for (int z = 0; z < R; z++) for (int y = 0; y < R; y++) for (int x = 0; x < R; x++) collect({ 0, x, y, z });
    std::stable_sort(leaves.begin(), leaves.end(), [](const BlockKey& a, const BlockKey& b) { return a.level < b.level; });
    if (leaves.size() >= (size_t)maxBlocks) {                 // (one place must stay free: see below)
        if (tooMany) { *tooMany = true; return false; }
        fprintf(stderr, "The mesh needs more than the %d cubes that there is room for. Lower detail (holes), starPoints (stars) or diskPoints (disks), close other "
                        "programs that use the graphics card, or raise maxBlocks if you have set it.\n", maxBlocks);
        exit(1);
    }

    // A new cube takes a free place, and the old ones that it is made of give theirs back. Whenever no place is left, the moves so far are made. So the
    // memory may be all but full: first 8 cubes at a time become one, then others are split.
    std::vector<Move> moves;
    std::vector<int> empty;
    const auto carryOver = [&] {
        if (!moves.empty()) {
            Move* d = gpuNew<Move>(moves.size());
            gpuPut(d, moves);
            moveBlocks<<<groups(moves.size() * BN3), kThreads>>>(U, rest, stride(), changeStride(), variables, gasAt, (real)gasG, d);
            GPU(cudaDeviceSynchronize());
            GPU(cudaFree(d));
        }
        freeSlots.insert(freeSlots.end(), empty.begin(), empty.end());
        moves.clear();
        empty.clear();
    };
    fresh.clear();
    std::unordered_map<uint64_t, int> slots;
    for (bool parts : { false, true }) for (const BlockKey& b : leaves) {
        if (slotOf.count(b.pack())) continue;                 // it is there already
        const auto up = b.level > 0 ? slotOf.find(parentOf(b).pack()) : slotOf.end();
        if ((up != slotOf.end()) != parts) continue;
        if (freeSlots.empty()) carryOver();
        Move m;
        m.to = freeSlots.back();
        m.octant = -1;
        freeSlots.pop_back();
        fresh.push_back(m.to);
        keys[m.to] = b;
        slots[b.pack()] = m.to;
        if (first) continue;
        if (parts) {
            m.octant = (b.x & 1) + 2 * (b.y & 1) + 4 * (b.z & 1);
            m.from[0] = up->second;
            if (m.octant == 7) empty.push_back(up->second);   // the 8 parts of a cube follow each other
        } else for (int n = 0; n < 8; n++) {
            const auto c = slotOf.find(childOf(b, n).pack());
            if (c == slotOf.end()) { fprintf(stderr, "Grid: a cube changed by more than one level\n"); exit(1); }
            m.from[n] = c->second;
            empty.push_back(c->second);
        }
        moves.push_back(m);
    }
    carryOver();
    std::vector<int> nextActive;
    for (const BlockKey& b : leaves) {
        const auto old = slotOf.find(b.pack());
        if (old != slotOf.end()) slots[b.pack()] = old->second;
        nextActive.push_back(slots[b.pack()]);
    }
    slotOf.swap(slots);
    inner.swap(next);
    active.swap(nextActive);
    connect();
    return true;
}

void Grid::connect() {
    std::vector<int> finer, edge;
    struct Pair { FinePair p; int level; };
    std::vector<Pair> pairs;
    edgeStart.assign(shape.maxLevel + 2, 0);
    finest = 0;
    for (int slot : active) {
        const BlockKey b = keys[slot];
        BlockInfo& f = infos[slot];
        const int size = shape.rootBlocks << b.level;
        f.dx = shape.spacing(b.level);
        f.x0[0] = origin + (double)b.x * BN * f.dx; f.x0[1] = origin + (double)b.y * BN * f.dx; f.x0[2] = origin + (double)b.z * BN * f.dx;
        f.edge = (b.x == 0 ? 1 : 0) | (b.x == size - 1 ? 2 : 0) | (b.y == 0 ? 4 : 0) | (b.y == size - 1 ? 8 : 0) | (b.z == 0 ? 16 : 0) | (b.z == size - 1 ? 32 : 0);
        if (f.edge) { edge.push_back(slot); edgeStart[b.level + 1]++; }
        finest = std::max(finest, b.level);
        for (int dz = -1; dz <= 1; dz++) for (int dy = -1; dy <= 1; dy++) for (int dx = -1; dx <= 1; dx++) {
            int& nb = f.nb[direction(dx, dy, dz)];
            if (!dx && !dy && !dz) { nb = slot; continue; }
            const BlockKey n{ b.level, b.x + dx, b.y + dy, b.z + dz };
            if (n.x < 0 || n.y < 0 || n.z < 0 || n.x >= size || n.y >= size || n.z >= size) { nb = BlockInfo::kOutside; continue; }
            const auto same = slotOf.find(n.pack());
            if (same != slotOf.end()) { nb = same->second; continue; }
            if (inner.count(n.pack())) {
                nb = BlockInfo::kFiner - (int)(finer.size() / 8);
                for (int c = 0; c < 8; c++) {
                    const auto it = slotOf.find(childOf(n, c).pack());
                    finer.push_back(it != slotOf.end() ? it->second : -1);     // -1: a part that does not touch this cube
                }
                continue;
            }
            nb = BlockInfo::kCoarser;
            const auto up = slotOf.find(parentOf(n).pack());
            if (up == slotOf.end()) { fprintf(stderr, "Grid: neighbours differ by more than one level\n"); exit(1); }
            const int i0 = dx < 0 ? -NG : dx > 0 ? BN : 0, i1 = dx < 0 ? 0 : dx > 0 ? BN + NG : BN;
            const int j0 = dy < 0 ? -NG : dy > 0 ? BN : 0, j1 = dy < 0 ? 0 : dy > 0 ? BN + NG : BN;
            const int k0 = dz < 0 ? -NG : dz > 0 ? BN : 0, k1 = dz < 0 ? 0 : dz > 0 ? BN + NG : BN;
            for (int k = k0; k < k1; k++) for (int j = j0; j < j1; j++) for (int i = i0; i < i1; i++) {
                const int gx = b.x * BN + i, gy = b.y * BN + j, gz = b.z * BN + k;      // in points of this level
                const uint32_t middle = (gx & 1) + 2 * (gy & 1) + 4 * (gz & 1);
                pairs.push_back({ { (uint32_t)(slot * (size_t)BP3 + at(i, j, k)),
                    (uint32_t)(up->second * (size_t)BP3 + at((gx >> 1) % BN, (gy >> 1) % BN, (gz >> 1) % BN)) | (middle << kMiddleShift) }, b.level });
            }
        }
    }
    std::stable_sort(pairs.begin(), pairs.end(), [](const Pair& a, const Pair& b) {
        return a.level != b.level ? a.level < b.level : (a.p.from >> kMiddleShift) < (b.p.from >> kMiddleShift); });
    pairStart.assign(shape.maxLevel + 2, 0);
    std::vector<FinePair> plain;
    plain.reserve(pairs.size());
    for (const Pair& p : pairs) { plain.push_back(p.p); pairStart[p.level + 1]++; }
    for (int l = 0; l <= shape.maxLevel; l++) { pairStart[l + 1] += pairStart[l]; edgeStart[l + 1] += edgeStart[l]; }

    if (finer.size() > (size_t)finerRoom) {
        if (dFiner) GPU(cudaFree(dFiner));
        finerRoom = (int)(finer.size() * 3 / 2);
        dFiner = gpuNew<int>(finerRoom);
    }
    if (plain.size() > pairRoom) {
        if (dPairs) GPU(cudaFree(dPairs));
        pairRoom = plain.size() * 3 / 2;
        dPairs = gpuNew<FinePair>(pairRoom);
    }
    gpuPut(dFiner, finer);
    gpuPut(dPairs, plain);
    gpuPut(dInfo, infos);
    gpuPut(dActive, active);
    gpuPut(dEdge, edge);
}

template <class T> void Grid::fillGhosts(T* data, int nv, int gas) const {
    copyGhosts<<<groups((size_t)active.size() * kGhosts), kThreads>>>(data, stride(), nv, (int)active.size(), dActive, dInfo, dFiner, dGhost);
    for (int l = 0; l <= finest; l++) {
        const int n = (int)(pairStart[l + 1] - pairStart[l]), e = edgeStart[l + 1] - edgeStart[l];
        if (n) coarserGhosts<<<groups(n), kThreads>>>(data, stride(), nv, gas, (T)gasG, n, dPairs + pairStart[l], dInfo);
        if (e) edgeGhosts<<<groups((size_t)e * kGhosts), kThreads>>>(data, stride(), nv, gas, e, dEdge + edgeStart[l], dInfo, dGhost);
    }
    GPU(cudaGetLastError());
}
template void Grid::fillGhosts<float>(float*, int, int) const;
template void Grid::fillGhosts<double>(double*, int, int) const;

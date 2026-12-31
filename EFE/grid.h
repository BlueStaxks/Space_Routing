#pragma once
// The mesh: space cut into cubes of 16 x 16 x 16 points. A cube is split into 8 cubes with points twice as close
// wherever detail is needed, so the points crowd around black holes and are far apart in empty space.
// Neighbouring cubes never differ by more than one level.
#include "tensor.h"
#include <cstdint>
#include <functional>
#include <unordered_map>
#include <unordered_set>
#include <vector>

constexpr int BN = 16;                       // points along a cube's edge
constexpr int NG = 3;                        // copies of the neighbours' points kept around it
constexpr int BP = BN + 2 * NG;
constexpr int BN3 = BN * BN * BN, BP3 = BP * BP * BP;
constexpr int SX = 1, SY = BP, SZ = BP * BP; // steps to the next point along x, y, z

// Index of the point (i, j, k) of a cube with its neighbour copies; -3 <= i, j, k < 19.
HD constexpr int at(int i, int j, int k) { return (i + NG) + BP * ((j + NG) + BP * (k + NG)); }
HD constexpr int direction(int dx, int dy, int dz) { return (dx + 1) + 3 * ((dy + 1) + 3 * (dz + 1)); }

struct BlockInfo {
    double x0[3];          // position of point (0, 0, 0)
    double dx;
    int edge;              // bits 0..5: the cube touches the world's edge at -x +x -y +y -z +z
    int nb[27];            // per direction: slot of the cube of the same size there; or one of these:
    static constexpr int kOutside = -1, kCoarser = -2, kFiner = -3;   // kFiner - n: entry n of the finer list
};

// At the world's edge: the slope along an axis (times the spacing), looking only inward if the edge is on that axis.
// s: the step along the axis; low, high: this point is the first or last of the world there.
template <class T> HD T edgeSlope(const T* c, int s, bool low, bool high) {
    const T f = c[0];
    if (low) return (T(18) * (c[s] - f) - T(9) * (c[2 * s] - f) + T(2) * (c[3 * s] - f)) * T(1.0 / 6);
    if (high) return (T(18) * (f - c[-s]) - T(9) * (f - c[-2 * s]) + T(2) * (f - c[-3 * s])) * T(1.0 / 6);
    return (T(8) * (c[s] - c[-s]) - (c[2 * s] - c[-2 * s])) * T(1.0 / 12);
}

// Which of the world's edges the point (i, j, k) of a cube lies on, as bits.
HD int edgesOf(const BlockInfo& b, int i, int j, int k) {
    if (!b.edge) return 0;
    return b.edge & ((i == 0 ? 1 : 0) | (i == BN - 1 ? 2 : 0) | (j == 0 ? 4 : 0) | (j == BN - 1 ? 8 : 0) | (k == 0 ? 16 : 0) | (k == BN - 1 ? 32 : 0));
}

struct BlockKey {
    int level, x, y, z;
    uint64_t pack() const { return ((uint64_t)level << 57) | ((uint64_t)x << 38) | ((uint64_t)y << 19) | (uint64_t)z; }
};
inline BlockKey parentOf(BlockKey b) { return { b.level - 1, b.x >> 1, b.y >> 1, b.z >> 1 }; }
inline BlockKey childOf(BlockKey b, int c) { return { b.level + 1, 2 * b.x + (c & 1), 2 * b.y + ((c >> 1) & 1), 2 * b.z + (c >> 2) }; }

struct FinePair { uint32_t to, from; };      // a point that is worked out from the coarser cube beside it

struct GridShape {
    double halfWidth = 256;                  // the world reaches from -halfWidth to +halfWidth
    int rootBlocks = 4;                      // cubes along the edge of the coarsest level
    int maxLevel = 8;                        // the finest level that may be used
    double spacing(int level) const { return 2 * halfWidth / (rootBlocks * BN) / (double)(1 << level); }
    // Of the first point, along each axis: half a step of the finest level aside, so that a thing at (0, 0, 0) never sits exactly on a point.
    double origin() const { return -halfWidth + 0.5 * spacing(maxLevel); }
};

// How fine a cube must be: called with its centre, half its edge, its level and whether it is split now.
using DetailRule = std::function<bool(const double centre[3], double half, int level, bool splitNow)>;

class Grid {
public:
    // gasAt: which variables are gas (from this one to the last); -1: none. gasG: G of its pressure law.
    Grid(const GridShape& shape, int variables, int maxBlocks, int gasAt = -1, double gasG = 2);
    ~Grid();
    Grid(const Grid&) = delete;
    Grid& operator=(const Grid&) = delete;

    // Makes the cubes the rule asks for. The first time they start empty; later their contents are carried over.
    // True if anything changed. tooMany (if given): set if there is no room for so many; then nothing changes.
    bool arrange(const DetailRule& split, bool* tooMany = nullptr);
    // Fills the copies around every cube: from equal cubes, finer ones, coarser ones, and beyond the world's edge.
    void fillGhosts() const { fillGhosts(U, variables, gasAt); }
    template <class T> void fillGhosts(T* data, int nv, int gasAt) const;
    template <class T> void fillGhosts(T* data, int nv) const { fillGhosts(data, nv, nv); }    // for other data on the same cubes, stride() apart

    int blockCount() const { return (int)active.size(); }
    size_t stride() const { return (size_t)maxBlocks * BP3; }      // from one variable to the next in U
    size_t changeStride() const { return (size_t)maxBlocks * BN3; }
    int finestLevel() const { return finest; }
    double finestSpacing() const { return shape.spacing(finest); }
    BlockKey keyAt(const double x[3], int level) const;            // of the cube of that level there, whether it exists or not
    // The slot of the cube at a place, or -1 outside the world. local: the place in units of the cube's points.
    int locate(const double x[3], double local[3]) const;

    const GridShape shape;
    const int variables, maxBlocks;
    const int gasAt;                         // the first variable that is gas; == variables if there is none
    const double gasG;
    std::vector<BlockKey> keys;              // by slot
    std::vector<BlockInfo> infos;            // by slot
    std::vector<int> active;                 // the slots in use, coarse ones first
    std::vector<int> fresh;                  // the slots that the last change of the mesh filled
    // On the GPU:
    real* U = nullptr;                       // U[v * stride() + slot * BP3 + at(i, j, k)]
    real* dU = nullptr;                      // its change, without neighbour copies: BN3 per cube
    real* rest = nullptr;                    // laid out like dU: what was too small to fit into U so far (see addTo in stencil.cuh)
    real* C = nullptr;                       // the gas's conserved numbers, laid out like dU. U shows its density, velocity and so on;
                                             // the gas's part of dU and rest belongs to C
    real* heat = nullptr;                    // two numbers that say how hot the gas can become (see flow.cu), laid out like dU
    int* dGas = nullptr;                     // the slots of the cubes with gas in them or right beside them
    int gasCubes = 0;
    BlockInfo* dInfo = nullptr;
    int* dActive = nullptr;
    int* dFiner = nullptr;                   // the cubes inside a neighbour that is split: 8 slots per entry (see BlockInfo)

private:
    std::unordered_map<uint64_t, int> slotOf;
    std::unordered_set<uint64_t> inner;      // cubes that are split
    std::vector<int> freeSlots;
    int finest = 0;
    double origin = 0;                       // position of the first point, along each axis
    int finerRoom = 0;
    FinePair* dPairs = nullptr;
    size_t pairRoom = 0;
    std::vector<size_t> pairStart;           // per level: where its points begin in dPairs
    std::vector<int> edgeStart;              // per level: the cubes at the world's edge
    int* dEdge = nullptr;
    int* dGhost = nullptr;                   // the points around a cube
    void connect();                          // works out who is beside whom
};

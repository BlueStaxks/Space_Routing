#pragma once
// Small helpers shared by the CPU and the GPU: symmetric 3x3 tensors as 6 numbers (xx xy xz yy yz zz).
#include <cmath>

#ifdef __CUDACC__
#define HD __host__ __device__ __forceinline__
#else
#define HD inline
#endif

// float runs about 64 times faster than double on a GeForce card. EFE_DOUBLE builds the slow reference version.
#ifdef EFE_DOUBLE
using real = double;
#else
using real = float;
#endif

constexpr double kPi = 3.14159265358979323846;

// Where the component (i, j) of a symmetric tensor is kept.
HD constexpr int sym(int i, int j) { return i + j + ((i > 0 && j > 0) ? 1 : 0); }

template <class T> HD T sq(T x) { return x * x; }

template <class T> HD T det3(const T m[6]) {
    return m[0] * (m[3] * m[5] - m[4] * m[4]) - m[1] * (m[1] * m[5] - m[4] * m[2]) + m[2] * (m[1] * m[4] - m[3] * m[2]);
}

// h^ij - delta^ij from e = h_ij - delta_ij, for det h = 1. Nothing of a tiny e is lost.
template <class T> HD void inverseDeviation(const T e[6], T i[6]) {
    i[0] = e[3] + e[5] + (e[3] * e[5] - e[4] * e[4]);
    i[1] = -e[1] + (e[2] * e[4] - e[1] * e[5]);
    i[2] = -e[2] + (e[1] * e[4] - e[2] * e[3]);
    i[3] = e[0] + e[5] + (e[0] * e[5] - e[2] * e[2]);
    i[4] = -e[4] + (e[1] * e[2] - e[0] * e[4]);
    i[5] = e[0] + e[3] + (e[0] * e[3] - e[1] * e[1]);
}

template <class T> HD void inverse3(const T m[6], T inv[6]) {
    const T c0 = m[3] * m[5] - m[4] * m[4], c1 = m[2] * m[4] - m[1] * m[5], c2 = m[1] * m[4] - m[2] * m[3];
    const T d = T(1) / (m[0] * c0 + m[1] * c1 + m[2] * c2);
    inv[0] = c0 * d;
    inv[1] = c1 * d;
    inv[2] = c2 * d;
    inv[3] = (m[0] * m[5] - m[2] * m[2]) * d;
    inv[4] = (m[1] * m[2] - m[0] * m[4]) * d;
    inv[5] = (m[0] * m[3] - m[1] * m[1]) * d;
}

// Sum over i and j of a^ij b_ij.
template <class T> HD T contract(const T a[6], const T b[6]) {
    return a[0] * b[0] + a[3] * b[3] + a[5] * b[5] + T(2) * (a[1] * b[1] + a[2] * b[2] + a[4] * b[4]);
}

// out_i = m_ij v_j
template <class T> HD void mul(const T m[6], const T v[3], T out[3]) {
    out[0] = m[0] * v[0] + m[1] * v[1] + m[2] * v[2];
    out[1] = m[1] * v[0] + m[3] * v[1] + m[4] * v[2];
    out[2] = m[2] * v[0] + m[4] * v[1] + m[5] * v[2];
}

template <class T> HD T dot3(const T a[3], const T b[3]) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

// m_ij a_i b_j
template <class T> HD T quad(const T m[6], const T a[3], const T b[3]) {
    T t[3];
    mul(m, b, t);
    return dot3(a, t);
}

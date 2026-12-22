#pragma once
// Small double3 helpers shared by host and device code.
#include <cuda_runtime.h>
#include <cmath>

#ifdef __CUDACC__
#define HD __host__ __device__
#else
#define HD
#endif

constexpr double kPi = 3.14159265358979323846;
constexpr double kDeg = 180.0 / kPi;   // degrees per radian

HD inline double3 operator+(double3 a, double3 b) { return make_double3(a.x + b.x, a.y + b.y, a.z + b.z); }
HD inline double3 operator-(double3 a, double3 b) { return make_double3(a.x - b.x, a.y - b.y, a.z - b.z); }
HD inline double3 operator-(double3 a) { return make_double3(-a.x, -a.y, -a.z); }
HD inline double3 operator*(double s, double3 a) { return make_double3(s * a.x, s * a.y, s * a.z); }
HD inline double3 operator*(double3 a, double s) { return make_double3(s * a.x, s * a.y, s * a.z); }
HD inline double3& operator+=(double3& a, double3 b) { a.x += b.x; a.y += b.y; a.z += b.z; return a; }
HD inline double3& operator-=(double3& a, double3 b) { a.x -= b.x; a.y -= b.y; a.z -= b.z; return a; }
HD inline double dot(double3 a, double3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
HD inline double3 cross(double3 a, double3 b) { return make_double3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x); }
HD inline double norm(double3 a) { return sqrt(dot(a, a)); }
HD inline double3 unit(double3 a) { return (1.0 / norm(a)) * a; }

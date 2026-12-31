#pragma once
// Every CUDA call goes through GPU(...): on an error the program says where and stops.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define GPU(call) gpuCheck((call), #call, __FILE__, __LINE__)
inline void gpuCheck(cudaError_t e, const char* what, const char* file, int line) {
    if (e == cudaSuccess) return;
    fprintf(stderr, "GPU error: %s\n  in %s\n  at %s:%d\n", cudaGetErrorString(e), what, file, line);
    exit(1);
}

template <class T> T* gpuNew(size_t n) { T* p = nullptr; GPU(cudaMalloc(&p, n * sizeof(T))); return p; }
template <class T> void gpuPut(T* to, const T* from, size_t n) { if (n) GPU(cudaMemcpy(to, from, n * sizeof(T), cudaMemcpyHostToDevice)); }
template <class T> void gpuPut(T* to, const std::vector<T>& from) { gpuPut(to, from.data(), from.size()); }
template <class T> void gpuGet(T* to, const T* from, size_t n) { if (n) GPU(cudaMemcpy(to, from, n * sizeof(T), cudaMemcpyDeviceToHost)); }

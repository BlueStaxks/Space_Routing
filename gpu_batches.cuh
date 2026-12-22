#pragma once
// Flying many paths on the GPU (for the .cu files): batches in which every SM gets the same number of
// warps, two of them queued at a time, so that the GPU does not wait for the CPU between batches.
#include "search.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <vector>

constexpr int kWarp = 32;   // threads per block: neighbouring paths run in lockstep, nothing else waits for them
inline int warps(int n) { return (n + kWarp - 1) / kWarp; }

// launch(first, count, out) starts the kernel for the paths first ... first + count - 1, one record each
// in out (device memory). take(first, count, records) gets the records of every batch, in order.
// One launch must stay well under the 2 s limit Windows puts on a GPU that also draws the desktop:
// warpsPerSm sets its size. Returns false after a CUDA error (printed).
template <class Launch, class Take>
bool flyBatches(const char* name, long long n, int warpsPerSm, const Launch& launch, const Take& take) {
    if (n <= 0) return true;
    int device = 0, sms = 1;
    cudaGetDevice(&device);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
    const int batch = (int)std::min<long long>(n, (long long)sms * warpsPerSm * kWarp);
    struct Slot { CrossingRecord *dev = nullptr, *host = nullptr; cudaEvent_t done = nullptr; long long first = 0; int count = 0; } slot[2];
    cudaError_t err = cudaSuccess;
    auto check = [&](cudaError_t e) { if (err == cudaSuccess) err = e; return err == cudaSuccess; };
    for (Slot& s : slot) {
        check(cudaMalloc(&s.dev, batch * sizeof(CrossingRecord)));
        check(cudaMallocHost(&s.host, batch * sizeof(CrossingRecord)));
        check(cudaEventCreateWithFlags(&s.done, cudaEventBlockingSync));
    }
    auto finish = [&](Slot& s) {
        if (s.count && check(cudaEventSynchronize(s.done))) take(s.first, s.count, (const CrossingRecord*)s.host);
        s.count = 0;
    };
    int k = 0;
    for (long long off = 0; off < n && err == cudaSuccess; off += batch, k ^= 1) {
        Slot& s = slot[k];
        finish(s);
        if (err != cudaSuccess) break;
        s.first = off; s.count = (int)std::min<long long>(batch, n - off);
        launch(s.first, s.count, s.dev);
        check(cudaGetLastError());
        check(cudaMemcpyAsync(s.host, s.dev, s.count * sizeof(CrossingRecord), cudaMemcpyDeviceToHost, 0));
        check(cudaEventRecord(s.done, 0));
        cudaEventQuery(s.done);   // hands the batch to the GPU now
    }
    finish(slot[k]); finish(slot[k ^ 1]);
    if (err != cudaSuccess) { printf("%s: CUDA error %s\n", name, cudaGetErrorString(err)); cudaDeviceSynchronize(); }
    for (Slot& s : slot) { cudaFree(s.dev); cudaFreeHost(s.host); if (s.done) cudaEventDestroy(s.done); }
    return err == cudaSuccess;
}

// A host array's copy on the GPU, for the lifetime of the object.
template <class T>
struct DeviceCopy {
    T* p = nullptr;
    DeviceCopy(const T* host, size_t n) { cudaMalloc(&p, n * sizeof(T)); cudaMemcpy(p, host, n * sizeof(T), cudaMemcpyHostToDevice); }
    DeviceCopy(const DeviceCopy&) = delete;
    DeviceCopy& operator=(const DeviceCopy&) = delete;
    ~DeviceCopy() { cudaFree(p); }
};

// Every step of a few paths, for the viewer: the device arrays a TraceSink writes to.
struct TraceBuffers {
    TraceSink sink;
    int n;
    TraceBuffers(int paths, int maxPts) : n(paths) {
        sink.maxPts = maxPts;
        cudaMalloc(&sink.pos, (size_t)n * maxPts * sizeof(double3)); cudaMalloc(&sink.t, (size_t)n * maxPts * sizeof(double));
        cudaMalloc(&sink.count, n * sizeof(int)); cudaMemset(sink.count, 0, n * sizeof(int));
    }
    TraceBuffers(const TraceBuffers&) = delete;
    TraceBuffers& operator=(const TraceBuffers&) = delete;
    ~TraceBuffers() { cudaFree(sink.pos); cudaFree(sink.t); cudaFree(sink.count); }
    // The sink of a launch that starts at path `first`.
    TraceSink from(long long first) const {
        TraceSink s = sink;
        s.pos += first * s.maxPts; s.t += first * s.maxPts; s.count += first;
        return s;
    }
    std::vector<TracedPath> paths() const {
        const size_t P = sink.maxPts;
        std::vector<double3> pos(n * P); std::vector<double> t(n * P); std::vector<int> count(n);
        cudaMemcpy(pos.data(), sink.pos, pos.size() * sizeof(double3), cudaMemcpyDeviceToHost);
        cudaMemcpy(t.data(), sink.t, t.size() * sizeof(double), cudaMemcpyDeviceToHost);
        cudaMemcpy(count.data(), sink.count, n * sizeof(int), cudaMemcpyDeviceToHost);
        std::vector<TracedPath> out(n);
        for (int i = 0; i < n; i++) {
            out[i].pos.assign(pos.begin() + i * P, pos.begin() + i * P + count[i]);
            out[i].t.assign(t.begin() + i * P, t.begin() + i * P + count[i]);
        }
        return out;
    }
};

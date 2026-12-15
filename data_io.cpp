#include "data_io.h"
#include "globals.h"
#include "ephemeris.h"
#include <vector>

#include <iostream>
#include <fstream>
#include <iomanip>
#include <sstream>

bool fileExists(const std::string& name) {
    std::ifstream f(name.c_str());
    return f.good();
}



void exportEphemeris(double3* d_history, int numBodies, int totalFrames, const char* filename) {
    std::cout << "Downloading 1 Week of Ephemeris Data from GPU..." << std::endl;

    // 1. Allocate CPU memory
    size_t bytes = numBodies * HISTORY_FRAMES * sizeof(double3);
    double3* h_history = new double3[numBodies * HISTORY_FRAMES];

    // 2. Copy from GPU
    cudaMemcpy(h_history, d_history, bytes, cudaMemcpyDeviceToHost);

    // 3. Unroll the circular buffer into a linear timeline (from frame 0 to totalFrames)
    // We assume the simulation started at totalSteps = 0 and ran linearly.
    size_t exportBytes = numBodies * totalFrames * sizeof(double3);
    double3* linearHistory = new double3[numBodies * totalFrames];

    for (int b = 0; b < numBodies; b++) {
        for (int f = 0; f < totalFrames; f++) {
            // If your simulation just started, the historyHead logic means 
            // frame 'f' is actually at index 'f' in the buffer.
            linearHistory[b * totalFrames + f] = h_history[b * HISTORY_FRAMES + f];
        }
    }

    // 4. Write to Binary File
    std::ofstream outFile(filename, std::ios::out | std::ios::binary);
    if (outFile.is_open()) {
        // Write a small header: NumBodies, TotalFrames
        outFile.write(reinterpret_cast<char*>(&numBodies), sizeof(int));
        outFile.write(reinterpret_cast<char*>(&totalFrames), sizeof(int));
        // Write the data
        outFile.write(reinterpret_cast<char*>(linearHistory), exportBytes);
        outFile.close();
        std::cout << "Ephemeris saved to " << filename << " (" << exportBytes / 1024 / 1024 << " MB)\n";
    }

    delete[] h_history;
    delete[] linearHistory;
}

void loadShipTrajectory(const std::string& filename, GPUResources& res, NavState& s) {
    std::ifstream inFile(filename, std::ios::in | std::ios::binary);
    if (!inFile.is_open()) {
        printf("ERROR: Could not find %s\n", filename.c_str());
        return;
    }

    int fileFrames;
    inFile.read(reinterpret_cast<char*>(&fileFrames), sizeof(int));

    // Allocate CPU memory and read from disk
    size_t bytes = fileFrames * sizeof(double3);
    double3* h_shipHistory = new double3[fileFrames];
    inFile.read(reinterpret_cast<char*>(h_shipHistory), bytes);
    inFile.close();

    // Ensure GPU memory exists, then copy to GPU
    if (res.d_shipHistory == nullptr) {
        cudaMalloc(&res.d_shipHistory, bytes);
    }
    cudaMemcpy(res.d_shipHistory, h_shipHistory, bytes, cudaMemcpyHostToDevice);
    delete[] h_shipHistory;

    // Trick the navigation computer into thinking it already finished a search
    s.searchComplete = true;

    printf("SUCCESS: Loaded Ship Trajectory from disk.\n");
}

void exportShipTrajectory(double3* d_shipHistory, int totalFrames, const std::string& filename) {
    if (d_shipHistory == nullptr) {
        printf("ERROR: No ship trajectory to save!\n");
        return;
    }
    printf("Saving Ship Trajectory to %s...\n", filename.c_str());

    // Allocate CPU memory and copy from GPU
    size_t bytes = totalFrames * sizeof(double3);
    double3* h_shipHistory = new double3[totalFrames];
    cudaMemcpy(h_shipHistory, d_shipHistory, bytes, cudaMemcpyDeviceToHost);

    // Write to Binary File
    std::ofstream outFile(filename, std::ios::out | std::ios::binary);
    if (outFile.is_open()) {
        outFile.write(reinterpret_cast<char*>(&totalFrames), sizeof(int));
        outFile.write(reinterpret_cast<char*>(h_shipHistory), bytes);
        outFile.close();
        printf("Ship Trajectory saved successfully (%.2f MB).\n", (float)bytes / 1024.0f / 1024.0f);
    }
    delete[] h_shipHistory;
}

// Loads the whole ephemeris into d_history (body-major, res.historyFrames per body). The buffer is
// reallocated to the file's length, so any length loads, or fails with a message (never overruns).
bool loadAndUnpackEphemeris(const std::string& filename, GPUResources& res, NavState& s) {
    std::ifstream inFile(filename, std::ios::in | std::ios::binary);
    if (!inFile.is_open()) { printf("Could not open %s\n", filename.c_str()); return false; }
    EphHeader hd;
    if (!readEphemerisHeader(inFile, filename, hd)) return false;
    size_t count = (size_t)hd.numBodies * hd.numFrames;
    std::vector<double3> packed;
    try { packed.resize(count); } catch (...) { printf("%s: not enough memory for %zu MB\n", filename.c_str(), count * sizeof(double3) >> 20); return false; }
    inFile.read(reinterpret_cast<char*>(packed.data()), count * sizeof(double3));
    if (!inFile) { printf("%s: file is truncated\n", filename.c_str()); return false; }
    if (res.historyFrames != hd.numFrames) {
        cudaFree(res.d_history);
        res.d_history = nullptr;
        if (cudaMalloc(&res.d_history, count * sizeof(double3)) != cudaSuccess) {
            printf("%s: the GPU has no room for %zu MB of body positions\n", filename.c_str(), count * sizeof(double3) >> 20);
            res.historyFrames = 0;
            return false;
        }
        res.historyFrames = hd.numFrames;
    }
    cudaMemcpy(res.d_history, packed.data(), count * sizeof(double3), cudaMemcpyHostToDevice);
    s.ephemerisFrames = hd.numFrames;
    s.dt = hd.dt;
    printf("Loaded %d frames of %g s (%.2f days, %zu MB) into the GPU.\n", hd.numFrames, hd.dt,
           (hd.numFrames - 1) * hd.dt / 86400.0, count * sizeof(double3) >> 20);
    return true;
}

#include "data_io.h"
#include "globals.h"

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

void exportSurvivors(GPUResources& res, const std::string& filename) {
    int totalFound = 0;
    // 1. Fetch the actual atomic counter from the GPU
    cudaMemcpy(&totalFound, res.d_survivorCount, sizeof(int), cudaMemcpyDeviceToHost);

    if (totalFound <= 0) {
        printf("ERROR: No survivors found to save!\n");
        return;
    }

    // 2. Determine exactly how many we can save based on our buffer capacity
    int countToSave = (totalFound > SURVIVOR_CAP) ? SURVIVOR_CAP : totalFound;

    if (totalFound > SURVIVOR_CAP) {
        printf("WARNING: Found %d survivors, but buffer is capped at %d. Saving first %d.\n",
            totalFound, SURVIVOR_CAP, SURVIVOR_CAP);
    }

    printf("Saving %d survivors to %s...\n", countToSave, filename.c_str());

    // 3. Allocate temporary host memory for the transfer
    double* h_pitch = new double[countToSave];
    double* h_yaw = new double[countToSave];

    // 4. Copy the valid data back from the GPU
    // We only copy 'countToSave' entries to avoid out-of-bounds reads
    cudaMemcpy(h_pitch, res.d_survivorPitch, countToSave * sizeof(double), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_yaw, res.d_survivorYaw, countToSave * sizeof(double), cudaMemcpyDeviceToHost);

    // 5. Write to Binary File
    std::ofstream outFile(filename, std::ios::out | std::ios::binary);
    if (outFile.is_open()) {
        // Write the count first so the loader knows how much to read
        outFile.write(reinterpret_cast<char*>(&countToSave), sizeof(int));

        // Write the data arrays
        outFile.write(reinterpret_cast<char*>(h_pitch), countToSave * sizeof(double));
        outFile.write(reinterpret_cast<char*>(h_yaw), countToSave * sizeof(double));

        outFile.close();
        printf("SUCCESS: Phase 1 Survivors saved successfully.\n");
    }
    else {
        printf("CRITICAL ERROR: Could not open %s for writing!\n", filename.c_str());
    }

    // 6. Free temporary host memory
    delete[] h_pitch;
    delete[] h_yaw;
}

void loadSurvivors(const std::string& filename, GPUResources& res, NavState& state) {
    std::ifstream inFile(filename, std::ios::in | std::ios::binary);
    if (inFile.is_open()) {
        int count = 0;
        inFile.read(reinterpret_cast<char*>(&count), sizeof(int));

        // --- NEW: Save the count to our global state ---
        state.survivorCount = count;

        printf("Loaded %d survivors from %s\n", count, filename.c_str());

        // Allocate host memory
        double* h_pitch = new double[count];
        double* h_yaw = new double[count];

        // Read data
        inFile.read(reinterpret_cast<char*>(h_pitch), count * sizeof(double));
        inFile.read(reinterpret_cast<char*>(h_yaw), count * sizeof(double));

        // Copy to GPU
        cudaMemcpy(res.d_survivorCount, &count, sizeof(int), cudaMemcpyHostToDevice);
        cudaMemcpy(res.d_survivorPitch, h_pitch, count * sizeof(double), cudaMemcpyHostToDevice);
        cudaMemcpy(res.d_survivorYaw, h_yaw, count * sizeof(double), cudaMemcpyHostToDevice);

        delete[] h_pitch; delete[] h_yaw;
        inFile.close();
    }
    else {
        printf("ERROR: Could not load %s\n", filename.c_str());
    }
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
    s.currentSearchBatch = TOTAL_SIMS;
    s.bestId = 999; // Arbitrary ID so the camera target logic works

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

void loadAndUnpackEphemeris(const std::string& filename, GPUResources& res, NavState& s) {
    std::ifstream inFile(filename, std::ios::in | std::ios::binary);

    if (!inFile.is_open()) {
        printf("CRITICAL ERROR: Could not find %s! Run in normal mode first.\n", filename.c_str());
        exit(-1); // Or handle more gracefully
    }

    int fileBodies, fileFrames;
    inFile.read(reinterpret_cast<char*>(&fileBodies), sizeof(int));
    inFile.read(reinterpret_cast<char*>(&fileFrames), sizeof(int));

    // Update the NavState so the rest of the app knows how long the playback is
    s.ephemerisFrames = fileFrames;

    // 1. Read the raw, packed data from disk
    size_t dataBytes = fileBodies * fileFrames * sizeof(double3);
    double3* h_packed = new double3[fileBodies * fileFrames];
    inFile.read(reinterpret_cast<char*>(h_packed), dataBytes);
    inFile.close();

    // 2. Prepare a temporary CPU buffer for the padded layout (stride = HISTORY_FRAMES)
    // HISTORY_FRAMES is likely your global 100,000 constant
    size_t unpackedSize = NUM_BODIES * HISTORY_FRAMES * sizeof(double3);
    double3* h_unpacked = new double3[NUM_BODIES * HISTORY_FRAMES];
    memset(h_unpacked, 0, unpackedSize);

    // 3. Perform the stride mapping (The Unpacking)
    for (int b = 0; b < fileBodies; b++) {
        for (int f = 0; f < fileFrames; f++) {
            // Source index (Packed): Body * FileLength + currentFrame
            // Dest index (Padded): Body * HISTORY_FRAMES + currentFrame
            h_unpacked[b * HISTORY_FRAMES + f] = h_packed[b * fileFrames + f];
        }
    }

    // 4. Send the unpacked data to the GPU History buffer
    cudaMemcpy(res.d_history, h_unpacked, unpackedSize, cudaMemcpyHostToDevice);

    // Cleanup
    delete[] h_packed;
    delete[] h_unpacked;

    printf("SUCCESS: Loaded %d frames into GPU padded buffer.\n", fileFrames);
}
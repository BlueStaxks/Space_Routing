#pragma once

#include <thread>
#include <string>
#include <atomic>
#include <GL/glew.h>
#include <GLFW/glfw3.h>
#include <cuda_runtime.h>
#include <vector_types.h>

struct NavState {
    // --- Application & UI State ---
    GLFWwindow* window;
    bool isNavMode = true;
    bool headless = false;          // --headless: no window, no OpenGL
    std::string outDir;             // prefix for search outputs ("" = project folder, as before)

    // --- Time & Playback Controls ---
    double dt = 10.0;
    int stepsPerFrame = 50;
    int ephemerisFrames = 60480;
    double playbackFrame = 0.0;
    double playbackSpeed = 10.0;

    // --- Rendering & Camera State ---
    int focusCameraID = 3;
    int trailFocusID = 3;
    int trailCounter = 0;
    int trailHead = 0;
    int validTrailPoints = 0;
    int lastRenderedBatch = 0;

    // --- File I/O State ---
    bool hasExported = false;
    bool hasSavedShip = false;
    bool hasLoadedShip = false;
    bool playbackSavedMode = false;

    // --- Threading Management ---
    std::thread physThread;
    std::thread searchThread;
    std::thread phase2Thread;

    // --- Global Search State ---
    std::atomic<bool> searchComplete{ false };
    std::atomic<int> currentSearchBatch{ 0 };
    std::atomic<double> globalBestFitness{ 1e12 };

    // --- Phase 1 (TLI Search) State ---
    bool isSearchingPhase1 = false;
    bool phase1Complete = false;
    int survivorCount = 0;
    int legacyTotalSims = 500 * 500;  // Phase 1 grid: N*N threads per pass (--grid N)
    int coarseSurvivorCount = 0;    // Phase 1A intersectors (for --bench)
    double coarseSeconds = 0.0;     // Phase 1A wall time (for --bench)
    double fineSeconds = 0.0;       // Phase 1B wall time (for --bench)

    // --- Phase 2 (LOI Search) State ---
    bool isSearchingPhase2 = false;
    bool phase2Complete = false;

    // --- Ship Initialization Parameters ---
    double engineAccel = 0.0000105;
    double3 initialPos;
    double3 initialVel;
    double3 planeU;
    double3 planeV;

    // --- Winning Trajectory Results ---
    int bestId = -1;
    double bestPitch = 0;
    double bestYaw = 0;
    int bestFlipFrame = 0;
    int bestBurnFrame = -1;
    double bestBurnDirPitch = 0;
    double bestBurnDirYaw = 0;
};

struct GPUResources {
    // ==========================================
    // 1. DEVICE MEMORY (CUDA)
    // ==========================================

    // --- Physics & Planetary Data ---
    double* d_mass = nullptr;
    double* d_radius = nullptr;
    double3* d_pos = nullptr;
    double3* d_vel = nullptr;
    double3* d_spin = nullptr;
    double3* d_history = nullptr;

    // --- Swarm & Ship History ---
    double3* d_swarmHistory = nullptr;
    double3* d_shipHistory = nullptr;

    // --- Phase 1 (TLI) Output Buffers ---
    int* d_survivorCount = nullptr;
    double* d_survivorPitch = nullptr;
    double* d_survivorYaw = nullptr;

    // --- Phase 2 (LOI) Output Buffers ---
    double* d_bestMissDist = nullptr;
    double* d_bestPitch = nullptr;
    double* d_bestYaw = nullptr;
    int* d_bestFrames = nullptr;
    int* d_bestFlipFrame = nullptr;
    int* d_bestBurnFrame = nullptr;
    double* d_bestBurnDirPitch = nullptr;
    double* d_bestBurnDirYaw = nullptr;

    // ==========================================
    // 2. HOST GRAPHICS OBJECTS (OPENGL)
    // ==========================================

    // --- Vertex Array Objects (VAO) ---
    GLuint VAO = 0;
    GLuint trailVAO = 0;
    GLuint shipVAO = 0;
    GLuint shipTrailVAO = 0;
    GLuint swarmVAO = 0;

    // --- Vertex Buffer Objects (VBO) ---
    GLuint VBO = 0;
    GLuint trailVBO = 0;
    GLuint shipVBO = 0;
    GLuint shipTrailVBO = 0;
    GLuint swarmVBO = 0;

    // ==========================================
    // 3. GRAPHICS INTEROP (CUDA <-> OPENGL)
    // ==========================================

    cudaGraphicsResource* cudaVboResource = nullptr;
    cudaGraphicsResource* cudaTrailVboResource = nullptr;
    cudaGraphicsResource* cudaShipTrailVboResource = nullptr;
    cudaGraphicsResource* cudaSwarmVboResource = nullptr;
    cudaGraphicsResource* cudaShipVboResource = nullptr;
};
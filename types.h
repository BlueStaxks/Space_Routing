#pragma once

#include <thread>
#include <string>
#include <atomic>
#include <vector>
#include <GL/glew.h>
#include <GLFW/glfw3.h>
#include <cuda_runtime.h>
#include <vector_types.h>
#include "config.h"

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
    double playbackSpeed = 5000.0;   // multiple of real time (simulated seconds per wall-clock second)
    double speedBeforeRealTime = 5000.0;   // R toggles between 1x and this
    bool paused = false;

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

    // --- Global Search State ---
    std::atomic<bool> searchComplete{ false };
    std::atomic<int> currentSearchBatch{ 0 };

    // --- Route search display ---
    int swarmPathCount = 0;          // paths currently in the swarm VBO
    int burnPathFirst = -1;          // paths from here on are engine burns, drawn on top of the bodies
    int routePathFirst = -1;         // first path that is the route (the ones before are swarm paths)
    float trailAnchorLo[3] = { 0, 0, 0 };   // rounding remainder of the anchor position (two-float paths)
    // Interplanetary trip: the frame paths and trails are drawn in. V cycles 0 auto (the body the camera
    // follows; following the ship, the body whose sphere of influence it is in, else the Sun), 1 Sun,
    // 2 Earth, 3 target. A change glides over 1.5 s: paths are drawn at
    // anchor + pos + glideK * (delta + glideNow), glideK going from 1 to 0.
    int frameMode = 0;
    int glidePrev = -1;               // the frame being left (-1: none)
    double glideStart = -1;           // wall time the glide began
    float glideK = 0;                 // 1 - glide progress (0: no glide)
    float glideNow[3] = { 0, 0, 0 };  // previous anchor minus current anchor, now
    float fadeR[2] = { 0, 0 };        // swarm fade radius around the previous / current anchor, Mm (0: none)
    float shipMarkerMm = 0.03f;      // drawn ship marker radius (Mm); shrinks when the camera follows it closely
    bool lightDelay = false;         // L: draw bodies where they appear (light travel time) instead of geometric
    int fineFirst = -1, fineEnd = -1;  // fine-tune paths in the path VBO: [fineFirst, fineEnd)
    bool showFine = true;            // F: fine-tune paths on / off
    int swarmMode = 0;               // H cycles: 0 dim (default), 1 hidden, 2 full brightness
    int swarmCounts[512] = {};       // points per path


    // --- Mission constants ---
    MissionConfig cfg;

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
    int historyFrames = 100000;           // (HISTORY_FRAMES) frames per body in d_history (nav mode: the ephemeris length)

    // --- Ship History ---
    double3* d_shipHistory = nullptr;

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
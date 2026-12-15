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
    // Interplanetary trip: how paths are drawn. V cycles 0 persistent (each point in the frame of the
    // body whose sphere of influence it is in at its own time, attached to that body now: departure
    // with Earth, arrival with the target, the cruise around the Sun; never changes), 1 Sun, 2 Earth,
    // 3 target. A change glides over 1.5 s.
    // Path vertices name an anchor slot (0 Sun, 1 Earth, 2 target); the shader draws a vertex at
    // anchor[slot] + pos, and while gliding adds glideK * (delta + anchor[prevSlot] - anchor[slot]).
    int frameMode = 0;
    int drawKey = -100;               // what the path VBO is built for: body id, -2 persistent, -100 none
    int glidePrev = -100;             // the key being left (-100: no glide)
    double glideStart = -1;           // wall time the glide began
    float glideK = 0;                 // 1 - glide progress (0: no glide)
    float anchorHi[9] = {}, anchorLo[9] = {};   // slot anchors relative to the camera target (two floats)
    float fadeCur[3] = {}, fadePrev[3] = {};    // per slot: swarm fade radius, Mm (0: none)
    std::vector<int> pieceFirst, pieceCount;    // drawn line strips (a path splits where it changes frame)
    int pathPieces[512][2] = {};                // per path: [first, end) into the piece lists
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
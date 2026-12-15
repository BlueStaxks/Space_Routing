#include "globals.h"
#include "types.h"
#include "legacy_phase1.cuh"
#include "nbody.cuh"
#include "viz_kernels.cuh"
#include "solar_system_data.h"
#include "app.h"
#include "renderer.h"
#include "data_io.h"
#include "headless.h"

#include <sstream>
#include <filesystem>
#include <iomanip>

float camDistance = 40000.0f; // Zoomed WAY out to see the inner solar system
float camYaw = 0.0f;
float camPitch = 0.5f;
glm::vec3 camTarget = glm::vec3(0.0f, 0.0f, 0.0f);
float lastX = 512, lastY = 384;
bool firstMouse = true;

void mouse_callback(GLFWwindow* window, double xpos, double ypos) {
    if (firstMouse) { lastX = xpos; lastY = ypos; firstMouse = false; }
    float xoffset = xpos - lastX;
    float yoffset = lastY - ypos;
    lastX = xpos; lastY = ypos;

    float sensitivity = 0.005f;
    camYaw -= xoffset * sensitivity;
    camPitch += yoffset * sensitivity;

    if (camPitch > 1.5f) camPitch = 1.5f;
    if (camPitch < -1.5f) camPitch = -1.5f;
}

void scroll_callback(GLFWwindow* window, double xoffset, double yoffset) {
    // Dynamic zoom speed: fast when far, slow when near
    float zoomSpeed = camDistance * 0.1f;
    camDistance -= yoffset * zoomSpeed;

    if (camDistance < 10.0f) camDistance = 10.0f;
    if (camDistance > 10000000.0f) camDistance = 10000000.0f;
}

void handleInputs(GLFWwindow* window, NavState& s, GPUResources& res) {
    if (glfwGetKey(window, GLFW_KEY_ESCAPE) == GLFW_PRESS) glfwSetWindowShouldClose(window, true);

    // Camera Focus
    if (glfwGetKey(window, GLFW_KEY_E) == GLFW_PRESS) s.focusCameraID = 3;  // Earth
    if (glfwGetKey(window, GLFW_KEY_M) == GLFW_PRESS) s.focusCameraID = 9;  // Moon
    if (glfwGetKey(window, GLFW_KEY_S) == GLFW_PRESS) s.focusCameraID = 99; // Ship

    // Trail Focus
    if (glfwGetKey(window, GLFW_KEY_T) == GLFW_PRESS && s.trailFocusID != 3) {
        s.trailFocusID = 3;
        s.validTrailPoints = 0;
        s.trailHead = 0;
    }
    if (glfwGetKey(window, GLFW_KEY_Y) == GLFW_PRESS && s.trailFocusID != 0) {
        s.trailFocusID = 0;
        s.validTrailPoints = 0;
        s.trailHead = 0;
    }

    // Phase Execution Triggers
    if (glfwGetKey(window, GLFW_KEY_1) == GLFW_PRESS) {
        if (!s.isSearchingPhase1 && !s.phase1Complete) {
            s.isSearchingPhase1 = true; // Set pre-emptively
            s.searchThread = std::thread(searchWorkerPhase1, &s, &res, s.dt);
        }
    }

    // Speed
    if (glfwGetKey(window, GLFW_KEY_RIGHT_BRACKET) == GLFW_PRESS) s.playbackSpeed += 0.005;
    if (glfwGetKey(window, GLFW_KEY_LEFT_BRACKET) == GLFW_PRESS)  s.playbackSpeed -= 0.005;
    s.playbackSpeed = std::max(0.001, std::min(50.0, s.playbackSpeed));
}

void checkAutoSave(GPUResources& res, NavState& s) {
    if (s.hasExported) return;

    double currentSimSeconds = (double)totalSteps.load() * 10.0; // Using dt=10
    const double SECONDS_IN_WEEK = 604800.0;

    if (currentSimSeconds >= SECONDS_IN_WEEK) {
        printf("\n--- AUTO-SAVE: 1 WEEK COMPLETE ---\n");
        // Never overwrite the recorded ephemeris.bin; live runs save beside it in out/.
        std::filesystem::create_directories("out");
        exportEphemeris(res.d_history, NUM_BODIES, 60480, "out/ephemeris_live.bin");
        s.hasExported = true;
    }
}


// Ship start state and the Earth-Moon plane basis from the loaded ephemeris.
void computeNavStart(GPUResources& res, NavState& s) {
    double3 earthStartPos, earthStartVel, earthNextPos;
    cudaMemcpy(&earthStartPos, &res.d_history[3 * HISTORY_FRAMES + 0], sizeof(double3), cudaMemcpyDeviceToHost);
    cudaMemcpy(&earthNextPos, &res.d_history[3 * HISTORY_FRAMES + 1], sizeof(double3), cudaMemcpyDeviceToHost);

    earthStartVel.x = (earthNextPos.x - earthStartPos.x) / s.dt;
    earthStartVel.y = (earthNextPos.y - earthStartPos.y) / s.dt;
    earthStartVel.z = (earthNextPos.z - earthStartPos.z) / s.dt;

    s.initialPos = make_double3(earthStartPos.x, earthStartPos.y, earthStartPos.z);
    s.initialVel = make_double3(earthStartVel.x, earthStartVel.y, earthStartVel.z);

    // --- ADD THIS BLOCK HERE: Calculate Orbital Basis BEFORE generating the swarm ---
    int leadFrame = 25920;
    if (leadFrame >= s.ephemerisFrames) leadFrame = s.ephemerisFrames - 1;
    double3 moonStart, earthFuture, moonFuture;
    cudaMemcpy(&moonStart, &res.d_history[9 * HISTORY_FRAMES + 0], sizeof(double3), cudaMemcpyDeviceToHost);
    cudaMemcpy(&earthFuture, &res.d_history[3 * HISTORY_FRAMES + leadFrame], sizeof(double3), cudaMemcpyDeviceToHost);
    cudaMemcpy(&moonFuture, &res.d_history[9 * HISTORY_FRAMES + leadFrame], sizeof(double3), cudaMemcpyDeviceToHost);

    double3 r1 = make_double3(moonStart.x - earthStartPos.x, moonStart.y - earthStartPos.y, moonStart.z - earthStartPos.z);
    double3 r2 = make_double3(moonFuture.x - earthFuture.x, moonFuture.y - earthFuture.y, moonFuture.z - earthFuture.z);

    double3 n = make_double3(r1.y * r2.z - r1.z * r2.y, r1.z * r2.x - r1.x * r2.z, r1.x * r2.y - r1.y * r2.x);
    double n_mag = sqrt(n.x * n.x + n.y * n.y + n.z * n.z);
    n.x /= n_mag; n.y /= n_mag; n.z /= n_mag;

    double r1_mag = sqrt(r1.x * r1.x + r1.y * r1.y + r1.z * r1.z);
    s.planeU = make_double3(r1.x / r1_mag, r1.y / r1_mag, r1.z / r1_mag);
    s.planeV = make_double3(
        n.y * s.planeU.z - n.z * s.planeU.y,
        n.z * s.planeU.x - n.x * s.planeU.z,
        n.x * s.planeU.y - n.y * s.planeU.x
    );
}

// --------------------------------------------------------
// WINDOWED APPLICATION
// --------------------------------------------------------
int runWindowed(const CliOptions& cli) {
    glfwInit();
    GLFWwindow* window = glfwCreateWindow(4 * 600, 3 * 600, "Full Solar System Orbit", NULL, NULL);
    glfwMakeContextCurrent(window);
    glfwSetCursorPosCallback(window, mouse_callback);
    glfwSetScrollCallback(window, scroll_callback);
    glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_DISABLED);

    glewExperimental = GL_TRUE;
    glewInit();

    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_LEQUAL);
    glEnable(GL_PROGRAM_POINT_SIZE);

    // --- 1. PLANET SHADERS ---
    GLuint shaderProgram, trailShaderProgram;
    initShaders(shaderProgram, trailShaderProgram);

    double h_mass[NUM_BODIES], h_radius[NUM_BODIES];
    double3 h_spin[NUM_BODIES], h_pos[NUM_BODIES], h_vel[NUM_BODIES];
    initSolarSystem(h_mass, h_radius, h_spin, h_pos, h_vel);

    // 1. Instantiate state and resource containers
    NavState navState;
    GPUResources resources;
    navState.window = window; // Store it here!

    // 2. Global Physics Memory Allocation
    cudaMalloc(&resources.d_mass, NUM_BODIES * sizeof(double));
    cudaMalloc(&resources.d_radius, NUM_BODIES * sizeof(double));
    cudaMalloc(&resources.d_pos, NUM_BODIES * sizeof(double3));
    cudaMalloc(&resources.d_vel, NUM_BODIES * sizeof(double3));
    cudaMalloc(&resources.d_history, NUM_BODIES * HISTORY_FRAMES * sizeof(double3));
    cudaMalloc(&resources.d_spin, NUM_BODIES * sizeof(double3));

    cudaMemcpy(resources.d_mass, h_mass, NUM_BODIES * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(resources.d_radius, h_radius, NUM_BODIES * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(resources.d_pos, h_pos, NUM_BODIES * sizeof(double3), cudaMemcpyHostToDevice);
    cudaMemcpy(resources.d_vel, h_vel, NUM_BODIES * sizeof(double3), cudaMemcpyHostToDevice);
    cudaMemcpy(resources.d_spin, h_spin, NUM_BODIES * sizeof(double3), cudaMemcpyHostToDevice);

    // 3. OpenGL Buffer Allocation & CUDA Interop
    setupOpenGLBuffers(resources);

    // 4. Navigation Search Memory Allocation
    initNavBuffers(resources, TOTAL_SIMS, SWARM_SIZE, navState.ephemerisFrames);

    // 5. Mode-Specific Setup
    if (navState.isNavMode) {
        printf("--- NAV COMPUTER: INITIALIZING ---\n");
        loadAndUnpackEphemeris("ephemeris.bin", resources, navState);

        computeNavStart(resources, navState);
        camDistance = 1000.0f;

        if (fileExists("ship_trajectory.bin")) {
            printf("\n--- FOUND EXISTING PHASE 2 DATA. AUTO-LOADING PLAYBACK ---\n");
            loadShipTrajectory("ship_trajectory.bin", resources, navState);
            navState.focusCameraID = 99;
            navState.trailFocusID = 3;
            navState.playbackSavedMode = true;
            navState.hasSavedShip = true;
        }
        else if (fileExists("phase1_survivors.bin")) {
            printf("\n--- FOUND EXISTING PHASE 1 DATA. AUTO-LOADING SURVIVORS ---\n");
            loadSurvivors("phase1_survivors.bin", resources, navState);

            navState.phase1Complete = true;

            // --- GENERATE THE SURVIVOR PREVIEW ---
            launchSurvivorPreview(resources, navState);

            // --- Push paths to OpenGL VBO securely via CUDA ---
            launchSwarmVboUpdate(resources, navState);

            navState.validTrailPoints = 0;
            navState.trailHead = 0;
        }
        else {
            printf("\n--- READY FOR PHASE 1. Press '1' to begin TLI Search. ---\n");
        }
    }
    else {
        printf("--- STARTING LIVE PHYSICS MODE ---\n");
        navState.physThread = std::thread(physicsWorker,
            resources.d_pos, resources.d_vel, resources.d_mass, resources.d_spin,
            resources.d_history, NUM_BODIES, navState.dt, navState.stepsPerFrame
        );
    }

    // -------------------------------------------------------------------------------------------
    // --- MAIN RENDER LOOP ---
    // -------------------------------------------------------------------------------------------
    bool hasExported = false;
    const double SECONDS_IN_WEEK = 7.0 * 24.0 * 60.0 * 60.0;
    int focusCameraID = 3;
    double lastFrameTime = glfwGetTime();

    glm::vec3 cachedCamTarget(0.0f);
    glm::vec3 cachedTrailAnchor(0.0f);
    bool firstFrame = true;

    while (!glfwWindowShouldClose(window)) {
        handleInputs(window, navState, resources);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

        if (!navState.isNavMode) checkAutoSave(resources, navState);

        if (glfwGetKey(window, GLFW_KEY_O) == GLFW_PRESS && navState.searchComplete && !navState.hasSavedShip) {
            exportShipTrajectory(resources.d_shipHistory, navState.ephemerisFrames, "ship_trajectory.bin");
            navState.hasSavedShip = true;
        }

        if (glfwGetKey(window, GLFW_KEY_I) == GLFW_PRESS && !navState.searchComplete && !navState.hasLoadedShip) {
            loadShipTrajectory("ship_trajectory.bin", resources, navState);
            navState.hasLoadedShip = true;
        }

        double currentFrameTime = glfwGetTime();
        double deltaTime = currentFrameTime - lastFrameTime;
        lastFrameTime = currentFrameTime;

        if (!navState.isNavMode && sharedHistoryHead.load() == 0) {
            glfwSwapBuffers(window);
            glfwPollEvents();
            continue;
        }

        int renderFrame = 0;
        bool isPreviewingPhase1 = navState.phase1Complete;

        if (navState.isNavMode) {
            renderFrame = (int)navState.playbackFrame;

            if (navState.searchComplete || isPreviewingPhase1) {
                navState.playbackFrame += (navState.playbackSpeed * 60.0) * deltaTime;
                if (navState.playbackFrame >= navState.ephemerisFrames)
                    navState.playbackFrame = 0;
            }
        }
        else {
            renderFrame = (sharedHistoryHead.load() - 1 + HISTORY_FRAMES) % HISTORY_FRAMES;
        }

        if (navState.isNavMode && (navState.searchComplete || isPreviewingPhase1)) {
            std::stringstream ss;
            std::string status = isPreviewingPhase1 ? "[PHASE 1 PREVIEW]" : "[SEARCH COMPLETE]";
            ss << "NAV COMPUTER " << status << " | Frame: " << (int)navState.playbackFrame
                << " | Speed: " << std::fixed << std::setprecision(3) << navState.playbackSpeed << "x";
            glfwSetWindowTitle(window, ss.str().c_str());
        }

        if (navState.isNavMode && !navState.playbackSavedMode) {
            int currentBatch = navState.currentSearchBatch.load();

            if (currentBatch > navState.lastRenderedBatch) {
                if (navState.isSearchingPhase1 && currentBatch <= TOTAL_SIMS) {
                    launchSwarmVboUpdate(resources, navState);
                }

                int maxSims = TOTAL_SIMS;

                std::stringstream ss;
                ss << "NAV COMPUTER | SEARCHING: " << (int)((float)currentBatch * 100.0f / maxSims) << "%";
                glfwSetWindowTitle(window, ss.str().c_str());

                navState.lastRenderedBatch = currentBatch;
            }
        }

        // --- Task 3, 5, 6 Setup: GPU BYPASS LOGIC ---
        bool shouldUpdateGPU = !navState.isNavMode || navState.searchComplete || isPreviewingPhase1 || firstFrame;

        if (shouldUpdateGPU) {
            double3 h_targetPos;
            int actualTargetID = navState.focusCameraID;

            if (actualTargetID == 99 && (!navState.searchComplete || resources.d_shipHistory == nullptr)) {
                actualTargetID = 3;
            }

            if (actualTargetID == 99) {
                cudaMemcpy(&h_targetPos, &resources.d_shipHistory[renderFrame], sizeof(double3), cudaMemcpyDeviceToHost);
            }
            else {
                cudaMemcpy(&h_targetPos, &resources.d_history[actualTargetID * HISTORY_FRAMES + renderFrame], sizeof(double3), cudaMemcpyDeviceToHost);
            }
            cachedCamTarget = glm::vec3((float)h_targetPos.x, (float)h_targetPos.y, (float)h_targetPos.z);

            double3 camPosCUDA = make_double3(cachedCamTarget.x, cachedCamTarget.y, cachedCamTarget.z);
            updateVisualBuffers(resources, navState, renderFrame, navState.dt, camPosCUDA);

            double3 h_anchorPos;
            cudaMemcpy(&h_anchorPos, &resources.d_history[navState.trailFocusID * HISTORY_FRAMES + renderFrame], sizeof(double3), cudaMemcpyDeviceToHost);
            cachedTrailAnchor = glm::vec3((float)h_anchorPos.x, (float)h_anchorPos.y, (float)h_anchorPos.z);

            firstFrame = false;
        }

        glm::vec3 cameraPos = calculateCameraPos(cachedCamTarget, camDistance, camPitch, camYaw);
        glm::mat4 projection = glm::perspective(glm::radians(45.0f), 1024.0f / 768.0f, 0.1f, 100000000.0f);
        glm::mat4 view = glm::lookAt(cameraPos, cachedCamTarget, glm::vec3(0.0f, 1.0f, 0.0f));

        glUseProgram(trailShaderProgram);
        glUniform3fv(glGetUniformLocation(trailShaderProgram, "trailAnchorPos"), 1, glm::value_ptr(cachedTrailAnchor));
        renderScene(navState, resources, projection, view, shaderProgram, trailShaderProgram, cachedTrailAnchor);

        glfwSwapBuffers(window);
        glfwPollEvents();
    }

    // --- CLEAN SHUTDOWN ---
    if (!navState.isNavMode) {
        simulationRunning = false;
        if (navState.physThread.joinable()) navState.physThread.join();
    }
    else {
        if (navState.searchThread.joinable()) navState.searchThread.join();
    }

    cudaFree(resources.d_mass);
    cudaFree(resources.d_radius);
    cudaFree(resources.d_pos);
    cudaFree(resources.d_vel);
    cudaFree(resources.d_history);
    cudaFree(resources.d_spin);
    cudaFree(resources.d_survivorCount);
    cudaFree(resources.d_survivorPitch);
    cudaFree(resources.d_survivorYaw);
    cudaFree(resources.d_swarmHistory);
    if (resources.d_shipHistory) cudaFree(resources.d_shipHistory);

    glDeleteVertexArrays(1, &resources.VAO);
    glDeleteBuffers(1, &resources.VBO);
    glDeleteVertexArrays(1, &resources.trailVAO);
    glDeleteBuffers(1, &resources.trailVBO);
    glDeleteVertexArrays(1, &resources.shipVAO);
    glDeleteBuffers(1, &resources.shipVBO);
    glDeleteVertexArrays(1, &resources.shipTrailVAO);
    glDeleteBuffers(1, &resources.shipTrailVBO);
    glDeleteVertexArrays(1, &resources.swarmVAO);
    glDeleteBuffers(1, &resources.swarmVBO);

    glfwTerminate();
    return 0;
}
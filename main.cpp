#include "globals.h"
#include "types.h"
#include "compute.cuh"
#include "renderer.h"
#include "data_io.h"
#include "headless.h"

#include <sstream>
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

    if (glfwGetKey(window, GLFW_KEY_2) == GLFW_PRESS) {
        if (s.phase1Complete && !s.isSearchingPhase2 && !s.phase2Complete) {
            s.isSearchingPhase2 = true; // Set pre-emptively to prevent multi-threading crash
            s.phase2Thread = std::thread(searchWorkerPhase2, &s, &res, s.dt);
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
        exportEphemeris(res.d_history, NUM_BODIES, 60480, "ephemeris.bin");
        s.hasExported = true;
    }
}


// --------------------------------------------------------
// SOLAR SYSTEM INITIAL STATE (shared by windowed and headless runs)
// --------------------------------------------------------
static void initSolarSystem(double* h_mass, double* h_radius, double3* h_spin, double3* h_pos, double3* h_vel) {
    // --- TRUE SCALE INITIALIZATION (NASA JPL DE440 - J2000.0 EPOCH) ---
        // Mass in 10^24 kg (NASA Planetary Fact Sheet)
    // Mass in 10^24 kg
    const double massInit[NUM_BODIES] = {
        1988500.0, 0.330103, 4.86731, 5.972167, 0.641691, 1898.125, 568.317, 86.8103, 102.410, // Sun + Planets
        0.07346,                                 // 9: Moon (Earth)
        1.0659e-8, 1.4762e-9,                    // 10-11: Phobos, Deimos (Mars)
        0.089319, 0.04800, 0.14819, 0.10759,     // 12-15: Io, Europa, Ganymede, Callisto (Jupiter)
        0.13452, 0.002306, 0.001805, 0.001095, 0.000617, 0.000108, 0.0000375, // 16-22: Titan, Rhea, Iapetus, Dione, Tethys, Enceladus, Mimas (Saturn)
        0.0034, 0.00301, 0.00117, 0.00135, 0.0000659, // 23-27: Titania, Oberon, Umbriel, Ariel, Miranda (Uranus)
        0.0214                                   // 28: Triton (Neptune)
    };

    // Radius in Mm
    const double radiusInit[NUM_BODIES] = {
        695.700, 2.4397, 6.0518, 6.3710, 3.3895, 69.911, 58.232, 25.362, 24.622, // Sun + Planets
        1.7374,                                  // Moon
        0.0111, 0.0062,                          // Phobos, Deimos
        1.8216, 1.5608, 2.6341, 2.4103,          // Galileans
        2.5747, 0.7638, 0.7345, 0.5614, 0.5311, 0.2521, 0.1982, // Saturnian
        0.7884, 0.7614, 0.5847, 0.5789, 0.2358,  // Uranian
        1.3534                                   // Triton
    };

    // --- ROTATION PERIODS (In Days) ---
    // Note: Negative values indicate retrograde rotation (spin opposite to orbit)
    double h_rot_period_days[NUM_BODIES] = {
        25.38, 58.65, -243.02, 0.997, 1.026, 0.413, 0.445, -0.718, 0.671, // Sun + Planets
        27.32,                                   // Moon
        0.318, 1.263,                            // Phobos, Deimos
        1.769, 3.551, 7.155, 16.69,              // Galileans
        15.95, 4.518, 79.33, 2.737, 1.888, 1.370, 0.942, // Saturnian
        8.706, 13.46, 4.144, 2.520, 1.413,       // Uranian
        -5.877                                   // Triton
    };

    // --- CALCULATE ANGULAR MOMENTUM (SPIN VECTORS) ---
    for (int i = 0; i < NUM_BODIES; i++) { h_mass[i] = massInit[i]; h_radius[i] = radiusInit[i]; }
    for (int i = 0; i < NUM_BODIES; i++) {
        double T_sec = h_rot_period_days[i] * 86400.0;
        // S = (2/5) * M * R^2 * (2*pi / T)
        double S_val = 0.4 * h_mass[i] * h_radius[i] * h_radius[i] * (2.0 * 3.14159265358979323846 / T_sec);

        // We assign this to the Y-axis (OpenGL's "Up") to match NASA's Z-axis.
        h_spin[i] = make_double3(0.0, S_val, 0.0);
    }


    // Heliocentric J2000 State Vectors (Mapped: X, Z, Y -> OpenGL X, Y, Z)
    // 0: Sun
    h_pos[0] = make_double3(0.0, 0.0, 0.0);
    h_vel[0] = make_double3(0.0, 0.0, 0.0);

    // 1: Mercury
    h_pos[1] = make_double3(-25.62447565355755e3, -4.068468205562711e3, -42.34091673898144e3);
    h_vel[1] = make_double3(0.037751965610815754, -0.005085350702157147, -0.015401309852277028);

    // 2: Venus
    h_pos[2] = make_double3(-107.5055375535515e3, 6.117144933909774e3, -3.451076412199086e3);
    h_vel[2] = make_double3(0.001111685955620922, -0.000305844898132801, -0.03487373981896791);

    // 3: Earth
    h_pos[3] = make_double3(-25.21091186847066e3, 0.0220268593306138e3, 144.9279120391311e3);
    h_vel[3] = make_double3(-0.0298396509490013, 0.0000021617255760, -0.0051996307223616);

    // 4: Mars
    h_pos[4] = make_double3(207.9961427181057e3, -5.246305608759557e3, -7.007412140417647e3);
    h_vel[4] = make_double3(0.0012953267568551, 0.0006277636605036, 0.0253813876003714);

    // 5: Jupiter
    h_pos[5] = make_double3(597.1959454152565e3, -15.04900609337574e3, 440.5368367924765e3);
    h_vel[5] = make_double3(-0.0078170792376993, 0.0001799738012625, 0.0106263590504786);

    // 6: Saturn
    h_pos[6] = make_double3(958.5567364175317e3, -39.51563859666018e3, 979.8441995817293e3);
    h_vel[6] = make_double3(-0.0070763991275988, 0.0003050800600494, 0.0066530635206307);

    // 7: Uranus
    h_pos[7] = make_double3(2137.684074219468e3, -32.39884501257404e3, -1952.135967923366e3);
    h_vel[7] = make_double3(0.0046554804342269, -0.0000388713788737, 0.0048604987050549);

    // 8: Neptune
    h_pos[8] = make_double3(2511.874136952865e3, 25.41344265691932e3, -3716.913045330366e3);
    h_vel[8] = make_double3(0.0044673893322106, -0.0001018898150493, 0.0031109033481285);

    // --- MOON INITIALIZATION (Relative to Parent Planets - Corrected Mm Scaling) ---

    // EARTH: Moon (384,400 km -> 384.4 Mm)
    h_pos[9] = make_double3(h_pos[3].x + 384.4, h_pos[3].y, h_pos[3].z);
    h_vel[9] = make_double3(h_vel[3].x, h_vel[3].y, h_vel[3].z + 0.001022);

    // MARS: Phobos (10), Deimos (11)
    h_pos[10] = make_double3(h_pos[4].x + 9.377, h_pos[4].y, h_pos[4].z);
    h_vel[10] = make_double3(h_vel[4].x, h_vel[4].y, h_vel[4].z + 0.00213);
    h_pos[11] = make_double3(h_pos[4].x + 23.460, h_pos[4].y, h_pos[4].z);
    h_vel[11] = make_double3(h_vel[4].x, h_vel[4].y, h_vel[4].z + 0.00135);

    // JUPITER: Io (12), Europa (13), Ganymede (14), Callisto (15)
    h_pos[12] = make_double3(h_pos[5].x + 421.7, h_pos[5].y, h_pos[5].z);
    h_vel[12] = make_double3(h_vel[5].x, h_vel[5].y, h_vel[5].z + 0.01733);
    h_pos[13] = make_double3(h_pos[5].x + 671.1, h_pos[5].y, h_pos[5].z);
    h_vel[13] = make_double3(h_vel[5].x, h_vel[5].y, h_vel[5].z + 0.01374);
    h_pos[14] = make_double3(h_pos[5].x + 1070.4, h_pos[5].y, h_pos[5].z);
    h_vel[14] = make_double3(h_vel[5].x, h_vel[5].y, h_vel[5].z + 0.01088);
    h_pos[15] = make_double3(h_pos[5].x + 1882.7, h_pos[5].y, h_pos[5].z);
    h_vel[15] = make_double3(h_vel[5].x, h_vel[5].y, h_vel[5].z + 0.00820);

    // SATURN: Titan (16), Rhea (17), Iapetus (18), Dione (19), Tethys (20), Enceladus (21), Mimas (22)
    h_pos[16] = make_double3(h_pos[6].x + 1221.8, h_pos[6].y, h_pos[6].z);
    h_vel[16] = make_double3(h_vel[6].x, h_vel[6].y, h_vel[6].z + 0.00557);
    h_pos[17] = make_double3(h_pos[6].x + 527.1, h_pos[6].y, h_pos[6].z);
    h_vel[17] = make_double3(h_vel[6].x, h_vel[6].y, h_vel[6].z + 0.00848);
    h_pos[18] = make_double3(h_pos[6].x + 3560.8, h_pos[6].y, h_pos[6].z);
    h_vel[18] = make_double3(h_vel[6].x, h_vel[6].y, h_vel[6].z + 0.00326);
    h_pos[19] = make_double3(h_pos[6].x + 377.4, h_pos[6].y, h_pos[6].z);
    h_vel[19] = make_double3(h_vel[6].x, h_vel[6].y, h_vel[6].z + 0.01003);
    h_pos[20] = make_double3(h_pos[6].x + 294.6, h_pos[6].y, h_pos[6].z);
    h_vel[20] = make_double3(h_vel[6].x, h_vel[6].y, h_vel[6].z + 0.01135);
    h_pos[21] = make_double3(h_pos[6].x + 237.9, h_pos[6].y, h_pos[6].z);
    h_vel[21] = make_double3(h_vel[6].x, h_vel[6].y, h_vel[6].z + 0.01263);
    h_pos[22] = make_double3(h_pos[6].x + 185.5, h_pos[6].y, h_pos[6].z);
    h_vel[22] = make_double3(h_vel[6].x, h_vel[6].y, h_vel[6].z + 0.01428);

    // URANUS: Titania (23), Oberon (24), Umbriel (25), Ariel (26), Miranda (27)
    h_pos[23] = make_double3(h_pos[7].x + 435.9, h_pos[7].y, h_pos[7].z);
    h_vel[23] = make_double3(h_vel[7].x, h_vel[7].y, h_vel[7].z + 0.00364);
    h_pos[24] = make_double3(h_pos[7].x + 583.5, h_pos[7].y, h_pos[7].z);
    h_vel[24] = make_double3(h_vel[7].x, h_vel[7].y, h_vel[7].z + 0.00315);
    h_pos[25] = make_double3(h_pos[7].x + 266.0, h_pos[7].y, h_pos[7].z);
    h_vel[25] = make_double3(h_vel[7].x, h_vel[7].y, h_vel[7].z + 0.00467);
    h_pos[26] = make_double3(h_pos[7].x + 191.0, h_pos[7].y, h_pos[7].z);
    h_vel[26] = make_double3(h_vel[7].x, h_vel[7].y, h_vel[7].z + 0.00551);
    h_pos[27] = make_double3(h_pos[7].x + 129.4, h_pos[7].y, h_pos[7].z);
    h_vel[27] = make_double3(h_vel[7].x, h_vel[7].y, h_vel[7].z + 0.00666);

    // NEPTUNE: Triton (28) - RETROGRADE
    h_pos[28] = make_double3(h_pos[8].x + 354.7, h_pos[8].y, h_pos[8].z);
    h_vel[28] = make_double3(h_vel[8].x, h_vel[8].y, h_vel[8].z - 0.00439);

    // --- RECALCULATE MOMENTUM BALANCE (Sun's wobble must account for moons too) ---
    double3 netMomentum = make_double3(0.0, 0.0, 0.0);
    for (int i = 1; i < NUM_BODIES; i++) {
        netMomentum.x += h_mass[i] * h_vel[i].x;
        netMomentum.y += h_mass[i] * h_vel[i].y;
        netMomentum.z += h_mass[i] * h_vel[i].z;
    }
    h_vel[0].x = -netMomentum.x / h_mass[0];
    h_vel[0].y = -netMomentum.y / h_mass[0];
    h_vel[0].z = -netMomentum.z / h_mass[0];

}

// Ship start state and the Earth-Moon plane basis from the loaded ephemeris.
static void computeNavStart(GPUResources& res, NavState& s) {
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
// MAIN APPLICATION
// --------------------------------------------------------
int main(int argc, char** argv) {
    CliOptions cli;
    if (!parseCli(argc, argv, cli)) return 2;
    if (cli.headless) {
        double h_mass[NUM_BODIES], h_radius[NUM_BODIES];
        double3 h_spin[NUM_BODIES], h_pos[NUM_BODIES], h_vel[NUM_BODIES];
        initSolarSystem(h_mass, h_radius, h_spin, h_pos, h_vel);
        return runHeadless(cli, h_mass, h_radius, h_spin, computeNavStart);
    }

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
            printf("Press '2' to begin Phase 2 LOI Search.\n");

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
        bool isPreviewingPhase1 = navState.phase1Complete && !navState.isSearchingPhase2 && !navState.phase2Complete;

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
                if (navState.isSearchingPhase2 && navState.survivorCount > 0) {
                    maxSims = navState.survivorCount * (TOTAL_SIMS / navState.survivorCount);
                }

                std::stringstream ss;
                ss << "NAV COMPUTER | SEARCHING: " << (int)((float)currentBatch * 100.0f / maxSims) << "%";
                glfwSetWindowTitle(window, ss.str().c_str());

                navState.lastRenderedBatch = currentBatch;
            }

            if (navState.searchComplete && navState.bestId == -1) {
                findWinnerOnCPU(navState, resources);

                // Generate the winning path for the camera to follow
                cudaMalloc(&resources.d_shipHistory, navState.ephemerisFrames * sizeof(double3));
                launchShipHistoryGeneration(resources, navState);

                glfwSetWindowTitle(window, "NAV COMPUTER | SEARCH COMPLETE");
                exportShipTrajectory(resources.d_shipHistory, navState.ephemerisFrames, "ship_trajectory.bin");
                navState.hasSavedShip = true;

                navState.focusCameraID = 99;
                navState.trailFocusID = 9;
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
        if (navState.phase2Thread.joinable()) navState.phase2Thread.join();
    }

    cudaFree(resources.d_mass);
    cudaFree(resources.d_radius);
    cudaFree(resources.d_pos);
    cudaFree(resources.d_vel);
    cudaFree(resources.d_history);
    cudaFree(resources.d_spin);
    cudaFree(resources.d_bestMissDist);
    cudaFree(resources.d_bestPitch);
    cudaFree(resources.d_bestYaw);
    cudaFree(resources.d_bestFrames);
    cudaFree(resources.d_bestFlipFrame);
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
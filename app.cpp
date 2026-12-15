#include <chrono>
#include "globals.h"
#include "types.h"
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
#include <mutex>
#include <vector>
#include <cstdio>
#include "ephemeris.h"
#include "search.h"

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

float mouseSensitivity = 0.0017f;   // set from the SETTINGS block (viewMouseSensitivity)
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

    float sensitivity = mouseSensitivity;   // radians per pixel of mouse movement (not per frame)
    camYaw -= xoffset * sensitivity;
    camPitch += yoffset * sensitivity;

    if (camPitch > 1.5f) camPitch = 1.5f;
    if (camPitch < -1.5f) camPitch = -1.5f;
}

// Closest the camera may come to the target's centre: its surface + 1 km (ship: 0.2 km). Set each frame.
float camMinDistance = 6.372f;

void scroll_callback(GLFWwindow* window, double xoffset, double yoffset) {
    // Zoom by height above the surface, 10% per notch, so it slows down near the ground
    // and can go down to 1 km above it.
    float h = camDistance - camMinDistance;
    h *= (float)pow(0.9, yoffset);
    camDistance = camMinDistance + std::max(h, 0.0f);
    if (camDistance > 10000000.0f) camDistance = 10000000.0f;
}

// --------------------------------------------------------
// ROUTE SEARCH AND DISPLAY STATE (viewer side)
// --------------------------------------------------------
struct ViewerRoute {
    bool loaded = false;
    int startFrame = 0;
    double flightHours = 0, pushMs = 0, brakeMs = 0;
    int verified = 0;
    int gradual = 0;                          // final route flown with timed burns
    double burn1Start = 0, burn1End = 0, burn2Start = 0, burn2End = 0;   // s since frame 0
    double instFlightHours = 0, instBrakeMs = 0;
    double parkingAltKm = -1, lunarAltKm = -1;  // saved with the route (older saves: 185 / 100 km)
    std::vector<int> kind;                    // 0 forward, 1 backward, 2 final route, 3 engine burn, 4 fine tune,
                                              // 5 forward zoom levels, 6 backward zoom levels
    std::vector<std::vector<double>> t;       // per path: times
    std::vector<std::vector<double3>> pos;    // per path: heliocentric positions
    int vboFocus = -1;                        // trail focus the VBO was built for
};

struct SearchJob {
    std::thread thread;
    std::atomic<bool> running{ false };
    std::atomic<bool> finished{ false };
    std::mutex mtx;
    std::string stage;
    int startFrame = 0;
    bool found = false;
};

// Route files are read from and written to --out-dir (default out/).
static std::string kOutDir = "out/";

static bool readRouteInfo(ViewerRoute& r) {
    FILE* f = fopen((std::string(kOutDir) + "route_info.txt").c_str(), "r");
    if (!f) return false;
    char key[64]; double v;
    while (fscanf(f, "%63s %lf", key, &v) == 2) {
        std::string k = key;
        if (k == "startFrame") r.startFrame = (int)v;
        else if (k == "flightHours") r.flightHours = v;
        else if (k == "pushMs") r.pushMs = v;
        else if (k == "brakeMs") r.brakeMs = v;
        else if (k == "verified") r.verified = (int)v;
        else if (k == "gradual") r.gradual = (int)v;
        else if (k == "burn1Start") r.burn1Start = v;
        else if (k == "burn1End") r.burn1End = v;
        else if (k == "burn2Start") r.burn2Start = v;
        else if (k == "burn2End") r.burn2End = v;
        else if (k == "instFlightHours") r.instFlightHours = v;
        else if (k == "instBrakeMs") r.instBrakeMs = v;
        else if (k == "parkingAltKm") r.parkingAltKm = v;
        else if (k == "lunarAltKm") r.lunarAltKm = v;
    }
    fclose(f);
    return true;
}

static void readSwarmPaths(ViewerRoute& r) {
    r.kind.clear(); r.t.clear(); r.pos.clear();
    FILE* f = fopen((std::string(kOutDir) + "route_swarm.bin").c_str(), "rb");
    if (!f) return;
    int n = 0;
    if (fread(&n, sizeof(int), 1, f) != 1) { fclose(f); return; }
    for (int i = 0; i < n; i++) {
        int kind = 0, c = 0;
        if (fread(&kind, sizeof(int), 1, f) != 1 || fread(&c, sizeof(int), 1, f) != 1) break;
        std::vector<double> t(c); std::vector<double3> p(c);
        for (int j = 0; j < c; j++) { fread(&t[j], sizeof(double), 1, f); fread(&p[j], sizeof(double3), 1, f); }
        r.kind.push_back(kind); r.t.push_back(std::move(t)); r.pos.push_back(std::move(p));
    }
    fclose(f);
}

// Loads out/route*.bin into the ship history and the path list. Returns false if there is none
// or it was made for a different ephemeris length.
static bool loadRoute(ViewerRoute& r, const Ephemeris& eph, GPUResources& res, NavState& s) {
    std::string p = std::string(kOutDir) + "route.bin";
    if (!fileExists(p) || !readRouteInfo(r)) return false;
    FILE* f = fopen(p.c_str(), "rb");
    int frames = 0;
    if (f) { fread(&frames, sizeof(int), 1, f); }
    std::vector<double3> ship(frames > 0 ? frames : 0);
    if (f && frames > 0) fread(ship.data(), sizeof(double3), frames, f);
    if (f) fclose(f);
    if (frames != eph.numFrames) {
        printf("%sroute.bin has %d frames, the ephemeris has %d: ignoring it\n", kOutDir.c_str(), frames, eph.numFrames);
        return false;
    }
    loadShipTrajectory(p, res, s);
    readSwarmPaths(r);
    // The final route: every 5th frame (50 s) from T0 (7-day data), in at most 14 pieces of at most SWARM_POINTS points
    // (each piece starts where the last one ended, so the line is continuous).
    {
        std::vector<double> t; std::vector<double3> q;
        int stride = std::max(5, (frames - r.startFrame) / (14 * (SWARM_POINTS - 1)) + 1);   // longer ephemerides: coarser
        for (int i = r.startFrame; i < frames; i += stride) {
            t.push_back(i * eph.dt); q.push_back(ship[i]);
            if ((int)t.size() == SWARM_POINTS) {
                r.kind.push_back(2); r.t.push_back(t); r.pos.push_back(q);
                t = { t.back() }; q = { q.back() };
            }
        }
        if (t.size() > 1) { r.kind.push_back(2); r.t.push_back(t); r.pos.push_back(q); }
    }
    // The two burns, every frame, in their own colour.
    if (r.gradual)
        for (int b = 0; b < 2; b++) {
            double t0 = b == 0 ? r.burn1Start : r.burn2Start, t1 = b == 0 ? r.burn1End : r.burn2End;
            std::vector<double> bt; std::vector<double3> bq;
            for (int i = (int)floor(t0 / eph.dt); i <= (int)ceil(t1 / eph.dt) && i < frames; i++) {
                if (i < 0) continue;
                bt.push_back(i * eph.dt); bq.push_back(ship[i]);
            }
            r.kind.push_back(3); r.t.push_back(bt); r.pos.push_back(bq);
        }
    // The route and burns always fit: if the saved swarm paths leave no room for them in the
    // SWARM_SIZE slots, drop fine-tune paths first, then search paths.
    for (int drop : { 4, 6, 5, 1, 0 })
        for (int i = (int)r.kind.size() - 1; i >= 0 && (int)r.kind.size() > SWARM_SIZE; i--)
            if (r.kind[i] == drop) { r.kind.erase(r.kind.begin() + i); r.t.erase(r.t.begin() + i); r.pos.erase(r.pos.begin() + i); }
    r.loaded = true;
    r.vboFocus = -1;
    printf("Route loaded: start frame %d, flight %.2f h, push %.1f m/s, brake %.1f m/s%s%s\n",
           r.startFrame, r.flightHours, r.pushMs, r.brakeMs, r.gradual ? ", timed burns" : ", instant burns",
           r.verified ? "" : " (verify FAILED)");
    return true;
}

// Fills the swarm VBO with the paths, relative to the trail focus body at each point's own time
// (the trail shader adds the focus body's current position back).
// prevFocus >= 0: the frame being left; its anchor change per vertex goes in the third part, for the glide.
static void buildPathVbo(ViewerRoute& r, const Ephemeris& eph, GPUResources& res, NavState& s, int prevFocus = -1) {
    // Positions as two floats (hi + lo), so a path 1.5 AU from the anchor still draws to metres.
    const size_t N = (size_t)SWARM_SIZE * SWARM_POINTS;
    const FullEphem E = eph.hostFull();
    std::vector<float4> buf(3 * N, make_float4(0, 0, 0, 0));
    int n = std::min((int)r.pos.size(), SWARM_SIZE);
    for (int i = 0; i < n; i++) {
        const auto& P = r.pos[i]; const auto& T = r.t[i];
        int c = (int)P.size();
        int stride = std::max(1, (c + SWARM_POINTS - 1) / SWARM_POINTS);
        float color = r.kind[i] == 0 ? 41.0f : r.kind[i] == 1 ? 42.0f : r.kind[i] == 2 ? 43.0f : r.kind[i] == 4 ? 44.0f
                    : r.kind[i] == 5 ? 45.0f : r.kind[i] == 6 ? 46.0f : 40.0f;
        int k = 0;
        for (int j = 0; j < c && k < SWARM_POINTS; j += stride) {
            double3 focus, fv;   // the anchor body at the vertex's own time (interpolated between frames)
            double tj = std::min(std::max(T[j], 0.0), (eph.numFrames - 1) * eph.dt);
            fullSample(E, s.trailFocusID, tj, focus, fv);
            double3 d = P[j] - focus;
            if (prevFocus >= 0 && prevFocus != s.trailFocusID) {
                double3 pf, pv;
                fullSample(E, prevFocus, tj, pf, pv);
                buf[2 * N + (size_t)i * SWARM_POINTS + k] = make_float4((float)(focus.x - pf.x), (float)(focus.y - pf.y), (float)(focus.z - pf.z), 0.0f);
            }
            float hx = (float)d.x, hy = (float)d.y, hz = (float)d.z;
            buf[(size_t)i * SWARM_POINTS + k] = make_float4(hx, hy, hz, color);
            buf[N + (size_t)i * SWARM_POINTS + k] = make_float4((float)(d.x - hx), (float)(d.y - hy), (float)(d.z - hz), 0.0f);
            k++;
        }
        s.swarmCounts[i] = k;
    }
    s.swarmPathCount = n;
    s.burnPathFirst = -1;
    s.routePathFirst = -1;
    for (int i = 0; i < n; i++) if (r.kind[i] == 2 || r.kind[i] == 3) { s.routePathFirst = i; break; }
    s.fineFirst = s.fineEnd = -1;
    for (int i = 0; i < n; i++) if (r.kind[i] == 4) { if (s.fineFirst < 0) s.fineFirst = i; s.fineEnd = i + 1; }
    for (int i = 0; i < n; i++) if (r.kind[i] == 3) { s.burnPathFirst = i; break; }
    glBindBuffer(GL_ARRAY_BUFFER, res.swarmVBO);
    glBufferSubData(GL_ARRAY_BUFFER, 0, buf.size() * sizeof(float4), buf.data());
    r.vboFocus = s.trailFocusID;
}

static void saveScreenshot(GLFWwindow* window, const std::string& path, bool offscreen, int fbW, int fbH) {
    int w, h;
    glfwGetFramebufferSize(window, &w, &h);
    if (offscreen) { w = fbW; h = fbH; }
    std::vector<unsigned char> px((size_t)w * h * 3), flip((size_t)w * h * 3);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glReadBuffer(offscreen ? GL_COLOR_ATTACHMENT0 : GL_BACK);
    glReadPixels(0, 0, w, h, GL_RGB, GL_UNSIGNED_BYTE, px.data());
    for (int y = 0; y < h; y++) memcpy(&flip[(size_t)y * w * 3], &px[(size_t)(h - 1 - y) * w * 3], (size_t)w * 3);
    std::filesystem::path pp(path);
    if (pp.has_parent_path()) std::filesystem::create_directories(pp.parent_path());
    stbi_write_png(path.c_str(), w, h, 3, flip.data(), w * 3);
    printf("Screenshot saved to %s (%dx%d)\n", path.c_str(), w, h);
}

static void startSearch(SearchJob& job, Ephemeris& eph, const MissionConfig& cfg, int f0) {
    if (job.running) return;
    if (job.thread.joinable()) job.thread.join();
    job.running = true; job.finished = false; job.startFrame = f0;
    { std::lock_guard<std::mutex> l(job.mtx); job.stage = "starting"; }
    job.thread = std::thread([&job, &eph, cfg, f0]() {
        RouteResult r = runRouteSearch(eph, cfg, f0, kOutDir, [&job](const std::string& st) {
            std::lock_guard<std::mutex> l(job.mtx); job.stage = st; });
        job.found = r.found;
        job.finished = true;
        job.running = false;
    });
}

void handleInputs(GLFWwindow* window, NavState& s, GPUResources& res, SearchJob& job, Ephemeris& eph) {
    if (glfwGetKey(window, GLFW_KEY_ESCAPE) == GLFW_PRESS) glfwSetWindowShouldClose(window, true);

    // Camera focus
    if (glfwGetKey(window, GLFW_KEY_E) == GLFW_PRESS) s.focusCameraID = 3;  // Earth
    if (glfwGetKey(window, GLFW_KEY_M) == GLFW_PRESS) s.focusCameraID = 9;  // Moon
    if (glfwGetKey(window, GLFW_KEY_S) == GLFW_PRESS) s.focusCameraID = 99; // Ship
    if (glfwGetKey(window, GLFW_KEY_A) == GLFW_PRESS) s.focusCameraID = 4;  // Mars
    if (glfwGetKey(window, GLFW_KEY_U) == GLFW_PRESS) s.focusCameraID = 0;  // Sun

    // Trail focus
    if (glfwGetKey(window, GLFW_KEY_T) == GLFW_PRESS && s.trailFocusID != 3) {
        s.trailFocusID = 3; s.validTrailPoints = 0; s.trailHead = 0;
    }
    if (glfwGetKey(window, GLFW_KEY_Y) == GLFW_PRESS && s.trailFocusID != 0) {
        s.trailFocusID = 0; s.validTrailPoints = 0; s.trailHead = 0;
    }

    // H: swarm paths dim -> hidden -> full brightness (one step per key press)
    static bool hWasDown = false;
    bool hDown = glfwGetKey(window, GLFW_KEY_H) == GLFW_PRESS;
    if (hDown && !hWasDown) s.swarmMode = (s.swarmMode + 1) % 3;
    hWasDown = hDown;
    // F: fine-tune paths (the refine's trial flights) on / off
    static bool fWasDown = false;
    bool fDown = glfwGetKey(window, GLFW_KEY_F) == GLFW_PRESS;
    if (fDown && !fWasDown) s.showFine = !s.showFine;
    fWasDown = fDown;

    // 1: route search from the frame on screen
    if (glfwGetKey(window, GLFW_KEY_1) == GLFW_PRESS && s.isNavMode && !job.running) {
        int f0 = (int)s.playbackFrame;
        int latest = eph.numFrames - 1 - (int)((s.cfg.bwdT2FirstHours + s.cfg.reserveAfterArrivalHours) * 3600 / eph.dt);
        if (f0 > latest) { printf("Too close to the end of the ephemeris; starting the search at frame %d instead.\n", latest); f0 = latest; }
        printf("\n--- ROUTE SEARCH from frame %d (day %.3f) ---\n", f0, f0 * eph.dt / 86400);
        startSearch(job, eph, s.cfg, f0);
    }

    // Speed
    // Speed, as a multiple of real time: [ ] step through 1, 2, 5, 10, 20, 50 ... 500000 (one step per press),
    // R jumps to 1x and back, Space pauses.
    static const double kSpeeds[] = { 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000,
                                      100000, 200000, 500000 };
    const int nSpeeds = (int)(sizeof(kSpeeds) / sizeof(kSpeeds[0]));
    auto edge = [&](int key, bool& was) { bool d = glfwGetKey(window, key) == GLFW_PRESS; bool e = d && !was; was = d; return e; };
    static bool upWas = false, downWas = false, rWas = false, spWas = false;
    int cur = 0;
    for (int i = 0; i < nSpeeds; i++) if (kSpeeds[i] <= s.playbackSpeed * 1.0001) cur = i;
    if (edge(GLFW_KEY_RIGHT_BRACKET, upWas)) s.playbackSpeed = kSpeeds[std::min(cur + 1, nSpeeds - 1)];
    if (edge(GLFW_KEY_LEFT_BRACKET, downWas)) s.playbackSpeed = kSpeeds[std::max(cur - 1, 0)];
    if (edge(GLFW_KEY_R, rWas)) {
        if (s.playbackSpeed != 1.0) { s.speedBeforeRealTime = s.playbackSpeed; s.playbackSpeed = 1.0; }
        else s.playbackSpeed = s.speedBeforeRealTime;
    }
    if (edge(GLFW_KEY_SPACE, spWas)) s.paused = !s.paused;
    static bool lWas = false;
    if (edge(GLFW_KEY_L, lWas)) s.lightDelay = !s.lightDelay;
    // V: drawing frame of an interplanetary trip: auto -> Sun -> Earth -> target -> auto.
    static bool vWas = false;
    if (edge(GLFW_KEY_V, vWas)) {
        if (s.cfg.targetId == s.cfg.moonId) printf("V: the Moon trip uses T / Y for its trails.\n");
        else s.frameMode = (s.frameMode + 1) % 4;
    }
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
// --------------------------------------------------------
// WINDOWED APPLICATION
// --------------------------------------------------------
int runWindowed(const CliOptions& cli) {
    kOutDir = cli.outDir;
    std::filesystem::create_directories(kOutDir);
    glfwInit();
    // Unattended runs (--auto-exit) never show a window: they render off screen into a framebuffer object.
    const bool offscreen = cli.autoExit > 0;
    if (offscreen) glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
    GLFWwindow* window = glfwCreateWindow(4 * 600, 3 * 600, "Full Solar System Orbit", NULL, NULL);
    glfwMakeContextCurrent(window);
    glfwSwapInterval(1);   // vsync: at most one frame per screen refresh (without it the GPU ran flat out)
    glfwSetCursorPosCallback(window, mouse_callback);
    glfwSetScrollCallback(window, scroll_callback);
    if (!offscreen) glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_DISABLED);

    glewExperimental = GL_TRUE;
    glewInit();

    GLuint fbo = 0, fboColor = 0, fboDepth = 0;
    int fbW = 4 * 600, fbH = 3 * 600;
    if (offscreen) {
        glGenFramebuffers(1, &fbo);
        glBindFramebuffer(GL_FRAMEBUFFER, fbo);
        glGenRenderbuffers(1, &fboColor);
        glBindRenderbuffer(GL_RENDERBUFFER, fboColor);
        glRenderbufferStorage(GL_RENDERBUFFER, GL_RGBA8, fbW, fbH);
        glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, fboColor);
        glGenRenderbuffers(1, &fboDepth);
        glBindRenderbuffer(GL_RENDERBUFFER, fboDepth);
        glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT24, fbW, fbH);
        glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, fboDepth);
        if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) printf("Off-screen framebuffer is incomplete\n");
        glViewport(0, 0, fbW, fbH);
    }

    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_LEQUAL);
    glEnable(GL_PROGRAM_POINT_SIZE);

    GLuint shaderProgram, trailShaderProgram;
    initShaders(shaderProgram, trailShaderProgram);

    // Body data of the ephemeris being shown (its .bodies.txt sidecar, or the legacy tables).
    BodySet bodies;
    if (!bodySetForEphemeris(cli.ephemeris, bodies)) return 1;
    double* h_mass = bodies.mass; double* h_radius = bodies.radius;
    double3* h_spin = bodies.spin; double3* h_pos = bodies.pos; double3* h_vel = bodies.vel;
    double viewDt = 10.0;   // seconds per ephemeris frame (set when the ephemeris is loaded)
    auto frameDate = [&](double frame) {
        return calendarAll(bodies.epochJD + (bodies.frame0OffsetSec + frame * viewDt) / 86400.0);
    };

    NavState navState;
    navState.cfg = cli.cfg;
    navState.swarmMode = cli.swarmMode;
    navState.lightDelay = cli.lightDelay;
    navState.showFine = cli.showFine;
    if (cli.mouseSensitivity > 0) mouseSensitivity = (float)cli.mouseSensitivity;
    GPUResources resources;
    navState.window = window;

    cudaMalloc(&resources.d_mass, NUM_BODIES * sizeof(double));
    cudaMalloc(&resources.d_radius, NUM_BODIES * sizeof(double));
    cudaMalloc(&resources.d_pos, NUM_BODIES * sizeof(double3));
    cudaMalloc(&resources.d_vel, NUM_BODIES * sizeof(double3));
    cudaMalloc(&resources.d_history, (size_t)NUM_BODIES * HISTORY_FRAMES * sizeof(double3));
    cudaMalloc(&resources.d_spin, NUM_BODIES * sizeof(double3));
    cudaMemcpy(resources.d_mass, h_mass, NUM_BODIES * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(resources.d_radius, h_radius, NUM_BODIES * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(resources.d_pos, h_pos, NUM_BODIES * sizeof(double3), cudaMemcpyHostToDevice);
    cudaMemcpy(resources.d_vel, h_vel, NUM_BODIES * sizeof(double3), cudaMemcpyHostToDevice);
    cudaMemcpy(resources.d_spin, h_spin, NUM_BODIES * sizeof(double3), cudaMemcpyHostToDevice);

    setupOpenGLBuffers(resources);

    Ephemeris eph;
    ViewerRoute route;
    SearchJob job;

    if (navState.isNavMode) {
        printf("--- NAV COMPUTER: INITIALIZING ---\n");
        if (!loadAndUnpackEphemeris(cli.ephemeris, resources, navState)) return 1;
        viewDt = navState.dt;
        if (!eph.load(cli.ephemeris, h_mass, h_spin, navState.cfg)) return 1;
        camDistance = 900.0f;
        navState.playbackFrame = std::min(std::max(cli.startFrame, 0), eph.numFrames - 1);
        if (loadRoute(route, eph, resources, navState)) {
            navState.playbackFrame = route.startFrame;
            // Searching again (key 1) keeps the saved route's orbits unless the command line sets them.
            applyOrbitAltitudes(navState.cfg, route.parkingAltKm, route.lunarAltKm);
            printf("Playing back the saved route. Press 1 to search again from the frame on screen.\n");
        } else {
            printf("\n--- NAV MODE: press 1 to search a route from the frame on screen ---\n");
        }
        applyOrbitAltitudes(navState.cfg, cli.parkingAltKm, cli.lunarAltKm);   // checked in parseCli
        if (cli.playbackFrame >= 0) navState.playbackFrame = std::min(cli.playbackFrame, eph.numFrames - 1);
        if (cli.focus >= 0) { navState.focusCameraID = cli.focus; navState.trailFocusID = cli.focus == 99 ? 3 : cli.focus; }
        if (cli.frameMode >= 0) navState.frameMode = cli.frameMode;
        // Mars trip: paths and trails follow the camera's body (set every frame in the loop below).
        // Speed 0 (automatic): the whole flight in about a minute (5000x with no route).
        if (!(cli.speed > 0)) navState.playbackSpeed = route.loaded && route.flightHours > 0 ? route.flightHours * 3600.0 / 60.0 : 5000.0;
        if (cli.camDistance > 0) camDistance = (float)cli.camDistance;
    }
    else {
        printf("--- STARTING LIVE PHYSICS MODE ---\n");
        navState.physThread = std::thread(physicsWorker,
            resources.d_pos, resources.d_vel, resources.d_mass, resources.d_spin,
            resources.d_history, NUM_BODIES, navState.dt, navState.stepsPerFrame);
    }

    double startTime = glfwGetTime();
    // --auto-exit report: playback position moved vs an independent clock (std::chrono).
    double playStartFrame = -1;
    std::chrono::steady_clock::time_point playStartClock;
    if (cli.speed > 0) navState.playbackSpeed = cli.speed;
    double lastFrameTime = startTime;
    double lastTitle = 0;
    glm::vec3 cachedCamTarget(0.0f);
    glm::vec3 cachedTrailAnchor(0.0f);
    bool firstFrame = true;

    while (!glfwWindowShouldClose(window)) {
        handleInputs(window, navState, resources, job, eph);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

        if (!navState.isNavMode) checkAutoSave(resources, navState);

        // A finished search: load what it saved and play it from its start.
        if (job.finished.exchange(false)) {
            if (job.thread.joinable()) job.thread.join();
            if (job.found && loadRoute(route, eph, resources, navState)) {
                navState.playbackFrame = route.startFrame;
                navState.validTrailPoints = 0; navState.trailHead = 0;
            }
        }
        if (route.loaded && route.vboFocus != navState.trailFocusID) buildPathVbo(route, eph, resources, navState, navState.glidePrev);

        double currentFrameTime = glfwGetTime();
        double deltaTime = currentFrameTime - lastFrameTime;
        lastFrameTime = currentFrameTime;

        if (!navState.isNavMode && sharedHistoryHead.load() == 0) {
            glfwSwapBuffers(window);
            glfwPollEvents();
            continue;
        }

        int renderFrame = 0;
        if (navState.isNavMode) {
            // Wall-clock driven: speed N = N simulated seconds per real second, whatever the frame rate.
            renderFrame = (int)navState.playbackFrame;
            if (!navState.paused) {
                if (playStartFrame < 0) { playStartFrame = navState.playbackFrame; playStartClock = std::chrono::steady_clock::now(); }
                navState.playbackFrame += navState.playbackSpeed * deltaTime / eph.dt;
            }
            if (navState.playbackFrame >= navState.ephemerisFrames)
                navState.playbackFrame = route.loaded ? route.startFrame : 0;
        }
        else {
            renderFrame = (sharedHistoryHead.load() - 1 + HISTORY_FRAMES) % HISTORY_FRAMES;
        }

        // " | camera: Earth, 1,234 km up" : which body the camera follows and how high above it.
        auto cameraText = [&]() {
            int id = navState.focusCameraID;
            if (id == 99 && !route.loaded) id = 3;
            const char* name = id == 99 ? "ship" : id == 3 ? "Earth" : id == 9 ? "Moon" : id == 0 ? "Sun" : id == 4 ? "Mars" : "body";
            double km = id == 99 ? camDistance * 1000.0 : (camDistance - camMinDistance) * 1000.0 + 1.0;
            char b[96];
            if (km < 10000) snprintf(b, sizeof b, " | camera: %s, %.1f km %s", name, km, id == 99 ? "away" : "up");
            else snprintf(b, sizeof b, " | camera: %s, %.0f Mm %s", name, km / 1000, id == 99 ? "away" : "up");
            return std::string(b);
        };
        if (navState.isNavMode && currentFrameTime - lastTitle > 0.2) {
            lastTitle = currentFrameTime;
            std::stringstream ss;
            ss << std::fixed;
            if (job.running) {
                std::lock_guard<std::mutex> l(job.mtx);
                ss << "ROUTE SEARCH from " << frameDate(job.startFrame) << " (frame " << job.startFrame << ", day " << std::setprecision(2) << job.startFrame * eph.dt / 86400
                   << ") | " << job.stage << "...";
            } else if (route.loaded) {
                // Short enough that the end (camera, frame) is not cut off: KST only, interplanetary flights in days.
                auto kst = [&](double f) { std::string d = frameDate(f); size_t c = d.find(" ("); return c == std::string::npos ? d : d.substr(0, c); };
                bool interplanetary = navState.cfg.targetId != navState.cfg.moonId;
                ss << "ROUTE | departs " << kst(route.startFrame) << " | flight ";
                if (interplanetary) ss << std::setprecision(1) << route.flightHours / 24.0 << " d";
                else ss << std::setprecision(2) << route.flightHours << " h";
                ss << " | orbits " << std::setprecision(0) << (route.parkingAltKm >= 0 ? route.parkingAltKm : 185.0)
                   << " -> " << (route.lunarAltKm >= 0 ? route.lunarAltKm : 100.0) << " km"
                   << " | push " << std::setprecision(1) << route.pushMs << " m/s"
                   << " | brake " << route.brakeMs << " m/s"
                   << (route.gradual ? "" : " | INSTANT burns (route saved by an older version: press 1 to search again)")
                   << (route.verified ? "" : " | VERIFY FAILED")
                   << " | " << kst(navState.playbackFrame);
                double tNow = navState.playbackFrame * eph.dt;
                if (route.gradual && tNow >= route.burn1Start && tNow < route.burn1End)
                    ss << " | BURNING push, " << std::setprecision(0) << ceil(route.burn1End - tNow) << " s left";
                else if (route.gradual && tNow >= route.burn2Start && tNow < route.burn2End)
                    ss << " | BURNING brake, " << std::setprecision(0) << ceil(route.burn2End - tNow) << " s left";
                ss
                   << " | " << std::setprecision(0) << navState.playbackSpeed << "x"
                   << (navState.paused ? " | PAUSED" : "")
                   << (navState.lightDelay ? " | light delay (L)" : "") << cameraText();
                if (interplanetary) {
                    int f = navState.trailFocusID;
                    ss << " | frame " << (f == 0 ? "Sun" : f == 3 ? "Earth" : f == 4 ? "Mars" : "body")
                       << (navState.frameMode == 0 ? " (auto, V)" : " (locked, V)");
                }
            } else {
                ss << "NAV | " << frameDate(navState.playbackFrame)
                   << " | speed " << std::setprecision(0) << navState.playbackSpeed << "x real time"
                   << (navState.paused ? " | PAUSED" : "") << cameraText() << " | press 1 to search a route from here";
            }
            glfwSetWindowTitle(window, ss.str().c_str());
        }

        // --- Task 3, 5, 6 Setup: GPU BYPASS LOGIC ---
        bool shouldUpdateGPU = !navState.isNavMode || true || firstFrame;

        if (shouldUpdateGPU) {
            double3 h_targetPos;
            int actualTargetID = navState.focusCameraID;

            if (actualTargetID == 99 && (!navState.searchComplete || resources.d_shipHistory == nullptr)) {
                actualTargetID = 3;
            }

            // Between frames: position at renderFrame + frac (linear; 10 s frames).
            int step = 0; double frac = 0.0;
            if (navState.isNavMode) {
                frac = navState.playbackFrame - renderFrame;
                frac = std::min(std::max(frac, 0.0), 1.0);
                step = renderFrame + 1 < navState.ephemerisFrames ? 1 : 0;
            }
            auto lerpAt = [&](const double3* base) {
                double3 a, b;
                cudaMemcpy(&a, base + renderFrame, sizeof(double3), cudaMemcpyDeviceToHost);
                cudaMemcpy(&b, base + renderFrame + step, sizeof(double3), cudaMemcpyDeviceToHost);
                return make_double3(a.x + frac * (b.x - a.x), a.y + frac * (b.y - a.y), a.z + frac * (b.z - a.z));
            };
            if (actualTargetID == 99) h_targetPos = lerpAt(resources.d_shipHistory);
            else h_targetPos = lerpAt(resources.d_history + (size_t)actualTargetID * resources.historyFrames);
            // Camera-relative drawing: everything is sent to the GPU relative to the camera target, in
            // double before the float conversion (heliocentric floats round to ~18 km at 1 AU).
            double3 origin = h_targetPos;
            cachedCamTarget = glm::vec3(0.0f);
            // Closest approach: 1 km above the surface; for the ship (a 30 km marker) 35 km from its centre.
            camMinDistance = actualTargetID == 99 ? 0.0005f : (float)bodies.radius[actualTargetID] + 0.001f;
            // Following the ship, the marker is 2% of the camera distance (at most 30 km), so the
            // orbit and the burn stay visible however close the camera is.
            navState.shipMarkerMm = actualTargetID == 99 ? std::min(0.03f, 0.02f * camDistance) : 0.03f;
            if (camDistance < camMinDistance) camDistance = camMinDistance;
            glm::vec3 camRel = calculateCameraPos(glm::vec3(0.0f), camDistance, camPitch, camYaw);
            double3 camPosCUDA = make_double3(origin.x + camRel.x, origin.y + camRel.y, origin.z + camRel.z);
            updateVisualBuffers(resources, navState, renderFrame, step, frac, navState.dt, camPosCUDA, origin);

            // Interplanetary trip: draw the route, burns, swarms and trails in the frame of the body the
            // camera follows (Earth: parking orbit, push arc, escape; Mars: approach, brake arc, the 300 km
            // orbit; Sun: heliocentric). Following the ship: the body whose sphere of influence it is in
            // (Earth 924 Mm, the target's sphere), else the Sun. V locks the frame (Sun, Earth, target).
            // A change glides over 1.5 s of wall time instead of jumping; in a planet frame, swarm and
            // fine-tune segments beyond 3 spheres of influence fade out. The Moon trip keeps T / Y.
            navState.glideK = 0;
            navState.fadeR[0] = navState.fadeR[1] = 0;
            if (navState.isNavMode && navState.cfg.targetId != navState.cfg.moonId) {
                const int tgt = navState.cfg.targetId;
                const double soiE = 924.0, soiT = navState.cfg.targetSphereRadius;
                auto bodyAt = [&](int id) { return lerpAt(resources.d_history + (size_t)id * resources.historyFrames); };
                int cam = navState.focusCameraID, want;
                if (navState.frameMode == 1) want = 0;
                else if (navState.frameMode == 2) want = 3;
                else if (navState.frameMode == 3) want = tgt;
                else if (cam == 99) want = norm(h_targetPos - bodyAt(3)) < soiE ? 3 : norm(h_targetPos - bodyAt(tgt)) < soiT ? tgt : 0;
                else want = cam == 0 ? 0 : cam == 3 || cam == 9 ? 3 : cam == tgt ? tgt : 0;
                if (want != navState.trailFocusID) {
                    navState.glidePrev = firstFrame ? -1 : navState.trailFocusID;
                    navState.glideStart = currentFrameTime;
                    navState.trailFocusID = want; navState.validTrailPoints = 0; navState.trailHead = 0;
                    if (route.loaded) buildPathVbo(route, eph, resources, navState, navState.glidePrev);
                    printf("Drawing frame: %s (%s) at day %.3f\n", want == 0 ? "Sun" : want == 3 ? "Earth" : want == 4 ? "Mars" : "body",
                           navState.frameMode == 0 ? "auto" : "locked", navState.playbackFrame * eph.dt / 86400);
                }
                auto fadeFor = [&](int id) { return id == 3 ? 3 * soiE : id == tgt ? 3 * soiT : 0.0; };
                navState.fadeR[1] = (float)fadeFor(navState.trailFocusID);
                if (navState.glidePrev >= 0) {
                    double w = std::min(1.0, (currentFrameTime - navState.glideStart) / 1.5);
                    w = w * w * (3 - 2 * w);
                    if (w >= 1) navState.glidePrev = -1;
                    else {
                        double3 d = bodyAt(navState.glidePrev) - bodyAt(navState.trailFocusID);
                        navState.glideK = (float)(1 - w);
                        navState.glideNow[0] = (float)d.x; navState.glideNow[1] = (float)d.y; navState.glideNow[2] = (float)d.z;
                        navState.fadeR[0] = (float)fadeFor(navState.glidePrev);
                    }
                }
            }
            double3 h_anchorPos = lerpAt(resources.d_history + (size_t)navState.trailFocusID * resources.historyFrames);
            double3 rel = make_double3(h_anchorPos.x - origin.x, h_anchorPos.y - origin.y, h_anchorPos.z - origin.z);
            cachedTrailAnchor = glm::vec3((float)rel.x, (float)rel.y, (float)rel.z);
            navState.trailAnchorLo[0] = (float)(rel.x - (double)cachedTrailAnchor.x);
            navState.trailAnchorLo[1] = (float)(rel.y - (double)cachedTrailAnchor.y);
            navState.trailAnchorLo[2] = (float)(rel.z - (double)cachedTrailAnchor.z);

            firstFrame = false;
        }

        glm::vec3 cameraPos = calculateCameraPos(cachedCamTarget, camDistance, camPitch, camYaw);
        // Near plane follows the camera's height above the target's surface (zoomed in to 1 km it is 100 m).
        float nearPlane = std::min(0.1f, std::max(1e-5f, 0.5f * (navState.focusCameraID == 99 ? 0.5f * camDistance : camDistance - camMinDistance + 0.001f)));
        glm::mat4 projection = glm::perspective(glm::radians(45.0f), 1024.0f / 768.0f, nearPlane, 100000000.0f);
        glm::mat4 view = glm::lookAt(cameraPos, cachedCamTarget, glm::vec3(0.0f, 1.0f, 0.0f));

        glUseProgram(trailShaderProgram);
        glUniform3fv(glGetUniformLocation(trailShaderProgram, "trailAnchorPos"), 1, glm::value_ptr(cachedTrailAnchor));
        renderScene(navState, resources, projection, view, shaderProgram, trailShaderProgram, cachedTrailAnchor);

        // Unattended check: screenshot and close after --auto-exit seconds.
        if (cli.autoExit > 0 && currentFrameTime - startTime >= cli.autoExit && !job.running) {
            if (!cli.screenshot.empty()) saveScreenshot(window, cli.screenshot, offscreen, fbW, fbH);
            if (navState.isNavMode && playStartFrame >= 0) {
                double sim = (navState.playbackFrame - playStartFrame) * eph.dt;
                double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - playStartClock).count();
                printf("Playback: %.2f simulated s in %.3f wall s (system clock) at %.0fx real time: %.4f of the set speed\n",
                       sim, wall, navState.playbackSpeed, wall > 0 ? sim / wall / navState.playbackSpeed : 0.0);
            }
            glfwSetWindowShouldClose(window, true);
        }

        glfwSwapBuffers(window);
        glfwPollEvents();
    }

    // --- CLEAN SHUTDOWN ---
    if (!navState.isNavMode) {
        simulationRunning = false;
        if (navState.physThread.joinable()) navState.physThread.join();
    }
    if (job.thread.joinable()) job.thread.join();

    cudaFree(resources.d_mass);
    cudaFree(resources.d_radius);
    cudaFree(resources.d_pos);
    cudaFree(resources.d_vel);
    cudaFree(resources.d_history);
    cudaFree(resources.d_spin);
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

    if (fbo) { glDeleteFramebuffers(1, &fbo); glDeleteRenderbuffers(1, &fboColor); glDeleteRenderbuffers(1, &fboDepth); }
    glfwTerminate();
    return 0;
}

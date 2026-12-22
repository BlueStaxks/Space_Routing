// The windowed viewer: plays back a saved route, and searches a new one from the frame on screen (key 1).
#include "app.h"
#include "body_rotation.h"
#include "route_trip.h"
#include "search.h"
#include "solar_system_data.h"
#include "text.h"
#include "viewer_route.h"
#include <GLFW/glfw3.h>
#include <glm/gtc/matrix_transform.hpp>

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iterator>
#include <mutex>
#include <thread>

namespace {

constexpr int kSun = 0, kEarth = 3, kMars = 4, kJupiter = 5, kSaturn = 6, kMoon = 9, kTitan = 16;
constexpr int kShip = 99;   // as a camera target

// What the camera can follow. C goes through the bodies of the route.
const struct { int key, id; } kCameraTargets[] = {
    { GLFW_KEY_E, kEarth }, { GLFW_KEY_M, kMoon }, { GLFW_KEY_S, kShip }, { GLFW_KEY_A, kMars }, { GLFW_KEY_U, kSun },
    { GLFW_KEY_J, kJupiter }, { GLFW_KEY_G, kSaturn }, { GLFW_KEY_N, kTitan },
};
// Playback speeds of [ and ], multiples of real time.
const double kSpeeds[] = { 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000,
                           100000, 200000, 500000, 1e6, 2e6, 5e6, 1e7, 2e7, 5e7, 1e8 };

// Mouse and wheel change it in GLFW callbacks, which carry no object.
struct Camera {
    float distance = 900.0f;        // from the target's centre, Mm
    float minDistance = 6.372f;     // the target's surface + 1 km (ship: 0.5 km), set for every picture
    float yaw = 0.0f, pitch = 0.5f; // rad
    float sensitivity = 0.0017f;    // radians per pixel of mouse movement
    float lastX = 0, lastY = 0;
    bool mouseSeen = false;
    glm::vec3 position() const {    // relative to the target
        return glm::vec3(distance * cos(pitch) * sin(yaw), distance * sin(pitch), distance * cos(pitch) * cos(yaw));
    }
} camera;

void onMouse(GLFWwindow*, double x, double y) {
    if (!camera.mouseSeen) { camera.lastX = (float)x; camera.lastY = (float)y; camera.mouseSeen = true; }
    const float dx = (float)(x - camera.lastX), dy = (float)(camera.lastY - y);
    camera.lastX = (float)x; camera.lastY = (float)y;
    camera.yaw -= dx * camera.sensitivity;
    camera.pitch = std::min(1.5f, std::max(-1.5f, camera.pitch + dy * camera.sensitivity));
}

// Zoom by height above the surface, 10% per notch, so it slows down near the ground.
void onWheel(GLFWwindow*, double, double notches) {
    const float h = (camera.distance - camera.minDistance) * (float)pow(0.9, notches);
    camera.distance = std::min(2e7f, camera.minDistance + std::max(h, 0.0f));
}

// F11: borderless full screen on the monitor the window is mostly on, and back to the window it was.
void toggleFullscreen(GLFWwindow* window) {
    static int wx = 100, wy = 100, ww = 1600, wh = 1200;
    if (glfwGetWindowMonitor(window)) {
        glfwSetWindowMonitor(window, NULL, wx, wy, ww, wh, 0);
        return;
    }
    glfwGetWindowPos(window, &wx, &wy); glfwGetWindowSize(window, &ww, &wh);
    int n = 0; GLFWmonitor** ms = glfwGetMonitors(&n);
    GLFWmonitor* best = glfwGetPrimaryMonitor(); long bestArea = -1;
    for (int i = 0; i < n; i++) {
        int mx, my; glfwGetMonitorPos(ms[i], &mx, &my);
        const GLFWvidmode* m = glfwGetVideoMode(ms[i]);
        long ox = std::max(0, std::min(wx + ww, mx + m->width) - std::max(wx, mx));
        long oy = std::max(0, std::min(wy + wh, my + m->height) - std::max(wy, my));
        if (ox * oy > bestArea) { bestArea = ox * oy; best = ms[i]; }
    }
    const GLFWvidmode* m = glfwGetVideoMode(best);
    glfwSetWindowMonitor(window, best, 0, 0, m->width, m->height, m->refreshRate);
}

// Playback speed for the title: 20,000,000x (digits grouped by thousands).
std::string speedText(double v) {
    std::string d = std::to_string((long long)llround(v)), o;
    for (size_t i = 0; i < d.size(); i++) { if (i && (d.size() - i) % 3 == 0) o += ','; o += d[i]; }
    return o + "x";
}

double3 lerp(double3 a, double3 b, double u) { return a + u * (b - a); }
glm::vec3 toFloat(double3 v) { return glm::vec3((float)v.x, (float)v.y, (float)v.z); }
double distanceTo(glm::vec3 eye, double3 p) { return norm(p - make_double3(eye.x, eye.y, eye.z)); }

// The instant a picture shows, between two stored frames.
struct Instant { int frame = 0, next = 0; double frac = 0, sec = 0; };

class Viewer {
public:
    explicit Viewer(const CliOptions& cli) : cli(cli), cfg(cli.cfg), outDir(cli.outDir) {}
    int run();

private:
    // Start and end
    bool load();
    bool openWindow();
    void closeWindow();
    void saveScreenshot() const;
    // Every picture
    void handleInputs();
    bool pressed(int key);
    void showWholeRoute();
    void lookAt(int target);
    void goToEclipse();
    void startSearch();
    void takeFinishedSearch();
    Instant shownInstant() const;
    void advancePlayback(double wallSec);
    double playbackEnd() const;
    std::string titleText();
    std::string routeTitle() const;
    std::string seedText() const;
    void updatePaths(const Instant& now);
    void drawPicture(const Instant& now);
    void addRings(Scene& s, const Instant& now, double3 origin, glm::vec3 eye, double mmPerPx) const;
    void addShip(Scene& s, const Instant& now, double3 origin, glm::vec3 eye, double mmPerPx) const;
    void reportShipGap(const Instant& now, double3 shipPos, double distance, double mmPerPx) const;
    // Positions (heliocentric, Mm)
    double3 bodyAt(int body, const Instant& now) const { return lerp(eph.bodyPos(body, now.frame), eph.bodyPos(body, now.next), now.frac); }
    double3 bodyAt(int body, double t) const { double3 p, v; fullSample(eph.hostFull(), body, t, p, v); return p; }
    double3 shipAt(const Instant& now) const;
    double3 lightFrom(int source, int body, double t) const;
    std::vector<float4> shadowsOn(int body, const Instant& now, double reach, double least, bool fullOnly) const;
    int lastRouteVertex(double t) const;

    bool interplanetary() const { return route.general() || cfg.targetId != cfg.moonId; }
    int startBody() const { return route.general() ? route.from : cfg.earthId; }
    int cameraTarget() const { return focus == kShip && !route.loaded ? kEarth : focus; }
    // The body everything is drawn around: V's choice, or on a Moon trip T / Y's.
    int frameBody() const { return interplanetary() ? frames[frameAt] : moonTripFrame; }
    const char* frameName() const { return kBodyNames[frameBody()]; }
    std::string dateOf(double frame) const { return calendarAll(bodies.epochJD + (bodies.frame0OffsetSec + frame * eph.dt) / 86400.0); }

    const CliOptions& cli;
    MissionConfig cfg;
    const std::string outDir;
    BodySet bodies;
    Ephemeris eph;
    ViewerRoute route;

    // Unattended runs (--auto-exit) never show a window: they draw into a framebuffer object.
    const bool offscreen = cli.autoExit > 0;
    GLFWwindow* window = nullptr;
    GLuint fbo = 0, fboColor = 0, fboDepth = 0;
    int fbW = 2400, fbH = 1800;
    Renderer renderer;
    bool keyWas[GLFW_KEY_LAST + 1] = {};
    std::string notice;          // shown in the title for a moment
    double noticeUntil = 0;

    double playback = 0;                      // the true time, in frames
    double speed = 5000, speedBeforeRealTime = 5000;   // multiple of real time; R toggles 1x and the one before
    bool paused = false;
    bool lightDelay = false;                  // L
    int focus = kEarth;                       // camera target
    std::vector<int> frames{ kSun };          // V, interplanetary trips: the Sun (or the planet the trip stays at), the start and the target
    size_t frameAt = 0;
    int moonTripFrame = kEarth;               // T / Y, Moon trip
    int swarmMode = 0;                        // H: 0 dim, 1 hidden, 2 full brightness
    bool showFine = true, showMarkers = true; // F, B

    bool pathsBuilt = false;                  // the renderer holds this route's paths
    double glideStart = -1;                   // when the frame body last changed (-1: no glide)
    int trailBody = -1;                       // the body the trails are recorded around
    unsigned pictures = 0;

    // The search (key 1) runs beside the playback.
    std::thread searchThread;
    std::atomic<bool> searching{ false }, searchDone{ false };
    std::mutex stageLock;
    std::string stage;
    int searchFrame = 0;
    bool found = false;
};

// ---------------------------------------------------------------------------------------------
// Start and end
// ---------------------------------------------------------------------------------------------
bool Viewer::load() {
    std::filesystem::create_directories(outDir.empty() ? "." : outDir);
    // The bodies of the ephemeris being shown (its .bodies.txt sidecar, or the legacy tables).
    if (!bodySetForEphemeris(cli.ephemeris, bodies)) return false;
    if (!eph.load(cli.ephemeris, bodies.mass, bodies.spin, cfg)) return false;
    playback = std::min(std::max(cli.startFrame, 0), eph.numFrames - 1);
    if (route.load(outDir, eph, cfg)) {
        playback = route.startFrame;
        // Searching again (key 1) keeps the saved route's orbits unless the command line sets them.
        if (!route.general()) applyOrbitAltitudes(cfg, route.parkingAltKm, route.lunarAltKm);
        printf("Playing back the saved route.%s\n", route.general() ? "" : " Press 1 to search again from the frame on screen.");
    } else {
        printf("\nNo saved route: press 1 to search one from the frame on screen.\n");
    }
    applyOrbitAltitudes(cfg, cli.parkingAltKm, cli.lunarAltKm);   // checked in parseCli

    if (cli.playbackFrame >= 0) playback = std::min(cli.playbackFrame, eph.numFrames - 1);
    // Speed 0 (automatic): the whole flight in about a minute.
    if (cli.speed > 0) speed = cli.speed;
    else if (route.loaded && route.flightHours > 0) speed = route.flightHours * 3600.0 / 60.0;
    if (cli.camDistance > 0) camera.distance = (float)cli.camDistance;
    if (cli.focus >= 0) { focus = cli.focus; moonTripFrame = focus == kShip ? kEarth : focus; }
    else if (route.general()) {
        showWholeRoute();
        if (cli.camDistance > 0) camera.distance = (float)cli.camDistance;
    }
    const int start = startBody();
    if (route.general()) frames = { centreOf(route.from, route.to) };   // around a planet: every line as seen from it
    for (int body : { planetOf(start), start, route.general() ? planetOf(cfg.targetId) : cfg.targetId, cfg.targetId })
        if (std::find(frames.begin(), frames.end(), body) == frames.end()) frames.push_back(body);
    const bool aroundPlanet = route.general() && frames[0] != kSun;
    if (aroundPlanet) frames.push_back(kSun);              // (V gets there; "sun" in the settings means the planet here)
    if (const int body = cli.frame == kTargetFrame ? cfg.targetId : cli.frame; body >= 0 && !(aroundPlanet && body == kSun)) {
        if (std::find(frames.begin(), frames.end(), body) == frames.end()) frames.push_back(body);
        frameAt = std::find(frames.begin(), frames.end(), body) - frames.begin();
    }
    swarmMode = cli.swarmMode;
    lightDelay = cli.lightDelay;
    showMarkers = cli.showMarkers;
    showFine = cli.showFine;
    if (cli.mouseSensitivity > 0) camera.sensitivity = (float)cli.mouseSensitivity;
    if (cli.camYawDeg > -999) camera.yaw = (float)(cli.camYawDeg / kDeg);
    if (cli.camPitchDeg > -999) camera.pitch = (float)std::min(1.5, std::max(-1.5, cli.camPitchDeg / kDeg));
    return true;
}

bool Viewer::openWindow() {
    if (!glfwInit()) { printf("Cannot start GLFW\n"); return false; }
    // On screen: maximized (default), borderless full screen on the main monitor, or a window of the set
    // size; F11 toggles full screen.
    if (offscreen) glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
    else if (cli.windowMode == "maximized") glfwWindowHint(GLFW_MAXIMIZED, GLFW_TRUE);
    const bool sized = !offscreen && cli.windowMode == "window";
    window = glfwCreateWindow(offscreen ? fbW : sized ? cli.windowW : 1600, offscreen ? fbH : sized ? cli.windowH : 1200,
                              "Full Solar System Orbit", NULL, NULL);
    if (!window) { printf("Cannot open an OpenGL window\n"); glfwTerminate(); return false; }
    if (!offscreen && cli.windowMode == "fullscreen") toggleFullscreen(window);
    glfwMakeContextCurrent(window);
    glfwSwapInterval(1);   // vsync: at most one picture per screen refresh (without it the GPU ran flat out)
    glfwSetCursorPosCallback(window, onMouse);
    glfwSetScrollCallback(window, onWheel);
    if (!offscreen) glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_DISABLED);
    glewExperimental = GL_TRUE;
    glewInit();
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
    }
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_LEQUAL);
    glEnable(GL_PROGRAM_POINT_SIZE);
    renderer.init(offscreen);
    return true;
}

void Viewer::closeWindow() {
    renderer.release();
    if (fbo) { glDeleteFramebuffers(1, &fbo); glDeleteRenderbuffers(1, &fboColor); glDeleteRenderbuffers(1, &fboDepth); }
    glfwTerminate();
}

void Viewer::saveScreenshot() const {
    const size_t row = (size_t)fbW * 3;
    std::vector<unsigned char> px(row * fbH), flip(row * fbH);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glReadBuffer(offscreen ? GL_COLOR_ATTACHMENT0 : GL_BACK);
    glReadPixels(0, 0, fbW, fbH, GL_RGB, GL_UNSIGNED_BYTE, px.data());
    for (int y = 0; y < fbH; y++) memcpy(&flip[y * row], &px[(fbH - 1 - y) * row], row);
    const std::filesystem::path path(cli.screenshot);
    if (path.has_parent_path()) std::filesystem::create_directories(path.parent_path());
    if (stbi_write_png(cli.screenshot.c_str(), fbW, fbH, 3, flip.data(), (int)row))
        printf("Screenshot saved to %s (%dx%d)\n", cli.screenshot.c_str(), fbW, fbH);
    else
        printf("Cannot write the screenshot %s\n", cli.screenshot.c_str());
}

int Viewer::run() {
    if (!load() || !openWindow()) return 1;
    const double start = glfwGetTime(), startPlayback = playback;
    const auto startClock = std::chrono::steady_clock::now();
    double last = start, lastTitle = 0;
    while (!glfwWindowShouldClose(window)) {
        handleInputs();
        takeFinishedSearch();
        const double wall = glfwGetTime();
        const Instant now = shownInstant();
        advancePlayback(wall - last);
        last = wall;
        if (wall - lastTitle > 0.2) { lastTitle = wall; glfwSetWindowTitle(window, titleText().c_str()); }
        updatePaths(now);
        drawPicture(now);

        // Unattended check: screenshot and close after --auto-exit seconds.
        if (offscreen && wall - start >= cli.autoExit && !searching) {
            if (!cli.screenshot.empty()) saveScreenshot();
            const double sim = (playback - startPlayback) * eph.dt;
            const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - startClock).count();
            printf("Playback: %.2f simulated s in %.3f wall s (system clock) at %.0fx real time: %.4f of the set speed\n", sim, sec, speed,
                   sim / sec / speed);
            glfwSetWindowShouldClose(window, true);
        }
        glfwSwapBuffers(window);
        glfwPollEvents();
    }
    if (searchThread.joinable()) searchThread.join();
    closeWindow();
    return 0;
}

// ---------------------------------------------------------------------------------------------
// Keys and the search
// ---------------------------------------------------------------------------------------------
// True once per key press.
bool Viewer::pressed(int key) {
    const bool down = glfwGetKey(window, key) == GLFW_PRESS, was = keyWas[key];
    keyWas[key] = down;
    return down && !was;
}

// A general trip as a whole: from above, the Sun in the middle.
void Viewer::showWholeRoute() {
    const int centre = route.general() ? centreOf(route.from, route.to) : kSun;
    double reach = 0;
    for (int f = route.startFrame; f < (int)route.ship.size(); f++) reach = std::max(reach, norm(route.ship[f] - eph.bodyPos(centre, f)));
    focus = centre;
    camera.pitch = 1.5f;
    camera.distance = (float)(1.1 * reach / tan(glm::radians(22.5)));
}

// Points the camera at a body or the ship. It keeps its distance if the body can be seen from there: at least some 3
// pixels wide, and not larger than the picture. Else it goes to where the body, and the route's orbit around it, fill a
// good part of the picture.
void Viewer::lookAt(int target) {
    if (target == kSun && route.general()) { showWholeRoute(); return; }
    focus = target;
    if (target == kShip) return;
    const double radius = bodies.radius[target], size = radius / camera.distance;
    if (size > 8e-4 && size < 0.5) return;
    double high = 0;                                 // the orbit's highest point
    if (route.general() && target == route.from) high = radius + 1e-3 * route.parkingHighKm;
    if (route.general() && target == route.to) high = std::max(high, radius + 1e-3 * route.targetHighKm);
    camera.distance = (float)std::max(8 * radius, 3 * high);
    if (camera.pitch > 1.4f) camera.pitch = 0.5f;    // (it looked down on the whole route)
}

void Viewer::handleInputs() {
    if (pressed(GLFW_KEY_ESCAPE)) glfwSetWindowShouldClose(window, true);
    for (auto& t : kCameraTargets) if (pressed(t.key)) lookAt(t.id);
    if (pressed(GLFW_KEY_C) && route.loaded) {       // the start, every slingshot, the target, the ship, and again
        std::vector<int> stops = route.stops(cfg);
        stops.push_back(kShip);
        const auto at = std::find(stops.begin(), stops.end(), focus);
        lookAt(at == stops.end() || at + 1 == stops.end() ? stops[0] : at[1]);
    }
    if (pressed(GLFW_KEY_X)) goToEclipse();
    if (pressed(GLFW_KEY_1) && !searchThread.joinable()) {
        if (!route.general()) startSearch();
        else { notice = "1 searches Moon and Mars routes only: this trip is searched with SIM (main.cpp)"; noticeUntil = glfwGetTime() + 4; }
    }

    // The body everything is drawn around. Interplanetary trip: Sun -> start -> target -> Sun. Moon trip: Earth or Sun.
    if (pressed(GLFW_KEY_T)) moonTripFrame = kEarth;
    if (pressed(GLFW_KEY_Y)) moonTripFrame = kSun;
    if (pressed(GLFW_KEY_V)) {
        if (interplanetary()) frameAt = (frameAt + 1) % frames.size();
        else printf("V: the Moon trip uses T / Y for its trails.\n");
    }

    // What is shown
    if (pressed(GLFW_KEY_H)) swarmMode = (swarmMode + 1) % 3;   // dim -> hidden -> full brightness
    if (pressed(GLFW_KEY_F)) showFine = !showFine;
    if (pressed(GLFW_KEY_B)) showMarkers = !showMarkers;
    if (pressed(GLFW_KEY_L)) lightDelay = !lightDelay;
    if (pressed(GLFW_KEY_F11)) toggleFullscreen(window);

    // Speed: [ ] step through kSpeeds, R jumps to 1x and back, Space pauses.
    const int n = (int)std::size(kSpeeds);
    const int cur = std::max(0, (int)(std::upper_bound(kSpeeds, kSpeeds + n, speed * 1.0001) - kSpeeds) - 1);
    if (pressed(GLFW_KEY_RIGHT_BRACKET)) speed = kSpeeds[std::min(cur + 1, n - 1)];
    if (pressed(GLFW_KEY_LEFT_BRACKET)) speed = kSpeeds[std::max(cur - 1, 0)];
    if (pressed(GLFW_KEY_R)) {
        if (speed != 1.0) { speedBeforeRealTime = speed; speed = 1.0; }
        else speed = speedBeforeRealTime;
    }
    if (pressed(GLFW_KEY_SPACE)) paused = !paused;
}

// X: to the next eclipse on the body the camera follows (Earth: the Moon's shadow, a solar eclipse; the Moon: Earth's, a
// lunar one), or on Earth if that body has none. It plays in 25 seconds, seen from the sunny side. After the last one
// comes the first again.
void Viewer::goToEclipse() {
    const int first = route.loaded ? route.startFrame : 0, count = (int)playbackEnd() - first;
    if (count < 2) return;
    auto instant = [&](int k) {
        Instant at;
        at.frame = at.next = first + k % count;
        at.sec = at.frame * eph.dt;
        return at;
    };
    // The core of a shadow (dark, or a ring of Sun left around the body), not the half-shade alone; only of bodies
    // that look at least 3/4 as wide as the Sun.
    auto cores = [&](int body, const Instant& at) { return shadowsOn(body, at, bodies.radius[body], 0.75, true); };
    auto eclipse = [&](int body, int k) { return !cores(body, instant(k)).empty(); };

    int body = cameraTarget();
    if (body == kShip || body == kSun) body = kEarth;
    for (;; body = kEarth) {
        int k = std::min(std::max((int)playback - first, 0), count - 1);
        const int last = k + count;
        while (k < last && eclipse(body, k)) k++;    // past the one on screen
        while (k <= last && !eclipse(body, k)) k++;
        if (k <= last) {
            const Instant start = instant(k);
            int frames = 1;
            while (start.frame + frames < first + count && eclipse(body, k + frames)) frames++;
            playback = start.frame;
            speed = std::max(1.0, frames * eph.dt / 25);

            // From the Sun's direction. A small body's shadow can fall near a pole: turned towards where it is
            // halfway through, by up to 45 degrees.
            const Instant middle = instant(k + frames / 2);
            const double3 sun = lightFrom(kSun, body, middle.sec), toSun = 1 / norm(sun) * sun;
            const float4 b = cores(body, middle)[0];
            const double3 at = make_double3(b.x, b.y, b.z), aside = at - dot(at, toSun) * toSun;
            const double turn = b.w < bodies.radius[body] ? 1 / std::max(bodies.radius[body], norm(aside)) : 0;
            const double3 from = toSun + turn * aside;
            camera.distance = (float)(4 * bodies.radius[body]);
            camera.pitch = (float)asin(from.y / norm(from));
            camera.yaw = (float)atan2(from.x, from.z);
            break;
        }
        if (body == kEarth) { notice = "X: no eclipse during this flight"; noticeUntil = glfwGetTime() + 4; return; }
    }
    focus = body;
    paused = false;
    renderer.restartTrails();
}

// 1: route search from the frame on screen.
void Viewer::startSearch() {
    const int latest = eph.numFrames - 1 - (int)((cfg.bwdT2FirstHours + cfg.reserveAfterArrivalHours) * 3600 / eph.dt);
    if (latest < 0) {
        printf("This ephemeris is too short to search a route to %s.\n", targetName(cfg));
        return;
    }
    searchFrame = (int)playback;
    if (searchFrame > latest) {
        printf("Too close to the end of the ephemeris; starting the search at frame %d instead.\n", latest);
        searchFrame = latest;
    }
    printf("\n--- ROUTE SEARCH from frame %d (day %.3f) ---\n", searchFrame, searchFrame * eph.dt / 86400);
    stage = "starting";
    searching = true;
    searchThread = std::thread([this, config = cfg] {
        found = runRouteSearch(eph, config, searchFrame, outDir, [this](const std::string& s) {
            std::lock_guard<std::mutex> l(stageLock);
            stage = s;
        }).found;
        searchDone = true;
        searching = false;
    });
}

// A finished search: load what it saved and play it from its start.
void Viewer::takeFinishedSearch() {
    if (!searchDone.exchange(false)) return;
    searchThread.join();
    ViewerRoute r;
    if (!found || !r.load(outDir, eph, cfg)) return;
    route = std::move(r);
    playback = route.startFrame;
    pathsBuilt = false;
    renderer.restartTrails();
}

// ---------------------------------------------------------------------------------------------
// Time
// ---------------------------------------------------------------------------------------------
// Light delay (L): the picture shows the scene as its light left it, at the true time minus the camera's
// distance from its target over c. Everything (bodies, ship, paths, trails, markers) is drawn at that one
// instant, so nothing near the target separates; for an object at another distance the light time differs,
// but that moves it by at most v/c = 1e-4 rad on screen (under a quarter of a pixel). The title clock stays
// the true time.
Instant Viewer::shownInstant() const {
    const double f = std::max(0.0, playback - (lightDelay ? camera.distance / C_SPEED / eph.dt : 0.0));
    Instant n;
    n.frame = std::min((int)f, eph.numFrames - 1);
    n.next = std::min(n.frame + 1, eph.numFrames - 1);
    n.frac = n.next > n.frame ? f - n.frame : 0.0;
    n.sec = (n.frame + n.frac) * eph.dt;
    return n;
}

// Driven by the wall clock: speed N is N simulated seconds per real second, whatever the frame rate.
void Viewer::advancePlayback(double wallSec) {
    if (!paused) playback += speed * wallSec / eph.dt;
    if (playback >= playbackEnd()) playback = route.loaded ? route.startFrame : 0;
}

// In frames: the end of the bodies file, or of the parked days saved with the route.
double Viewer::playbackEnd() const {
    const double end = eph.numFrames;
    return route.loaded && route.playEndT > 0 ? std::min(end, route.playEndT / eph.dt) : end;
}

// ---------------------------------------------------------------------------------------------
// Title
// ---------------------------------------------------------------------------------------------
std::string Viewer::titleText() {
    if (glfwGetTime() < noticeUntil) return notice;
    if (searching) {
        std::lock_guard<std::mutex> l(stageLock);
        return fmt("ROUTE SEARCH from %s (frame %d, day %.2f) | %s...", dateOf(searchFrame).c_str(), searchFrame, searchFrame * eph.dt / 86400,
                   stage.c_str());
    }
    // Which body the camera follows and how high above it.
    const int id = cameraTarget();
    const char* name = id == kShip ? "ship" : kBodyNames[id];
    const double km = id == kShip ? camera.distance * 1000.0 : (camera.distance - camera.minDistance) * 1000.0 + 1.0;
    const char* up = id == kShip ? "away" : "up";
    const std::string cam = km < 10000 ? fmt(" | camera: %s, %.1f km %s", name, km, up) : fmt(" | camera: %s, %.0f Mm %s", name, km / 1000, up);
    const std::string pace = speedText(speed) + (paused ? " | PAUSED" : "");
    if (!route.loaded) return "NAV | " + dateOf(playback) + " | speed " + pace + cam + " | press 1 to search a route from here";
    return routeTitle() + " | " + pace + seedText() + (lightDelay ? " | light delay on (L)" : " | light delay off (L)") + cam +
           (interplanetary() ? fmt(" | frame %s (V)", frameName()) : "");
}

// The route's numbers, the date and what the ship is doing. KST only and interplanetary flights in days, so
// that a long title is not cut before the date.
std::string Viewer::routeTitle() const {
    const ViewerRoute& r = route;
    auto kst = [&](double frame) { const std::string d = dateOf(frame); return d.substr(0, d.find(" (")); };
    std::string s = "ROUTE" + (r.general() ? std::string(" ") + kBodyNames[r.from] + " to " + kBodyNames[r.to] : "") + " | departs " + kst(r.startFrame) + " | flight " +
                    (interplanetary() ? fmt("%.1f d", r.flightHours / 24.0) : fmt("%.2f h", r.flightHours));
    auto orbit = [](double low, double high) { return high > low + 1 ? fmt("%.0f x %.0f", low, high) : fmt("%.0f", low); };
    s += " | orbits " + orbit(r.parkingAltKm >= 0 ? r.parkingAltKm : 185, r.parkingHighKm) + " -> " + orbit(r.lunarAltKm >= 0 ? r.lunarAltKm : 100, r.targetHighKm) + " km";
    s += fmt(" | push %.1f m/s", r.pushMs);
    if (!r.wayBurns.empty()) s += fmt(" | %s %.1f m/s", r.wayBurns.size() > 1 ? "on the way" : "middle push", r.middleMs);
    for (const auto& p : r.slingshots) s += fmt(" | %s pass %.1f km", kBodyNames[p.body], p.altKm);
    s += fmt(" | brake %.1f m/s", r.brakeMs);
    if (!r.gradual) s += " | INSTANT burns (route saved by an older version: press 1 to search again)";
    if (!r.verified) s += " | VERIFY FAILED";
    s += " | " + kst(playback);

    const double t = playback * eph.dt;
    auto burning = [&](const char* what, double from, double to) {
        if (t >= from && t < to) s += fmt(" | BURNING %s, %.0f s left", what, ceil(to - t));
    };
    if (r.gradual) { burning("push", r.burn1Start, r.burn1End); burning("brake", r.burn2Start, r.burn2End); }
    for (const auto& b : r.wayBurns) burning(b.body < 0 ? "middle push" : "at the slingshot", b.start, b.end);
    if (r.inOrbitT > 0 && t >= r.inOrbitT && r.parkedDays > 0) {
        std::string target = kBodyNames[cfg.targetId];
        for (char& c : target) c = (char)toupper((unsigned char)c);
        s += fmt(" | IN %s ORBIT, day %.0f of %.0f", target.c_str(), std::min(floor((t - r.inOrbitT) / 86400.0) + 1, ceil(r.parkedDays)), ceil(r.parkedDays - 1e-6));
    }
    return s;
}

// Which seed a Titan route came from, and how much later or earlier the other one's route arrives.
std::string Viewer::seedText() const {
    const ViewerRoute& r = route;
    if (!r.denseRoute || r.general()) return "";
    std::string s = r.fromSwarm ? " | swarm search A/B/C + fine-tune" : " | designer seed + fine-tune";
    if (r.swarmInOrbitT > 0 && r.designerInOrbitT > 0) {
        const double h = (r.fromSwarm ? 1 : -1) * (r.designerInOrbitT - r.swarmInOrbitT) / 3600.0;
        const char* other = r.fromSwarm ? "designer" : "swarm";
        s += fabs(h) < 0.05 ? fmt("; %s route the same", other) : fmt("; %s route %.1f h %s", other, fabs(h), h >= 0 ? "later" : "earlier");
    }
    return s;
}

// ---------------------------------------------------------------------------------------------
// The picture
// ---------------------------------------------------------------------------------------------
// The paths are rebuilt when the frame body changes; on an interplanetary trip they glide there in 1.5 s.
void Viewer::updatePaths(const Instant& now) {
    const int body = frameBody();
    if (body != trailBody) { trailBody = body; renderer.restartTrails(); }
    if (!route.loaded || (pathsBuilt && renderer.paths().body == body)) return;
    const int prev = interplanetary() && pathsBuilt ? renderer.paths().body : -1;
    std::vector<float4> vertices;
    PathSet set = buildPaths(route, eph, cfg, body, prev, now.sec, vertices);
    renderer.setPaths(std::move(set), vertices);
    pathsBuilt = true;
    glideStart = prev >= 0 ? glfwGetTime() : -1;
    if (interplanetary()) printf("Drawing frame: %s\n", frameName());
}

// The route line's last vertex not after t (an index into routeVerts), or -1.
int Viewer::lastRouteVertex(double t) const {
    const PathSet& P = renderer.paths();
    if (P.routeVerts.size() < 2) return -1;
    const auto after = std::upper_bound(P.routeVerts.begin(), P.routeVerts.end(), t, [&](double x, int v) { return x < P.t[v]; });
    return (int)(after - P.routeVerts.begin()) - 1;
}

// The ship. A Titan route or one of the general search (dense route line): on the drawn line between its two vertices around this instant, in
// the line's drawing frame, so the marker sits on the line however sharp the bend; elsewhere, and on other
// routes, between the stored frames.
double3 Viewer::shipAt(const Instant& now) const {
    const PathSet& P = renderer.paths();
    const int k = route.denseRoute ? lastRouteVertex(now.sec) : -1;
    if (k < 0 || k + 1 >= (int)P.routeVerts.size()) return lerp(route.ship[now.frame], route.ship[now.next], now.frac);
    const int a = P.routeVerts[k], b = P.routeVerts[k + 1];
    return lerp(P.rel[a], P.rel[b], (now.sec - P.t[a]) / (P.t[b] - P.t[a])) + bodyAt(P.body, now);
}

// Where the light arriving at a body at time t shows another one, from its centre. With the light delay on, that
// light left the Sun r / c ago (8 minutes for Earth, 80 for Saturn), and passed a body that shades this one d / c
// ago. The body also moves through the light, which turns the direction it arrives from forward by v / c; both
// together give the line between the two at the moment the light left. That moves the day/night line by about
// 0.01 degrees at most.
double3 Viewer::lightFrom(int source, int body, double t) const {
    const double3 d = bodyAt(source, t) - bodyAt(body, t);
    if (!lightDelay) return d;
    const double left = std::max(0.0, t - norm(d) / C_SPEED);
    return bodyAt(source, left) - bodyAt(body, left);
}

// The bodies whose shadow falls on a ball of `reach` Mm around a body: their places from its centre (lightFrom) and radii.
// The half-shade counts too unless fullOnly. Left out: those that look smaller than `least` Suns from everywhere on the ball.
std::vector<float4> Viewer::shadowsOn(int body, const Instant& now, double reach, double least, bool fullOnly) const {
    std::vector<float4> found;
    const double3 here = bodyAt(body, now), sun = lightFrom(kSun, body, now.sec);
    const double sunRadius = bodies.radius[kSun], sunFar = norm(sun);
    for (int j = kSun + 1; j < NUM_BODIES; j++) {
        const double radius = bodies.radius[j];
        if (j == body || radius * sunFar < least * sunRadius * (norm(bodyAt(j, now) - here) - reach)) continue;
        const double3 at = lightFrom(j, body, now.sec);
        const double part = dot(at, sun) / (sunFar * sunFar);   // of the way to the Sun
        // There the lines from the ball to the Sun's centre fill a disc of the first radius, and those from one point of
        // the ball to the whole Sun one of the second: the shadow is full where the body covers all of the second disc.
        const double beam = reach * (1 - part) + (fullOnly ? -1 : 1) * sunRadius * part;
        if (part > 0 && part < 1 && norm(at - part * sun) < beam + radius)
            found.push_back(make_float4((float)at.x, (float)at.y, (float)at.z, (float)radius));
    }
    return found;
}

void Viewer::drawPicture(const Instant& now) {
    if (!offscreen) {   // the window can be resized, maximized or full screen
        int w = 0, h = 0;
        glfwGetFramebufferSize(window, &w, &h);
        if (w > 0 && h > 0) { fbW = w; fbH = h; }
    }
    const int target = cameraTarget();
    const double3 origin = target == kShip ? shipAt(now) : bodyAt(target, now);
    camera.minDistance = target == kShip ? 0.0005f : (float)bodies.radius[target] + 0.001f;
    camera.distance = std::max(camera.distance, camera.minDistance);
    const glm::vec3 eye = camera.position();
    const double mmPerPx = tan(glm::radians(22.5)) / (0.5 * fbH);   // a pixel at distance 1

    // Trails: every second picture, at the stored frame.
    if (pictures++ % 2 == 0) {
        const double3 centre = eph.bodyPos(trailBody, now.frame);
        auto point = [&](double3 p, float color) { const glm::vec3 r = toFloat(p - centre); return make_float4(r.x, r.y, r.z, color); };
        float4 at[NUM_BODIES], ship = {};
        for (int i = 0; i < NUM_BODIES; i++) at[i] = point(eph.bodyPos(i, now.frame), (float)i);
        if (route.loaded) ship = point(route.ship[now.frame], 4.0f);
        renderer.addTrailPoint(at, route.loaded ? &ship : nullptr);
    }

    Scene s;
    const double jd = bodies.epochJD + (bodies.frame0OffsetSec + now.sec) / 86400.0;
    for (int i = 0; i < NUM_BODIES; i++) {
        const glm::vec3 p = toFloat(bodyAt(i, now) - origin);
        s.bodies[i] = make_float4(p.x, p.y, p.z, (float)bodies.radius[i]);
        const glm::vec3 l = toFloat(lightFrom(kSun, i, now.sec));
        s.toSun[i] = make_float4(l.x, l.y, l.z, 0);
        // Saturn's rings are shaded too. A tenth of the Sun's width hides 1% of its light.
        if (i != kSun) s.blockers[i] = shadowsOn(i, now, i == kSaturn ? kRingOuter : bodies.radius[i], 0.1, false);
        const BodyAxes a = bodyAxes(i, jd);
        s.turned[i] = glm::transpose(glm::mat3(toFloat(a.x), toFloat(a.y), toFloat(a.z)));
    }
    s.anchor = SplitVec(bodyAt(trailBody, now) - origin);
    if (glideStart >= 0) {
        const double w = std::min(1.0, (glfwGetTime() - glideStart) / 1.5);
        s.glide = (float)(1 - w * w * (3 - 2 * w));
        if (w >= 1) glideStart = -1;
    }
    s.swarmMode = swarmMode;
    s.showFine = showFine;
    addRings(s, now, origin, eye, mmPerPx);
    if (route.loaded) addShip(s, now, origin, eye, mmPerPx);

    // The near plane follows the camera's height above the target's surface (1 km up it is 500 m).
    const float height = target == kShip ? 0.5f * camera.distance : camera.distance - camera.minDistance + 0.001f;
    const float nearPlane = std::min(0.1f, std::max(1e-5f, 0.5f * height));
    const glm::mat4 projection = glm::perspective(glm::radians(45.0f), (float)fbW / (float)fbH, nearPlane, 100000000.0f);
    const glm::mat4 view = glm::lookAt(eye, glm::vec3(0.0f), glm::vec3(0.0f, 1.0f, 0.0f));
    glViewport(0, 0, fbW, fbH);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    renderer.draw(s, projection, view);
}

// Rings facing the camera. Colour ids: 47 / 48 ghosts, 50 + id bodies, 61 / 62 events, 63 a smaller moon the trip visits.
void Viewer::addRings(Scene& s, const Instant& now, double3 origin, glm::vec3 eye, double mmPerPx) const {
    if (interplanetary() && route.loaded) {
        // Something that was at p at time t, where it was relative to the frame body then.
        const int frame = frameBody();
        const double3 frameNow = bodyAt(frame, now);
        auto placed = [&](double3 p, double t) { return p - bodyAt(frame, t) + frameNow - origin; };
        // Faint ghosts at the ends of the route: the start at the push and the target at the brake.
        auto ghost = [&](int body, double t, float color) {
            const double3 p = placed(bodyAt(body, t), t);
            s.rings.push_back({ toFloat(p), (float)std::max(1.5 * bodies.radius[body], 9.0 * distanceTo(eye, p) * mmPerPx), color });
        };
        ghost(startBody(), route.departure(eph.dt), 47.0f);
        ghost(cfg.targetId, route.arrival(eph.dt), 48.0f);
        // The ship at the pushes on the way and at the slingshots, a fixed 8 pixels.
        auto event = [&](double t, float color) {
            double3 p;
            if (t < 0 || !route.positionAt(t, p)) return;
            p = placed(p, t);
            s.rings.push_back({ toFloat(p), (float)(8.0 * distanceTo(eye, p) * mmPerPx), color });
        };
        for (const auto& b : route.wayBurns) if (b.body < 0) event(0.5 * (b.start + b.end), 61.0f);
        for (const auto& p : route.slingshots) event(p.t, 62.0f);
    }
    // Body markers: the Sun, the planets, the Moon and the moons the trip visits, when drawn smaller than 3 pixels across.
    if (!showMarkers) return;
    auto marker = [&](int id, float color) {
        const double3 p = bodyAt(id, now) - origin;
        const double pixel = distanceTo(eye, p) * mmPerPx;
        if (pixel > 0 && bodies.radius[id] / pixel < 1.5) s.rings.push_back({ toFloat(p), (float)(5.0 * pixel), color });
    };
    for (int id : { startBody(), cfg.targetId }) if (id > kMoon) marker(id, 63.0f);
    for (int id = kSun; id <= kMoon; id++) marker(id, 50.0f + id);
}

// The ship: a white diamond of fixed size (6 pixels from the centre to a corner) and the way flown so far.
void Viewer::addShip(Scene& s, const Instant& now, double3 origin, glm::vec3 eye, double mmPerPx) const {
    const double3 pos = shipAt(now), p = pos - origin;
    const double d = std::max(distanceTo(eye, p), 1e-9);
    s.rings.push_back({ toFloat(p), (float)(6.0 * d * mmPerPx), kShipRing });
    s.ship = true;
    if (const int k = lastRouteVertex(now.sec); k >= 0) {
        const PathSet& P = renderer.paths();
        s.shipTime = now.sec;
        s.shipTail[0] = toFloat(P.rel[P.routeVerts[k]] + bodyAt(P.body, now) - origin);
        s.shipTail[1] = toFloat(p);
    }
    static const bool check = std::getenv("CR_SHIP_CHECK") != nullptr;   // set for viewer checks
    if (check) reportShipGap(now, pos, d, mmPerPx);
}

// Prints how far the drawn ship is from the drawn route line.
void Viewer::reportShipGap(const Instant& now, double3 shipPos, double distance, double mmPerPx) const {
    const int frame = frameBody();
    const double3 frameNow = bodyAt(frame, now);
    double best = 1e30;
    for (const DrawnPath& path : route.paths) {
        if (path.kind != PATH_ROUTE && path.kind != PATH_BURN) continue;
        double3 prev{};
        for (size_t j = 0; j < path.pos.size(); j++) {
            const double3 q = path.pos[j] - bodyAt(frame, path.t[j]) + frameNow;
            if (j > 0) {
                const double3 e = q - prev;
                const double L2 = dot(e, e), u = L2 > 0 ? std::min(1.0, std::max(0.0, dot(shipPos - prev, e) / L2)) : 0;
                best = std::min(best, norm(shipPos - (prev + u * e)));
            }
            prev = q;
        }
    }
    printf("ship-check: ship to route line %.3f m = %.4f px (camera %.1f Mm, light delay %s)\n", best * 1e6, best / (distance * mmPerPx), distance,
           lightDelay ? "on" : "off");
}

}  // namespace

int runWindowed(const CliOptions& cli) { return Viewer(cli).run(); }

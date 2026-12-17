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
#include <map>
#include <algorithm>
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
    double burn3Start = -1, burn3End = -1, passTime = -1;   // Titan route: the middle push and the Earth pass
    double middleMs = 0, passAltKm = 0;
    int denseRoute = 0;                       // route line and burns come in route_swarm.bin (Titan route)
    int fromSwarm = 0;                        // Titan: the route was seeded by the swarm search
    int keptSeed = 0;                         // Titan SIM: 1 swarm search, 2 designer seed (the earlier verified arrival)
    double swarmInOrbitT = -1, designerInOrbitT = -1;   // both routes' arrival on the orbit (s since frame 0; -1 none)
    double inOrbitT = -1, playEndT = -1, parkedDays = 0;  // Titan: in orbit, end of the parked month (playback loops there)
    double instFlightHours = 0, instBrakeMs = 0;
    double parkingAltKm = -1, lunarAltKm = -1;  // saved with the route (older saves: 185 / 100 km)
    std::vector<int> kind;                    // 0 forward, 1 backward, 2 final route, 3 engine burn, 4 fine tune,
                                              // 5 forward zoom levels, 6 backward zoom levels
    std::vector<std::vector<double>> t;       // per path: times
    std::vector<std::vector<double3>> pos;    // per path: heliocentric positions
    int vboFocus = -100;                      // draw key the VBO was built for (NavState::drawKey)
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

// Playback speed for the title: 20,000,000x (digits grouped by thousands).
static std::string speedText(double v) {
    std::string d = std::to_string((long long)llround(v)), o;
    for (size_t i = 0; i < d.size(); i++) { if (i && (d.size() - i) % 3 == 0) o += ','; o += d[i]; }
    return o + "x";
}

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
        else if (k == "burn3Start") r.burn3Start = v;
        else if (k == "burn3End") r.burn3End = v;
        else if (k == "passTime") r.passTime = v;
        else if (k == "middleMs") r.middleMs = v;
        else if (k == "passAltKm") r.passAltKm = v;
        else if (k == "denseRoute") r.denseRoute = (int)v;
        else if (k == "fromSwarm") r.fromSwarm = (int)v;
        else if (k == "keptSeed") r.keptSeed = (int)v;
        else if (k == "swarmInOrbitT") r.swarmInOrbitT = v;
        else if (k == "designerInOrbitT") r.designerInOrbitT = v;
        else if (k == "inOrbitT") r.inOrbitT = v;
        else if (k == "playEndT") r.playEndT = v;
        else if (k == "parkedDays") r.parkedDays = v;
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
    // (each piece starts where the last one ended, so the line is continuous). The Titan route brings its
    // line and its three burns in route_swarm.bin, from the flight's own steps.
    if (!r.denseRoute) {
        std::vector<double> t; std::vector<double3> q;
        if (s.cfg.targetId == s.cfg.moonId) {
            int stride = std::max(5, (frames - r.startFrame) / (14 * (SWARM_POINTS - 1)) + 1);   // longer ephemerides: coarser
            for (int i = r.startFrame; i < frames; i += stride) {
                t.push_back(i * eph.dt); q.push_back(ship[i]);
                if ((int)t.size() == SWARM_POINTS) {
                    r.kind.push_back(2); r.t.push_back(t); r.pos.push_back(q);
                    t = { t.back() }; q = { q.back() };
                }
            }
        } else {
            // Interplanetary: fine near Earth and the target (every frame within 50 Mm: the parking orbit,
            // the push, the brake and the orbit ring), every 5 frames within 1000 Mm, hourly in the cruise;
            // up to a day after the brake (the ring then repeats). Pieces leave room for the points
            // repeated where a path changes frame.
            const FullEphem E = eph.hostFull();
            double tEnd = (r.gradual ? r.burn2End : r.startFrame * eph.dt + r.flightHours * 3600.0) + 86400.0;
            int last = std::min(frames - 1, (int)(tEnd / eph.dt));
            for (int i = r.startFrame; i <= last;) {
                t.push_back(i * eph.dt); q.push_back(ship[i]);
                if ((int)t.size() == SWARM_POINTS - 8) {
                    r.kind.push_back(2); r.t.push_back(t); r.pos.push_back(q);
                    t = { t.back() }; q = { q.back() };
                }
                double3 e, tg, v;
                fullSample(E, 3, i * eph.dt, e, v); fullSample(E, s.cfg.targetId, i * eph.dt, tg, v);
                double d = std::min(norm(ship[i] - e), norm(ship[i] - tg));
                int step = d < 50 ? 1 : d < 1000 ? 5 : (int)std::max(1.0, 3600.0 / eph.dt);
                if (i < last && i + step > last) step = last - i;
                if (i == last) break;
                i += step;
            }
        }
        if (t.size() > 1) { r.kind.push_back(2); r.t.push_back(t); r.pos.push_back(q); }
    }
    // The two burns, every frame, in their own colour.
    if (r.gradual && !r.denseRoute)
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
    r.vboFocus = -100;
    printf("Route loaded: start frame %d, flight %.2f h, push %.1f m/s, brake %.1f m/s%s%s\n",
           r.startFrame, r.flightHours, r.pushMs, r.brakeMs, r.gradual ? ", timed burns" : ", instant burns",
           r.verified ? "" : " (verify FAILED)");
    return true;
}

// Fills the swarm VBO with the paths: every point relative to the frame body (key) at the point's own
// time, placed at that body as drawn now. The geometry depends on nothing else (not the camera, not
// the playback time). prevKey (glide after V): the key being left; the third part holds, per vertex,
// where the old frame drew it minus where the new one does (at nowSec), and in w the old fade factor.
static int drawBodyAt(const FullEphem&, const NavState&, int key, double3, double) { return key; }
struct PathRun { int body; double t0, t1; };
static void pathRuns(const FullEphem& E, const NavState& s, int key, const std::vector<double3>& P,
                     const std::vector<double>& tc, const std::vector<int>& js, std::vector<int>& runOf, std::vector<PathRun>& runs) {
    runOf.assign(js.size(), 0); runs.clear();
    for (size_t m = 0; m < js.size(); m++) {
        int b = drawBodyAt(E, s, key, P[js[m]], tc[m]);
        if (runs.empty() || runs.back().body != b) {
            if (!runs.empty()) runs.back().t1 = tc[m];
            runs.push_back({ b, tc[m], tc[m] });
        } else runs.back().t1 = tc[m];
        runOf[m] = (int)runs.size() - 1;
    }
    if (!runs.empty()) { runs[0].t0 = -1e30; runs[0].t1 = 1e30; }
}
static double fadeRadius(const NavState& s, int key) {
    if (s.cfg.targetId == s.cfg.moonId) return 0;
    return key == 3 ? 3 * 924.0 : key == s.cfg.targetId ? 3 * s.cfg.targetSphereRadius : 0;
}
static double fadeFactor(double R, double x) {
    if (!(R > 0)) return 1;
    double u = std::min(1.0, std::max(0.0, (x - R) / (0.5 * R)));
    return 1 - u * u * (3 - 2 * u);
}
static void buildPathVbo(ViewerRoute& r, const Ephemeris& eph, GPUResources& res, NavState& s, int key, int prevKey = -100, double nowSec = 0) {
    // Positions as two floats (hi + lo), so a path 1.5 AU from the anchor still draws to metres.
    const size_t N = (size_t)SWARM_SIZE * SWARM_POINTS;
    const FullEphem E = eph.hostFull();
    const double tMax = (eph.numFrames - 1) * eph.dt;
    std::vector<float4> buf(3 * N, make_float4(0, 0, 0, 0));
    s.pieceFirst.clear(); s.pieceCount.clear(); s.pieceBody.clear(); s.pieceT0.clear(); s.pieceT1.clear(); s.pieceFade.clear();
    s.vertT.assign(N, 0.0); s.vertRel.assign(N, make_double3(0, 0, 0)); s.routeVerts.clear(); s.routeBody = key; s.routeLineEnd = -1;
    const float fadeCur = (float)fadeRadius(s, key);
    const double fadePrev = fadeRadius(s, prevKey);
    int n = std::min((int)r.pos.size(), SWARM_SIZE);
    std::vector<int> js, runOf, prevRunOf;
    std::vector<double> tc;
    std::vector<PathRun> runs, prevRuns;
    for (int i = 0; i < n; i++) {
        const auto& P = r.pos[i]; const auto& T = r.t[i];
        int c = (int)P.size();
        int stride = std::max(1, (c + SWARM_POINTS - 1) / SWARM_POINTS);
        float color = r.kind[i] == 0 ? 41.0f : r.kind[i] == 1 ? 42.0f : r.kind[i] == 2 ? 43.0f : r.kind[i] == 4 ? 44.0f
                    : r.kind[i] == 5 ? 45.0f : r.kind[i] == 6 ? 46.0f : 40.0f;
        js.clear(); tc.clear();
        for (int j = 0; j < c && (int)js.size() < SWARM_POINTS; j += stride) { js.push_back(j); tc.push_back(std::min(std::max(T[j], 0.0), tMax)); }
        pathRuns(E, s, key, P, tc, js, runOf, runs);
        if (prevKey != -100) pathRuns(E, s, prevKey, P, tc, js, prevRunOf, prevRuns);
        auto drawnAt = [&](const PathRun& run, double3 p, double t, double3* rel) {
            double3 b, v, bn;
            fullSample(E, run.body, t, b, v);
            if (rel) *rel = p - b;
            fullSample(E, run.body, std::min(std::max(nowSec, run.t0), run.t1), bn, v);
            return p - b + bn;
        };
        int k = 0;
        s.pathPieces[i][0] = (int)s.pieceFirst.size();
        auto put = [&](size_t m, int ri) {
            const double3 p = P[js[m]];
            double3 a, av;   // the anchor body at the vertex's own time (interpolated between frames)
            fullSample(E, runs[ri].body, tc[m], a, av);
            double3 d = p - a;
            float hx = (float)d.x, hy = (float)d.y, hz = (float)d.z;
            size_t at = (size_t)i * SWARM_POINTS + k;
            buf[at] = make_float4(hx, hy, hz, color);
            s.vertT[at] = tc[m]; s.vertRel[at] = d;
            buf[N + at] = make_float4((float)(d.x - hx), (float)(d.y - hy), (float)(d.z - hz), 0.0f);
            if (prevKey != -100) {
                double3 relPrev;
                double3 now = drawnAt(runs[ri], p, tc[m], nullptr), old = drawnAt(prevRuns[prevRunOf[m]], p, tc[m], &relPrev);
                buf[2 * N + at] = make_float4((float)(old.x - now.x), (float)(old.y - now.y), (float)(old.z - now.z),
                                              (float)fadeFactor(fadePrev, norm(relPrev)));
            }
            k++;
        };
        for (size_t m = 0; m < js.size() && k < SWARM_POINTS; m++) {
            if (m == 0 || runOf[m] != runOf[m - 1]) {
                if (m > 0 && k < SWARM_POINTS - 1) {        // close the piece at this point, in its own frame
                    put(m, runOf[m - 1]);
                    s.pieceCount.back() = i * SWARM_POINTS + k - s.pieceFirst.back();
                }
                const PathRun& R = runs[runOf[m]];
                s.pieceFirst.push_back(i * SWARM_POINTS + k); s.pieceCount.push_back(0);
                s.pieceBody.push_back(R.body); s.pieceT0.push_back(R.t0); s.pieceT1.push_back(R.t1); s.pieceFade.push_back(fadeCur);
            }
            put(m, runOf[m]);
            s.pieceCount.back() = i * SWARM_POINTS + k - s.pieceFirst.back();
        }
        s.swarmCounts[i] = k;
        s.pathPieces[i][1] = (int)s.pieceFirst.size();
    }
    s.pieceAnchor.assign(6 * s.pieceFirst.size(), 0.0f);
    // Mars trip: a backward swarm path is drawn by default only if it arrives within a day of the
    // route's arrival (the brake); the others lie along Mars's path at their own arrival dates. H at
    // full brightness shows them all.
    const double tArr = r.gradual ? r.burn2Start : r.startFrame * eph.dt + r.flightHours * 3600.0;
    for (int i = 0; i < n; i++) {
        bool back = r.kind[i] == 1 || r.kind[i] == 6;
        double tEnd = r.t[i].empty() ? 0 : std::max(r.t[i].front(), r.t[i].back());
        s.pathFar[i] = s.cfg.targetId != s.cfg.moonId && back && std::fabs(tEnd - tArr) > 86400.0;
    }
    s.swarmPathCount = n;
    s.burnPathFirst = -1;
    s.routePathFirst = -1;
    for (int i = 0; i < n; i++) if (r.kind[i] == 2 || r.kind[i] == 3) { s.routePathFirst = i; break; }
    for (int i = 0; i < n; i++)
        if (r.kind[i] == 2) {
            s.routeLineEnd = i + 1;
            for (int k = 0; k < s.swarmCounts[i]; k++) {
                int at = i * SWARM_POINTS + k;
                if (s.routeVerts.empty() || s.vertT[at] > s.vertT[s.routeVerts.back()]) s.routeVerts.push_back(at);
            }
        }
    s.fineFirst = s.fineEnd = -1;
    for (int i = 0; i < n; i++) if (r.kind[i] == 4) { if (s.fineFirst < 0) s.fineFirst = i; s.fineEnd = i + 1; }
    for (int i = 0; i < n; i++) if (r.kind[i] == 3) { s.burnPathFirst = i; break; }
    glBindBuffer(GL_ARRAY_BUFFER, res.swarmVBO);
    glBufferSubData(GL_ARRAY_BUFFER, 0, buf.size() * sizeof(float4), buf.data());
    r.vboFocus = key;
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
    if (glfwGetKey(window, GLFW_KEY_G) == GLFW_PRESS) s.focusCameraID = 6;  // Saturn
    if (glfwGetKey(window, GLFW_KEY_N) == GLFW_PRESS) s.focusCameraID = 16; // Titan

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
    // Speed, as a multiple of real time: [ ] step through 1, 2, 5, 10, 20, 50 ... 100000000 (one step per press),
    // R jumps to 1x and back, Space pauses.
    static const double kSpeeds[] = { 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000,
                                      100000, 200000, 500000, 1e6, 2e6, 5e6, 1e7, 2e7, 5e7, 1e8 };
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
    static bool bWas = false;
    if (edge(GLFW_KEY_B, bWas)) s.showMarkers = !s.showMarkers;   // B: body markers on / off
    static bool f11Was = false;
    if (edge(GLFW_KEY_F11, f11Was)) toggleFullscreen(window);
    static bool lWas = false;
    if (edge(GLFW_KEY_L, lWas)) s.lightDelay = !s.lightDelay;
    // V: drawing frame of an interplanetary trip: Sun -> Earth -> target -> Sun.
    static bool vWas = false;
    if (edge(GLFW_KEY_V, vWas)) {
        if (s.cfg.targetId == s.cfg.moonId) printf("V: the Moon trip uses T / Y for its trails.\n");
        else s.frameMode = s.frameMode % 3 + 1;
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
    // On screen: maximized (default), borderless full screen on the main monitor, or a window of the set
    // size; F11 toggles full screen. Off screen: a fixed 2400 x 1800 framebuffer, as before.
    if (!offscreen && cli.windowMode == "maximized") glfwWindowHint(GLFW_MAXIMIZED, GLFW_TRUE);
    int winW = offscreen ? 4 * 600 : cli.windowMode == "window" ? cli.windowW : 1600;
    int winH = offscreen ? 3 * 600 : cli.windowMode == "window" ? cli.windowH : 1200;
    GLFWwindow* window = glfwCreateWindow(winW, winH, "Full Solar System Orbit", NULL, NULL);
    if (!offscreen && cli.windowMode == "fullscreen") toggleFullscreen(window);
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
    navState.showMarkers = cli.showMarkers;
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
        if (cli.camYawDeg > -999) camYaw = (float)(cli.camYawDeg * 3.14159265358979 / 180.0);
        if (cli.camPitchDeg > -999) camPitch = (float)std::min(1.5, std::max(-1.5, cli.camPitchDeg * 3.14159265358979 / 180.0));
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

        double currentFrameTime = glfwGetTime();
        double deltaTime = currentFrameTime - lastFrameTime;
        lastFrameTime = currentFrameTime;

        if (!navState.isNavMode && sharedHistoryHead.load() == 0) {
            glfwSwapBuffers(window);
            glfwPollEvents();
            continue;
        }

        int renderFrame = 0;
        // Light delay (L, on by default): the picture shows the scene as its light left it, at the true
        // time minus the camera's distance from its target over c. Everything (bodies, ship, paths,
        // trails, markers) is drawn at that one instant, so nothing near the target separates; for an
        // object at another distance the light time differs, but that moves it by at most v/c = 1e-4
        // rad on screen (under a quarter of a pixel). The title clock stays the true time.
        double delayFrames = 0;
        if (navState.isNavMode && navState.lightDelay) delayFrames = camDistance / C_SPEED / eph.dt;
        if (navState.isNavMode) {
            // Wall-clock driven: speed N = N simulated seconds per real second, whatever the frame rate.
            renderFrame = std::max(0, (int)(navState.playbackFrame - delayFrames));
            if (!navState.paused) {
                if (playStartFrame < 0) { playStartFrame = navState.playbackFrame; playStartClock = std::chrono::steady_clock::now(); }
                navState.playbackFrame += navState.playbackSpeed * deltaTime / eph.dt;
            }
            // The end: the bodies file, or (Titan) the end of the parked month saved with the route.
            double endFrame = navState.ephemerisFrames;
            if (route.loaded && route.playEndT > 0) endFrame = std::min(endFrame, route.playEndT / eph.dt);
            if (navState.playbackFrame >= endFrame)
                navState.playbackFrame = route.loaded ? route.startFrame : 0;
        }
        else {
            renderFrame = (sharedHistoryHead.load() - 1 + HISTORY_FRAMES) % HISTORY_FRAMES;
        }

        // " | camera: Earth, 1,234 km up" : which body the camera follows and how high above it.
        auto cameraText = [&]() {
            int id = navState.focusCameraID;
            if (id == 99 && !route.loaded) id = 3;
            const char* name = id == 99 ? "ship" : id == 3 ? "Earth" : id == 9 ? "Moon" : id == 0 ? "Sun" : id == 4 ? "Mars"
                             : id == 6 ? "Saturn" : id == 16 ? "Titan" : "body";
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
                   << " | push " << std::setprecision(1) << route.pushMs << " m/s";
                if (route.burn3Start >= 0) ss << " | middle push " << route.middleMs << " m/s | Earth pass " << route.passAltKm << " km";
                ss << " | brake " << route.brakeMs << " m/s"
                   << (route.gradual ? "" : " | INSTANT burns (route saved by an older version: press 1 to search again)")
                   << (route.verified ? "" : " | VERIFY FAILED")
                   << " | " << kst(navState.playbackFrame);
                double tNow = navState.playbackFrame * eph.dt;
                // Short status right after the date, then the speed, so a long title cuts only the static parts.
                std::stringstream st; st << std::fixed;
                if (route.gradual && tNow >= route.burn1Start && tNow < route.burn1End)
                    st << " | BURNING push, " << std::setprecision(0) << ceil(route.burn1End - tNow) << " s left";
                else if (route.gradual && tNow >= route.burn2Start && tNow < route.burn2End)
                    st << " | BURNING brake, " << std::setprecision(0) << ceil(route.burn2End - tNow) << " s left";
                else if (route.burn3Start >= 0 && tNow >= route.burn3Start && tNow < route.burn3End)
                    st << " | BURNING middle push, " << std::setprecision(0) << ceil(route.burn3End - tNow) << " s left";
                else if (route.inOrbitT > 0 && tNow >= route.inOrbitT && route.parkedDays > 0)
                    st << " | IN TITAN ORBIT, day " << std::setprecision(0) << std::min(std::floor((tNow - route.inOrbitT) / 86400.0) + 1, std::ceil(route.parkedDays))
                       << " of " << std::ceil(route.parkedDays - 1e-6);
                ss << st.str() << " | " << speedText(navState.playbackSpeed) << (navState.paused ? " | PAUSED" : "");
                if (route.denseRoute) {
                    ss << (route.fromSwarm ? " | swarm search A/B/C + fine-tune" : route.keptSeed == 2 ? " | designer seed + fine-tune"
                                                                                       : " | route designer + fine-tune (swarm search not yet run)");
                    if (route.swarmInOrbitT > 0 && route.designerInOrbitT > 0) {
                        double dh = (route.fromSwarm ? route.designerInOrbitT - route.swarmInOrbitT : route.swarmInOrbitT - route.designerInOrbitT) / 3600.0;
                        char b[96]; snprintf(b, sizeof b, "; %s route %.1f h %s", route.fromSwarm ? "designer" : "swarm", std::fabs(dh), dh >= 0 ? "later" : "earlier");
                        ss << b;
                    }
                }
                ss
                   << (navState.lightDelay ? " | light delay on (L)" : " | light delay off (L)") << cameraText();
                if (interplanetary) {
                    int m = navState.frameMode;
                    ss << " | frame " << (m == 1 ? "Sun" : m == 2 ? "Earth" : navState.cfg.targetId == 4 ? "Mars" : navState.cfg.targetId == 16 ? "Titan" : "target") << " (V)";
                }
            } else {
                ss << "NAV | " << frameDate(navState.playbackFrame)
                   << " | speed " << speedText(navState.playbackSpeed) << " real time"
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
                frac = std::max(0.0, navState.playbackFrame - delayFrames) - renderFrame;
                frac = std::min(std::max(frac, 0.0), 1.0);
                step = renderFrame + 1 < navState.ephemerisFrames ? 1 : 0;
            }
            auto lerpAt = [&](const double3* base) {
                double3 a, b;
                cudaMemcpy(&a, base + renderFrame, sizeof(double3), cudaMemcpyDeviceToHost);
                cudaMemcpy(&b, base + renderFrame + step, sizeof(double3), cudaMemcpyDeviceToHost);
                return make_double3(a.x + frac * (b.x - a.x), a.y + frac * (b.y - a.y), a.z + frac * (b.z - a.z));
            };
            // The ship. A Titan route (dense route line): on the drawn route line between its two vertices around
            // this instant, in the line's drawing frame (so the marker sits on the line however sharp the bend);
            // elsewhere, and other routes, between the stored frames. routeK: the last line vertex not after now.
            const double shipT = (renderFrame + frac) * eph.dt;
            int routeK = -1;
            {
                const auto& V = navState.routeVerts;
                if (V.size() >= 2 && shipT >= navState.vertT[V.front()]) {
                    size_t lo = 0, hi = V.size() - 1;
                    if (shipT >= navState.vertT[V.back()]) lo = hi;
                    else while (hi - lo > 1) { size_t mid = (lo + hi) / 2; (navState.vertT[V[mid]] <= shipT ? lo : hi) = mid; }
                    routeK = (int)lo;
                }
            }
            auto shipNow = [&]() {
                const auto& V = navState.routeVerts;
                if (route.denseRoute && routeK >= 0 && routeK + 1 < (int)V.size()) {
                    double ta = navState.vertT[V[routeK]], tb = navState.vertT[V[routeK + 1]];
                    double u = tb > ta ? (shipT - ta) / (tb - ta) : 0;
                    double3 a = navState.vertRel[V[routeK]], b = navState.vertRel[V[routeK + 1]];
                    double3 B = lerpAt(resources.d_history + (size_t)navState.routeBody * resources.historyFrames);
                    return make_double3(a.x + u * (b.x - a.x) + B.x, a.y + u * (b.y - a.y) + B.y, a.z + u * (b.z - a.z) + B.z);
                }
                return lerpAt(resources.d_shipHistory);
            };
            if (actualTargetID == 99) h_targetPos = shipNow();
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

            // How the paths are drawn. Interplanetary trip: everything around the Sun (frameMode 1, the
            // default), or V: around Earth (2) or the target (3), gliding over 1.5 s on a change; around a
            // planet, swarm paths beyond three spheres of influence fade out. The camera keys only choose
            // what the camera follows. The Moon trip: everything around the trail body (T / Y).
            const bool interplanetary = navState.cfg.targetId != navState.cfg.moonId;
            const int tgt = navState.cfg.targetId;
            const double nowSec = (renderFrame + (step ? frac : 0.0)) * eph.dt;
            int key = navState.trailFocusID;
            if (interplanetary) {
                key = navState.frameMode == 2 ? 3 : navState.frameMode == 3 ? tgt : 0;
                int trailBody = key;
                if (trailBody != navState.trailFocusID) { navState.trailFocusID = trailBody; navState.validTrailPoints = 0; navState.trailHead = 0; }
            }
            if (route.loaded && route.vboFocus != key) {
                int prev = interplanetary && !firstFrame ? route.vboFocus : -100;
                navState.glidePrev = prev;
                navState.glideStart = currentFrameTime;
                buildPathVbo(route, eph, resources, navState, key, prev, nowSec);
                if (interplanetary)
                    printf("Drawing frame: %s\n", key == 0 ? "Sun" : key == 3 ? "Earth" : navState.cfg.targetId == 16 ? "Titan" : "target");
            }
            navState.glideK = 0;
            if (navState.glidePrev != -100) {
                double w = std::min(1.0, (currentFrameTime - navState.glideStart) / 1.5);
                w = w * w * (3 - 2 * w);
                if (w >= 1) navState.glidePrev = -100;
                else navState.glideK = (float)(1 - w);
            }
            // Each piece's anchor: its body at the current time clamped to the piece's time span (always
            // "now" for a single-frame drawing, so the Moon trip is drawn exactly as before).
            {
                const FullEphem E = eph.hostFull();
                std::map<int, double3> nowPos;
                for (size_t q = 0; q < navState.pieceFirst.size(); q++) {
                    int body = navState.pieceBody[q];
                    double t = std::min(std::max(nowSec, navState.pieceT0[q]), navState.pieceT1[q]);
                    double3 b;
                    if (t == nowSec) {
                        auto it = nowPos.find(body);
                        if (it == nowPos.end()) it = nowPos.emplace(body, lerpAt(resources.d_history + (size_t)body * resources.historyFrames)).first;
                        b = it->second;
                    } else { double3 v; fullSample(E, body, t, b, v); }
                    double3 rl = make_double3(b.x - origin.x, b.y - origin.y, b.z - origin.z);
                    float* A = &navState.pieceAnchor[6 * q];
                    A[0] = (float)rl.x; A[1] = (float)rl.y; A[2] = (float)rl.z;
                    A[3] = (float)(rl.x - (double)A[0]); A[4] = (float)(rl.y - (double)A[1]); A[5] = (float)(rl.z - (double)A[2]);
                }
                // Rings: pixels to Mm at a distance d: d * tan(22.5 deg) / (half the framebuffer height).
                int fbHnow = fbH;
                if (!offscreen) { int w = 0; glfwGetFramebufferSize(window, &w, &fbHnow); if (fbHnow <= 0) fbHnow = 1; }
                const double mmPerPx = std::tan(glm::radians(22.5)) / (0.5 * fbHnow);
                const glm::dvec3 cam(camRel.x, camRel.y, camRel.z);
                navState.rings.clear();
                auto ring = [&](double3 rel, double radius, float color) {
                    navState.rings.insert(navState.rings.end(), { (float)rel.x, (float)rel.y, (float)rel.z, (float)radius, color });
                };
                // Faint ghosts at the ends of the route: Earth at launch and the target at the brake, in the
                // drawing frame (body minus frame body at that time, placed at the frame body now).
                if (interplanetary && route.loaded) {
                    double3 fNow = lerpAt(resources.d_history + (size_t)key * resources.historyFrames);
                    auto ghost = [&](int body, double t, float color) {
                        double3 b, f, v; fullSample(E, body, t, b, v); fullSample(E, key, t, f, v);
                        double3 rl = make_double3(b.x - f.x + fNow.x - origin.x, b.y - f.y + fNow.y - origin.y, b.z - f.z + fNow.z - origin.z);
                        double d = glm::length(glm::dvec3(rl.x, rl.y, rl.z) - cam);
                        ring(rl, std::max(1.5 * bodies.radius[body], 9.0 * d * mmPerPx), color);
                    };
                    ghost(3, route.gradual ? route.burn1Start : route.startFrame * eph.dt, 47.0f);
                    ghost(tgt, route.gradual ? route.burn2Start : route.startFrame * eph.dt + route.flightHours * 3600.0, 48.0f);
                    // Titan route: rings where the middle push and the Earth pass happen (the ship there, in the
                    // drawing frame), a fixed 8 pixels.
                    auto eventRing = [&](double t, float color) {
                        if (t < 0) return;
                        double3 sp = make_double3(0, 0, 0); bool got = false;
                        for (size_t i = 0; i < route.kind.size() && !got; i++) {
                            if (route.kind[i] != 2) continue;
                            const auto& T = route.t[i];
                            if (T.empty() || t < T.front() || t > T.back()) continue;
                            size_t j = std::upper_bound(T.begin(), T.end(), t) - T.begin();
                            if (j == 0) j = 1; if (j >= T.size()) j = T.size() - 1;
                            double u = (t - T[j - 1]) / std::max(1e-9, T[j] - T[j - 1]);
                            const double3 &a = route.pos[i][j - 1], &b = route.pos[i][j];
                            sp = make_double3(a.x + u * (b.x - a.x), a.y + u * (b.y - a.y), a.z + u * (b.z - a.z)); got = true;
                        }
                        if (!got) return;
                        double3 f, v; fullSample(E, key, t, f, v);
                        double3 rl = make_double3(sp.x - f.x + fNow.x - origin.x, sp.y - f.y + fNow.y - origin.y, sp.z - f.z + fNow.z - origin.z);
                        double d = glm::length(glm::dvec3(rl.x, rl.y, rl.z) - cam);
                        ring(rl, 8.0 * d * mmPerPx, color);
                    };
                    eventRing(route.burn3Start >= 0 ? 0.5 * (route.burn3Start + route.burn3End) : -1, 61.0f);
                    eventRing(route.passTime, 62.0f);
                }
                {   // body lighting: the Sun as drawn (same instant as everything else)
                    double3 b = lerpAt(resources.d_history);
                    navState.sunRel[0] = (float)(b.x - origin.x); navState.sunRel[1] = (float)(b.y - origin.y); navState.sunRel[2] = (float)(b.z - origin.z);
                }
                // Body markers: the Sun, the planets and the Moon, when drawn smaller than 3 pixels across.
                if (navState.showMarkers && tgt == 16) {   // Titan, like the planets
                    double3 b = lerpAt(resources.d_history + (size_t)16 * resources.historyFrames);
                    double3 rl = make_double3(b.x - origin.x, b.y - origin.y, b.z - origin.z);
                    double d = glm::length(glm::dvec3(rl.x, rl.y, rl.z) - cam);
                    if (d > 0 && bodies.radius[16] / (d * mmPerPx) < 1.5) ring(rl, 5.0 * d * mmPerPx, 63.0f);
                }
                if (navState.showMarkers)
                    for (int id = 0; id <= 9; id++) {
                        double3 b = lerpAt(resources.d_history + (size_t)id * resources.historyFrames);
                        double3 rl = make_double3(b.x - origin.x, b.y - origin.y, b.z - origin.z);
                        double d = glm::length(glm::dvec3(rl.x, rl.y, rl.z) - cam);
                        if (!(d > 0) || bodies.radius[id] / (d * mmPerPx) >= 1.5) continue;
                        ring(rl, 5.0 * d * mmPerPx, 50.0f + id);
                    }
                // The ship: a small white diamond of fixed size (6 pixels from the centre to a corner).
                navState.trailTailOn = false; navState.trailNowSec = -1;
                if (navState.isNavMode && navState.searchComplete && resources.d_shipHistory != nullptr) {
                    double3 b = shipNow();
                    // Ship trail: the route line up to the ship, then the last vertex -> the ship.
                    if (route.loaded && routeK >= 0) {
                        navState.trailNowSec = shipT;
                        double3 B = lerpAt(resources.d_history + (size_t)navState.routeBody * resources.historyFrames);
                        double3 a = navState.vertRel[navState.routeVerts[routeK]];
                        float* T = navState.trailTail;
                        T[0] = (float)(a.x + B.x - origin.x); T[1] = (float)(a.y + B.y - origin.y); T[2] = (float)(a.z + B.z - origin.z); T[3] = 49.0f;
                        T[4] = (float)(b.x - origin.x); T[5] = (float)(b.y - origin.y); T[6] = (float)(b.z - origin.z); T[7] = 49.0f;
                        navState.trailTailOn = true;
                    }
                    double3 rl = make_double3(b.x - origin.x, b.y - origin.y, b.z - origin.z);
                    double d = std::max(glm::length(glm::dvec3(rl.x, rl.y, rl.z) - cam), 1e-9);
                    ring(rl, 6.0 * d * mmPerPx, 60.0f);
                    // CR_SHIP_CHECK=1: print how far the drawn ship is from the drawn route line (checks).
                    static const bool shipCheck = std::getenv("CR_SHIP_CHECK") != nullptr;
                    if (shipCheck && route.loaded) {
                        double3 fNow = lerpAt(resources.d_history + (size_t)key * resources.historyFrames);
                        glm::dvec3 S(b.x, b.y, b.z), prev(0); double best = 1e30;
                        for (size_t i = 0; i < route.pos.size(); i++) {
                            if (route.kind[i] != 2 && route.kind[i] != 3) continue;
                            for (size_t j = 0; j < route.pos[i].size(); j++) {
                                double3 f, v; fullSample(E, key, route.t[i][j], f, v);
                                glm::dvec3 q(route.pos[i][j].x - f.x + fNow.x, route.pos[i][j].y - f.y + fNow.y, route.pos[i][j].z - f.z + fNow.z);
                                if (j > 0) {
                                    glm::dvec3 e = q - prev; double L2 = glm::dot(e, e);
                                    double u = L2 > 0 ? std::min(1.0, std::max(0.0, glm::dot(S - prev, e) / L2)) : 0;
                                    best = std::min(best, glm::length(S - (prev + u * e)));
                                }
                                prev = q;
                            }
                        }
                        printf("ship-check: ship to route line %.3f m = %.4f px (camera %.1f Mm, light delay %s)\n",
                               best * 1e6, best / (d * mmPerPx), d, navState.lightDelay ? "on" : "off");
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
        // The window can be resized, maximized or full screen: viewport and aspect follow it.
        float aspect = 1024.0f / 768.0f;
        if (!offscreen) {
            int w = 0, h = 0;
            glfwGetFramebufferSize(window, &w, &h);
            if (w > 0 && h > 0) { glViewport(0, 0, w, h); aspect = (float)w / (float)h; }
        }
        glm::mat4 projection = glm::perspective(glm::radians(45.0f), aspect, nearPlane, 100000000.0f);
        glm::mat4 view = glm::lookAt(cameraPos, cachedCamTarget, glm::vec3(0.0f, 1.0f, 0.0f));

        glUseProgram(trailShaderProgram);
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

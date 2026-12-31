#include "viewer.h"
#include "video.h"
#define NOMINMAX
#include <windows.h>
#include <imm.h>
#include <GL/glew.h>
#include <GLFW/glfw3.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#pragma comment(lib, "imm32.lib")

namespace {

double seconds() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
double length(const Vec& v) { return sqrt(v.x * v.x + v.y * v.y + v.z * v.z); }

std::string timeText(double M, double suns) {
    const double s = M * suns * 4.92549e-6;
    char t[64];
    if (fabs(s) < 0.1) snprintf(t, sizeof t, "%.3f ms", 1000 * s);
    else if (fabs(s) < 120) snprintf(t, sizeof t, "%.1f s", s);
    else if (fabs(s) < 7200) snprintf(t, sizeof t, "%.1f min", s / 60);
    else snprintf(t, sizeof t, "%.1f h", s / 3600);
    return t;
}

// The camera circles the point it looks at: two angles and a distance.
struct Orbit {
    double yaw, pitch, distance;
    Vec centre;
    explicit Orbit(const Camera& c) : centre(c.look) {
        const Vec d{ c.at.x - c.look.x, c.at.y - c.look.y, c.at.z - c.look.z };
        distance = length(d);
        yaw = atan2(d.y, d.x);
        pitch = std::clamp(asin(d.z / distance), -1.55, 1.55);
    }
    void place(Camera& c) const {
        c.at = { centre.x + distance * cos(pitch) * cos(yaw), centre.y + distance * cos(pitch) * sin(yaw), centre.z + distance * sin(pitch) };
        c.look = centre;
        c.up = { 0, 0, 1 };
    }
};

// The keys that do something: while one is down no picture is worth waiting for.
const int kKeys[] = { GLFW_KEY_ESCAPE, GLFW_KEY_F11, GLFW_KEY_SPACE, GLFW_KEY_R, GLFW_KEY_RIGHT_BRACKET, GLFW_KEY_LEFT_BRACKET, GLFW_KEY_HOME, GLFW_KEY_RIGHT, GLFW_KEY_LEFT,
                      GLFW_KEY_Z, GLFW_KEY_X, GLFW_KEY_EQUAL, GLFW_KEY_KP_ADD, GLFW_KEY_MINUS, GLFW_KEY_KP_SUBTRACT, GLFW_KEY_0, GLFW_KEY_P, GLFW_KEY_V };

struct Input {
    double wheel = 0;
    bool hit[GLFW_KEY_LAST + 1] = {};         // pressed since the last look, also if it is up again
};

} // namespace

std::string freeName(const std::string& start, const char* end) {
    char n[16];
    for (int k = 0;; k++) {
        snprintf(n, sizeof n, "_%03d", k);
        if (!std::filesystem::exists(start + n + end)) return start + n + end;
    }
}

static SkyPicture skyOf(const ViewSettings& set) {
    SkyPicture s = loadSky(set.sky);
    s.turn = set.skyTurn;
    s.brightness = set.skyBrightness;
    return s;
}

double viewStart(const FilmReader& film, const Camera& c) { return std::min(film.timeOf(0) + length(c.at), viewEnd(film, c)); }
// The last moment's light still has to reach the camera.
double viewEnd(const FilmReader& film, const Camera& c) { return film.timeOf(film.count() - 1) + length(c.at); }

void showFilm(const std::string& path, const ViewSettings& set) {
    const FilmReader film(path);
    if (film.count() < 2) { fprintf(stderr, "%s holds no film yet.\n", path.c_str()); return; }
    // (every film picture that the light goes through has to be loaded; closer together than this they only make the window slow)
    LightTracer light(sourceOf(film, 0.5), makeStars(set.stars), makeStars(set.otherSide), skyOf(set));

    ImmDisableIME(0);                          // else the letter keys do nothing while the keyboard is set to Korean
    if (!glfwInit()) { fprintf(stderr, "No window could be opened.\n"); return; }
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
    GLFWwindow* window = glfwCreateWindow(set.windowWidth, set.windowHeight, "EFE", nullptr, nullptr);
    if (!window) { fprintf(stderr, "No window could be opened.\n"); glfwTerminate(); return; }
    glfwMakeContextCurrent(window);
    glfwSwapInterval(1);
    glewExperimental = GL_TRUE;
    glewInit();
    Input input;
    glfwSetWindowUserPointer(window, &input);
    glfwSetScrollCallback(window, [](GLFWwindow* w, double, double y) { ((Input*)glfwGetWindowUserPointer(w))->wheel += y; });
    glfwSetKeyCallback(window, [](GLFWwindow* w, int key, int, int action, int) { if (action == GLFW_PRESS && key >= 0) ((Input*)glfwGetWindowUserPointer(w))->hit[key] = true; });
    int wx = 0, wy = 0, ww = 0, wh = 0;
    const auto toggleFullscreen = [&] {
        if (glfwGetWindowMonitor(window)) { glfwSetWindowMonitor(window, nullptr, wx, wy, ww, wh, 0); return; }
        glfwGetWindowPos(window, &wx, &wy);
        glfwGetWindowSize(window, &ww, &wh);
        const GLFWvidmode* m = glfwGetVideoMode(glfwGetPrimaryMonitor());
        glfwSetWindowMonitor(window, glfwGetPrimaryMonitor(), 0, 0, m->width, m->height, m->refreshRate);
    };
    if (set.fullscreen) toggleFullscreen();

    // One triangle over the whole window with the picture on it
    const char* vertex = "#version 330 core\nout vec2 at; void main() { vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2); at = vec2(p.x, 1 - p.y); gl_Position = vec4(2 * p - 1, 0, 1); }";
    const char* fragment = "#version 330 core\nin vec2 at; out vec4 colour; uniform sampler2D picture; void main() { colour = vec4(texture(picture, at).rgb, 1); }";
    const GLuint program = glCreateProgram();
    for (const auto& s : { std::pair<GLenum, const char*>(GL_VERTEX_SHADER, vertex), std::pair<GLenum, const char*>(GL_FRAGMENT_SHADER, fragment) }) {
        const GLuint id = glCreateShader(s.first);
        glShaderSource(id, 1, &s.second, nullptr);
        glCompileShader(id);
        glAttachShader(program, id);
    }
    glLinkProgram(program);
    glUseProgram(program);
    GLuint nothing, texture;
    glGenVertexArrays(1, &nothing);
    glBindVertexArray(nothing);
    glGenTextures(1, &texture);
    glBindTexture(GL_TEXTURE_2D, texture);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);

    printf("\nSpace: play and pause        Left, Right: back and forward      [ ]: slower, faster      R: play backwards\n"
           "Home: to the start           Mouse drag: turn the camera        wheel: nearer, farther   Z X: zoom the lens\n"
           "- +: darker, brighter        0: automatic brightness            P: save this picture     V: the whole film as a video\n"
           "F11: full screen             Esc: quit\n");

    Camera camera = set.camera;
    Orbit orbit(camera);
    const double farthest = 0.4 * film.header.cubeSize * film.header.rootBlocks;         // still inside the simulated world
    orbit.distance = std::clamp(orbit.distance, 1.0, farthest);
    orbit.place(camera);
    double t = viewStart(film, camera), speed = set.speed, lastFrame = seconds(), lastMove = 0, cost = 0.07;
    double mouseX = 0, mouseY = 0, titleAt = 0;
    int drawnW = 0, drawnH = 0, shown = 0;       // shown: how good the picture on show is: 0 rough, 1 every pixel, 2 smooth
    glfwGetCursorPos(window, &mouseX, &mouseY);
    bool paused = false, changed = true;
    const std::string name = std::filesystem::path(path).stem().string(), start = (std::filesystem::path(path).parent_path() / name).string();
    std::string note;
    while (!glfwWindowShouldClose(window)) {
        glfwPollEvents();
        const double now = seconds(), dt = std::min(now - lastFrame, 0.25);
        lastFrame = now;
        const auto pressed = [&](int key) { const bool p = input.hit[key]; input.hit[key] = false; return p; };
        const auto down = [&](int key) { return pressed(key) || glfwGetKey(window, key) == GLFW_PRESS; };
        if (pressed(GLFW_KEY_ESCAPE)) break;
        if (pressed(GLFW_KEY_F11)) toggleFullscreen();
        const double first = film.timeOf(0), end = viewEnd(film, camera);
        if (pressed(GLFW_KEY_SPACE)) { if (paused && speed > 0 && t >= end) t = viewStart(film, camera); paused = !paused; }
        if (pressed(GLFW_KEY_R)) { speed = -speed; paused = false; }
        if (pressed(GLFW_KEY_RIGHT_BRACKET)) speed *= 1.5;
        if (pressed(GLFW_KEY_LEFT_BRACKET)) speed /= 1.5;
        if (pressed(GLFW_KEY_HOME)) { t = viewStart(film, camera); changed = true; }
        const double before = t;
        if (!paused) t += speed * dt;
        if (down(GLFW_KEY_RIGHT)) t += 2 * fabs(speed) * dt;
        if (down(GLFW_KEY_LEFT)) t -= 2 * fabs(speed) * dt;
        if (t >= end || t <= first) { t = std::clamp(t, first, end); if (!paused && (speed > 0) == (t >= end)) paused = true; }
        if (t != before) changed = true;

        double x, y;
        glfwGetCursorPos(window, &x, &y);
        bool moved = false;
        if (glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_LEFT) == GLFW_PRESS && (x != mouseX || y != mouseY)) {
            orbit.yaw -= 0.004 * (x - mouseX);
            orbit.pitch = std::clamp(orbit.pitch + 0.004 * (y - mouseY), -1.55, 1.55);
            moved = true;
        }
        mouseX = x; mouseY = y;
        if (input.wheel) {
            orbit.distance = std::clamp(orbit.distance * exp(-0.12 * input.wheel), 1.0, farthest);
            input.wheel = 0;
            moved = true;
        }
        if (down(GLFW_KEY_Z)) { camera.field = std::max(camera.field * exp(-dt), 1.0); moved = true; }
        if (down(GLFW_KEY_X)) { camera.field = std::min(camera.field * exp(dt), 120.0); moved = true; }
        if (down(GLFW_KEY_EQUAL) || down(GLFW_KEY_KP_ADD)) { camera.brighter *= exp(2 * dt); moved = true; }
        if (down(GLFW_KEY_MINUS) || down(GLFW_KEY_KP_SUBTRACT)) { camera.brighter *= exp(-2 * dt); moved = true; }
        if (pressed(GLFW_KEY_0)) { camera.exposure = 0; camera.brighter = 1; moved = true; }
        if (moved) { changed = true; lastMove = now; }

        int w, h;
        glfwGetFramebufferSize(window, &w, &h);
        if (w < 8 || h < 8) { glfwWaitEventsTimeout(0.1); continue; }
        if (w != drawnW || h != drawnH) changed = true;
        // While something moves the picture is as fine as time allows. When all rests it is made again, better, unless
        // something moves in the meantime.
        const bool rest = !changed && now - lastMove > 0.25;
        if (changed || (rest && shown < 2)) {
            const int quality = changed ? 0 : shown + 1;
            const double scale = quality ? 1 : std::clamp(sqrt(0.07 / cost), 0.4, 1.0);
            orbit.place(camera);
            camera.width = std::max((int)(w * scale), 8);
            camera.height = std::max((int)(h * scale), 8);
            camera.fine = quality == 2 ? 2 : 1;
            camera.rough = !quality;
            const double back = light.prepare(t, std::max(set.lightBack, orbit.distance + 50));
            note = back < std::min(t - first, orbit.distance + 20) - 1 ? "   only the last " + std::to_string((int)back) + " M of film fit on the graphics card: older light is wrong" : "";
            const double t0 = seconds();
            const auto nothingHappens = [&] {
                glfwPollEvents();
                double mx, my;
                glfwGetCursorPos(window, &mx, &my);
                bool same = mx == mouseX && my == mouseY && !input.wheel && !glfwWindowShouldClose(window);
                for (int key : kKeys) same = same && !input.hit[key] && glfwGetKey(window, key) != GLFW_PRESS;
                return same;
            };
            const Picture p = light.take(camera, t, false, quality ? std::function<bool()>(nothingHappens) : nullptr);
            if (p.impossible) { orbit.distance *= length(camera.at) < farthest ? 1.05 : 0.95; changed = true; continue; }      // too close to a hole, or outside the world
            if (!p.rgba.empty()) {
                drawnW = w;
                drawnH = h;
                if (!quality) cost = std::max((seconds() - t0) / (scale * scale), 1e-3);
                shown = quality;
                glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, p.width, p.height, 0, GL_RGBA, GL_UNSIGNED_BYTE, p.rgba.data());
                glViewport(0, 0, w, h);
                glDrawArrays(GL_TRIANGLES, 0, 3);
                glfwSwapBuffers(window);
            } else lastMove = seconds();
            changed = false;
            if (quality) lastFrame = seconds();                                               // the time a fine picture takes does not count
        } else glfwWaitEventsTimeout(0.02);

        if (pressed(GLFW_KEY_P)) {
            camera.width = w; camera.height = h; camera.fine = 3; camera.rough = false;
            const std::string file = freeName(start, ".png");
            savePicture(file, light.take(camera, t));
            printf("saved %s\n", file.c_str());
        }
        if (pressed(GLFW_KEY_V)) {
            ViewSettings v = set;
            v.camera = camera;
            v.camera.width = set.camera.width;
            v.camera.height = set.camera.height;
            v.speed = speed;
            light.forget();                                                                    // the video needs the memory
            try {
                filmToVideo(path, freeName(start, ".mp4"), v, [&](double done) {
                    char title[96];
                    snprintf(title, sizeof title, "EFE   writing the video: %.0f%%   Esc: stop here", 100 * done);
                    glfwSetWindowTitle(window, title);
                    glfwPollEvents();
                    return !pressed(GLFW_KEY_ESCAPE) && !glfwWindowShouldClose(window);
                });
            } catch (const std::exception& e) { fprintf(stderr, "%s\n", e.what()); }
            changed = true;
            lastFrame = seconds();
        }
        if (now - titleAt > 0.2) {
            titleAt = now;
            char title[400];
            snprintf(title, sizeof title, "EFE  %s   t = %.1f M (%s)   %s%.3g M per second   camera %.1f M away, lens %.0f degrees   %s%s", name.c_str(), t, timeText(t, film.header.suns).c_str(),
                     paused ? "paused, " : "", speed, orbit.distance, camera.field, t - film.timeOf(0) < orbit.distance ? "(this light is older than the run)" : "", note.c_str());
            glfwSetWindowTitle(window, title);
        }
    }
    glfwDestroyWindow(window);
    glfwTerminate();
}

void filmToVideo(const std::string& path, const std::string& out, const ViewSettings& set, const std::function<bool(double)>& goOn) {
    const FilmReader film(path);
    if (film.count() < 2) { fprintf(stderr, "%s holds no film yet.\n", path.c_str()); return; }
    LightTracer light(sourceOf(film), makeStars(set.stars), makeStars(set.otherSide), skyOf(set));
    Camera camera = set.camera;
    Orbit orbit(camera);                                                                               // the same view as in the window
    orbit.distance = std::clamp(orbit.distance, 1.0, 0.4 * film.header.cubeSize * film.header.rootBlocks);
    orbit.place(camera);
    camera.width &= ~1;
    camera.height &= ~1;
    camera.fine = 2;
    camera.rough = false;
    const double start = viewStart(film, camera), end = viewEnd(film, camera), dt = fabs(set.speed) / set.videoFps, distance = length(camera.at);
    if (!(dt > 0)) { fprintf(stderr, "A video needs a speed.\n"); return; }
    const int frames = std::max((int)((end - start) / dt), 1);
    const double t0 = seconds();
    double said = t0, tooShort = 0;
    int n = 0, black = 0;
    VideoWriter video(out, camera.width, camera.height, set.videoFps);
    for (; n < frames && (!goOn || goOn(n / (double)frames)); n++) {
        const double t = set.speed > 0 ? start + n * dt : end - n * dt, back = light.prepare(t, std::max(set.lightBack, distance + 50));
        if (back < std::min(t - film.timeOf(0), distance + 20) - 1) {
            if (!(tooShort > 0)) printf("Not enough of the film fits on the graphics card at once: the oldest light in this video will be wrong. Fewer film pictures per M would help.\n");
            tooShort = tooShort > 0 ? std::min(tooShort, back) : back;
        }
        Picture p = light.take(camera, t);
        if (p.impossible) { p.rgba.assign(4 * (size_t)camera.width * camera.height, 0); black++; }     // a hole swallowed the camera
        video.add(p.rgba);
        if (seconds() - said > 5) { said = seconds(); printf("video: picture %d of %d, %.0f s left\n", n + 1, frames, (said - t0) / (n + 1) * (frames - n - 1)); fflush(stdout); }
    }
    video.finish();
    if (black) printf("%d of its pictures are black: nobody could stand still where the camera is.\n", black);
    if (tooShort > 0) printf("Only %.0f M of film fit on the graphics card: light older than that is wrong in this video.\n", tooShort);
    printf("video: %s, %d pictures in %.0f s\n", out.c_str(), n, seconds() - t0);
}

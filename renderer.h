#pragma once
// The OpenGL side of the viewer. app.cpp fills a Scene for every picture; every position in it is relative
// to the camera target (in double before the float conversion: heliocentric floats round to ~18 km at 1 AU).
#include "globals.h"
#include "surface_maps.h"
#include <GL/glew.h>
#include <glm/glm.hpp>
#include <vector_types.h>
#include <vector>

// A position as two floats, so a path 1.5 AU from its anchor still draws to metres.
struct SplitVec {
    glm::vec3 hi{ 0.0f }, lo{ 0.0f };
    SplitVec() = default;
    explicit SplitVec(double3 v) : hi((float)v.x, (float)v.y, (float)v.z),
                                   lo((float)(v.x - (double)hi.x), (float)(v.y - (double)hi.y), (float)(v.z - (double)hi.z)) {}
};

// The paths in the path buffer: SWARM_SIZE slots of SWARM_POINTS vertices each. Every vertex is stored
// relative to the frame body at the vertex's own time, and drawn at that body now.
struct PathSet {
    int count = 0;
    int points[SWARM_SIZE] = {};               // vertices per path
    bool otherArrival[SWARM_SIZE] = {};        // backward path arriving more than a day from the route (drawn at full brightness only)
    int routeFirst = -1, routeLineEnd = -1;    // the route line: paths [routeFirst, routeLineEnd) ...
    int burnFirst = -1;                        // ... then the engine burns, from this path on
    int fineFirst = -1, fineEnd = -1;          // fine-tune paths: [fineFirst, fineEnd)
    int body = -1;                             // the frame body (-1: no paths yet)
    float fadeRadius = 0;                      // swarm paths fade out beyond this distance from it (Mm; 0: they do not)
    std::vector<double> t;                     // per vertex: time (s) ...
    std::vector<double3> rel;                  // ... and position relative to the frame body
    std::vector<int> routeVerts;               // the route line's vertices in time order
    static int slot(int path) { return path * SWARM_POINTS; }
};

// A circle that faces the camera (colour ids: the trail shader in renderer.cpp). The ship's is a diamond.
struct Ring { glm::vec3 at; float radius; float color; };
constexpr float kShipRing = 60.0f;

struct Scene {
    float4 bodies[NUM_BODIES];        // x, y, z, radius (Mm)
    float4 toSun[NUM_BODIES];         // from each body to the Sun that lights it (Mm; w unused)
    std::vector<float4> blockers[NUM_BODIES];   // bodies that may shade it, from its centre as its sunlight passed them; radius
    glm::mat3 turned[NUM_BODIES];     // simulator axes to each body's own (bodyAxes), for its surface map
    SplitVec anchor;                  // where the frame body of the paths and the trails is now
    float glide = 0;                  // 1 - progress of a change of frame (0: none)
    std::vector<Ring> rings;          // body markers, ghosts, events and the ship
    bool ship = false;                // there is a ship to draw a trail for ...
    double shipTime = -1;             // ... along the route line up to this time (s), or as points (-1)
    glm::vec3 shipTail[2];            // the last piece of that line: its last vertex, the ship
    int swarmMode = 0;                // 0 dim, 1 hidden, 2 full brightness
    bool showFine = true;             // fine-tune paths
};

class Renderer {
public:
    // Needs a current OpenGL context. waitForMaps: the first picture waits until every surface map is there.
    void init(bool waitForMaps);
    void release();
    // The vertices of all slots, three parts one after the other: position, its rounding remainder, and while
    // the frame changes the old drawn position minus the new one (w: the old fade factor).
    void setPaths(PathSet&& set, const std::vector<float4>& vertices);
    const PathSet& paths() const { return set; }
    // Trails: the last TRAIL_LENGTH positions of the bodies and the ship relative to a body, drawn as points.
    void addTrailPoint(const float4 (&bodies)[NUM_BODIES], const float4* ship);
    void restartTrails() { trailCount = trailHead = 0; }
    void draw(const Scene& s, const glm::mat4& projection, const glm::mat4& view);

private:
    struct Buffer { GLuint vao = 0, vbo = 0; size_t bytes = 0; };
    static Buffer makeBuffer(size_t bytes);
    static void fill(Buffer& b, const void* data, size_t bytes);
    void drawPath(int path, int points) const;
    void drawSwarm(const Scene& s);
    void drawBodies(const Scene& s, const glm::mat4& view);
    void drawSaturnRings(const Scene& s, const glm::mat4& view);
    void drawRoute();
    void drawTrails();
    void drawRings(const Scene& s, const glm::mat4& view);
    void drawShipTrail(const Scene& s);
    void setAnchor(const SplitVec& a) const;
    void set1f(const char* name, float v) const;
    void set1i(const char* name, int v) const;

    GLuint bodyShader = 0, ringShader = 0, lineShader = 0;
    Buffer bodyBuf, trailBuf, shipTrailBuf, pathBuf, lineBuf;
    PathSet set;
    SurfaceMaps maps;
    bool waitForMaps = false;
    int trailCount = 0, trailHead = 0;
};

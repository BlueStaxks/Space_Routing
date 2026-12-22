#include "renderer.h"
#include <glm/gtc/type_ptr.hpp>
#include <algorithm>
#include <cmath>
#include <cstdio>

constexpr int kSun = 0, kSaturn = 6;

// --------------------------------------------------------
// ECLIPSES, for the bodies and Saturn's rings
// --------------------------------------------------------
constexpr int kMaxBlockers = 8;   // the size of blocker[]
#define SUN_SEEN_SOURCE R"(
    uniform int blockers;        // how many bodies may stand between this one and the Sun ...
    uniform vec4 blocker[8];     // ... their places from its centre, and radii (Mm)
    uniform float sunRadius;

    // How bright they leave the sunlight at point X (X and toSun from the body's centre): 0 in the full shadow, 0 to 1
    // in the half-shade. It follows from the share of the Sun's disc seen past them: two overlapping discs, in units of
    // the Sun's apparent radius. No asin: the graphics card's is rough, and the Sun is small. A blocker 20 times as
    // wide has as good as a straight edge.
    float sunSeen(vec3 X, vec3 toSun) {
        vec3 L = toSun - X;
        float share = 1.0, sun = sunRadius / length(L);
        L = normalize(L);
        for (int i = 0; i < blockers; i++) {
            vec3 B = blocker[i].xyz - X;
            float r = blocker[i].w, along = dot(L, B), far2 = dot(B, B);
            if (along <= 0.0) continue;
            float size = min(r / sqrt(far2) / sun, 20.0);
            float gap = (length(cross(L, B)) * sqrt(max(far2 - r * r, 0.0)) - along * r) / far2 / sun;   // its edge to the Sun's centre
            float apart = size + gap;                                                                     // the two centres
            if (gap >= 1.0) continue;
            if (gap <= -1.0) return 0.0;
            if (apart <= 1.0 - size) { share *= 1.0 - size * size; continue; }
            // The line through the two points where the edges cross cuts a segment off each disc.
            float x = (gap * (apart + size) + 1.0) / (2.0 * apart), h = sqrt(max(1.0 - x * x, 0.0));
            float hidden = atan(h, x) - h * x + size * size * atan(h, apart - x) - h * (apart - x);
            share *= clamp(1.0 - hidden / 3.14159265, 0.0, 1.0);
        }
        // Half the light is 73% of a screen's (or a photo's) brightness value. That is why the real half-shade is hard
        // to see and the full shadow has a clear edge.
        return pow(share, 1.0 / 2.2);
    }
)"

// --------------------------------------------------------
// BODY SHADERS (true-scale spheres, coloured by body id)
// --------------------------------------------------------
static const char* vertexShaderSource = R"(
    #version 330 core
    layout (location = 0) in vec4 aPos; 
    layout (location = 1) in vec4 aToSun;
    out float vRadius; 
    out float vPlanetID;
    out vec3 vToSun;
    
    void main() {
        gl_Position = vec4(aPos.xyz, 1.0);
        vRadius = aPos.w;
        vPlanetID = float(gl_VertexID);
        vToSun = aToSun.xyz;
    }
)";

static const char* geometryShaderSource = R"(
    #version 330 core
    layout (points) in;
    layout (triangle_strip, max_vertices = 4) out;

    in float vRadius[];
    in float vPlanetID[];
    in vec3 vToSun[];

    out vec3 fragViewPos;     // view-space point on the quad (the ray through this pixel)
    flat out vec3 fragCenter; // view-space sphere centre
    flat out float fragR;     // true radius (Mm, same unit as the positions)
    out float fragPlanetID;
    flat out vec3 fragToSun;  // from the sphere's centre to the Sun that lights it, along the view axes

    uniform mat4 view;
    uniform mat4 projection;

    void main() {
        vec4 c = view * gl_in[0].gl_Position;
        float r = vRadius[0];
        // TRUE SCALE. The quad must cover the sphere's silhouette as seen from the camera: half-size
        // r * d / sqrt(d^2 - r^2) through the centre, at right angles to the line of sight to it (also when
        // the centre is beside or behind the camera). Each pixel then ray-casts the real sphere.
        float d = length(c.xyz);
        float h = d > r * 1.0001 ? r * d / sqrt(d * d - r * r) : r * 100.0;
        vec3 toCentre = c.xyz / d;
        vec3 side = normalize(cross(toCentre, abs(toCentre.y) < 0.9 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0)));
        vec3 up = cross(side, toCentre);
        vec2 corner[4] = vec2[](vec2(-1, 1), vec2(-1, -1), vec2(1, 1), vec2(1, -1));
        for (int k = 0; k < 4; k++) {
            vec4 p = c + vec4((corner[k].x * side + corner[k].y * up) * h, 0.0);
            gl_Position = projection * p;
            fragViewPos = p.xyz;
            fragCenter = c.xyz;
            fragR = r;
            fragPlanetID = vPlanetID[0];
            fragToSun = mat3(view) * vToSun[0];
            EmitVertex();
        }
        EndPrimitive();
    }
)";

static const char* fragmentShaderSource = R"(
    #version 330 core
    in vec3 fragViewPos;
    flat in vec3 fragCenter;
    flat in float fragR;
    in float fragPlanetID;
    flat in vec3 fragToSun;
    out vec4 FragColor;
    uniform mat4 projection;
    uniform sampler2D surfaceMap;
    uniform bool hasMap;
    uniform mat3 bodyFromView;   // view axes to the body's own: x at longitude 0, z the north pole
    uniform bool hasRings;       // Saturn with its rings (ringMap: surface_maps.h), which cast a shadow on it
    uniform sampler2D ringMap;
    uniform vec2 ringEdges;      // the strip's ends, Mm from the centre
)" SUN_SEEN_SOURCE R"(
    // The map's colour at a surface normal n (body axes) that changes by dnx, dny to the next pixels. The steps
    // on the map come from these, not from the map position, which jumps at longitude 180 and at the poles.
    vec3 mapColor(vec3 n, vec3 dnx, vec3 dny) {
        const float PI = 3.14159265;
        float r2 = max(dot(n.xy, n.xy), 1e-10), r = sqrt(r2);
        vec2 at = vec2(0.5 + atan(n.y, n.x) / (2.0 * PI), atan(r, n.z) / PI);
        vec2 dx = vec2((n.x * dnx.y - n.y * dnx.x) / (2.0 * PI * r2), -dnx.z / (PI * r));
        vec2 dy = vec2((n.x * dny.y - n.y * dny.x) / (2.0 * PI * r2), -dny.z / (PI * r));
        return textureGrad(surfaceMap, at, dx, dy).rgb;
    }

    void main() {
        // Ray from the eye through this pixel against the sphere (centre fragCenter, radius fragR).
        vec3 D = normalize(fragViewPos);
        float b = dot(D, fragCenter);
        float c = dot(fragCenter, fragCenter) - fragR * fragR;
        float disc = b * b - c;
        float root = sqrt(max(disc, 0.0));
        float t = b - root > 0.0 ? b - root : b + root;
        vec3 P = t * D;
        vec3 normal = normalize(P - fragCenter);
        vec3 onBody = bodyFromView * normal, dnx = dFdx(onBody), dny = dFdy(onBody);
        vec4 clip = projection * vec4(P, 1.0);
        gl_FragDepth = (clip.z / clip.w) * 0.5 + 0.5;   // true depth of the surface point
        vec3 lightDir = normalize(fragToSun - (P - fragCenter));   // lit from the Sun's direction

        int id = int(fragPlanetID + 0.5);
        vec3 baseColor;
        
        // The surface map, or without one NASA Planet Colors
        if (hasMap) baseColor = mapColor(onBody, dnx, dny);
        else if (id == 0) baseColor = vec3(1.0, 0.9, 0.2);      // Sun (Yellow)
        else if (id == 1) baseColor = vec3(0.6, 0.6, 0.6); // Mercury (Gray)
        else if (id == 2) baseColor = vec3(0.9, 0.8, 0.5); // Venus (Pale Yellow)
        else if (id == 3) baseColor = vec3(0.2, 0.5, 1.0); // Earth (Blue)
        else if (id == 4) baseColor = vec3(0.8, 0.3, 0.1); // Mars (Red)
        else if (id == 5) baseColor = vec3(0.8, 0.6, 0.4); // Jupiter (Orange)
        else if (id == 6) baseColor = vec3(0.9, 0.8, 0.6); // Saturn (Pale Gold)
        else if (id == 7) baseColor = vec3(0.5, 0.8, 0.9); // Uranus (Light Blue)
        else if (id == 8) baseColor = vec3(0.1, 0.2, 0.8); // Neptune (Dark Blue)
        else if (id == 16) baseColor = vec3(0.85, 0.6, 0.3); // Titan (orange haze)
        else if (id >= 9) baseColor = vec3(0.7, 0.7, 0.7); // Moon (Silver/Gray)
        
        float diffuse = max(dot(normal, lightDir), 0.0);
        float ambient = 0.06;   // night side dark but visible
        if (blockers > 0) diffuse *= sunSeen(P - fragCenter, fragToSun);
        if (hasRings) {
            vec3 toSun = bodyFromView * lightDir;
            float along = -onBody.z * fragR / toSun.z;   // to the ring plane
            float at = (length(onBody.xy * fragR + along * toSun.xy) - ringEdges.x) / (ringEdges.y - ringEdges.x);
            float stopped = texture(ringMap, vec2(at, 0.5)).a;
            if (along > 0.0 && at > 0.0 && at < 1.0) diffuse *= pow(1.0 - stopped, 1.0 / abs(toSun.z));
        }
        
        // Make the Sun glow instead of receiving shadows
        if (id == 0) { diffuse = 1.0; ambient = hasMap ? 0.0 : 1.0; }
        
        FragColor = vec4(baseColor * (diffuse + ambient), 1.0);
        if (disc < 0.0) discard;   // beside the sphere; last, as the map lookups compare neighbouring pixels
    }
)";

// --------------------------------------------------------
// SATURN'S RINGS: a flat sheet in the plane of its equator, all vectors in Saturn's own axes
// --------------------------------------------------------
static const char* ringVertexShaderSource = R"(
    #version 330 core
    uniform mat4 projection;
    uniform mat4 view;
    uniform vec3 center;         // relative to the camera target
    uniform mat3 turned;         // from there to Saturn's own axes
    uniform vec2 ringEdges;
    out vec2 at;                 // place in the ring plane, Mm

    void main() {
        at = ringEdges.y * (2.0 * vec2(gl_VertexID % 2, gl_VertexID / 2) - 1.0);
        gl_Position = projection * view * vec4(center + transpose(turned) * vec3(at, 0.0), 1.0);
    }
)";

static const char* ringFragmentShaderSource = R"(
    #version 330 core
    in vec2 at;
    out vec4 FragColor;
    uniform sampler2D ringMap;
    uniform vec2 ringEdges;
    uniform vec3 toSun, toEye;   // from Saturn's centre
    uniform float radius;        // Saturn's
)" SUN_SEEN_SOURCE R"(
    void main() {
        float r = length(at);
        vec4 ring = texture(ringMap, vec2((r - ringEdges.x) / (ringEdges.y - ringEdges.x), 0.5));
        vec3 X = vec3(at, 0.0), L = normalize(toSun - X), V = normalize(toEye - X);
        float edge = fwidth(r);

        // Saturn's shadow: the way to the Sun passes the sphere at distance `miss` from its centre. The Sun is
        // a disc (0.5 thousandths of a radian from here), so the edge softens with the distance behind Saturn.
        float behind = -dot(X, L), miss = length(X + behind * L), soft = 0.0005 * abs(behind) + edge;
        float sunlit = behind > 0.0 ? smoothstep(radius - soft, radius + soft, miss) : 1.0;
        if (blockers > 0) sunlit *= sunSeen(X, toSun);   // its moons' shadows

        // Light scattered once in a sheet of small bodies of optical depth tau (Chandrasekhar): back from the
        // side the Sun shines on, or through to the other.
        float mu0 = max(abs(L.z), 1e-3), mu = max(abs(V.z), 1e-3);
        float tau = -log(max(1.0 - ring.a, 1e-3));
        float lit;
        if (L.z * V.z > 0.0) lit = mu0 / (mu0 + mu) * (1.0 - exp(-tau * (1.0 / mu0 + 1.0 / mu)));
        else if (abs(mu0 - mu) < 1e-3) lit = tau / mu0 * exp(-tau / mu0);
        else lit = mu0 / (mu0 - mu) * (exp(-tau / mu0) - exp(-tau / mu));
        float stopped = 1.0 - exp(-tau / mu);   // of what is behind, along the line of sight
        float bright = 3.4 * lit / (1.0 + 2.0 * lit);   // seen flat, the lit side would be too bright for the screen
        FragColor = vec4(ring.rgb * (bright * sunlit + 0.06 * stopped), stopped);
        // Hidden by Saturn itself: tested here, as far away the depth buffer cannot tell the two apart.
        float ahead = -dot(X, V);
        bool hidden = ahead > 0.0 && ahead < length(toEye - X) && length(X + ahead * V) < radius;
        if (hidden || r < ringEdges.x || r > ringEdges.y) discard;
    }
)";


// --------------------------------------------------------
// LINE SHADERS (paths, trails, rings)
// --------------------------------------------------------
static const char* trailVertexShaderSource = R"(
    #version 330 core
    layout (location = 0) in vec4 aPos; // xyz = Relative Position, w = bodyId
    layout (location = 1) in vec4 aLo;  // paths: the float rounding left over from aPos (0 for trails)
    layout (location = 2) in vec4 aDelta; // paths, frame glide: old drawn position minus new; w = old fade factor
    uniform float glideK;    // 1 - glide progress (0: no glide; the glide term then vanishes exactly)
    uniform float fadeR;     // swarm paths fade out beyond this distance from the frame body, Mm (0: no fade)
    out float vFade;
    
    uniform mat4 view;
    uniform mat4 projection;
    uniform vec3 anchorHi;   // the frame body, relative to the camera target
    uniform vec3 anchorLo;   // its rounding remainder
    uniform float idOverride; // > 0: draw in this colour id (the ship trail over the route line)
    
    out float bodyId;

    void main() {
        // Reconstruct world position: Current Anchor + Historical Relative Vector, as two-float sums
        // (large parts first, so near the camera they cancel exactly and the small parts keep metres
        // at 1.5 AU from the anchor).
        vec3 big = aPos.xyz + anchorHi;
        vec3 worldPos = big + (aLo.xyz + anchorLo);
        if (glideK > 0.0) worldPos += glideK * aDelta.xyz;
        float fB = fadeR > 0.0 ? 1.0 - smoothstep(fadeR, 1.5 * fadeR, length(aPos.xyz + aLo.xyz)) : 1.0;
        vFade = glideK > 0.0 ? mix(fB, aDelta.w, glideK) : fB;
        
        gl_Position = projection * view * vec4(worldPos, 1.0);
        gl_PointSize = 2.0; 
        bodyId = idOverride > 0.0 ? idOverride : aPos.w;
    }
)";

static const char* trailFragmentShaderSource = R"(
    #version 330 core
    in float bodyId;
    in float vFade;
    out vec4 FragOut;
    vec4 FragColor;
    uniform int swarmFull;   // 1: swarm paths at full brightness
    void shade();
    void main() {
        if (vFade < 0.02) discard;
        shade();
        FragOut = vec4(FragColor.rgb * vFade, FragColor.a);
    }
    void shade() {
        int id = int(bodyId + 0.5);
        if (swarmFull == 1 && id == 41) id = 7;
        if (swarmFull == 1 && id == 42) id = 5;
        if (swarmFull == 1 && id == 45) id = 7;
        if (swarmFull == 1 && id == 46) id = 5;
        vec3 color;
        if (id == 0) color = vec3(1.0, 0.9, 0.2); 
        else if (id == 1) color = vec3(0.6, 0.6, 0.6); 
        else if (id == 2) color = vec3(0.9, 0.8, 0.5); 
        else if (id == 3) color = vec3(0.2, 0.5, 1.0); 
        else if (id == 4) color = vec3(0.8, 0.3, 0.1); 
        else if (id == 5) color = vec3(0.8, 0.6, 0.4); 
        else if (id == 6) color = vec3(0.9, 0.8, 0.6); 
        else if (id == 7) color = vec3(0.5, 0.8, 0.9); 
        else if (id == 8) color = vec3(0.1, 0.2, 0.8);
        else if (id == 9) color = vec3(0.7, 0.7, 0.7); 
        else if (id == 40) { FragColor = vec4(1.0, 0.25, 0.9, 1.0); return; } // engine burns (route)
        else if (id == 41) color = vec3(0.10, 0.20, 0.24);   // forward swarm (rejected paths), dim cyan
        else if (id == 42) color = vec3(0.24, 0.16, 0.08);   // backward swarm (rejected paths), dim orange
        else if (id == 45) color = vec3(0.20, 0.42, 0.50);   // forward zoom levels (finer grids), brighter cyan
        else if (id == 46) color = vec3(0.50, 0.33, 0.16);   // backward zoom levels, brighter orange
        else if (id == 44) { FragColor = vec4(0.30, 0.75, 0.38, 1.0); return; }  // fine-tune paths (refine trial flights), soft green
        else if (id == 47) { FragColor = vec4(0.15, 0.30, 0.60, 1.0); return; }  // ghost of Earth (route launch)
        else if (id == 60) { FragColor = vec4(1.0, 1.0, 1.0, 1.0); return; }    // the ship marker
        else if (id >= 50 && id <= 59) {                                         // body markers, opaque
            int b = id - 50;
            vec3 m = b == 0 ? vec3(1.0, 0.9, 0.2) : b == 1 ? vec3(0.6, 0.6, 0.6) : b == 2 ? vec3(0.95, 0.85, 0.55)
                   : b == 3 ? vec3(0.25, 0.55, 1.0) : b == 4 ? vec3(1.0, 0.3, 0.15) : b == 5 ? vec3(0.85, 0.6, 0.35)
                   : b == 6 ? vec3(0.9, 0.8, 0.5) : b == 7 ? vec3(0.4, 0.9, 0.9) : b == 8 ? vec3(0.3, 0.35, 1.0)
                   : vec3(0.75, 0.75, 0.75);
            FragColor = vec4(m, 1.0); return;
        }
        else if (id == 48) { FragColor = vec4(0.55, 0.25, 0.10, 1.0); return; }  // ghost of the target
        else if (id == 61) { FragColor = vec4(1.0, 0.85, 0.2, 1.0); return; }   // marker: the middle push
        else if (id == 62) { FragColor = vec4(0.3, 0.9, 1.0, 1.0); return; }    // marker: the Earth pass
        else if (id == 63) { FragColor = vec4(0.95, 0.65, 0.3, 1.0); return; }  // body marker: Titan
        else if (id == 43) { FragColor = vec4(1.0, 0.35, 0.1, 1.0); return; }  // the chosen route, bright
        else if (id == 49) { FragColor = vec4(1.0, 0.06, 0.06, 1.0); return; } // the ship trail (the route flown so far), red
        
        FragColor = vec4(color, 0.6); // 60% opacity for trails
    }
)";

// --------------------------------------------------------
// SHADERS AND BUFFERS
// --------------------------------------------------------
static GLuint buildProgram(std::initializer_list<std::pair<GLenum, const char*>> sources) {
    const GLuint program = glCreateProgram();
    std::vector<GLuint> shaders;
    for (auto& [type, text] : sources) {
        const GLuint sh = glCreateShader(type);
        glShaderSource(sh, 1, &text, NULL);
        glCompileShader(sh);
        glAttachShader(program, sh);
        shaders.push_back(sh);
    }
    glLinkProgram(program);
    GLint ok = 0;
    glGetProgramiv(program, GL_LINK_STATUS, &ok);
    if (!ok) {
        char log[1024] = "";
        glGetProgramInfoLog(program, sizeof log, NULL, log);
        printf("Shader error: %s\n", log);
    }
    for (GLuint sh : shaders) glDeleteShader(sh);
    return program;
}

// A vertex buffer of float4 (attribute 0).
Renderer::Buffer Renderer::makeBuffer(size_t bytes) {
    Buffer b;
    glGenVertexArrays(1, &b.vao);
    glGenBuffers(1, &b.vbo);
    glBindVertexArray(b.vao);
    glBindBuffer(GL_ARRAY_BUFFER, b.vbo);
    glBufferData(GL_ARRAY_BUFFER, bytes, NULL, GL_DYNAMIC_DRAW);
    glVertexAttribPointer(0, 4, GL_FLOAT, GL_FALSE, sizeof(float4), (void*)0);
    glEnableVertexAttribArray(0);
    b.bytes = bytes;
    return b;
}

// Replaces the start of the buffer, which grows when it is too small.
void Renderer::fill(Buffer& b, const void* data, size_t bytes) {
    glBindBuffer(GL_ARRAY_BUFFER, b.vbo);
    if (bytes > b.bytes) { glBufferData(GL_ARRAY_BUFFER, bytes, NULL, GL_DYNAMIC_DRAW); b.bytes = bytes; }
    glBufferSubData(GL_ARRAY_BUFFER, 0, bytes, data);
}

void Renderer::init(bool wait) {
    waitForMaps = wait;
    maps.startReading();
    bodyShader = buildProgram({ { GL_VERTEX_SHADER, vertexShaderSource }, { GL_GEOMETRY_SHADER, geometryShaderSource },
                                { GL_FRAGMENT_SHADER, fragmentShaderSource } });
    lineShader = buildProgram({ { GL_VERTEX_SHADER, trailVertexShaderSource }, { GL_FRAGMENT_SHADER, trailFragmentShaderSource } });
    ringShader = buildProgram({ { GL_VERTEX_SHADER, ringVertexShaderSource }, { GL_FRAGMENT_SHADER, ringFragmentShaderSource } });
    for (GLuint program : { bodyShader, ringShader }) {
        glUseProgram(program);
        glUniform1i(glGetUniformLocation(program, "ringMap"), 1);   // texture unit 1; the bodies' maps are on unit 0
        glUniform2f(glGetUniformLocation(program, "ringEdges"), (float)kRingInner, (float)kRingOuter);
    }
    bodyBuf = makeBuffer(2 * NUM_BODIES * sizeof(float4));   // Scene::bodies, then Scene::toSun
    glVertexAttribPointer(1, 4, GL_FLOAT, GL_FALSE, sizeof(float4), (void*)(NUM_BODIES * sizeof(float4)));
    glEnableVertexAttribArray(1);
    trailBuf = makeBuffer(TRAIL_LENGTH * NUM_BODIES * sizeof(float4));
    shipTrailBuf = makeBuffer(TRAIL_LENGTH * sizeof(float4));
    lineBuf = makeBuffer(0);
    const size_t part = (size_t)SWARM_SIZE * SWARM_POINTS * sizeof(float4);
    pathBuf = makeBuffer(3 * part);
    for (int k = 1; k < 3; k++) {   // the rounding remainder and the change of frame
        glVertexAttribPointer(k, 4, GL_FLOAT, GL_FALSE, sizeof(float4), (void*)(k * part));
        glEnableVertexAttribArray(k);
    }
}

void Renderer::release() {
    for (Buffer* b : { &bodyBuf, &trailBuf, &shipTrailBuf, &pathBuf, &lineBuf }) {
        glDeleteVertexArrays(1, &b->vao);
        glDeleteBuffers(1, &b->vbo);
    }
    maps.release();
    glDeleteProgram(bodyShader);
    glDeleteProgram(ringShader);
    glDeleteProgram(lineShader);
}

void Renderer::setPaths(PathSet&& paths, const std::vector<float4>& vertices) {
    set = std::move(paths);
    fill(pathBuf, vertices.data(), vertices.size() * sizeof(float4));
}

void Renderer::addTrailPoint(const float4 (&bodies)[NUM_BODIES], const float4* ship) {
    glBindBuffer(GL_ARRAY_BUFFER, trailBuf.vbo);
    glBufferSubData(GL_ARRAY_BUFFER, trailHead * sizeof bodies, sizeof bodies, bodies);
    if (ship) {
        glBindBuffer(GL_ARRAY_BUFFER, shipTrailBuf.vbo);
        glBufferSubData(GL_ARRAY_BUFFER, trailHead * sizeof(float4), sizeof(float4), ship);
    }
    trailHead = (trailHead + 1) % TRAIL_LENGTH;
    trailCount = std::min(trailCount + 1, TRAIL_LENGTH);
}

// --------------------------------------------------------
// DRAWING
// --------------------------------------------------------
void Renderer::set1f(const char* name, float v) const { glUniform1f(glGetUniformLocation(lineShader, name), v); }
void Renderer::set1i(const char* name, int v) const { glUniform1i(glGetUniformLocation(lineShader, name), v); }
void Renderer::setAnchor(const SplitVec& a) const {
    glUniform3fv(glGetUniformLocation(lineShader, "anchorHi"), 1, glm::value_ptr(a.hi));
    glUniform3fv(glGetUniformLocation(lineShader, "anchorLo"), 1, glm::value_ptr(a.lo));
}

void Renderer::draw(const Scene& s, const glm::mat4& projection, const glm::mat4& view) {
    for (GLuint program : { bodyShader, ringShader, lineShader }) {
        glUseProgram(program);
        glUniformMatrix4fv(glGetUniformLocation(program, "projection"), 1, GL_FALSE, glm::value_ptr(projection));
        glUniformMatrix4fv(glGetUniformLocation(program, "view"), 1, GL_FALSE, glm::value_ptr(view));
    }
    // The paths, around the frame body and with the glide of a change of frame ...
    setAnchor(s.anchor);
    set1f("glideK", s.glide);
    drawSwarm(s);
    drawBodies(s, view);
    glUseProgram(lineShader);
    drawRoute();
    // ... then what has neither, nor a fade; these buffers hold positions only.
    set1f("glideK", 0);
    glVertexAttrib4f(1, 0, 0, 0, 0);
    glVertexAttrib4f(2, 0, 0, 0, 0);
    drawTrails();
    drawRings(s, view);
    if (s.ship) drawShipTrail(s);
    drawSaturnRings(s, view);   // last: they are see-through
}

void Renderer::drawPath(int path, int points) const {
    if (points > 1) glDrawArrays(GL_LINE_STRIP, PathSet::slot(path), points);
}

// The search paths: coarse swarms (H: dim, hidden, full) first, then the fine-tune paths (F) over them. They
// write no depth, so the route drawn later is never hidden by a path lying on it.
void Renderer::drawSwarm(const Scene& s) {
    glBindVertexArray(pathBuf.vao);
    set1i("swarmFull", s.swarmMode == 2 ? 1 : 0);
    set1f("fadeR", set.fadeRadius);
    glDepthMask(GL_FALSE);
    const int last = set.routeFirst >= 0 ? set.routeFirst : set.count;
    for (bool finePass : { false, true })
        for (int i = 0; i < last; i++) {
            const bool fine = i >= set.fineFirst && i < set.fineEnd;
            if (fine != finePass || (fine ? !s.showFine : s.swarmMode == 1)) continue;
            if (set.otherArrival[i] && s.swarmMode != 2) continue;
            drawPath(i, set.points[i]);
        }
    glDepthMask(GL_TRUE);
    set1i("swarmFull", 0);
    set1f("fadeR", 0);
}

// What sunSeen needs to know about a body. axes: from the simulator's to the shader's.
static void setBlockers(GLuint program, const Scene& s, int body, const glm::mat3& axes) {
    glm::vec4 v[kMaxBlockers];
    const int n = std::min((int)s.blockers[body].size(), kMaxBlockers);
    for (int k = 0; k < n; k++) {
        const float4& b = s.blockers[body][k];
        v[k] = glm::vec4(axes * glm::vec3(b.x, b.y, b.z), b.w);
    }
    glUniform1i(glGetUniformLocation(program, "blockers"), n);
    if (n > 0) glUniform4fv(glGetUniformLocation(program, "blocker"), n, glm::value_ptr(v[0]));
    glUniform1f(glGetUniformLocation(program, "sunRadius"), s.bodies[kSun].w);
}

void Renderer::drawBodies(const Scene& s, const glm::mat4& view) {
    maps.upload(waitForMaps);
    glUseProgram(bodyShader);
    fill(bodyBuf, s.bodies, sizeof s.bodies);
    glBufferSubData(GL_ARRAY_BUFFER, sizeof s.bodies, sizeof s.toSun, s.toSun);
    glBindVertexArray(bodyBuf.vao);
    const GLint hasMap = glGetUniformLocation(bodyShader, "hasMap"), turn = glGetUniformLocation(bodyShader, "bodyFromView");
    const GLint hasRings = glGetUniformLocation(bodyShader, "hasRings");
    const glm::mat3 fromView = glm::transpose(glm::mat3(view));
    glActiveTexture(GL_TEXTURE1);
    glBindTexture(GL_TEXTURE_2D, maps.rings());
    glActiveTexture(GL_TEXTURE0);
    for (int i = 0; i < NUM_BODIES; i++) {
        glUniform1i(hasRings, i == kSaturn && maps.rings());
        glUniform1i(hasMap, maps.of(i) != 0);
        glUniformMatrix3fv(turn, 1, GL_FALSE, glm::value_ptr(s.turned[i] * fromView));
        glBindTexture(GL_TEXTURE_2D, maps.of(i));
        setBlockers(bodyShader, s, i, glm::mat3(view));
        glDrawArrays(GL_POINTS, i, 1);
    }
    glBindTexture(GL_TEXTURE_2D, 0);
}

void Renderer::drawSaturnRings(const Scene& s, const glm::mat4& view) {
    if (!maps.rings()) return;
    glUseProgram(ringShader);
    auto set = [&](const char* name, glm::vec3 v) { glUniform3fv(glGetUniformLocation(ringShader, name), 1, glm::value_ptr(v)); };
    const float4 &at = s.bodies[kSaturn], &sun = s.toSun[kSaturn];
    const glm::vec3 center(at.x, at.y, at.z), eye = -glm::transpose(glm::mat3(view)) * glm::vec3(view[3]);
    const glm::mat3& turned = s.turned[kSaturn];
    set("center", center);
    set("toSun", turned * glm::vec3(sun.x, sun.y, sun.z));
    set("toEye", turned * (eye - center));
    glUniform1f(glGetUniformLocation(ringShader, "radius"), at.w);
    setBlockers(ringShader, s, kSaturn, turned);
    glUniformMatrix3fv(glGetUniformLocation(ringShader, "turned"), 1, GL_FALSE, glm::value_ptr(turned));
    glBindVertexArray(bodyBuf.vao);   // the four corners come from the vertex number
    glEnable(GL_BLEND);
    glBlendFunc(GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
    glDepthMask(GL_FALSE);
    glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
    glDepthMask(GL_TRUE);
    glDisable(GL_BLEND);
}

// The route and its engine burns, thick and bright. Depth-tested against the true-depth spheres, so Earth
// and the Moon hide only the parts really behind them.
void Renderer::drawRoute() {
    if (set.routeFirst < 0) return;
    glBindVertexArray(pathBuf.vao);
    for (int i = set.routeFirst; i < set.count; i++) {
        glLineWidth(set.burnFirst >= 0 && i >= set.burnFirst ? 5.0f : 3.0f);
        drawPath(i, set.points[i]);
    }
    glLineWidth(1.0f);
}

void Renderer::drawTrails() {
    glBindVertexArray(trailBuf.vao);
    glDrawArrays(GL_POINTS, 0, trailCount * NUM_BODIES);
}

void Renderer::drawRings(const Scene& s, const glm::mat4& view) {
    if (s.rings.empty()) return;
    const int K = 48;   // corners
    const glm::vec3 right(view[0][0], view[1][0], view[2][0]), up(view[0][1], view[1][1], view[2][1]);
    std::vector<glm::vec4> v;
    for (const Ring& r : s.rings)
        for (int k = 0; k < K; k++) {
            const float a = r.color == kShipRing ? 1.5707963f * (k * 4 / K) : 6.2831853f * k / K;   // 4 corners, each repeated
            v.push_back(glm::vec4(r.at + r.radius * (cosf(a) * right + sinf(a) * up), r.color));
        }
    fill(lineBuf, v.data(), v.size() * sizeof v[0]);
    setAnchor(SplitVec());
    glBindVertexArray(lineBuf.vao);
    for (int g = 0; g < (int)s.rings.size(); g++) glDrawArrays(GL_LINE_LOOP, g * K, K);
}

// The way flown so far, in red: the route line itself up to the ship (the same vertices, anchor and glide, so
// it lies on the line at any speed and zoom), then the last vertex -> the ship. Without a route line: points.
void Renderer::drawShipTrail(const Scene& s) {
    if (set.routeFirst < 0 || s.shipTime < 0) {
        setAnchor(s.anchor);
        glBindVertexArray(shipTrailBuf.vao);
        glDrawArrays(GL_POINTS, 0, trailCount);
        return;
    }
    const float color = 49.0f;
    set1f("idOverride", color);
    glLineWidth(2.0f);
    setAnchor(s.anchor);
    set1f("glideK", s.glide);
    glBindVertexArray(pathBuf.vao);
    for (int i = set.routeFirst; i < set.routeLineEnd; i++) {
        const auto first = set.t.begin() + PathSet::slot(i);
        drawPath(i, (int)(std::upper_bound(first, first + set.points[i], s.shipTime) - first));
    }
    const glm::vec4 tail[2] = { glm::vec4(s.shipTail[0], color), glm::vec4(s.shipTail[1], color) };
    fill(lineBuf, tail, sizeof tail);
    setAnchor(SplitVec());
    set1f("glideK", 0);
    glVertexAttrib4f(1, 0, 0, 0, 0);
    glVertexAttrib4f(2, 0, 0, 0, 0);
    glBindVertexArray(lineBuf.vao);
    glDrawArrays(GL_LINES, 0, 2);
    glLineWidth(1.0f);
    set1f("idOverride", 0);
}

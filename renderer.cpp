#include "renderer.h"
#include <algorithm>
#include "globals.h"

#include <cuda_gl_interop.h>

// --------------------------------------------------------
// PLANET SHADERS (With Planet ID and Visual Scaling)
// --------------------------------------------------------
const char* vertexShaderSource = R"(
    #version 330 core
    layout (location = 0) in vec4 aPos; 
    out float vRadius; 
    out float vPlanetID;
    
    uniform float overrideID; // NEW: Allows manual color overrides
    
    void main() {
        gl_Position = vec4(aPos.xyz, 1.0);
        vRadius = aPos.w;
        // If override is >= 0, use it. Otherwise use the standard VertexID
        vPlanetID = (overrideID >= 0.0) ? overrideID : float(gl_VertexID); 
    }
)";

const char* geometryShaderSource = R"(
    #version 330 core
    layout (points) in;
    layout (triangle_strip, max_vertices = 4) out;

    in float vRadius[];
    in float vPlanetID[];

    out vec3 fragViewPos;     // view-space point on the quad (the ray through this pixel)
    flat out vec3 fragCenter; // view-space sphere centre
    flat out float fragR;     // true radius (Mm, same unit as the positions)
    out float fragPlanetID;

    uniform mat4 view;
    uniform mat4 projection;

    void main() {
        vec4 c = view * gl_in[0].gl_Position;
        float r = vRadius[0];
        // TRUE SCALE. The quad must cover the sphere's silhouette as seen from the camera: half-size
        // r * d / sqrt(d^2 - r^2) at the centre's depth. Each pixel then ray-casts the real sphere.
        float d = length(c.xyz);
        float h = d > r * 1.0001 ? r * d / sqrt(d * d - r * r) : r * 100.0;
        vec2 corner[4] = vec2[](vec2(-1, 1), vec2(-1, -1), vec2(1, 1), vec2(1, -1));
        for (int k = 0; k < 4; k++) {
            vec4 p = c + vec4(corner[k] * h, 0.0, 0.0);
            gl_Position = projection * p;
            fragViewPos = p.xyz;
            fragCenter = c.xyz;
            fragR = r;
            fragPlanetID = vPlanetID[0];
            EmitVertex();
        }
        EndPrimitive();
    }
)";

const char* fragmentShaderSource = R"(
    #version 330 core
    in vec3 fragViewPos;
    flat in vec3 fragCenter;
    flat in float fragR;
    in float fragPlanetID;
    out vec4 FragColor;
    uniform mat4 projection;
    uniform vec3 sunView;   // the Sun as drawn, in view space

    void main() {
        // Ray from the eye through this pixel against the sphere (centre fragCenter, radius fragR).
        vec3 D = normalize(fragViewPos);
        float b = dot(D, fragCenter);
        float c = dot(fragCenter, fragCenter) - fragR * fragR;
        float disc = b * b - c;
        if (disc < 0.0) discard;
        float t = b - sqrt(disc);
        if (t <= 0.0) t = b + sqrt(disc);
        vec3 P = t * D;
        vec4 clip = projection * vec4(P, 1.0);
        gl_FragDepth = (clip.z / clip.w) * 0.5 + 0.5;   // true depth of the surface point
        vec3 normal = normalize(P - fragCenter);
        vec3 lightDir = normalize(sunView - P);   // lit from the Sun's direction

        int id = int(fragPlanetID + 0.5);
        vec3 baseColor;
        
        // NASA Planet Colors
        if (id == 0) baseColor = vec3(1.0, 0.9, 0.2);      // Sun (Yellow)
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
        
        // Make the Sun glow instead of receiving shadows
        if (id == 0) { diffuse = 1.0; ambient = 1.0; }
        
        FragColor = vec4(baseColor * (diffuse + ambient), 1.0);
    }
)";


// --------------------------------------------------------
// TRAIL SHADERS
// --------------------------------------------------------
const char* trailVertexShaderSource = R"(
    #version 330 core
    layout (location = 0) in vec4 aPos; // xyz = Relative Position, w = bodyId
    layout (location = 1) in vec4 aLo;  // paths: the float rounding left over from aPos (0 for trails)
    layout (location = 2) in vec4 aDelta; // paths, frame glide: old drawn position minus new; w = old fade factor
    uniform float glideK;    // 1 - glide progress (0: no glide; the glide term then vanishes exactly)
    uniform float fadeR;     // swarm paths fade out beyond this distance from the piece's body, Mm (0: no fade)
    out float vFade;
    
    uniform mat4 view;
    uniform mat4 projection;
    uniform vec3 anchorHi;   // the piece's (or trail's) body, relative to the camera target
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

const char* trailFragmentShaderSource = R"(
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


void initShaders(GLuint& planetShader, GLuint& trailShader) {
    // --- 1. PLANET SHADERS ---
    GLuint vertexShader = glCreateShader(GL_VERTEX_SHADER);
    glShaderSource(vertexShader, 1, &vertexShaderSource, NULL);
    glCompileShader(vertexShader);
    GLuint geometryShader = glCreateShader(GL_GEOMETRY_SHADER);
    glShaderSource(geometryShader, 1, &geometryShaderSource, NULL);
    glCompileShader(geometryShader);
    GLuint fragmentShader = glCreateShader(GL_FRAGMENT_SHADER);
    glShaderSource(fragmentShader, 1, &fragmentShaderSource, NULL);
    glCompileShader(fragmentShader);

    planetShader = glCreateProgram();
    glAttachShader(planetShader, vertexShader);
    glAttachShader(planetShader, geometryShader);
    glAttachShader(planetShader, fragmentShader);
    glLinkProgram(planetShader);

    // --- 2. TRAIL SHADERS ---
    GLuint tVertexShader = glCreateShader(GL_VERTEX_SHADER);
    glShaderSource(tVertexShader, 1, &trailVertexShaderSource, NULL);
    glCompileShader(tVertexShader);
    GLuint tFragmentShader = glCreateShader(GL_FRAGMENT_SHADER);
    glShaderSource(tFragmentShader, 1, &trailFragmentShaderSource, NULL);
    glCompileShader(tFragmentShader);

    trailShader = glCreateProgram();
    glAttachShader(trailShader, tVertexShader);
    glAttachShader(trailShader, tFragmentShader);
    glLinkProgram(trailShader);

    // Cleanup shaders as they are linked into the program now
    glDeleteShader(vertexShader);
    glDeleteShader(geometryShader);
    glDeleteShader(fragmentShader);
    glDeleteShader(tVertexShader);
    glDeleteShader(tFragmentShader);
}

void setupOpenGLBuffers(GPUResources& res) {
    // 1. PLANETS
    glGenVertexArrays(1, &res.VAO);
    glGenBuffers(1, &res.VBO);
    glBindVertexArray(res.VAO);
    glBindBuffer(GL_ARRAY_BUFFER, res.VBO);
    glBufferData(GL_ARRAY_BUFFER, NUM_BODIES * sizeof(float4), NULL, GL_DYNAMIC_DRAW);
    glVertexAttribPointer(0, 4, GL_FLOAT, GL_FALSE, sizeof(float4), (void*)0);
    glEnableVertexAttribArray(0);
    cudaGraphicsGLRegisterBuffer(&res.cudaVboResource, res.VBO, cudaGraphicsMapFlagsNone);

    // 2. PLANET TRAILS
    glGenVertexArrays(1, &res.trailVAO);
    glGenBuffers(1, &res.trailVBO);
    glBindVertexArray(res.trailVAO);
    glBindBuffer(GL_ARRAY_BUFFER, res.trailVBO);
    float4* h_trails = new float4[NUM_BODIES * TRAIL_LENGTH];
    for (int i = 0; i < NUM_BODIES * TRAIL_LENGTH; i++) h_trails[i] = make_float4(nanf(""), nanf(""), nanf(""), 0.0f);
    glBufferData(GL_ARRAY_BUFFER, NUM_BODIES * TRAIL_LENGTH * sizeof(float4), h_trails, GL_DYNAMIC_DRAW);
    delete[] h_trails;
    glVertexAttribPointer(0, 4, GL_FLOAT, GL_FALSE, sizeof(float4), (void*)0);
    glEnableVertexAttribArray(0);
    cudaGraphicsGLRegisterBuffer(&res.cudaTrailVboResource, res.trailVBO, cudaGraphicsMapFlagsNone);

    // 3. SPACESHIP DOT
    glGenVertexArrays(1, &res.shipVAO);
    glGenBuffers(1, &res.shipVBO);
    glBindVertexArray(res.shipVAO);
    glBindBuffer(GL_ARRAY_BUFFER, res.shipVBO);
    glBufferData(GL_ARRAY_BUFFER, sizeof(float) * 4, NULL, GL_DYNAMIC_DRAW);
    glVertexAttribPointer(0, 4, GL_FLOAT, GL_FALSE, 4 * sizeof(float), (void*)0);
    glEnableVertexAttribArray(0);
    cudaGraphicsGLRegisterBuffer(&res.cudaShipVboResource, res.shipVBO, cudaGraphicsMapFlagsNone);

    // 4. SPACESHIP TRAIL
    glGenVertexArrays(1, &res.shipTrailVAO);
    glGenBuffers(1, &res.shipTrailVBO);
    glBindVertexArray(res.shipTrailVAO);
    glBindBuffer(GL_ARRAY_BUFFER, res.shipTrailVBO);
    float4* h_ship_trails = new float4[TRAIL_LENGTH];
    for (int i = 0; i < TRAIL_LENGTH; i++) h_ship_trails[i] = make_float4(nanf(""), nanf(""), nanf(""), 0.0f);
    glBufferData(GL_ARRAY_BUFFER, TRAIL_LENGTH * sizeof(float4), h_ship_trails, GL_DYNAMIC_DRAW);
    delete[] h_ship_trails;
    glVertexAttribPointer(0, 4, GL_FLOAT, GL_FALSE, sizeof(float4), (void*)0);
    glEnableVertexAttribArray(0);
    cudaGraphicsGLRegisterBuffer(&res.cudaShipTrailVboResource, res.shipTrailVBO, cudaGraphicsMapFlagsNone);

    // 5. THE SWARM
    glGenVertexArrays(1, &res.swarmVAO);
    glGenBuffers(1, &res.swarmVBO);
    glBindVertexArray(res.swarmVAO);
    glBindBuffer(GL_ARRAY_BUFFER, res.swarmVBO);

    // Search paths for display: SWARM_SIZE paths of up to SWARM_POINTS points each (filled from the host).
    // Two halves: the float positions, then their rounding remainders (attribute 1).
    // A third part: the anchor change at each vertex's time, used while the drawing frame glides.
    glBufferData(GL_ARRAY_BUFFER, 3 * (size_t)SWARM_SIZE * SWARM_POINTS * sizeof(float4), NULL, GL_DYNAMIC_DRAW);
    glVertexAttribPointer(0, 4, GL_FLOAT, GL_FALSE, sizeof(float4), (void*)0);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(1, 4, GL_FLOAT, GL_FALSE, sizeof(float4), (void*)((size_t)SWARM_SIZE * SWARM_POINTS * sizeof(float4)));
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(2, 4, GL_FLOAT, GL_FALSE, sizeof(float4), (void*)(2 * (size_t)SWARM_SIZE * SWARM_POINTS * sizeof(float4)));
    glEnableVertexAttribArray(2);

    cudaGraphicsGLRegisterBuffer(&res.cudaSwarmVboResource, res.swarmVBO, cudaGraphicsMapFlagsNone);
}

// Path drawing: glide and fade (see NavState::frameMode); each piece sets its own anchor.
static void setPathUniforms(const NavState& s, GLuint sh) {
    glUniform1f(glGetUniformLocation(sh, "glideK"), s.glideK);
}
// One path: its line strips (a path is split where its drawing frame changes).
static void drawPathPieces(const NavState& s, GLuint sh, int i, bool fade) {
    GLint lh = glGetUniformLocation(sh, "anchorHi"), ll = glGetUniformLocation(sh, "anchorLo"), lf = glGetUniformLocation(sh, "fadeR");
    for (int p = s.pathPieces[i][0]; p < s.pathPieces[i][1] && p < (int)s.pieceFirst.size(); p++) {
        if (s.pieceCount[p] < 2 || 6 * p + 5 >= (int)s.pieceAnchor.size()) continue;
        const float* A = &s.pieceAnchor[6 * p];
        glUniform3f(lh, A[0], A[1], A[2]);
        glUniform3f(ll, A[3], A[4], A[5]);
        glUniform1f(lf, fade ? s.pieceFade[p] : 0.0f);
        glDrawArrays(GL_LINE_STRIP, s.pieceFirst[p], s.pieceCount[p]);
    }
}
// Rings facing the camera (body markers and ghosts; see NavState::rings).
static void drawRings(const NavState& s, GLuint sh, const glm::mat4& view) {
    const int nr = (int)s.rings.size() / 5;
    if (nr == 0) return;
    static GLuint vao = 0, vbo = 0;
    static int cap = 0;
    const int K = 48;
    if (!vao) {
        glGenVertexArrays(1, &vao); glGenBuffers(1, &vbo);
        glBindVertexArray(vao); glBindBuffer(GL_ARRAY_BUFFER, vbo);
        glVertexAttribPointer(0, 4, GL_FLOAT, GL_FALSE, 4 * sizeof(float), (void*)0);
        glEnableVertexAttribArray(0);
    }
    glm::vec3 right(view[0][0], view[1][0], view[2][0]), up(view[0][1], view[1][1], view[2][1]);
    std::vector<float> v;
    for (int g = 0; g < nr; g++) {
        const float* R = &s.rings[5 * g];
        glm::vec3 c(R[0], R[1], R[2]);
        const bool diamond = R[4] == 60.0f;   // the ship: 4 corners, repeated to fill the K slots
        for (int k = 0; k < K; k++) {
            float a = diamond ? 1.5707963f * (k * 4 / K) : 6.2831853f * k / K;
            glm::vec3 p = c + R[3] * (cosf(a) * right + sinf(a) * up);
            v.insert(v.end(), { p.x, p.y, p.z, R[4] });
        }
    }
    glBindVertexArray(vao);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    if ((int)v.size() > cap) { cap = (int)v.size(); glBufferData(GL_ARRAY_BUFFER, cap * sizeof(float), NULL, GL_DYNAMIC_DRAW); }
    glBufferSubData(GL_ARRAY_BUFFER, 0, v.size() * sizeof(float), v.data());
    glUniform3f(glGetUniformLocation(sh, "anchorHi"), 0, 0, 0);
    glUniform3f(glGetUniformLocation(sh, "anchorLo"), 0, 0, 0);
    glUniform1f(glGetUniformLocation(sh, "fadeR"), 0.0f);
    glUniform1f(glGetUniformLocation(sh, "glideK"), 0.0f);
    glVertexAttrib4f(1, 0, 0, 0, 0);
    glVertexAttrib4f(2, 0, 0, 0, 0);
    for (int g = 0; g < nr; g++) glDrawArrays(GL_LINE_LOOP, g * K, K);
}

void renderScene(NavState& s, GPUResources& res, glm::mat4& proj, glm::mat4& view, GLuint planetShader, GLuint trailShader, glm::vec3 trailAnchor) {

    // --- 1. THE SWARM (sampled search paths) ---
    if (s.swarmPathCount > 0) {
        glUseProgram(trailShader);

        glUniformMatrix4fv(glGetUniformLocation(trailShader, "projection"), 1, GL_FALSE, glm::value_ptr(proj));
        glUniformMatrix4fv(glGetUniformLocation(trailShader, "view"), 1, GL_FALSE, glm::value_ptr(view));
        setPathUniforms(s, trailShader);

        glBindVertexArray(res.swarmVAO);

        glUniform1i(glGetUniformLocation(trailShader, "swarmFull"), s.swarmMode == 2 ? 1 : 0);
        int drawCount = s.swarmPathCount < SWARM_SIZE ? s.swarmPathCount : SWARM_SIZE;
        // Swarm paths only here (dim, hidden or full); the route and the burns are drawn on top below.
        int last = s.routePathFirst >= 0 ? std::min(s.routePathFirst, drawCount) : drawCount;
        // Coarse swarms (H: dim / hidden / full) first, then the fine-tune paths (F) over them. They write no
        // depth, so the route drawn later is never hidden by a path lying on it.
        glDepthMask(GL_FALSE);
        for (int pass = 0; pass < 2; pass++)
            for (int i = 0; i < last; i++) {
                bool fine = i >= s.fineFirst && i < s.fineEnd;
                if (fine != (pass == 1)) continue;
                if (fine ? !s.showFine : s.swarmMode == 1) continue;
                if (s.pathFar[i] && s.swarmMode != 2) continue;
                drawPathPieces(s, trailShader, i, true);
            }
        glDepthMask(GL_TRUE);
    }

    // --- 2. THE PLANETS ---
    glUseProgram(planetShader);
    glUniformMatrix4fv(glGetUniformLocation(planetShader, "projection"), 1, GL_FALSE, glm::value_ptr(proj));
    glUniformMatrix4fv(glGetUniformLocation(planetShader, "view"), 1, GL_FALSE, glm::value_ptr(view));
    {
        glm::vec4 sv = view * glm::vec4(s.sunRel[0], s.sunRel[1], s.sunRel[2], 1.0f);
        glUniform3f(glGetUniformLocation(planetShader, "sunView"), sv.x, sv.y, sv.z);
    }

    glUniform1f(glGetUniformLocation(planetShader, "overrideID"), -1.0f); // Default behavior
    glBindVertexArray(res.VAO);
    glDrawArrays(GL_POINTS, 0, NUM_BODIES);

    // --- 3. THE SHIP: a white diamond of fixed size, drawn with the rings (4b) ---

    // --- 3b. THE ROUTE AND ITS ENGINE BURNS, after the swarm: thick and bright. Depth-tested against the
    //         true-depth spheres, so Earth and the Moon hide only the parts really behind them. ---
    if (s.routePathFirst >= 0 && s.routePathFirst < s.swarmPathCount) {
        glUseProgram(trailShader);
        glUniformMatrix4fv(glGetUniformLocation(trailShader, "projection"), 1, GL_FALSE, glm::value_ptr(proj));
        glUniformMatrix4fv(glGetUniformLocation(trailShader, "view"), 1, GL_FALSE, glm::value_ptr(view));
        setPathUniforms(s, trailShader);
        glBindVertexArray(res.swarmVAO);
        glUniform1i(glGetUniformLocation(trailShader, "swarmFull"), 0);
        int last = s.swarmPathCount < SWARM_SIZE ? s.swarmPathCount : SWARM_SIZE;
        for (int i = s.routePathFirst; i < last; i++) {
            bool burn = s.burnPathFirst >= 0 && i >= s.burnPathFirst;
            glLineWidth(burn ? 5.0f : 3.0f);
            drawPathPieces(s, trailShader, i, false);
        }
        glLineWidth(1.0f);
    }

    // --- 4. PLANET TRAILS ---
    glUseProgram(trailShader);
    glUniformMatrix4fv(glGetUniformLocation(trailShader, "projection"), 1, GL_FALSE, glm::value_ptr(proj));
    glUniformMatrix4fv(glGetUniformLocation(trailShader, "view"), 1, GL_FALSE, glm::value_ptr(view));
    // Trails: slot 0 is the trail body; they restart in a new frame, so no glide terms and no fade.
    glUniform3f(glGetUniformLocation(trailShader, "anchorHi"), trailAnchor.x, trailAnchor.y, trailAnchor.z);
    glUniform3f(glGetUniformLocation(trailShader, "anchorLo"), s.trailAnchorLo[0], s.trailAnchorLo[1], s.trailAnchorLo[2]);
    glUniform1f(glGetUniformLocation(trailShader, "glideK"), 0.0f);
    glUniform1f(glGetUniformLocation(trailShader, "fadeR"), 0.0f);
    glVertexAttrib4f(1, 0, 0, 0, 0);
    glVertexAttrib4f(2, 0, 0, 0, 0);

    glBindVertexArray(res.trailVAO);
    for (int i = 0; i < NUM_BODIES; i++) {
        int offset = i * TRAIL_LENGTH;

        if (s.validTrailPoints < TRAIL_LENGTH) {
            if (s.validTrailPoints > 1) { // Need at least 2 points to draw a line
                glDrawArrays(GL_POINTS, offset, s.validTrailPoints);
            }
        }
        else {
            // Buffer is full, wrap around normally
            glDrawArrays(GL_POINTS, offset + s.trailHead, TRAIL_LENGTH - s.trailHead);
            glDrawArrays(GL_POINTS, offset, s.trailHead);
        }
    }

    // --- 4b. BODY MARKERS AND GHOSTS ---
    drawRings(s, trailShader, view);
    glBindVertexArray(res.trailVAO);

    // --- 5. SHIP TRAIL ---
    // With a route: the route line itself up to the ship (the same vertices, anchors and glide as the line,
    // so it lies on it at any speed and zoom), then the last vertex -> the ship; red, over the line.
    if (s.isNavMode && s.searchComplete && res.d_shipHistory != nullptr && s.routePathFirst >= 0 && s.trailNowSec >= 0) {
        glUseProgram(trailShader);
        setPathUniforms(s, trailShader);
        glUniform1f(glGetUniformLocation(trailShader, "fadeR"), 0.0f);
        glUniform1f(glGetUniformLocation(trailShader, "idOverride"), 49.0f);
        glUniform1i(glGetUniformLocation(trailShader, "swarmFull"), 0);
        glBindVertexArray(res.swarmVAO);
        glLineWidth(2.0f);
        GLint lh = glGetUniformLocation(trailShader, "anchorHi"), ll = glGetUniformLocation(trailShader, "anchorLo");
        int end = std::min(s.routeLineEnd, std::min(s.swarmPathCount, SWARM_SIZE));
        for (int i = s.routePathFirst; i < end; i++)
            for (int p = s.pathPieces[i][0]; p < s.pathPieces[i][1] && p < (int)s.pieceFirst.size(); p++) {
                int f = s.pieceFirst[p], c = s.pieceCount[p];
                if (c < 2 || 6 * p + 5 >= (int)s.pieceAnchor.size() || f + c > (int)s.vertT.size()) continue;
                int n = (int)(std::upper_bound(s.vertT.begin() + f, s.vertT.begin() + f + c, s.trailNowSec) - (s.vertT.begin() + f));
                if (n < 2) continue;
                const float* A = &s.pieceAnchor[6 * p];
                glUniform3f(lh, A[0], A[1], A[2]);
                glUniform3f(ll, A[3], A[4], A[5]);
                glDrawArrays(GL_LINE_STRIP, f, n);
            }
        if (s.trailTailOn) {
            static GLuint vao = 0, vbo = 0;
            if (!vao) {
                glGenVertexArrays(1, &vao); glGenBuffers(1, &vbo);
                glBindVertexArray(vao); glBindBuffer(GL_ARRAY_BUFFER, vbo);
                glBufferData(GL_ARRAY_BUFFER, 8 * sizeof(float), NULL, GL_DYNAMIC_DRAW);
                glVertexAttribPointer(0, 4, GL_FLOAT, GL_FALSE, 4 * sizeof(float), (void*)0);
                glEnableVertexAttribArray(0);
            }
            glBindVertexArray(vao); glBindBuffer(GL_ARRAY_BUFFER, vbo);
            glBufferSubData(GL_ARRAY_BUFFER, 0, 8 * sizeof(float), s.trailTail);
            glUniform3f(lh, 0, 0, 0); glUniform3f(ll, 0, 0, 0);
            glUniform1f(glGetUniformLocation(trailShader, "glideK"), 0.0f);
            glVertexAttrib4f(1, 0, 0, 0, 0);
            glVertexAttrib4f(2, 0, 0, 0, 0);
            glDrawArrays(GL_LINES, 0, 2);
        }
        glLineWidth(1.0f);
        glUniform1f(glGetUniformLocation(trailShader, "idOverride"), 0.0f);
    } else if (s.isNavMode && s.searchComplete && res.d_shipHistory != nullptr) {
        // No route line: the ship's points relative to the trail body (drawRings set the anchor to 0).
        glUseProgram(trailShader);
        glUniform3f(glGetUniformLocation(trailShader, "anchorHi"), trailAnchor.x, trailAnchor.y, trailAnchor.z);
        glUniform3f(glGetUniformLocation(trailShader, "anchorLo"), s.trailAnchorLo[0], s.trailAnchorLo[1], s.trailAnchorLo[2]);
        glUniform1f(glGetUniformLocation(trailShader, "glideK"), 0.0f);
        glUniform1f(glGetUniformLocation(trailShader, "fadeR"), 0.0f);
        glVertexAttrib4f(1, 0, 0, 0, 0);
        glVertexAttrib4f(2, 0, 0, 0, 0);
        glBindVertexArray(res.shipTrailVAO);
        if (s.validTrailPoints < TRAIL_LENGTH) {
            if (s.validTrailPoints > 1) glDrawArrays(GL_POINTS, 0, s.validTrailPoints);
        } else {
            glDrawArrays(GL_POINTS, s.trailHead, TRAIL_LENGTH - s.trailHead);
            glDrawArrays(GL_POINTS, 0, s.trailHead);
        }
    }
}

glm::vec3 calculateCameraPos(glm::vec3 target, float dist, float pitch, float yaw) {
    glm::vec3 pos;
    pos.x = target.x + dist * cos(pitch) * sin(yaw);
    pos.y = target.y + dist * sin(pitch);
    pos.z = target.z + dist * cos(pitch) * cos(yaw);
    return pos;
}
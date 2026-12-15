#include "renderer.h"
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
    
    out vec2 UV; 
    out float fragPlanetID; 

    uniform mat4 view;
    uniform mat4 projection;

    void main() {
        vec4 viewPos = view * gl_in[0].gl_Position;
        fragPlanetID = vPlanetID[0];
        
        // TRUE SCALE: Use the actual radius passed from the physics engine
        float r = vRadius[0]; 
        
        gl_Position = projection * (viewPos + vec4(-r, r, 0.0, 0.0));
        UV = vec2(-1.0, 1.0);
        EmitVertex();
        
        gl_Position = projection * (viewPos + vec4(-r, -r, 0.0, 0.0));
        UV = vec2(-1.0, -1.0);
        EmitVertex();
        
        gl_Position = projection * (viewPos + vec4(r, r, 0.0, 0.0));
        UV = vec2(1.0, 1.0);
        EmitVertex();
        
        gl_Position = projection * (viewPos + vec4(r, -r, 0.0, 0.0));
        UV = vec2(1.0, -1.0);
        EmitVertex();
        
        EndPrimitive();
    }
)";

const char* fragmentShaderSource = R"(
    #version 330 core
    in vec2 UV; 
    in float fragPlanetID;
    out vec4 FragColor;
    
    void main() {
        float r2 = dot(UV, UV);
        if (r2 > 1.0) discard;
        
        float z = sqrt(max(1.0 - r2, 0.0));
        vec3 normal = normalize(vec3(UV.x, UV.y, z));
        vec3 lightDir = normalize(vec3(1.0, 1.0, 1.0)); 
        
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
        else if (id >= 9) baseColor = vec3(0.7, 0.7, 0.7); // Moon (Silver/Gray)
        
        float diffuse = max(dot(normal, lightDir), 0.0);
        float ambient = 0.15;
        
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
    
    uniform mat4 view;
    uniform mat4 projection;
    uniform vec3 trailAnchorPos; // Current Absolute Position of Focus Planet
    
    out float bodyId;

    void main() {
        // Reconstruct world position: Current Anchor + Historical Relative Vector
        vec3 worldPos = aPos.xyz + trailAnchorPos;
        
        gl_Position = projection * view * vec4(worldPos, 1.0);
        gl_PointSize = 2.0; 
        bodyId = aPos.w;
    }
)";

const char* trailFragmentShaderSource = R"(
    #version 330 core
    in float bodyId;
    out vec4 FragColor;
    void main() {
        int id = int(bodyId + 0.5);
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
    glBufferData(GL_ARRAY_BUFFER, (size_t)SWARM_SIZE * SWARM_POINTS * sizeof(float4), NULL, GL_DYNAMIC_DRAW);
    glVertexAttribPointer(0, 4, GL_FLOAT, GL_FALSE, sizeof(float4), (void*)0);
    glEnableVertexAttribArray(0);

    cudaGraphicsGLRegisterBuffer(&res.cudaSwarmVboResource, res.swarmVBO, cudaGraphicsMapFlagsNone);
}

void renderScene(NavState& s, GPUResources& res, glm::mat4& proj, glm::mat4& view, GLuint planetShader, GLuint trailShader, glm::vec3 trailAnchor) {

    // --- 1. THE SWARM (sampled search paths) ---
    if (s.swarmPathCount > 0) {
        glUseProgram(trailShader);

        glUniformMatrix4fv(glGetUniformLocation(trailShader, "projection"), 1, GL_FALSE, glm::value_ptr(proj));
        glUniformMatrix4fv(glGetUniformLocation(trailShader, "view"), 1, GL_FALSE, glm::value_ptr(view));
        glUniform3f(glGetUniformLocation(trailShader, "trailAnchorPos"), trailAnchor.x, trailAnchor.y, trailAnchor.z);

        glBindVertexArray(res.swarmVAO);

        int drawCount = s.swarmPathCount < SWARM_SIZE ? s.swarmPathCount : SWARM_SIZE;
        for (int i = 0; i < drawCount; i++) {
            if (s.swarmCounts[i] > 1) glDrawArrays(GL_LINE_STRIP, i * SWARM_POINTS, s.swarmCounts[i]);
        }
    }

    // --- 2. THE PLANETS ---
    glUseProgram(planetShader);
    glUniformMatrix4fv(glGetUniformLocation(planetShader, "projection"), 1, GL_FALSE, glm::value_ptr(proj));
    glUniformMatrix4fv(glGetUniformLocation(planetShader, "view"), 1, GL_FALSE, glm::value_ptr(view));

    glUniform1f(glGetUniformLocation(planetShader, "overrideID"), -1.0f); // Default behavior
    glBindVertexArray(res.VAO);
    glDrawArrays(GL_POINTS, 0, NUM_BODIES);

    // --- 3. THE WINNING SHIP ---
    if (s.isNavMode && s.searchComplete) {
        glUseProgram(planetShader);

        glUniform1f(glGetUniformLocation(planetShader, "overrideID"), 4.0f); // ID 4 = Mars = Red/Orange
        glBindVertexArray(res.shipVAO);
        glDrawArrays(GL_POINTS, 0, 1);
    }

    // --- 3b. ENGINE BURNS, on top: they run 100-185 km above the surface and would hide behind the body ---
    if (s.burnPathFirst >= 0 && s.burnPathFirst < s.swarmPathCount) {
        glUseProgram(trailShader);
        glUniformMatrix4fv(glGetUniformLocation(trailShader, "projection"), 1, GL_FALSE, glm::value_ptr(proj));
        glUniformMatrix4fv(glGetUniformLocation(trailShader, "view"), 1, GL_FALSE, glm::value_ptr(view));
        glUniform3f(glGetUniformLocation(trailShader, "trailAnchorPos"), trailAnchor.x, trailAnchor.y, trailAnchor.z);
        glBindVertexArray(res.swarmVAO);
        glDisable(GL_DEPTH_TEST);
        int last = s.swarmPathCount < SWARM_SIZE ? s.swarmPathCount : SWARM_SIZE;
        for (int i = s.burnPathFirst; i < last; i++)
            if (s.swarmCounts[i] > 1) glDrawArrays(GL_LINE_STRIP, i * SWARM_POINTS, s.swarmCounts[i]);
        glEnable(GL_DEPTH_TEST);
    }

    // --- 4. PLANET TRAILS ---
    glUseProgram(trailShader);
    glUniformMatrix4fv(glGetUniformLocation(trailShader, "projection"), 1, GL_FALSE, glm::value_ptr(proj));
    glUniformMatrix4fv(glGetUniformLocation(trailShader, "view"), 1, GL_FALSE, glm::value_ptr(view));
    glUniform3f(glGetUniformLocation(trailShader, "trailAnchorPos"), trailAnchor.x, trailAnchor.y, trailAnchor.z);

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

    // --- 5. SHIP TRAIL ---
    if (s.isNavMode && s.searchComplete && res.d_shipHistory != nullptr) {
        glBindVertexArray(res.shipTrailVAO);

        if (s.validTrailPoints < TRAIL_LENGTH) {
            if (s.validTrailPoints > 1) {
                glDrawArrays(GL_POINTS, 0, s.validTrailPoints);
            }
        }
        else {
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
// Kernels that fill the OpenGL buffers.
#include "viz_kernels.cuh"
#include "globals.h"
#include <device_launch_parameters.h>
#include <cuda_gl_interop.h>

__global__ void observationKernel(float4* vbo, double3* history, double* radius, int currentFrame, int numBodies, double dt, double3 camPos) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= numBodies) return;

    // Start with an initial guess: 0 delay
    double lightTravelTime = 0.0;
    double3 observedPos;

    // Iteratively refine the light travel time
    // 3 iterations is the standard for high-precision space sims (e.g., Celestia/Elite)
    for (int iter = 0; iter < 3; iter++) {
        int framesBack = (int)(lightTravelTime / dt);
        if (framesBack >= HISTORY_FRAMES) framesBack = HISTORY_FRAMES - 1;

        int targetFrame = currentFrame - framesBack;
        if (targetFrame < 0) targetFrame += HISTORY_FRAMES;

        // Get the position of the planet at that specific past frame
        observedPos = history[i * HISTORY_FRAMES + targetFrame];

        // Calculate the distance from that PAST position to the CURRENT camera
        double dx = observedPos.x - camPos.x;
        double dy = observedPos.y - camPos.y;
        double dz = observedPos.z - camPos.z;
        double distToCam = sqrt(dx * dx + dy * dy + dz * dz);

        // Update the travel time for the next iteration
        lightTravelTime = distToCam / C_SPEED;
    }

    // Final observed position sent to OpenGL
    vbo[i] = make_float4((float)observedPos.x, (float)observedPos.y, (float)observedPos.z, (float)radius[i]);
}

__global__ void updateSwarmVboKernel(float4* swarmVbo, double3* swarmHistory, const double3* history, int totalFrames, int pointsPerPath, int trailFocusID) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= 128) return;

    int vboOffset = tid * pointsPerPath;
    int ptIdx = 0;

    // --- NEW: COLOR ASSIGNMENT ---
    // tid % 8 gives 0-7. We add 1 to get 1-8 (Mercury through Neptune colors).
    // We avoid 0 (Sun) because its shader glows bright yellow and hides the other dots!
    float colorID = (float)((tid % 8) + 1);

    for (int f = 0; f < totalFrames; f += 100) {
        double3 p = swarmHistory[tid * totalFrames + f];

        double3 focusPos = make_double3(0.0, 0.0, 0.0);
        if (trailFocusID >= 0 && trailFocusID < 29) {
            focusPos = history[trailFocusID * HISTORY_FRAMES + f];
        }

        // Pass the colorID instead of the hardcoded 4.0f
        swarmVbo[vboOffset + ptIdx] = make_float4((float)(p.x - focusPos.x), (float)(p.y - focusPos.y), (float)(p.z - focusPos.z), colorID);
        ptIdx++;
    }
}

__global__ void updateTrailKernel(float4* trailVbo, double3* history, int currentFrame, int trailHead, int numBodies, int maxTrailLength, int trailFocusID) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= numBodies) return;

    // 1. Get the target planet's position at this frame
    double3 myPos = history[i * HISTORY_FRAMES + currentFrame];

    // 2. Get the Focus Planet's position at this EXACT SAME frame
    double3 focusPos = make_double3(0.0, 0.0, 0.0);
    if (trailFocusID >= 0 && trailFocusID < numBodies) {
        focusPos = history[trailFocusID * HISTORY_FRAMES + currentFrame];
    }

    // 3. Calculate and store the RELATIVE position (Planet - FocusPlanet)
    float relX = (float)(myPos.x - focusPos.x);
    float relY = (float)(myPos.y - focusPos.y);
    float relZ = (float)(myPos.z - focusPos.z);

    trailVbo[i * maxTrailLength + trailHead] = make_float4(relX, relY, relZ, (float)i);
}

__global__ void updateShipTrailKernel(float4* shipTrailVbo, double3* shipHistory, double3* planetHistory, int currentFrame, int trailHead, int maxTrailLength, int trailFocusID) {
    // 1. Get Ship Position
    double3 myPos = shipHistory[currentFrame];

    // 2. Get Focus Planet Position
    double3 focusPos = make_double3(0.0, 0.0, 0.0);
    if (trailFocusID >= 0) {
        focusPos = planetHistory[trailFocusID * HISTORY_FRAMES + currentFrame];
    }

    // 3. Calculate Relative Position
    float relX = (float)(myPos.x - focusPos.x);
    float relY = (float)(myPos.y - focusPos.y);
    float relZ = (float)(myPos.z - focusPos.z);

    // 4. Store in trail buffer (Body ID 4.0f makes it Mars-Red so it stands out!)
    shipTrailVbo[trailHead] = make_float4(relX, relY, relZ, 4.0f);
}

__global__ void updateShipVboKernel(float4* shipVbo, double3* shipHistory, int currentFrame) {
    double3 p = shipHistory[currentFrame];

    // The 4th component (.w) is the RADIUS. 
    // 0.2f makes it 200 km wide (much smaller and more manageable on screen!)
    shipVbo[0] = make_float4((float)p.x, (float)p.y, (float)p.z, 0.2f);
}



void updateVisualBuffers(GPUResources& res, NavState& s, int renderFrame, double dt, double3 camPosCUDA) {
    // 1. Update Planet Positions for the shader
    float4* d_vbo_pos;
    size_t num_bytes;
    cudaGraphicsMapResources(1, &res.cudaVboResource, 0);
    cudaGraphicsResourceGetMappedPointer((void**)&d_vbo_pos, &num_bytes, res.cudaVboResource);

    observationKernel << <1, NUM_BODIES >> > (d_vbo_pos, res.d_history, res.d_radius, renderFrame, NUM_BODIES, dt, camPosCUDA);

    cudaGraphicsUnmapResources(1, &res.cudaVboResource, 0);

    // 2. Update Trails
    // REMOVE the static ints here, use the ones from NavState!
    if (s.trailCounter++ % 2 == 0) {
        float4* d_trail_vbo_pos;
        size_t trail_bytes;

        cudaGraphicsMapResources(1, &res.cudaTrailVboResource, 0);
        cudaGraphicsResourceGetMappedPointer((void**)&d_trail_vbo_pos, &trail_bytes, res.cudaTrailVboResource);
        updateTrailKernel << <1, NUM_BODIES >> > (d_trail_vbo_pos, res.d_history, renderFrame, s.trailHead, NUM_BODIES, TRAIL_LENGTH, s.trailFocusID);
        cudaGraphicsUnmapResources(1, &res.cudaTrailVboResource, 0);

        // Ship Trail
        if (s.isNavMode && s.searchComplete && res.d_shipHistory != nullptr) {
            float4* d_ship_trail_vbo_pos;
            cudaGraphicsMapResources(1, &res.cudaShipTrailVboResource, 0);
            cudaGraphicsResourceGetMappedPointer((void**)&d_ship_trail_vbo_pos, &trail_bytes, res.cudaShipTrailVboResource);
            updateShipTrailKernel << <1, 1 >> > (d_ship_trail_vbo_pos, res.d_shipHistory, res.d_history, renderFrame, s.trailHead, TRAIL_LENGTH, s.trailFocusID);
            cudaGraphicsUnmapResources(1, &res.cudaShipTrailVboResource, 0);
        }

        // NEW: Fill the buffer up to its maximum capacity
        if (s.validTrailPoints < TRAIL_LENGTH) {
            s.validTrailPoints++;
        }

        // Advance the head inside the state
        s.trailHead = (s.trailHead + 1) % TRAIL_LENGTH;
    }

    // 3. Update the Ship Dot (Add this inside updateVisualBuffers)
    if (s.isNavMode && s.searchComplete && res.d_shipHistory != nullptr) {
        float4* d_ship_vbo_pos;
        size_t bytes;
        cudaGraphicsMapResources(1, &res.cudaShipVboResource, 0);
        cudaGraphicsResourceGetMappedPointer((void**)&d_ship_vbo_pos, &bytes, res.cudaShipVboResource);

        updateShipVboKernel << <1, 1 >> > (d_ship_vbo_pos, res.d_shipHistory, renderFrame);

        cudaGraphicsUnmapResources(1, &res.cudaShipVboResource, 0);
    }
}

void launchSwarmVboUpdate(GPUResources& res, NavState& s) {
    float4* d_swarm_vbo_pos;
    size_t bytes;
    cudaGraphicsMapResources(1, &res.cudaSwarmVboResource, 0);
    cudaGraphicsResourceGetMappedPointer((void**)&d_swarm_vbo_pos, &bytes, res.cudaSwarmVboResource);

    int pointsPerPath = (s.ephemerisFrames - 1) / 100 + 1;
    updateSwarmVboKernel << <1, SWARM_SIZE >> > (
        d_swarm_vbo_pos, res.d_swarmHistory, res.d_history,
        s.ephemerisFrames, pointsPerPath, s.trailFocusID
        );

    cudaGraphicsUnmapResources(1, &res.cudaSwarmVboResource, 0);
}


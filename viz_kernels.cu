// Kernels that fill the OpenGL buffers.
#include "viz_kernels.cuh"
#include "globals.h"
#include <device_launch_parameters.h>
#include <cuda_gl_interop.h>

// lightDelay 0 (default): every body at the same instant as the ship, route and trails.
// lightDelay 1: each body where it appeared to the camera (light travel time, 3 iterations).
__global__ void observationKernel(float4* vbo, double3* history, double* radius, int currentFrame, int step, double frac,
                                  int numBodies, double dt, double3 camPos, int lightDelay, double3 origin, int hf) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= numBodies) return;

    // Start with an initial guess: 0 delay
    double lightTravelTime = 0.0;
    double3 observedPos;

    // Iteratively refine the light travel time
    // 3 iterations is the standard for high-precision space sims (e.g., Celestia/Elite)
    for (int iter = 0; iter < (lightDelay ? 3 : 1); iter++) {
        int framesBack = (int)(lightTravelTime / dt);
        if (framesBack >= hf) framesBack = hf - 1;

        int targetFrame = currentFrame - framesBack;
        if (targetFrame < 0) targetFrame += hf;

        // Position at that past frame, interpolated toward the next frame (playback between 10 s frames)
        double3 a = history[(size_t)i * hf + targetFrame];
        double3 b = history[i * hf + (targetFrame + step) % hf];
        observedPos = make_double3(a.x + frac * (b.x - a.x), a.y + frac * (b.y - a.y), a.z + frac * (b.z - a.z));

        // Calculate the distance from that PAST position to the CURRENT camera
        double dx = observedPos.x - camPos.x;
        double dy = observedPos.y - camPos.y;
        double dz = observedPos.z - camPos.z;
        double distToCam = sqrt(dx * dx + dy * dy + dz * dz);

        // Update the travel time for the next iteration
        lightTravelTime = distToCam / C_SPEED;
    }

    // Final observed position sent to OpenGL
    vbo[i] = make_float4((float)(observedPos.x - origin.x), (float)(observedPos.y - origin.y), (float)(observedPos.z - origin.z),
                         (float)radius[i]);
}

__global__ void updateTrailKernel(float4* trailVbo, double3* history, int currentFrame, int trailHead, int numBodies, int maxTrailLength, int trailFocusID, int hf) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= numBodies) return;

    // 1. Get the target planet's position at this frame
    double3 myPos = history[i * hf + currentFrame];

    // 2. Get the Focus Planet's position at this EXACT SAME frame
    double3 focusPos = make_double3(0.0, 0.0, 0.0);
    if (trailFocusID >= 0 && trailFocusID < numBodies) {
        focusPos = history[trailFocusID * hf + currentFrame];
    }

    // 3. Calculate and store the RELATIVE position (Planet - FocusPlanet)
    float relX = (float)(myPos.x - focusPos.x);
    float relY = (float)(myPos.y - focusPos.y);
    float relZ = (float)(myPos.z - focusPos.z);

    trailVbo[i * maxTrailLength + trailHead] = make_float4(relX, relY, relZ, (float)i);
}

__global__ void updateShipTrailKernel(float4* shipTrailVbo, double3* shipHistory, double3* planetHistory, int currentFrame, int trailHead, int maxTrailLength, int trailFocusID, int hf) {
    // 1. Get Ship Position
    double3 myPos = shipHistory[currentFrame];

    // 2. Get Focus Planet Position
    double3 focusPos = make_double3(0.0, 0.0, 0.0);
    if (trailFocusID >= 0) {
        focusPos = planetHistory[trailFocusID * hf + currentFrame];
    }

    // 3. Calculate Relative Position
    float relX = (float)(myPos.x - focusPos.x);
    float relY = (float)(myPos.y - focusPos.y);
    float relZ = (float)(myPos.z - focusPos.z);

    // 4. Store in trail buffer (Body ID 4.0f makes it Mars-Red so it stands out!)
    shipTrailVbo[trailHead] = make_float4(relX, relY, relZ, 4.0f);
}

__global__ void updateShipVboKernel(float4* shipVbo, double3* shipHistory, int currentFrame, int step, double frac, double3 origin, float markerR) {
    double3 a = shipHistory[currentFrame], b = shipHistory[currentFrame + step];
    double3 p = make_double3(a.x + frac * (b.x - a.x), a.y + frac * (b.y - a.y), a.z + frac * (b.z - a.z));

    // .w is the drawn radius. The ship is a marker, not to scale: 30 km radius (smaller when the camera
    // follows it closely), small enough to sit clearly on the 185 km parking and 100 km lunar orbits.
    shipVbo[0] = make_float4((float)(p.x - origin.x), (float)(p.y - origin.y), (float)(p.z - origin.z), markerR);
}



void updateVisualBuffers(GPUResources& res, NavState& s, int renderFrame, int step, double frac, double dt, double3 camPosCUDA,
                         double3 origin) {
    // 1. Update Planet Positions for the shader
    float4* d_vbo_pos;
    size_t num_bytes;
    cudaGraphicsMapResources(1, &res.cudaVboResource, 0);
    cudaGraphicsResourceGetMappedPointer((void**)&d_vbo_pos, &num_bytes, res.cudaVboResource);

    observationKernel << <1, NUM_BODIES >> > (d_vbo_pos, res.d_history, res.d_radius, renderFrame, step, frac, NUM_BODIES, dt, camPosCUDA, 0, origin, res.historyFrames);   // light delay: see app.cpp (one shown instant)

    cudaGraphicsUnmapResources(1, &res.cudaVboResource, 0);

    // 2. Update Trails
    // REMOVE the static ints here, use the ones from NavState!
    if (s.trailCounter++ % 2 == 0) {
        float4* d_trail_vbo_pos;
        size_t trail_bytes;

        cudaGraphicsMapResources(1, &res.cudaTrailVboResource, 0);
        cudaGraphicsResourceGetMappedPointer((void**)&d_trail_vbo_pos, &trail_bytes, res.cudaTrailVboResource);
        updateTrailKernel << <1, NUM_BODIES >> > (d_trail_vbo_pos, res.d_history, renderFrame, s.trailHead, NUM_BODIES, TRAIL_LENGTH, s.trailFocusID, res.historyFrames);
        cudaGraphicsUnmapResources(1, &res.cudaTrailVboResource, 0);

        // Ship Trail
        if (s.isNavMode && s.searchComplete && res.d_shipHistory != nullptr) {
            float4* d_ship_trail_vbo_pos;
            cudaGraphicsMapResources(1, &res.cudaShipTrailVboResource, 0);
            cudaGraphicsResourceGetMappedPointer((void**)&d_ship_trail_vbo_pos, &trail_bytes, res.cudaShipTrailVboResource);
            updateShipTrailKernel << <1, 1 >> > (d_ship_trail_vbo_pos, res.d_shipHistory, res.d_history, renderFrame, s.trailHead, TRAIL_LENGTH, s.trailFocusID, res.historyFrames);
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

        updateShipVboKernel << <1, 1 >> > (d_ship_vbo_pos, res.d_shipHistory, renderFrame, step, frac, origin, s.shipMarkerMm);

        cudaGraphicsUnmapResources(1, &res.cudaShipVboResource, 0);
    }
}

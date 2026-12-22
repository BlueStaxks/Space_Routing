#pragma once
// Constants shared by the host and device code. Units: Mm, s, 1e24 kg.
#define NUM_BODIES 29
#define HISTORY_FRAMES 100000        // N-body steps kept on the GPU per launch
#define G_CONST 6.674e-5
#define C_SPEED 299.792458
#define TRAIL_LENGTH 2000            // points per viewer trail

constexpr int SWARM_SIZE = 512;      // drawn paths: 128 forward + 128 backward + up to 240 fine-tune paths + the route (up to 14 pieces) + 2 burn arcs
constexpr int SWARM_POINTS = 1200;   // points per drawn path

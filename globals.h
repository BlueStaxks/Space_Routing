#pragma once
// Constants shared by the host and device code. Units: Mm, s, 1e24 kg.
#define NUM_BODIES 29
#define HISTORY_FRAMES 100000        // N-body steps kept on the GPU per launch
#define G_CONST 6.674e-5
#define C_SPEED 299.792458
#define TRAIL_LENGTH 2000            // points per viewer trail

// The viewer's drawn paths: the route line in pieces, its burns, and the other routes that were worked out.
constexpr int kPathSlots = 512;
constexpr int kPathPoints = 1200;    // per slot

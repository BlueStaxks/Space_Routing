// globals.h
#pragma once
#include <atomic>

// Constants
#define NUM_BODIES 29
#define HISTORY_FRAMES 100000
#define G_CONST 6.674e-5
#define C_SPEED 299.792458
#define TRAIL_LENGTH 2000

constexpr int SWARM_SIZE = 512;     // 128 forward + 128 backward search paths + up to 240 fine-tune paths + the route (up to 14 pieces) + 2 burn arcs
constexpr int SWARM_POINTS = 1200;  // points per drawn path

// Thread-Safe Globals (Leave these as extern)
extern std::atomic<int> sharedHistoryHead;
extern std::atomic<bool> simulationRunning;
extern std::atomic<long long> totalSteps;
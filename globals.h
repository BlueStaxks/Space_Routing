// globals.h
#pragma once
#include <atomic>

// Constants
#define NUM_BODIES 29
#define HISTORY_FRAMES 100000
#define G_CONST 6.674e-5
#define C_SPEED 299.792458
#define TRAIL_LENGTH 2000

// --- FIX: Put the constants directly in the header using constexpr ---
constexpr int SWARM_SIZE = 128;

// Thread-Safe Globals (Leave these as extern)
extern std::atomic<int> sharedHistoryHead;
extern std::atomic<bool> simulationRunning;
extern std::atomic<long long> totalSteps;
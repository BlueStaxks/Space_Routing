// globals.cpp
#include "globals.h"

// Initialize only the atomic variables here
std::atomic<int> sharedHistoryHead(0);
std::atomic<bool> simulationRunning(true);
std::atomic<long long> totalSteps(0);
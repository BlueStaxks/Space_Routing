#pragma once
#include "types.h"
#include "headless.h"

int runWindowed(const CliOptions& cli);
void computeNavStart(GPUResources& res, NavState& s);

#pragma once
#include "types.h"
#include <string>

// Command-line options. Without --headless the windowed viewer runs as before.
struct CliOptions {
    bool headless = false;
    std::string bench;        // --bench <name>
    std::string check;        // --check <name>
    std::string outDir = "out/";
    int grid = 500;           // --grid N: Phase 1 bench uses N*N threads per pass
};

bool parseCli(int argc, char** argv, CliOptions& o);

typedef void (*NavStartFn)(GPUResources&, NavState&);
int runHeadless(const CliOptions& o, const double* h_mass, const double* h_radius, const double3* h_spin, NavStartFn navStart);

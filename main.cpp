// Entry point: windowed viewer (no arguments) or --headless commands.
#include "app.h"
#include "headless.h"
#include "solar_system_data.h"
#include "globals.h"
#include "nbody.cuh"
#include <filesystem>
#include <cstdio>

// Refuses to replace a file outside out/ (ephemeris.bin and the other recorded data are never overwritten).
static bool safeToWrite(const std::string& path) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (!fs::exists(path, ec)) return true;
    fs::path rel = fs::relative(fs::absolute(path), fs::absolute("out"), ec);
    if (!ec && !rel.empty() && rel.native()[0] != L'.') return true;
    printf("%s already exists outside out/: refusing to overwrite it\n", path.c_str());
    return false;
}

int main(int argc, char** argv) {
    CliOptions cli;
    if (!parseCli(argc, argv, cli)) return 2;
    if (cli.headless) {
        double h_mass[NUM_BODIES], h_radius[NUM_BODIES];
        double3 h_spin[NUM_BODIES], h_pos[NUM_BODIES], h_vel[NUM_BODIES];
        initSolarSystem(h_mass, h_radius, h_spin, h_pos, h_vel);
        if (cli.generate) {
            if (!safeToWrite(cli.genOut)) return 1;
            std::filesystem::path parent = std::filesystem::path(cli.genOut).parent_path();
            if (!parent.empty()) std::filesystem::create_directories(parent);
            return generateEphemeris(h_mass, h_spin, h_pos, h_vel, cli.startDay, cli.days, 10.0, cli.genOut.c_str()) ? 0 : 1;
        }
        return runHeadless(cli, h_mass, h_radius, h_spin);
    }
    return runWindowed(cli);
}

// Entry point: windowed viewer (no arguments) or --headless commands.
#include "app.h"
#include "headless.h"
#include "solar_system_data.h"
#include "globals.h"

int main(int argc, char** argv) {
    CliOptions cli;
    if (!parseCli(argc, argv, cli)) return 2;
    if (cli.headless) {
        double h_mass[NUM_BODIES], h_radius[NUM_BODIES];
        double3 h_spin[NUM_BODIES], h_pos[NUM_BODIES], h_vel[NUM_BODIES];
        initSolarSystem(h_mass, h_radius, h_spin, h_pos, h_vel);
        return runHeadless(cli, h_mass, h_radius, h_spin, computeNavStart);
    }
    return runWindowed(cli);
}

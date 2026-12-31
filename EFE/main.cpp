// EFE: Einstein's field equations in full 3D, solved in time on the graphics card. Black holes, wormholes, stars and gas move and
// bend space; a camera catches the light that lamps, stars and hot gas really sent, along the real curved paths, with its real delay.
//   No arguments (Ctrl+F5 in Visual Studio): runs the SETTINGS below.
#include "run.h"
#include "scenes.h"
#include "viewer.h"
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <map>

enum class RunMode { SIM, VIEW, VIDEO };

struct RunSettings {
    RunMode mode = RunMode::SIM;
    std::string name;
    World world;
    double length = 100, every = 0.5;
    ViewSettings view;
};

static RunSettings settings() {
    RunSettings s;
    // =====================================================================================
    //  SETTINGS: change these, then Ctrl+F5.
    //  Lengths and times are in M, the size of the black hole's mass: for a hole of 4.3 million Suns (the one in the
    //  middle of our galaxy) 1 M is 6.3 million km and 21 seconds; for 10 Suns 15 km and 0.05 milliseconds.
    // =====================================================================================
    s.mode = RunMode::VIEW;                                 // SIM: solve the equations, save the film, then show it.
                                                            // VIEW: show the saved film of this name.  VIDEO: turn it into an MP4, out/<name>_000.mp4
                                                            // or the next number that is free.

    // The world. Ready ones (scenes.h shows how they are made): oneBlackHole()  spinningBlackHole()  twoBlackHoles()
    // twoBlackHolesClose()  headOnCrash()  threeBlackHoles()  wormhole(0)  wormhole(-0.01) closes  wormhole(0.01) grows
    // and with gas: collapsingStar()  twoNeutronStars()  starTornApart()  gasDisk()
    s.world = twoNeutronStars();
    s.name = "two_neutron_stars";                           // the film is saved as out/<name>.film; the one before is kept as <name>.old.film
                                                            // (of two old ones the larger)
    s.length = 450;                                         // how long to simulate, M
    s.every = 1;                                            // time between the film's pictures, M. Smaller takes more disk and only helps videos: the
                                                            // window uses pictures 0.5 M apart. Worlds with gas: as scenes.h says for each, else
                                                            // too little of the film fits on the graphics card at once

    // More things for the world, on top of the ready one:
    // s.world.suns = 10;                                   // what M is, in Suns: for the time shown in seconds and for how gas glows
    // s.world.holes.push_back({ 0.5, { 6, 0, 0 }, { 0, 0.05, 0 }, { 0, 0, 0.1 } });          // mass, place, momentum, spin
    // s.world.lamps.push_back({ { 0, 12, 0 }, { 0.2, 0, 0 }, 0.5, 3000 });                   // place, velocity (1 = light), radius, temperature in K
    // s.world.lamps.push_back(orbitingLamp(12, 1, { 0, 0, 1 }, 90, 0.5, 2500));              // on a round orbit: distance, mass inside, axis, degrees
    // s.world.grid.maxLevel += 1; s.world.detail /= 2;     // twice the detail at the holes: more exact, two to three times slower
    // s.world.starPoints *= 2;                             // twice the detail in stars: about 8 times slower. In disks: diskPoints, 2 times slower

    // The camera and the window
    s.view.camera.at = { 0, -24, 11 };                      // where it stands, M
    s.view.camera.look = { 0, 0, 0 };                       // what it looks at
    s.view.camera.field = 45;                               // width of the picture, degrees
    s.view.camera.exposure = 0;                             // 0: automatic brightness. Else: the brightness that becomes white (1 = the Sun's surface)
    s.view.camera.eye = 0;                                  // the waves it sees hot gas in. 0: X-rays, set for the film. 1: like our eyes, to which all that is
                                                            // so hot has the same blue. 200: waves 200 times shorter, shown in the colours of light
    s.view.camera.spots = 1;                                // warm and cool places on the surface of neutron stars. 0: the same warmth all over
    s.view.camera.glare = 1;                                // the shine that a lens puts around bright things. 0: none
    s.view.speed = 5;                                       // M per second
    s.view.sky = "sky/stars.hdr";                           // the background: a picture of the whole sky, endlessly far away. It never touches the simulation.
                                                            // "": made-up stars instead, as many as the next line says
    s.view.skyTurn = 153;                                   // turns it around, degrees
    s.view.skyBrightness = 1;                               // 2: twice as bright
    s.view.stars.count = 300000;
    s.view.windowWidth = 1600; s.view.windowHeight = 900;
    s.view.fullscreen = false;
    s.view.camera.width = 1920; s.view.camera.height = 1080;    // size of videos
    return s;
}

int main(int argc, char** argv) {
    RunSettings s = settings();
    // For scripts: EFE.exe [sim|view|video] [name] [scene] [length] [every] [levels added]; "-" keeps a setting
    const std::map<std::string, RunMode> modes = { { "sim", RunMode::SIM }, { "view", RunMode::VIEW }, { "video", RunMode::VIDEO } };
    const std::map<std::string, std::function<World()>> scenes = {
        { "one", oneBlackHole }, { "spin", spinningBlackHole }, { "two", twoBlackHoles }, { "close", twoBlackHolesClose }, { "crash", headOnCrash }, { "three", threeBlackHoles },
        { "worm", [] { return wormhole(0); } }, { "worm-", [] { return wormhole(-0.01); } }, { "worm+", [] { return wormhole(0.01); } },
        { "collapse", collapsingStar }, { "neutron", twoNeutronStars }, { "torn", starTornApart }, { "disk", gasDisk } };
    const auto given = [&](int n) { return argc > n && strcmp(argv[n], "-"); };
    if ((given(1) && !modes.count(argv[1])) || (given(3) && !scenes.count(argv[3]))) {
        fprintf(stderr, "EFE.exe [sim|view|video] [name] [scene] [length] [every] [levels added]\nscenes:");
        for (const auto& c : scenes) fprintf(stderr, " %s", c.first.c_str());
        fprintf(stderr, "\n");
        return 1;
    }
    if (given(1)) s.mode = modes.at(argv[1]);
    if (given(2)) s.name = argv[2];
    if (given(3)) s.world = scenes.at(argv[3])();
    if (given(4)) s.length = atof(argv[4]);
    if (given(5)) s.every = atof(argv[5]);
    if (given(6)) for (int n = 0; n < atoi(argv[6]); n++) { s.world.grid.maxLevel++; s.world.detail /= 2; }

    const std::string film = "out/" + s.name + ".film";
    if (s.mode == RunMode::SIM) makeFilm(s.world, s.length, s.every, film);
    else if (!std::filesystem::exists(film)) { printf("There is no %s yet: set s.mode = RunMode::SIM first.\n", film.c_str()); return 1; }
    if (s.mode == RunMode::VIDEO) {
        try { filmToVideo(film, freeName("out/" + s.name, ".mp4"), s.view); }
        catch (const std::exception& e) { fprintf(stderr, "%s\n", e.what()); return 1; }
    } else if (s.mode == RunMode::VIEW || argc == 1) showFilm(film, s.view);
    return 0;
}

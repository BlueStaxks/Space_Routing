#pragma once
// Worlds to start with. Each is only a list of things; copy one and change it as you like.
#include "world.h"
#include <cmath>

// A ring of lamps on round orbits around a mass in the middle.
inline void addRing(World& w, int count, double distance, double mass, const Vec& axis, double radius, double kelvin) {
    for (int n = 0; n < count; n++) w.lamps.push_back(orbitingLamp(distance, mass, axis, 360.0 * n / count, radius, kelvin));
}

// The momentum, to the side, of each of two bodies that circle each other at this distance (in grid coordinates).
// Good from about 6 M on (post-Newtonian: Kidder 1995).
inline double circlingMomentum(double distance, double m1, double m2) {
    const double M = m1 + m2, mu = m1 * m2 / M, x = M / distance;
    return mu * sqrt(x) * (1 + 2 * x + (42 - 43 * mu / M) / 16 * x * x);
}
// The velocity that gives each of two equal stars that momentum. Each one's gravity shrinks the rulers at the other by `near`^2.
inline double speedFor(double momentum, double mass, double distance) {
    const double near = 0.5 * (1 + sqrt(1 + 2 * mass / distance)), p = momentum / (near * near);
    return p / sqrt(p * p + mass * mass);
}

// One black hole at rest. Three lamps circle it.
inline World oneBlackHole() {
    World w;
    w.holes = { { 1.0 } };
    addRing(w, 3, 8, 1, { 0.2, 0, 1 }, 0.4, 2200);
    w.grid.maxLevel = 7;
    return w;
}

// A black hole of mass 1 that spins at 0.8 of the most that is possible. It drags space around: lamps that go with the spin and
// lamps against it need different speeds to stay on a round orbit, and its shadow is flattened on one side.
inline World spinningBlackHole() {
    World w;
    w.holes = { { 0.6222, {}, {}, { 0, 0, 0.8 } } };
    addRing(w, 2, 7, 0.836, { 0, 0, 1 }, 0.35, 2300);           // these masses give the speeds that such a hole asks for
    addRing(w, 2, 9, 1.149, { 0, 0, -1 }, 0.35, 1800);
    w.grid.maxLevel = 8;
    return w;
}

// Two equal black holes that circle each other almost twice and merge into one that spins at 0.69. They merge after about 160 M:
// length 200 or more.
inline World twoBlackHoles() {
    World w;
    w.holes = { { 0.483, { 3.257, 0, 0 }, { 0, 0.133, 0 } }, { 0.483, { -3.257, 0, 0 }, { 0, -0.133, 0 } } };
    addRing(w, 4, 16, 1, { 0, 0.5, 1 }, 0.6, 2200);
    w.grid.maxLevel = 8;
    return w;
}

// The same, but so close that they merge after half a turn: a short run.
inline World twoBlackHolesClose() {
    World w;
    w.holes = { { 0.453, { 1.168642873, 0, 0 }, { 0, 0.3331917498, 0 } }, { 0.453, { -1.168642873, 0, 0 }, { 0, -0.3331917498, 0 } } };
    addRing(w, 3, 10, 1, { 0, 0.5, 1 }, 0.5, 2200);
    w.grid.maxLevel = 8;
    return w;
}

// Two black holes that fall straight into each other.
inline World headOnCrash() {
    World w;
    w.holes = { { 0.5, { 5, 0, 0 } }, { 0.5, { -5, 0, 0 } } };
    addRing(w, 3, 14, 1, { 1, 0, 0.3 }, 0.6, 2200);
    w.grid.maxLevel = 8;
    return w;
}

// Three black holes. Nobody can say in advance what they do.
inline World threeBlackHoles() {
    World w;
    w.holes = { { 0.33, { 4, 0, 0 }, { 0, 0.07, 0 } }, { 0.33, { -2, 3.4, 0 }, { -0.06, -0.035, 0 } }, { 0.33, { -2, -3.4, 0 }, { 0.06, -0.035, 0 } } };
    addRing(w, 4, 18, 1, { 0, 0.4, 1 }, 0.6, 2200);
    w.grid.maxLevel = 9;
    return w;
}

// A tunnel to another universe, 2 M in radius at its narrowest place, held open by a field of negative energy. Nothing can
// hold it for long: it is balanced like a pencil on its tip. push says which way it falls:
//   below 0 (-0.01): it closes, and a black hole is left at both ends.    above 0 (0.01): it grows and grows.
//   0: it falls anyway after a while, pushed by the smallest rounding errors.
// Through it you see the stars of the other universe.
inline World wormhole(double push) {
    World w;
    w.wormholes = { { 2.0, push, {} } };
    w.lamps = { { { 7, 0, 0.5 }, {}, 0.4, 2200 }, { { -5, 5, -1 }, {}, 0.4, 1800 } };
    w.grid.maxLevel = 7;
    w.detail = 1.6;
    return w;
}

// Stars made of gas. How gas glows depends on what M is in Suns (w.suns). A star's own surface has the temperature you give it.
// Gas that shocks have heated also glows by its own heat; where it is dense only its thin, cooler skin can be seen.

// A neutron star of 1.6 Suns, close to the most that can hold, with 2% too little pressure. It falls together into a black
// hole at about 66 M. First the middle of its disc goes dark, then the edge, within a few M. Length 90, every 0.5: 8 minutes and 8.5 GB.
inline World collapsingStar() {
    World w;
    w.suns = 1.637;
    w.stars = { { 1, 4.6754 } };
    w.stars[0].pressure = 0.98;
    w.dust = 6e-3;                                              // its surface leaves a little behind as it falls: thinner than this is not shown
    addRing(w, 3, 9, 1, { 0.2, 0, 1 }, 0.3, 1e6);
    w.physics.gasG = 2;
    w.grid.maxLevel = 7;
    w.starPoints = 28;
    return w;
}

// Two neutron stars of 1.5 Suns and 13 km that circle each other, touch at about 205 M and fall together into a black hole at about 280 M.
// Gas hides the hole at first. Length 450, every 1: that takes two hours and 30 GB.
inline World twoNeutronStars() {
    World w;
    const double d = 8, v = speedFor(circlingMomentum(d, 0.5, 0.5), 0.5, d);
    w.suns = 3.06;
    w.stars = { { 0.5, 2.9, { d / 2, 0, 0 }, { 0, v, 0 } }, { 0.5, 2.9, { -d / 2, 0, 0 }, { 0, -v, 0 } } };
    w.dust = 1e-3;                                              // thinner than this, what the grid's errors heat glows as bright as what the crash does
    w.physics.gasG = 2;
    w.grid.maxLevel = 8;
    w.starPoints = 17;
    return w;
}

// A star comes too close to a black hole nine times as heavy. The hole pulls harder on its near side than on its far side, and
// tears it apart: a part falls in, the rest is thrown out as a stream. Length 300, every 2: 70 minutes and 22 GB.
inline World starTornApart() {
    World w;
    w.suns = 10;
    w.holes = { { 0.9, { -1.4, 0, 0 }, { 0, -0.022, 0 } } };
    w.stars = { { 0.1, 4, { 12.6, 0, 0 }, { 0, 0.21, 0 } } };
    w.grid.maxLevel = 7;
    w.starPoints = 15;
    return w;
}

// A ring of hot gas around a black hole of 4.3 million Suns, like the one in the middle of our galaxy. Its left side comes towards
// you and looks brighter; the far side is lifted above the hole by its gravity. It only circles, so a short film is enough.
// Length 100, every 1: 10 minutes and 5 GB.
inline World gasDisk() {
    World w;
    w.holes = { { 1.0 } };
    w.disks = { { 0, 6, 9, 1e-10 } };
    w.physics.gasG = 4.0 / 3;
    w.grid.maxLevel = 7;
    return w;
}

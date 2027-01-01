#include "simulation.h"
#include "gpu.h"
#include "path.h"
#include "probe.h"
#include <algorithm>
#include <stdexcept>
#include <string>

constexpr double kNothing = 1e-9;        // of the densest gas at the start: what is thinner is taken away
constexpr int kLook = 8;                 // steps from one look at the mesh and the stars to the next

// On the grid the edge of a star is about one cell wide, and thin gas stays up there only if it is warm enough to carry its own weight. So the
// errors of the grid warm it: up to this many times (pressure / rho in the star's middle) * (cell / radius). Where two neutron stars crash, a quarter
// to a half of the thin gas has more heat than that; on their far sides 0 to 5% of it.
constexpr double kUnreal = 0.8;

int cubesThatFit(int variables, bool gas, size_t spare) {
    size_t freeBytes = 0, all = 0;
    GPU(cudaMemGetInfo(&freeBytes, &all));
    if (freeBytes < spare) return 0;
    const size_t perCube = ((size_t)variables * (BP3 + 2 * BN3) + (gas ? (kGas + 2) * BN3 : 0)) * sizeof(real) + (2 * BP3 + (gas ? 7 : 6) * BN3) * sizeof(double);
    return (int)std::min<size_t>((freeBytes - spare) / perCube, 50000);
}

static SpaceOf<double> spaceFrom(const std::vector<double>& f) {
    SpaceOf<double> s;
    const auto d = [&](int v, int axis) { return f[4 * v + 1 + axis]; };
    s.alpha = 1 + f[4 * vAlpha];
    s.W = std::max(1 + f[4 * vW], 1e-6);
    for (int i = 0; i < 3; i++) s.beta[i] = f[4 * (vBeta + i)];
    for (int i = 0; i < 6; i++) s.h[i] = f[4 * (vH + i)] + ((i == 0 || i == 3 || i == 5) ? 1 : 0);
    for (int a = 0; a < 3; a++) {
        s.dAlpha[a] = d(vAlpha, a);
        s.dW[a] = d(vW, a);
        for (int i = 0; i < 3; i++) s.dBeta[a][i] = d(vBeta + i, a);
        for (int i = 0; i < 6; i++) s.dh[a][i] = d(vH + i, a);
    }
    return s;
}

Simulation::Simulation(const World& w) : world(w) {
    for (const Hole& h : w.holes) if (!(h.mass > 0)) { fprintf(stderr, "A black hole needs a mass above 0.\n"); exit(1); }
    for (const Wormhole& h : w.wormholes) if (!(h.throat > 0)) { fprintf(stderr, "A wormhole needs a throat above 0.\n"); exit(1); }
    const bool gas = w.needsGas();
    const int gasAt = w.needsScalar() ? NV_SCALAR : NV_GRAVITY, nv = gasAt + (gas ? kGas : 0);
    world.dust = std::max(world.dust, kNothing);
    for (Star& s : world.stars) s.pressure = std::max(s.pressure, 1e-3);           // as good as none; with none at all there is no number for the heat
    stars = placeStars(world);
    disks = placeDisks(world);
    thickest.resize(stars.size());
    centres = detailCentres(world, stars);
    for (size_t n = 0; n < stars.size(); n++) needs.push_back({ stars[n].model.densest, stars[n].model.K, stars[n].size, stars[n].level });
    for (const PlacedDisk& d : disks) needs.push_back({ d.densest, d.K, d.reach, d.level });
    const DetailRule places = detailRule(centres), first = [&](const double c[3], double half, int level, bool now) {
        if (places(c, half, level, now)) return true;
        for (const PlacedDisk& d : disks) if (level < d.level) {          // is any gas of the disk in this cube? Looked at on 9^3 places
            for (int n = 0; n < 729; n++)
                if (gasOfDisk(d, c[0] + half * (n % 9 / 4.0 - 1), c[1] + half * (n / 9 % 9 / 4.0 - 1), c[2] + half * (n / 81 / 4.0 - 1)).rho > thin * d.densest) return true;
            double far2 = 0, e[3];                                        // a large cube may have a flat ring between those places
            for (int a = 0; a < 3; a++) { e[a] = c[a] - d.at[a]; far2 += sq(std::max(0.0, fabs(e[a]) - half)); }
            if (half > d.tall && far2 < sq(d.reach) && fabs(dot3(e, d.axis)) < d.tall + sqrt(3) * half) return true;
        }
        return false;
    };
    // Room for 4000 cubes is plenty for most worlds. One that needs more than half of that at the start gets all the memory there is, and so does one
    // with stars: it needs many more once a star falls together or is torn apart.
    const int most = world.maxBlocks ? world.maxBlocks : cubesThatFit(nv, gas, (size_t)2 << 30);
    for (int room : { world.maxBlocks || !stars.empty() ? most : std::min(most, 4000), most }) {
        bool tooMany = false;
        grid.reset();
        grid = std::make_unique<Grid>(world.grid, nv, room, gas ? gasAt : -1, world.physics.gasG);
        grid->arrange(first, room < most ? &tooMany : nullptr);
        if (room == most || (!tooMany && 2 * grid->blockCount() < room)) break;
    }
    printf("grid: %d cubes of 16^3 (%.1f million points), finest spacing %.4g M, time step %.4g M\n",
           grid->blockCount(), grid->blockCount() * (double)BN3 * 1e-6, grid->finestSpacing(), dt());
    double points = 1e30;                                                 // of the mesh, from the middle of the smallest hole to its edge
    for (const Hole& h : w.holes) points = std::min(points, 0.5 * h.mass / grid->finestSpacing());
    for (const Wormhole& h : w.wormholes) points = std::min(points, 0.25 * h.throat / grid->finestSpacing());         // (a wormhole needs more)
    if (points < 7) fprintf(stderr, "WARNING: the smallest hole is too small for this mesh. Its mass will drift, and it may even dissolve. Raise maxLevel by %d.\n", (int)std::ceil(std::log2(7 / points)));
    start = makeStart(*grid, world, stars, disks);
    printf("start: solved in %d steps (error %.1e), total mass seen from far away %.6f M\n", start.steps, start.residual, start.adm);

    for (const Centre& c : centres) tracks.push_back({ { c.at[0], c.at[1], c.at[2] }, {}, tracks.size() < w.holes.size() + w.wormholes.size() ? Track::kHole : Track::kStar });
    if (gas) {
        rules = { world.physics.gasG, 1e30, 1e30, 30 };
        for (size_t n = 0; n < stars.size(); n++) {
            const StarModel& m = stars[n].model;
            rules.thinnest = std::min(rules.thinnest, kNothing * m.densest);
            rules.coldest = std::min(rules.coldest, world.stars[n].pressure * m.K);
            printf("star: densest %.3e, matter %.4f M, %.0f points from its middle to its surface%s\n", m.densest, m.matter, stars[n].size / world.grid.spacing(stars[n].level),
                   m.stable ? "" : ". A star this dense cannot last");
        }
        for (const PlacedDisk& d : disks) {
            rules.thinnest = std::min(rules.thinnest, kNothing * d.densest);
            rules.coldest = std::min(rules.coldest, d.K);
            printf("disk: densest %.3e, from %.1f to %.1f M away from its hole\n", d.densest, d.inner, d.reach);
        }
        gasStart(*grid, rules, grid->active);
    }
    for (const Lamp& l : world.lamps) lamps.push_back({ { l.at.x, l.at.y, l.at.z }, {}, {}, {}, false });
    grid->fillGhosts();
    const auto f = look(tracks, lamps);
    for (size_t n = 0; n < tracks.size(); n++) for (int a = 0; a < 3; a++) if (tracks[n].kind == Track::kHole) tracks[n].velocity[a] = -f[n][4 * (vBeta + a)];
    for (size_t n = 0; n < lamps.size(); n++) {
        const SpaceOf<double> s = spaceFrom(f[tracks.size() + n]);
        const Vec& v = world.lamps[n].velocity;
        const double c[3] = { v.x, v.y, v.z }, speed2 = dot3(c, c), length2 = quad(s.h, c, c) / sq(s.W);
        if (speed2 >= 1) { fprintf(stderr, "A lamp cannot move as fast as light.\n"); exit(1); }
        double low[3];
        mul(s.h, c, low);
        for (int a = 0; a < 3; a++) lamps[n].u[a] = speed2 > 0 ? low[a] / sq(s.W) * sqrt(speed2 / length2 / (1 - speed2)) : 0;
        pathRhs(s, lamps[n].u, 1.0, lamps[n].velocity, lamps[n].pull);
    }
}

// The fields at the holes' middles and at the lamps. The copies around the cubes must be filled.
std::vector<std::vector<double>> Simulation::look(const std::vector<Track>& a, const std::vector<LampTrack>& b) {
    std::vector<std::vector<double>> places;
    for (const Track& p : a) places.push_back({ p.at[0], p.at[1], p.at[2] });
    for (const LampTrack& p : b) places.push_back({ p.at[0], p.at[1], p.at[2] });
    return probe(*grid, places);
}

void Simulation::advance(double to) {
    while (to - t > 1e-9 * (1 + fabs(to))) step((to - t) / std::ceil((to - t) / dt() - 1e-6));
    t = to;
}

double Simulation::apart(size_t n, size_t m) const {
    double far = 0;
    for (int a = 0; a < 3; a++) far += sq(tracks[n].at[a] - tracks[m].at[a]);
    return sqrt(far);
}

// Keeps up with the stars. One whose time runs very slowly in the middle is falling together: it gets the cubes a black hole needs.
void Simulation::followStars() {
    const size_t first = world.holes.size() + world.wormholes.size();
    std::vector<CubeState> states;
    for (size_t n = 0; n < stars.size(); n++) {
        Track& p = tracks[first + n];
        if (p.kind == Track::kHole) continue;
        double at[3] = { p.at[0], p.at[1], p.at[2] }, unused[3];
        if (gasMiddle(*grid, at, 1.3 * stars[n].size)) for (int a = 0; a < 3; a++) {
            p.velocity[a] += 0.5 * (at[a] - p.at[a]) / (kLook * dt());
            p.at[a] = at[a];
        }
        if (states.empty()) states = cubeStates(*grid);
        const int slot = grid->locate(p.at, unused);
        const float lapse = slot < 0 ? 1 : states[slot].slowest;
        if (p.kind == Track::kStar && lapse < 0.4f) {
            p.kind = Track::kFalling;
            double mass = 0;
            for (size_t k = 0; k < stars.size(); k++) if (apart(first + n, first + k) < stars[n].size + stars[k].size) mass += stars[k].model.mass;
            const double points = 32 * std::max(1.0, 1.5 / world.detail);        // per mass: a hole that spins fast needs this many. Less detail: more of them
            int level = 0;
            while (level < world.grid.maxLevel && world.grid.spacing(level) > mass / points) level++;
            centres.push_back({ { p.at[0], p.at[1], p.at[2] }, world.detail * std::min(mass, points * world.grid.spacing(level)), level });
            hole.push_back((int)(first + n));
        }
        if (lapse < 0.1f) {
            p.kind = Track::kHole;
            for (double& v : p.velocity) v = 0;
        }
        if (p.kind == Track::kStar && slot >= 0) {
            // Does it come apart, swell again, or is it squeezed so far that a shock will throw off a hot shell? (That is out before the middle swells.)
            const float now = states[slot].densest, calm = (float)stars[n].model.densest;
            thickest[n] = std::max(thickest[n], now);
            if (thickest[n] > 2 * calm || now < (thickest[n] > 1.5f * calm ? 0.95f : 0.5f) * thickest[n]) shaken = true;
        }
    }
}

// Puts the fine cubes where the holes, the stars and the rest of the gas are now. The copies around the cubes must be filled.
void Simulation::arrange() {
    const auto noRoom = [&] { return std::runtime_error("The world needs more than " + std::to_string(grid->maxBlocks) + " cubes now: that is all it may have. If the graphics card has memory left, set maxBlocks higher."); };
    if (world.needsGas()) followStars();
    // (numbers that broke down must not break the mesh as well)
    const auto follow = [](Centre& c, const Track& p) { for (int a = 0; a < 3; a++) if (std::isfinite(p.at[a])) c.at[a] = p.at[a]; };
    for (size_t n = 0; n < tracks.size(); n++) follow(centres[n], tracks[n]);
    for (size_t n = 0; n < hole.size(); n++) follow(centres[tracks.size() + n], tracks[hole[n]]);
    std::vector<Centre> all = centres;
    for (size_t n = 0; n < world.holes.size(); n++) {              // holes that have come together are one: its horizon lies farther out than theirs did
        double mass = 0;
        for (size_t m = 0; m < world.holes.size(); m++) if (apart(n, m) < world.holes[n].mass + world.holes[m].mass) mass += world.holes[m].mass;
        if (mass > world.holes[n].mass) all.push_back(holeCentre(world, centres[n].at, mass));
    }
    if (!world.needsGas()) {
        bool tooMany = false;
        grid->arrange(detailRule(all), &tooMany);
        if (tooMany) throw noRoom();
        return;
    }
    std::unordered_map<uint64_t, float> densest;                   // in every cube, and in every split cube
    const std::vector<CubeState> states = cubeStates(*grid);
    for (int slot : grid->active) for (BlockKey b = grid->keys[slot];; b = parentOf(b)) {
        float& d = densest[b.pack()];
        d = std::max(d, states[slot].densest);
        if (b.level == 0) break;
    }
    const DetailRule places = detailRule(all);
    const double before = thin;
    for (;; thin *= 4) {
        const DetailRule rule = [&](const double c[3], double half, int level, bool splitNow) {
            if (places(c, half, level, splitNow)) return true;
            const auto it = densest.find(grid->keyAt(c, level).pack());
            if (it == densest.end()) return false;
            for (size_t n = 0; n < needs.size(); n++) {            // 30 times thinner gas gets one level less
                const Need& a = needs[n];
                if (level >= a.level || it->second <= (splitNow ? 0.5 : 1.0) * thin * a.densest * std::pow(30.0, level + 1 - a.level)) continue;
                if (n < stars.size() || stars.empty()) return true;
                double far = 0;                                    // a star's thinnest gas can be thicker than a disk: that far from the disk it does not count
                for (int d = 0; d < 3; d++) far += sq(std::max(0.0, fabs(c[d] - tracks[world.disks[n - stars.size()].hole].at[d]) - half));
                if (far < sq(a.size)) return true;
            }
            return false;
        };
        bool tooMany = false;
        if (grid->arrange(rule, &tooMany)) gasStart(*grid, rules, grid->fresh);
        if (!tooMany) break;
        if (thin > 1) throw noRoom();
    }
    if (thin > before) printf("  t = %.1f M: there is no room for more cubes, so thin gas gets coarser ones from now on\n", t);
}

void Simulation::step(double h) {
    stepForward(*grid, world.physics, h, rules);
    t += h;
    steps++;
    grid->fillGhosts();
    // Holes (a puncture moves against the shift: dx/dt = -beta) and lamps: a step ahead with the old speeds, then
    // the average of the speeds at both ends. Good to dt^2, and dt is tiny for them. Stars: see followStars.
    std::vector<Track> a = tracks;
    std::vector<LampTrack> b = lamps;
    for (Track& p : a) for (int c = 0; c < 3; c++) p.at[c] += h * p.velocity[c];
    for (LampTrack& p : b) if (!p.gone) for (int c = 0; c < 3; c++) { p.at[c] += h * p.velocity[c]; p.u[c] += h * p.pull[c]; }
    const auto f = look(a, b);
    for (size_t n = 0; n < tracks.size(); n++) for (int c = 0; c < 3; c++) {
        const double now = tracks[n].kind == Track::kHole ? -f[n][4 * (vBeta + c)] : tracks[n].velocity[c];
        tracks[n].at[c] += 0.5 * h * (now + tracks[n].velocity[c]);
        tracks[n].velocity[c] = now;
    }
    const double edge = 0.98 * grid->shape.halfWidth;
    for (size_t n = 0; n < lamps.size(); n++) {
        LampTrack& p = lamps[n];
        if (p.gone) continue;
        double v[3], pull[3];
        const SpaceOf<double> s = spaceFrom(f[tracks.size() + n]);
        pathRhs(s, b[n].u, 1.0, v, pull);
        for (int c = 0; c < 3; c++) {
            p.at[c] += 0.5 * h * (v[c] + p.velocity[c]);
            p.u[c] += 0.5 * h * (pull[c] + p.pull[c]);
            p.velocity[c] = v[c];
            p.pull[c] = pull[c];
            if (!(fabs(p.at[c]) < edge)) p.gone = true;            // left the simulated world
        }
        if (s.alpha < 0.02) p.gone = true;
        if (p.gone) for (int c = 0; c < 3; c++) p.velocity[c] = p.pull[c] = 0;
    }
    if (steps % kLook == 0) arrange();
}

FilmHeader Simulation::header(double interval) const {
    FilmHeader f = filmHeader(*grid, interval);
    f.bodies = (int)(tracks.size() + lamps.size());
    f.holes = (int)tracks.size();
    f.stars = (int)stars.size();
    f.suns = world.suns;
    f.gasG = world.needsGas() ? world.physics.gasG : 0;
    f.startLapse = !world.holes.empty();
    return f;
}

Frame Simulation::frame() {
    grid->fillGhosts();
    const size_t holes = world.holes.size(), both = holes + world.wormholes.size();
    // Around a star that flies alone the only hot gas is fray (see film.cu). There can be real clouds once something touches it, or comes so close
    // that its tides pull it apart. (Or it comes apart by itself: see followStars.)
    for (size_t n = 0; n < stars.size(); n++) {
        for (size_t m = 0; m < tracks.size(); m++) if (m != both + n) {
            const double mass = m < holes ? world.holes[m].mass : m < both ? 0 : stars[m - both].model.mass;
            const double size = m < holes ? 0.5 * mass : m < both ? world.wormholes[m - holes].throat : stars[m - both].size;
            if (apart(both + n, m) < 1.2 * std::max(stars[n].size + size, stars[n].size * cbrt(mass / stars[n].model.mass))) shaken = true;
        }
        for (size_t d = 0; d < disks.size(); d++) if (apart(both + n, world.disks[d].hole) < 1.2 * (stars[n].size + disks[d].reach)) shaken = true;
    }
    std::vector<GasLimits> limits;                                 // for each cube: measured by the star or disk that is nearest for its size
    if (world.needsGas()) for (int slot : grid->active) {
        const BlockInfo& b = grid->infos[slot];
        double nearest = 1e300;
        GasLimits own{};
        for (size_t n = 0; n < needs.size(); n++) {
            const Track& p = tracks[n < stars.size() ? both + n : world.disks[n - stars.size()].hole];
            double far = 0;
            for (int a = 0; a < 3; a++) far += sq((b.x0[a] + 0.5 * BN * b.dx - p.at[a]) / needs[n].size);
            far = farForSize((float)far, n < stars.size());
            if (far < nearest) { nearest = far; own = { (float)(world.dust * needs[n].densest), stars.empty() ? 1e30f : (float)(kHot * needs[n].K), n < stars.size() ? (float)needs[n].K : 0.0f }; }
        }
        limits.push_back(own);
    }
    Frame f = capture(*grid, t, world.physics.gasG, shaken, limits);
    for (size_t n = 0; n < tracks.size(); n++) {
        Body b{};
        for (int a = 0; a < 3; a++) { b.at[a] = (float)tracks[n].at[a]; b.velocity[a] = (float)tracks[n].velocity[a]; }
        b.size = n < holes ? -0.5f * (float)world.holes[n].mass : n < both ? (float)world.wormholes[n - holes].throat : 0;
        if (n >= both) {
            b.kelvin = (float)world.stars[n - both].kelvin;
            b.u[0] = (float)needs[n - both].K;
            b.u[1] = (float)needs[n - both].size;
            b.u[2] = (float)(kUnreal * needs[n - both].K * pow(needs[n - both].densest, world.physics.gasG - 1) * world.grid.spacing(needs[n - both].level) / needs[n - both].size);
            b.thinnest = (float)(world.dust * needs[n - both].densest);
        }
        f.bodies.push_back(b);
    }
    for (size_t n = 0; n < disks.size(); n++) {
        Body& b = f.bodies[world.disks[n].hole];
        b.u[1] = (float)needs[stars.size() + n].size;
        b.thinnest = (float)(world.dust * needs[stars.size() + n].densest);
    }
    for (size_t n = 0; n < lamps.size(); n++) {
        Body b{};
        for (int a = 0; a < 3; a++) { b.at[a] = (float)lamps[n].at[a]; b.velocity[a] = (float)lamps[n].velocity[a]; b.u[a] = (float)lamps[n].u[a]; }
        b.size = lamps[n].gone ? 0 : (float)world.lamps[n].radius;
        b.kelvin = (float)world.lamps[n].kelvin;
        f.bodies.push_back(b);
    }
    return f;
}

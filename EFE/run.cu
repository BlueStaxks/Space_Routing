#include "run.h"
#include "horizon.h"
#include "probe.h"
#include "simulation.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <filesystem>
#include <memory>

namespace {

std::string clockText(double s) {
    char t[32];
    if (s < 100) snprintf(t, sizeof t, "%.0f s", s);
    else if (s < 6000) snprintf(t, sizeof t, "%.0f min", s / 60);
    else snprintf(t, sizeof t, "%.1f h", s / 3600);
    return t;
}

double apart(const double* a, const double* b) { return sqrt(sq(a[0] - b[0]) + sq(a[1] - b[1]) + sq(a[2] - b[2])); }

// The narrowest place of a wormhole: the smallest sphere around its middle, by area, with wider ones on both sides. Close to the middle, where the
// grid has too few points for the far parts of the other universe, the spheres seem to get smaller once more. That does not count.
// to: the radius of the largest sphere looked at.
double narrowest(const Simulation& s, const double middle[3], double throat, double to) {
    constexpr int kRadii = 256, kWays = 6;
    const double from = 0.03 * throat;
    std::vector<std::vector<double>> places;
    std::vector<double> radii, wide;
    for (int n = 0; n < kRadii; n++) {
        radii.push_back(from * pow(to / from, n / (kRadii - 1.0)));
        for (int d = 0; d < kWays; d++) {
            places.push_back({ middle[0], middle[1], middle[2] });
            places.back()[d / 2] += (d & 1 ? -1 : 1) * radii[n];
        }
    }
    const auto f = probe(*s.grid, places);
    for (int n = 0; n < kRadii; n++) {
        double area = 0;
        for (int d = 0; d < kWays; d++) {
            const auto& q = f[n * kWays + d];
            const int along = d / 2, a = (along + 1) % 3, b = (along + 2) % 3;     // the two directions along the sphere
            const double haa = 1 + q[4 * (vH + sym(a, a))], hbb = 1 + q[4 * (vH + sym(b, b))], hab = q[4 * (vH + sym(a, b))];
            area += sqrt(std::max(haa * hbb - hab * hab, 0.0)) / sq(std::max(1 + q[4 * vW], 1e-6)) / kWays;
        }
        wide.push_back(radii[n] * sqrt(area));
    }
    double least = 1e30;
    for (int n = 1; n + 1 < kRadii; n++) if (wide[n] <= wide[n - 1] && wide[n] <= wide[n + 1]) least = std::min(least, wide[n]);
    return least < 1e30 ? least : *std::min_element(wide.begin(), wide.end());
}

// Which holes have merged, found by looking for one horizon around several of them; how the wormholes are, and the stars.
class Watch {
public:
    explicit Watch(const Simulation& s) : count((int)s.world.holes.size()), group(count), horizon(count), throat(s.world.wormholes.size()), closed(throat.size()),
                                          gone(s.stars.size()), thick(gone.size()), collapsed(gone.size()) {
        for (int n = 0; n < count; n++) group[n] = n;
    }

    void look(Simulation& s) {
        s.grid->fillGhosts();
        for (int n = 0; n < count; n++) if (group[n] == n) {
            const Horizon h = findHorizon(*s.grid, middle(s, n).data(), horizon[n].found ? horizon[n].meanRadius : 0.8 * mass(s, n), horizon[n].found ? &horizon[n] : nullptr);
            horizon[n] = h;
        }
        for (int a = 0; a < count; a++) for (int b = a + 1; b < count; b++) if (group[a] == a && group[b] == b) {
            const auto p = middle(s, a), q = middle(s, b);
            const double both = mass(s, a) + mass(s, b), d = apart(p.data(), q.data());
            if (d > 2.2 * both) continue;
            double m[3];
            for (int c = 0; c < 3; c++) m[c] = (mass(s, a) * p[c] + mass(s, b) * q[c]) / both;
            const Horizon h = findHorizon(*s.grid, m, 0.6 * d + 0.7 * both);
            const auto holds = [&](const std::array<double, 3>& x) {      // a horizon around both, not only around the larger one
                const double v[3] = { x[0] - h.centre[0], x[1] - h.centre[1], x[2] - h.centre[2] }, r = sqrt(dot3(v, v));
                return r < 1e-9 || r < h.radiusAt(v);
            };
            if (!h.found || !holds(p) || !holds(q)) continue;
            printf("  t = %.1f M: two black holes have become one. Mass %.4f, spin %.3f of the most possible\n", s.time(), h.mass, spin(h));
            for (int& g : group) if (g == b) g = a;
            horizon[a] = h;
        }
        for (size_t n = 0; n < throat.size(); n++) {
            const double* at = s.tracks[count + n].at;
            const double start = s.world.wormholes[n].throat;
            throat[n] = narrowest(s, at, start, 0.5 * s.world.grid.halfWidth);
            const Horizon h = findHorizon(*s.grid, at, closed[n].found ? closed[n].meanRadius : 0.7 * start, closed[n].found ? &closed[n] : nullptr);
            // A surface that no light gets out of, clearly wider than the narrowest place inside it: the way through is cut off. (Farther out
            // the spheres get narrower behind any other body too.)
            if (!h.found || 2 * h.irreducibleMass < 1.15 * narrowest(s, at, start, h.meanRadius)) continue;
            if (!closed[n].found) printf("  t = %.1f M: the wormhole has closed. A black hole of mass %.3f is left, and it still shrinks\n", s.time(), h.mass);
            closed[n] = h;
        }
        const Track* star = s.tracks.data() + count + throat.size();
        const std::vector<CubeState> states = gone.empty() ? std::vector<CubeState>() : cubeStates(*s.grid);
        for (size_t n = 0; n < gone.size(); n++) if (!gone[n]) {
            double unused[3];
            const int slot = s.grid->locate(star[n].at, unused);
            thick[n] = slot < 0 ? 0 : states[slot].densest / s.stars[n].model.densest;
            for (size_t k = 0; k < n && !gone[n]; k++) if (!gone[k] && apart(star[n].at, star[k].at) < 0.5 * std::min(s.stars[n].size, s.stars[k].size)) {
                printf("  t = %.1f M: two stars have become one\n", s.time());
                gone[n] = true;
            }
            for (int k = 0; k < count && !gone[n]; k++) if (group[k] == k && horizon[k].found && apart(star[n].at, middle(s, k).data()) < horizon[k].meanRadius) {
                printf("  t = %.1f M: the middle of a star is inside a black hole\n", s.time());
                gone[n] = true;
            }
            if (gone[n] || star[n].kind == Track::kStar) continue;
            const Horizon h = findHorizon(*s.grid, star[n].at, collapsed[n].found ? collapsed[n].meanRadius : s.stars[n].model.mass, collapsed[n].found ? &collapsed[n] : nullptr);
            if (!h.found) continue;
            if (!collapsed[n].found) printf("  t = %.1f M: a star has become a black hole. Mass %.4f, spin %.3f of the most possible\n", s.time(), h.mass, spin(h));
            collapsed[n] = h;
        }
    }
    std::string text() const {
        std::string all;
        for (int n = 0; n < count; n++) if (group[n] == n && horizon[n].found) {
            char t[96];
            snprintf(t, sizeof t, "  hole: mass %.4f, spin %.3f", horizon[n].mass, spin(horizon[n]));
            all += t;
        }
        for (size_t n = 0; n < throat.size(); n++) {
            char t[96];
            if (closed[n].found) snprintf(t, sizeof t, "  closed wormhole: hole of mass %.4f", closed[n].mass);
            else snprintf(t, sizeof t, "  wormhole: %.3f M at its narrowest", throat[n]);
            all += t;
        }
        for (size_t n = 0; n < gone.size(); n++) if (!gone[n]) {
            char t[96];
            if (collapsed[n].found) snprintf(t, sizeof t, "  hole: mass %.4f, spin %.3f", collapsed[n].mass, spin(collapsed[n]));
            else snprintf(t, sizeof t, "  star: %.2f of its first density", thick[n]);
            all += t;
        }
        return all;
    }
private:
    int count;
    std::vector<int> group;                        // the first hole of those that have merged into one
    std::vector<Horizon> horizon;
    std::vector<double> throat;                    // of every wormhole: its narrowest place
    std::vector<Horizon> closed;                   // and the black hole it has become
    std::vector<char> gone;                        // stars that are part of something else now
    std::vector<double> thick;                     // a star's densest place, compared with the start
    std::vector<Horizon> collapsed;                // the black hole a star has become
    static double spin(const Horizon& h) { return sqrt(dot3(h.spin, h.spin)) / sq(h.mass); }
    double mass(const Simulation& s, int n) const {
        if (horizon[n].found) return horizon[n].mass;
        double m = 0;
        for (int k = 0; k < count; k++) if (group[k] == n) m += s.world.holes[k].mass;
        return m;
    }
    std::array<double, 3> middle(const Simulation& s, int n) const {
        std::array<double, 3> at{ 0, 0, 0 };
        double m = 0;
        for (int k = 0; k < count; k++) if (group[k] == n) { const double w = s.world.holes[k].mass; m += w; for (int c = 0; c < 3; c++) at[c] += w * s.tracks[k].at[c]; }
        for (double& c : at) c /= m;
        return at;
    }
};

// The film that was there before is kept as <name>.old.film. Of two old ones the larger is kept: the other is often a run that went wrong.
bool putAway(const std::filesystem::path& file) {
    namespace fs = std::filesystem;
    if (!fs::exists(file)) return true;
    fs::path old = file;
    old.replace_extension(".old.film");
    std::error_code bad;
    if (fs::exists(old) && fs::file_size(old) > fs::file_size(file)) {
        fs::remove(file, bad);
        if (!bad) printf("%s is larger than the film that was there and stays; that one is deleted\n", old.string().c_str());
    } else {
        fs::rename(file, old, bad);
        if (!bad) printf("The film that was there is now %s\n", old.string().c_str());
    }
    if (bad) fprintf(stderr, "%s is still in use: close the window that shows it.\n", file.string().c_str());
    return !bad;
}

} // namespace

void makeFilm(const World& world, double length, double every, const std::string& path) {
    namespace fs = std::filesystem;
    if (!(length > 0 && every > 0)) { fprintf(stderr, "The length of a run and the time between its pictures must be above 0.\n"); exit(1); }
    const fs::path file(path);
    if (!file.parent_path().empty()) fs::create_directories(file.parent_path());
    Simulation s(world);
    if (!putAway(file)) exit(1);
    const int frames = (int)std::ceil(length / every - 1e-9) + 1;
    FilmWriter film(path, s.header(every));
    Watch watch(s);
    const auto t0 = std::chrono::steady_clock::now();
    const auto seconds = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
    double said = -100, last = 0, pace = 0;                              // pace: seconds per picture, over about the last minute
    for (int n = 0; n < frames; n++) {
        const Frame now = s.frame();               // (this also fills the copies around the cubes)
        const ConstraintError e = constraintError(*s.grid, s.world.physics, 0.3, 50);
        if (!e.finite) { printf("The numbers broke down at t = %.1f M. The film ends just before.\n", s.time()); return; }
        film.add(now);
        if (n) { const double took = seconds() - last; pace += (n == 1 ? 1 : std::min(took / 60, 1.0)) * (took - pace); }
        last = seconds();
        if (n == frames - 1 || seconds() - said > 10) {
            said = seconds();
            watch.look(s);
            printf("t = %6.1f of %.0f M, %s left, %d cubes, error %.1e, film %.1f GB%s\n", s.time(), length, n ? clockText(pace * (frames - 1 - n)).c_str() : "?",
                   s.grid->blockCount(), e.energy, film.gigabytes, watch.text().c_str());
            fflush(stdout);
            if (fs::space(file.has_parent_path() ? file.parent_path() : fs::path(".")).available < 5000000000ull) { printf("The disk is almost full: the run ends here. The film up to this moment is good.\n"); return; }
        }
        if (n < frames - 1) {
            try { s.advance((n + 1) * every); }
            catch (const std::exception& e) { printf("%s The run ends at t = %.1f M. The film up to there is good.\n", e.what(), s.time()); return; }
        }
    }
    printf("saved %s: %.0f M in %s, %.1f GB\n", path.c_str(), s.time(), clockText(seconds()).c_str(), film.gigabytes);
}

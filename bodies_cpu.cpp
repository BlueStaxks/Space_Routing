#include "bodies_cpu.h"
#include "body_sum.h"
#include "ephemeris.h"
#include "force_model.cuh"
#include "text.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <vector>

namespace {

// Position and velocity of every body, one coordinate after another, padded like the tables of BodySum.
struct alignas(64) Bodies29 {
    double v[6][kBodySlots];
    double3 pos(int i) const { return make_double3(v[0][i], v[1][i], v[2][i]); }
    double3 vel(int i) const { return make_double3(v[3][i], v[4][i], v[5][i]); }
};

// Dormand and Prince's 8th-order Runge-Kutta method with 12 stages (Hairer, Norsett, Wanner: DOP853).
constexpr int kStages = 12;
const double kA[kStages][kStages] = {
    { 0 },
    { 0.05260015195876773 },
    { 0.0197250569845379, 0.0591751709536137 },
    { 0.02958758547680685, 0, 0.08876275643042054 },
    { 0.2413651341592667, 0, -0.8845494793282861, 0.924834003261792 },
    { 0.037037037037037035, 0, 0, 0.17082860872947386, 0.12546768756682242 },
    { 0.037109375, 0, 0, 0.17025221101954405, 0.06021653898045596, -0.017578125 },
    { 0.03709200011850479, 0, 0, 0.17038392571223998, 0.10726203044637328, -0.015319437748624402, 0.008273789163814023 },
    { 0.6241109587160757, 0, 0, -3.3608926294469414, -0.868219346841726, 27.59209969944671, 20.154067550477894, -43.48988418106996 },
    { 0.47766253643826434, 0, 0, -2.4881146199716677, -0.590290826836843, 21.230051448181193, 15.279233632882423, -33.28821096898486,
      -0.020331201708508627 },
    { -0.9371424300859873, 0, 0, 5.186372428844064, 1.0914373489967295, -8.149787010746927, -18.52006565999696, 22.739487099350505,
      2.4936055526796523, -3.0467644718982196 },
    { 2.273310147516538, 0, 0, -10.53449546673725, -2.0008720582248625, -17.9589318631188, 27.94888452941996, -2.8589982771350235,
      -8.87285693353063, 12.360567175794303, 0.6433927460157636 },
};
const double kB[kStages] = { 0.054293734116568765, 0, 0, 0, 0, 4.450312892752409, 1.8915178993145003, -5.801203960010585, 0.3111643669578199,
                             -0.1521609496625161, 0.20136540080403034, 0.04471061572777259 };

class Simulation {
public:
    Simulation(const BodySet& b, int flags) : mass(b.mass), pulls(b.mass, b.spin, NUM_BODIES), flags(flags), pole(unit(b.spin[SATURN_ID])) {
        for (int i = 0; i < kBodySlots; i++) {
            const bool used = i < NUM_BODIES;
            const double3 p = used ? b.pos[i] : make_double3(1e30, 1e30, 1e30), w = used ? b.vel[i] : make_double3(0, 0, 0);
            const double all[6] = { p.x, p.y, p.z, w.x, w.y, w.z };
            for (int c = 0; c < 6; c++) { now.v[c][i] = all[c]; low.v[c][i] = 0; }
        }
    }
    double3 pos(int i) const { return now.pos(i); }
    double3 vel(int i) const { return now.vel(i); }

    void step(double h) {
        for (int s = 0; s < kStages; s++) {
            Bodies29 y = now;
            for (int c = 0; c < 6; c++) for (int i = 0; i < NUM_BODIES; i++) {
                double d = 0;
                for (int k = 0; k < s; k++) if (kA[s][k] != 0) d += kA[s][k] * rate[k].v[c][i];
                y.v[c][i] += h * d;
            }
            rates(y, rate[s]);
        }
        // What the sum rounds off is carried over to the next step.
        for (int c = 0; c < 6; c++) for (int i = 0; i < NUM_BODIES; i++) {
            double d = 0;
            for (int k = 0; k < kStages; k++) if (kB[k] != 0) d += kB[k] * rate[k].v[c][i];
            const double a = now.v[c][i], add = h * d + low.v[c][i], sum = a + add;
            low.v[c][i] = add - (sum - a);
            now.v[c][i] = sum;
        }
    }

private:
    const double* mass;
    BodySum pulls;
    int flags;
    double3 pole;
    Bodies29 now, low, rate[kStages];

    void rates(const Bodies29& y, Bodies29& d) const {
        BodiesAt b;
        for (int i = 0; i < kBodySlots; i++) {
            b.px[i] = y.v[0][i]; b.py[i] = y.v[1][i]; b.pz[i] = y.v[2][i];
            b.vx[i] = y.v[3][i]; b.vy[i] = y.v[4][i]; b.vz[i] = y.v[5][i];
        }
        double3 a[NUM_BODIES];
        for (int i = 0; i < NUM_BODIES; i++) a[i] = pulls.accel(b, b.pos(i), b.vel(i));   // a body does not pull itself: r = 0
        if (flags & kSaturnJ2Flag) {      // on every other body, and the reaction on Saturn
            const double GM = G_CONST * mass[SATURN_ID];
            for (int i = 0; i < NUM_BODIES; i++) {
                if (i == SATURN_ID) continue;
                const double3 j2 = oblateJ2Accel(b.pos(i) - b.pos(SATURN_ID), pole, GM, SATURN_J2, SATURN_J2_R);
                a[i] += j2;
                a[SATURN_ID] -= (mass[i] / mass[SATURN_ID]) * j2;
            }
        }
        for (int i = 0; i < NUM_BODIES; i++) {
            d.v[0][i] = y.v[3][i]; d.v[1][i] = y.v[4][i]; d.v[2][i] = y.v[5][i];
            d.v[3][i] = a[i].x; d.v[4][i] = a[i].y; d.v[5][i] = a[i].z;
        }
    }
};

}  // namespace

bool simulateBodies(const BodySet& b, double startDay, double days, const std::string& outPath, double frameStep, int physicsFlags, int stepsPerFrame,
                    bool quiet) {
    const double h = frameStep / stepsPerFrame;
    const long long frames = llround(days * 86400.0 / frameStep) + 1;
    if (startDay < 0 || frames < 3 || frames > 0x3fffffff) { printf("Bad span for the bodies: %g days from day %g\n", days, startDay); return false; }

    Simulation sim(b, physicsFlags);
    using Clock = std::chrono::steady_clock;
    const Clock::time_point t0 = Clock::now();
    auto since = [&](Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); };
    // To the start of the recording: whole steps, then one shorter step for what is left.
    const double lead = startDay * 86400.0;
    const long long leadSteps = (long long)floor(lead / h);
    const long long all = leadSteps + (frames - 1) * stepsPerFrame;
    Clock::time_point lastNote = t0;
    auto note = [&](long long done) {
        if (quiet || (done & 1023) || since(lastNote) < 10) return;
        lastNote = Clock::now();
        const double part = (double)done / (double)all;
        printf("  bodies: %4.1f%%, about %.0f s left\n", 100 * part, since(t0) * (1 - part) / part);
        fflush(stdout);
    };
    for (long long i = 0; i < leadSteps; i++) { sim.step(h); note(i); }
    if (lead - leadSteps * h > 1e-6) sim.step(lead - leadSteps * h);

    BodySet first = b;
    for (int i = 0; i < NUM_BODIES; i++) { first.pos[i] = sim.pos(i); first.vel[i] = sim.vel(i); }
    first.epochJD = b.epochJD + (b.frame0OffsetSec + lead) / 86400.0;
    first.frame0OffsetSec = 0;

    std::vector<double3> pos((size_t)NUM_BODIES * frames);
    for (long long f = 0; f < frames; f++) {
        if (f > 0) for (int k = 0; k < stepsPerFrame; k++) { sim.step(h); note(leadSteps + (f - 1) * stepsPerFrame + k); }
        for (int i = 0; i < NUM_BODIES; i++) pos[(size_t)i * frames + f] = sim.pos(i);
    }
    EphKey key = ephemerisKey(b, h, physicsFlags);
    key.startJD = first.epochJD;
    if (!writeEphemeris(outPath, key, frameStep, pos, first,
                        fmt("ephemeris %s: frame 0 is this epoch, %g s per frame (8th-order steps of %g s on the CPU), %lld frames", outPath.c_str(), frameStep, h, frames)))
        return false;
    if (!quiet) printf("  bodies: %.1f days from %s, %.0f s -> %s\n", days, calendarAll(first.epochJD).c_str(), since(t0), outPath.c_str());
    return true;
}

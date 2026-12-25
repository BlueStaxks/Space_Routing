#include "bodies_cpu.h"
#include "body_sum.h"
#include "dop853.h"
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

class Simulation {
public:
    Simulation(const BodySet& b, int flags) : mass(b.mass), pulls(b.mass, b.spin, NUM_BODIES), flags(flags) {
        for (int k = 0; k < kFlattened; k++) pole[k] = unit(b.spin[flattened(k).body]);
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
    double3 pole[kFlattened];
    Bodies29 now, low, rate[kStages];

    void rates(const Bodies29& y, Bodies29& d) const {
        BodiesAt b;
        for (int i = 0; i < kBodySlots; i++) {
            b.px[i] = y.v[0][i]; b.py[i] = y.v[1][i]; b.pz[i] = y.v[2][i];
            b.vx[i] = y.v[3][i]; b.vy[i] = y.v[4][i]; b.vz[i] = y.v[5][i];
        }
        double3 a[NUM_BODIES];
        for (int i = 0; i < NUM_BODIES; i++) a[i] = pulls.accel(b, b.pos(i), b.vel(i));   // a body does not pull itself: r = 0
        for (int k = 0; k < kFlattened; k++) if (isFlat(flags, k)) {   // the pull on every other body, and the reaction on the planet
            const Flattened f = flattened(k);
            const double GM = G_CONST * mass[f.body];
            for (int i = 0; i < NUM_BODIES; i++) {
                if (i == f.body) continue;
                const double3 j2 = oblateJ2Accel(b.pos(i) - b.pos(f.body), pole[k], GM, f.J2, f.R);
                a[i] += j2;
                a[f.body] -= (mass[i] / mass[f.body]) * j2;
            }
        }
        for (int i = 0; i < NUM_BODIES; i++) {
            d.v[0][i] = y.v[3][i]; d.v[1][i] = y.v[4][i]; d.v[2][i] = y.v[5][i];
            d.v[3][i] = a[i].x; d.v[4][i] = a[i].y; d.v[5][i] = a[i].z;
        }
    }
};

}  // namespace

bool simulateBodies(const BodySet& b, double startDay, double days, const std::string& outPath, double frameStep, int physicsFlags, int stepsPerFrame) {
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
        if ((done & 1023) || since(lastNote) < 10) return;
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
    printf("  bodies: %.1f days from %s, %.0f s -> %s\n", days, calendarAll(first.epochJD).c_str(), since(t0), outPath.c_str());
    return true;
}

void simulateBefore(const BodySet& b, Ephemeris& e) {
    Simulation sim(b, e.physicsFlags);
    for (int f = e.before - 1; f >= 0; f--) {
        sim.step(-e.dt);
        for (int i = 0; i < NUM_BODIES; i++) e.pos[(size_t)i * e.numFrames + f] = sim.pos(i);
    }
}

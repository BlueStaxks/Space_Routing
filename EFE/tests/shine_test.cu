// What a camera sees of a glowing star made of gas. All of this is known exactly: the size of its disc (gravity makes it look
// larger), its colour (light that climbs out loses energy) and, for a star that flies, the Doppler shift. That last one also tells
// the star's true speed, whatever the coordinates do.
//   tests\run shine [picture.png]
#include "../camera.h"
#include "../simulation.h"
#include <chrono>

static World starWorld(double mass) {
    World w;
    Star star;
    star.mass = mass;
    star.radius = 6.846;                       // for mass 1 a neutron star of 1.4 Suns and 14.15 km
    star.kelvin = 8000;
    w.stars = { star };
    w.physics.gasG = 2;
    w.suns = 1.4;
    w.grid.halfWidth = 128;
    w.grid.maxLevel = 5;
    w.starPoints = 22;
    w.maxBlocks = 1500;
    return w;
}

int main(int argc, char** argv) {
    bool good = true;
    double climb = sqrt(1 - 2 / 6.846);                            // the light's frequency far away / at the surface
    const auto lapseAt = [](double m, double r) { return (1 - 0.5 * m / r) / (1 + 0.5 * m / r); };
    {
        Simulation s(starWorld(1));
        const std::vector<Frame> frames{ s.frame() };
        LightTracer light(sourceOf(s.header(1), frames), makeStars({}), {});
        // The camera at r = 40 in grid coordinates. A ray at an angle a has the impact parameter b = R sin a / lapse; the star's edge
        // is at b = Rs / sqrt(1 - 2 M / Rs).
        const double r = 40, R = r * sq(1 + 0.5 / r), lapse = lapseAt(1, r), edge = 6.846 / climb;
        double least = 1e9, most = 0, sum = 0;
        for (int k = 0; k < 48; k++) {
            const double f = 2 * kPi * (k + 0.3) / 48;
            double lo = 0, hi = 0.5;
            for (int n = 0; n < 18; n++) {
                const double a = 0.5 * (lo + hi);
                (light.follow({ r, 0, 0 }, 0, { { -cos(a), sin(a) * cos(f), sin(a) * sin(f) } })[0].status == LightTracer::kGasHit ? lo : hi) = a;
            }
            const double b = R * sin(lo) / lapse;
            least = std::min(least, b);
            most = std::max(most, b);
            sum += b / 48;
        }
        printf("edge of the star at impact parameter %.4f (exact %.4f), all around from %+.2f%% to %+.2f%%\n", sum, edge, 100 * (least / edge - 1), 100 * (most / edge - 1));
        good = good && fabs(sum / edge - 1) < 0.003 && least / edge > 0.99 && most / edge < 1.01;
        for (const auto& q : light.follow({ r, 0, 0 }, 0, { { -1, 0, 0 }, { -1, 0.1, 0.05 }, { -1, 0.15, 0 } })) {
            printf("status %d, shift %.5f (exact %.5f)\n", q.status, q.shift, climb / lapse);
            good = good && q.status == LightTracer::kGasHit && fabs(q.shift * lapse / climb - 1) < 0.005;
        }
        Camera c;
        c.eye = 1;                                    // plain light
        c.spots = 0;
        c.at = { r, 0, 0 };
        c.field = 40;
        c.width = 1280; c.height = 960;
        c.fine = 2;
        const auto t0 = std::chrono::steady_clock::now();
        const Picture p = light.take(c, 0, true);
        printf("picture in %.2f s: %lld gas, %lld sky, %lld swallowed, %lld lost, white %.3g\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
               p.toGas, p.toSky, p.swallowed, p.lost, p.whiteAt);
        good = good && p.lost == 0;
        savePicture(argc > 1 ? argv[1] : "out/tests/shine.png", p);
    }
    {
        // The star flies along x at 0.2 of the speed of light, towards one camera and away from another. A light one: near a heavy one
        // that moves, "at rest" is not the same for everyone.
        const double mass = 0.1;
        climb = sqrt(1 - 2 * mass / 6.846);
        World w = starWorld(mass);
        w.stars[0].at = { -6, 0, 0 };
        w.stars[0].velocity = { 0.2, 0, 0 };
        Simulation s(w);
        std::vector<Frame> frames;
        for (int n = 0; n <= 50; n++) { s.advance(n); frames.push_back(s.frame()); }
        LightTracer light(sourceOf(s.header(1), frames), {}, {});
        light.prepare(50, 50);
        const auto front = light.follow({ 25, 0, 0 }, 50, { { -1, 0, 0 } })[0], back = light.follow({ -35, 0, 0 }, 50, { { 1, 0, 0 } })[0];
        // The lapse at the cameras now, as far as the star is from them now. Both shifts together leave the climb, their ratio the speed.
        const double x = s.tracks[0].at[0], f = front.shift * lapseAt(mass, 25 - x), b = back.shift * lapseAt(mass, 35 + x), v = (f / b - 1) / (f / b + 1);
        printf("a star that flies at 0.2: shift %.4f seen from the front (exact %.4f), %.4f from behind (%.4f). So it flies at %.4f\n", f, climb * sqrt(1.2 / 0.8), b, climb * sqrt(0.8 / 1.2), v);
        printf("its coordinates say %.4f: they are still catching up with it\n", s.tracks[0].velocity[0]);
        good = good && front.status == LightTracer::kGasHit && back.status == LightTracer::kGasHit && fabs(b / (climb * sqrt(0.8 / 1.2)) - 1) < 0.01 && fabs(f / (climb * sqrt(1.2 / 0.8)) - 1) < 0.01;
    }
    printf(good ? "all good\n" : "SOMETHING IS WRONG\n");
    return !good;
}

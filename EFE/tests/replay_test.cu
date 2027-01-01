// Takes one picture of a film:  tests\run replay film time x y z field out.png [M back]
#include "../camera.h"
#include <chrono>
int main(int argc, char** argv) {
    if (argc < 8) { printf("tests\\run replay film time x y z field out.png [M back, 150]\n"); return 2; }
    const FilmReader film(argv[1]);
    LightTracer light(sourceOf(film), makeStars({}), {});
    Camera c;
    c.at = { atof(argv[3]), atof(argv[4]), atof(argv[5]) };
    c.field = atof(argv[6]);
    const double t = atof(argv[2]) < 0 ? film.timeOf(film.count() - 1) : atof(argv[2]);
    const auto t0 = std::chrono::steady_clock::now();
    const double back = light.prepare(t, argc > 8 ? atof(argv[8]) : 150);
    const auto t1 = std::chrono::steady_clock::now();
    const Picture p = light.take(c, t);
    const auto t2 = std::chrono::steady_clock::now();
    printf("%d frames, %.0f M back, loaded in %.2f s, picture in %.2f s: %lld sky, %lld other side, %lld lamp, %lld swallowed, %lld lost, white %.2e\n", film.count(), back,
           std::chrono::duration<double>(t1 - t0).count(), std::chrono::duration<double>(t2 - t1).count(), p.toSky, p.toOtherSide, p.toLamp, p.swallowed, p.lost, p.whiteAt);
    savePicture(argv[7], p);
}

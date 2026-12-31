#pragma once
// A camera in the simulated world. It catches only light that left a real source: a lamp, a far star or hot gas. What
// swallows light stays dark. There is no other light.
// Light needs time: what the camera sees at a moment left its source earlier, so a picture needs the film before it.
#include "film.h"
#include "sky.h"
#include <functional>
#include <string>
#include <vector>

struct Camera {
    Vec at{ 0, -30, 6 }, look, up{ 0, 0, 1 };
    Vec velocity;                 // how fast `at` changes (speed of light = 1): a moving camera sees shifted colours, like a real traveller
    double field = 40;            // width of the picture, in degrees
    int width = 1280, height = 720;
    int fine = 1;                 // light paths per pixel along each edge: 2 or 3 give smooth edges and take 4 or 9 times as long
    bool rough = false;           // follows the light in longer steps: twice as fast, for moving pictures
    double eye = 0;               // it sees gas and lamps in waves so many times shorter than those of visible light, shown in the colours of light. A million
                                  // degrees all look the same blue to us; with 200 (soft X-rays) they look like 5000. 1: like our eyes. 0: set for the
                                  // stars or the disk of the film. The far sky is always as we see it
    double spots = 1;             // the surface of a neutron star is not equally warm all over: how strong that is. 0: one temperature
    double glare = 1;             // the light that a lens scatters around bright things. 0: a perfect lens
    double exposure = 0;          // the brightness that becomes white (1: the Sun's surface); 0: set for the stars, or for gas that is brighter.
                                  // A picture of the sky keeps its own
    double brighter = 1;          // makes the picture this much brighter
};

struct Picture {
    int width = 0, height = 0;
    std::vector<unsigned char> rgba;
    std::vector<float> light;     // if asked for: red, green, blue per pixel without any limit, 1 = the Sun's surface. Without the light of a sky picture
    std::vector<float> sky;       // if asked for: that light, 1 = white
    long long toSky = 0, toOtherSide = 0, toLamp = 0, toGas = 0, swallowed = 0, lost = 0;    // where the pixels' light came from
    long long followed = 0;       // so many rays had to be followed
    bool impossible = false;                 // nobody could stand still at the camera's place (or it is outside the world): no picture
    double whiteAt = 0;           // the brightness that became white
};

// Where frames come from: a file, or memory.
struct FilmSource {
    FilmHeader header;
    int count = 0;
    double first = 0;             // time of frame 0; frame n: first + n * header.interval
    std::function<Frame(int)> read;
};
FilmSource sourceOf(const FilmReader& file, double apart = 0);                   // apart: leaves out frames that are closer together than this
FilmSource sourceOf(const FilmHeader& header, const std::vector<Frame>& frames);

// Follows the light of every pixel back in time through the film to where it came from.
class LightTracer {
public:
    // otherSide: the stars of the universe at the other end of a wormhole.
    // sky: a picture of the sky here, instead of the stars.
    LightTracer(const FilmSource& film, const std::vector<FarStar>& stars, const std::vector<FarStar>& otherSide, const SkyPicture& sky = {});
    ~LightTracer();
    LightTracer(const LightTracer&) = delete;
    LightTracer& operator=(const LightTracer&) = delete;

    // Makes sure the film from `back` before `time` is on the graphics card, as far as its memory goes. Light older than
    // that sees the oldest frame there, standing still. Returns how far back it goes.
    double prepare(double time, double back);
    void forget();                                                               // gives the film's memory back
    // goOn (if given) is asked again and again; once it says no, the work stops and the picture is empty.
    Picture take(const Camera& camera, double time, bool keepLight = false, const std::function<bool()>& goOn = nullptr);

    // Where single rays end, for tests: from a place in the directions given, frequency 1 for an observer who stays there.
    enum End { kGoing = 0, kSky = 1, kOtherSide = 2, kSwallowed = 3, kLampHit = 4, kLost = 5, kGasHit = 6 };
    struct PathEnd { int status, steps; float direction[3], at[3], shift, time; };
    std::vector<PathEnd> follow(const Vec& from, double time, const std::vector<Vec>& directions);
private:
    struct Inside;
    Inside* in;
};

void savePicture(const std::string& path, const Picture& picture);

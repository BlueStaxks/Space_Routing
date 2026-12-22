#pragma once
// The bodies' surface maps: textures/<name>.jpg, written by tools/fetch_textures.py. Every map is
// equirectangular, longitude 0 in the middle, east to the right, north up. A body without a file keeps
// its flat colour. textures/saturn_rings.png is a strip from the rings' inner to their outer edge: colour, and
// how much light the ring stops straight through (alpha). The files are read while the viewer already runs.
#include "globals.h"
#include <GL/glew.h>
#include <atomic>
#include <thread>

constexpr double kRingInner = 74.51, kRingOuter = 140.39;   // the strip's ends: C ring to F ring, Mm from Saturn's centre

class SurfaceMaps {
public:
    void startReading();
    // Puts what has been read onto the GPU: one map per call, or with `all` every map (waits for the files).
    void upload(bool all);
    GLuint of(int body) const { return texture[body]; }   // 0: no map (yet)
    GLuint rings() const { return texture[kRings]; }
    void release();

private:
    static constexpr int kRings = NUM_BODIES, kMaps = NUM_BODIES + 1;
    struct Image { unsigned char* pixels = nullptr; int w = 0, h = 0; std::atomic<bool> ready{ false }; };
    Image image[kMaps];
    GLuint texture[kMaps] = {};
    std::thread reader;
};

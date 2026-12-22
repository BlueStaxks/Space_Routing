#include "surface_maps.h"
#include "parallel.h"
#include <algorithm>
#include <cstdio>
#include <iterator>
#include <string>

#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_JPEG
#define STBI_ONLY_PNG
#include "stb_image.h"

static const char* const kMapNames[] = { "sun.jpg", "mercury.jpg", "venus.jpg", "earth.jpg", "mars.jpg", "jupiter.jpg", "saturn.jpg",
    "uranus.jpg", "neptune.jpg", "moon.jpg", "phobos.jpg", "deimos.jpg", "io.jpg", "europa.jpg", "ganymede.jpg", "callisto.jpg",
    "titan.jpg", "rhea.jpg", "iapetus.jpg", "dione.jpg", "tethys.jpg", "enceladus.jpg", "mimas.jpg", "titania.jpg", "oberon.jpg",
    "umbriel.jpg", "ariel.jpg", "miranda.jpg", "triton.jpg", "saturn_rings.png" };

void SurfaceMaps::startReading() {
    static_assert(std::size(kMapNames) == kMaps);
    reader = std::thread([this] {
        parallelFor(kMaps, [this](int i) {
            int channels = 0;
            image[i].pixels = stbi_load((std::string("textures/") + kMapNames[i]).c_str(), &image[i].w, &image[i].h, &channels, i == kRings ? 4 : 3);
            image[i].ready = true;
        });
        int missing = 0;
        for (const Image& m : image) if (!m.w) missing++;
        if (missing) printf("%d of %d surface maps are missing: python tools/fetch_textures.py downloads them.\n", missing, kMaps);
    });
}

void SurfaceMaps::upload(bool all) {
    if (all && reader.joinable()) reader.join();
    for (int i = 0; i < kMaps; i++) {
        Image& m = image[i];
        if (!m.ready || !m.pixels) continue;
        glGenTextures(1, &texture[i]);
        glBindTexture(GL_TEXTURE_2D, texture[i]);
        glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
        glTexImage2D(GL_TEXTURE_2D, 0, i == kRings ? GL_RGBA8 : GL_RGB8, m.w, m.h, 0, i == kRings ? GL_RGBA : GL_RGB, GL_UNSIGNED_BYTE, m.pixels);
        glGenerateMipmap(GL_TEXTURE_2D);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, i == kRings ? GL_CLAMP_TO_EDGE : GL_REPEAT);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        float most = 1;
        glGetFloatv(GL_MAX_TEXTURE_MAX_ANISOTROPY_EXT, &most);
        glTexParameterf(GL_TEXTURE_2D, GL_TEXTURE_MAX_ANISOTROPY_EXT, std::min(16.0f, most));
        stbi_image_free(m.pixels);
        m.pixels = nullptr;
        if (!all) return;
    }
}

void SurfaceMaps::release() {
    if (reader.joinable()) reader.join();
    for (Image& m : image) { stbi_image_free(m.pixels); m.pixels = nullptr; }
    glDeleteTextures(kMaps, texture);
}

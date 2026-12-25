#include "ephemeris.h"
#include "globals.h"
#include "solar_system_data.h"
#include <cstdio>
#include <ctime>
#include <fstream>

bool readEphemerisHeader(std::istream& in, const std::string& path, EphHeader& h) {
    int first = 0;
    in.read((char*)&first, sizeof(int));
    if (first == kEphMagic) {
        int version = 0;
        in.read((char*)&version, sizeof(int));
        in.read((char*)&h.numBodies, sizeof(int));
        in.read((char*)&h.numFrames, sizeof(int));
        in.read((char*)&h.dt, sizeof(double));
        h.dataOffset = 4 * sizeof(int) + sizeof(double);
        h.version = version;
        if (version == 2) { in.read((char*)&h.key, sizeof(EphKey)); h.dataOffset += sizeof(EphKey); }
        if (!in || (version != 1 && version != 2)) { printf("%s: unknown ephemeris version %d\n", path.c_str(), version); return false; }
    } else {
        h.numBodies = first;
        in.read((char*)&h.numFrames, sizeof(int));
        h.dt = 10.0;
        h.dataOffset = 2 * sizeof(int);
    }
    if (!in || h.numBodies != NUM_BODIES || h.numFrames < 3 || !(h.dt > 0 && h.dt <= 86400)) {
        printf("%s: unexpected header (%d bodies, %d frames, %g s per frame)\n", path.c_str(), h.numBodies, h.numFrames, h.dt);
        return false;
    }
    return true;
}

EphKey ephemerisKey(const BodySet& b, double integrationDt, int physicsFlags) {
    EphKey k;
    k.integrationDt = integrationDt; k.physicsFlags = physicsFlags;
    unsigned long long h = 1469598103934665603ull;
    auto mix = [&](const void* p, size_t n) { const unsigned char* c = (const unsigned char*)p; for (size_t i = 0; i < n; i++) { h ^= c[i]; h *= 1099511628211ull; } };
    mix(b.pos, sizeof(double3) * NUM_BODIES); mix(b.vel, sizeof(double3) * NUM_BODIES);
    mix(b.mass, sizeof(double) * NUM_BODIES); mix(b.spin, sizeof(double3) * NUM_BODIES);
    mix(&b.epochJD, sizeof(double)); mix(&b.frame0OffsetSec, sizeof(b.frame0OffsetSec));
    k.sourceHash = h;
    time_t now = time(nullptr); tm lt; localtime_s(&lt, &now);
    strftime(k.built, sizeof k.built, "%Y-%m-%d %H:%M", &lt);
    return k;
}

bool writeEphemeris(const std::string& path, const EphKey& key, double frameDt, const std::vector<double3>& pos, const BodySet& frame0,
                    const std::string& note) {
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) { printf("Cannot write %s\n", path.c_str()); return false; }
    const int magic = kEphMagic, version = 2, nb = NUM_BODIES, nf = (int)(pos.size() / NUM_BODIES);
    const bool ok = fwrite(&magic, sizeof(int), 1, f) == 1 && fwrite(&version, sizeof(int), 1, f) == 1
        && fwrite(&nb, sizeof(int), 1, f) == 1 && fwrite(&nf, sizeof(int), 1, f) == 1
        && fwrite(&frameDt, sizeof(double), 1, f) == 1
        && fwrite(&key, sizeof(EphKey), 1, f) == 1
        && fwrite(pos.data(), sizeof(double3), pos.size(), f) == pos.size();
    if (fclose(f) != 0 || !ok) { printf("Write to %s failed\n", path.c_str()); return false; }
    return writeBodyFile(bodySidecar(path), frame0, note);
}

bool Ephemeris::load(const std::string& path, const double* h_mass, const double3* h_spin, double daysBefore) {
    std::ifstream in(path, std::ios::binary);
    if (!in) { printf("Could not open %s\n", path.c_str()); return false; }
    EphHeader hd;
    if (!readEphemerisHeader(in, path, hd)) return false;
    in.seekg(hd.dataOffset);
    int nb = hd.numBodies, nf = hd.numFrames;
    before = (int)ceil(daysBefore * 86400 / hd.dt);
    numBodies = nb; numFrames = before + nf; dt = hd.dt; physicsFlags = hd.key.physicsFlags;
    pos.resize((size_t)nb * numFrames);
    if (before == 0) in.read((char*)pos.data(), pos.size() * sizeof(double3));
    else for (int j = 0; j < nb; j++) in.read((char*)&pos[(size_t)j * numFrames + before], nf * sizeof(double3));
    if (!in) { printf("%s: file is truncated\n", path.c_str()); return false; }
    mass.assign(h_mass, h_mass + nb);
    spin.assign(h_spin, h_spin + nb);
    printf("Ephemeris: %s, %d bodies, %d frames of %g s (%.2f days)\n", path.c_str(), nb, nf, dt, (nf - 1) * dt / 86400.0);
    return true;
}

FullEphem Ephemeris::view() const {
    FullEphem E;
    E.pos = pos.data(); E.numBodies = numBodies; E.numFrames = numFrames; E.before = before; E.dt = dt;
    E.mass = mass.data(); E.spin = spin.data();
    return E;
}

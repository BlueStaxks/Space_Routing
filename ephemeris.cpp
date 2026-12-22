#include "ephemeris.h"
#include "parallel.h"
#include "force_model.cuh"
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

bool Ephemeris::load(const std::string& path, const double* h_mass, const double3* h_spin, const MissionConfig& cfg) {
    if (!loadPositions(path, h_mass, h_spin)) return false;
    buildNav(cfg);
    return true;
}

bool Ephemeris::loadPositions(const std::string& path, const double* h_mass, const double3* h_spin) {
    std::ifstream in(path, std::ios::binary);
    if (!in) { printf("Could not open %s\n", path.c_str()); return false; }
    EphHeader hd;
    if (!readEphemerisHeader(in, path, hd)) return false;
    in.seekg(hd.dataOffset);
    int nb = hd.numBodies, nf = hd.numFrames;
    numBodies = nb; numFrames = nf; dt = hd.dt;
    pos.resize((size_t)nb * nf);
    in.read((char*)pos.data(), pos.size() * sizeof(double3));
    if (!in) { printf("%s: file is truncated\n", path.c_str()); return false; }
    mass.assign(h_mass, h_mass + nb);
    spin.assign(h_spin, h_spin + nb);
    printf("Ephemeris: %s, %d bodies, %d frames of %g s (%.2f days)\n", path.c_str(), nb, nf, dt, (nf - 1) * dt / 86400.0);
    return true;
}

void Ephemeris::buildNav(const MissionConfig& cfg) {
    earthId = cfg.earthId; moonId = cfg.moonId; sunId = cfg.sunId;
    // Near slots: Sun, Earth, Moon, then (if the target is not the Moon) the target and the extra bodies.
    nearIds.assign({ sunId, earthId, moonId });
    targetSlot = NB_MOON;
    if (cfg.targetId != moonId) {
        targetSlot = (int)nearIds.size();
        nearIds.push_back(cfg.targetId);
        for (int k = 0; k < 4; k++) if (cfg.extraNear[k] >= 0) nearIds.push_back(cfg.extraNear[k]);
    }
    const int nn = (int)nearIds.size();
    std::vector<char> isNear(numBodies, 0);
    for (int id : nearIds) isNear[id] = 1;
    FullEphem E = hostFull();
    nav.assign(numFrames, NavFrame{});
    double mE = mass[earthId], mM = mass[moonId];
    parallelBlocks(numFrames, 1024, [&](size_t from, size_t to) { for (int i = (int)from; i < (int)to; i++) {
        NavFrame& F = nav[i];
        for (int b = 0; b < nn; b++) fullFrameState(E, nearIds[b], i, F.p[b], F.v[b]);
        F.bP = (1.0 / (mE + mM)) * (mE * F.p[NB_EARTH] + mM * F.p[NB_MOON]);
        F.bV = (1.0 / (mE + mM)) * (mE * F.v[NB_EARTH] + mM * F.v[NB_MOON]);
        F.aFar = make_double3(0, 0, 0);
        for (int k = 0; k < 6; k++) F.g[k] = 0.0;
        for (int j = 0; j < numBodies; j++) {
            if (isNear[j]) continue;
            double3 pj, vj;
            fullFrameState(E, j, i, pj, vj);
            F.aFar += calculateRelativisticAccel(F.bP, F.bV, pj, vj, mass[j], spin[j]);
            double3 d = pj - F.bP;
            double r2 = dot(d, d), r = sqrt(r2);
            double GM = G_CONST * mass[j];
            double c3 = GM / (r2 * r), c5 = 3.0 * GM / (r2 * r2 * r);
            F.g[0] += c5 * d.x * d.x - c3; F.g[1] += c5 * d.x * d.y; F.g[2] += c5 * d.x * d.z;
            F.g[3] += c5 * d.y * d.y - c3; F.g[4] += c5 * d.y * d.z; F.g[5] += c5 * d.z * d.z - c3;
        }
    } });
    freeDevice();
}

NavTable Ephemeris::hostNav() const {
    NavTable T;
    T.frames = nav.data(); T.numFrames = numFrames; T.dt = dt;
    T.nNear = (int)nearIds.size();
    T.target = targetSlot;
    for (int b = 0; b < T.nNear; b++) { T.mass[b] = mass[nearIds[b]]; T.spin[b] = spin[nearIds[b]]; }
    return T;
}

FullEphem Ephemeris::hostFull() const {
    FullEphem E;
    E.pos = pos.data(); E.numBodies = numBodies; E.numFrames = numFrames; E.dt = dt;
    E.mass = mass.data(); E.spin = spin.data();
    return E;
}

NavTable Ephemeris::deviceNav() {
    if (!d_nav) {
        cudaMalloc(&d_nav, nav.size() * sizeof(NavFrame));
        cudaMemcpy(d_nav, nav.data(), nav.size() * sizeof(NavFrame), cudaMemcpyHostToDevice);
    }
    NavTable T = hostNav();
    T.frames = d_nav;
    return T;
}

void Ephemeris::freeDevice() {
    if (d_nav) { cudaFree(d_nav); d_nav = nullptr; }
}

void Ephemeris::planeBasis(int frame, const MissionConfig& cfg, double3& U, double3& V, double3& n) const {
    double3 r1 = bodyPos(cfg.targetId, frame) - bodyPos(cfg.earthId, frame);
    if (cfg.planeRule == 1) {
        // Universal rule, by hierarchy. A target that orbits the origin (inside its Hill sphere, the
        // Moon): their mutual orbital plane, n = (r_target - r_origin) x (v_target - v_origin), U toward
        // the target. Origin and target orbiting the same parent (Earth and Mars around the Sun): the
        // origin's own orbital plane about the parent at T0, U along the parent-to-origin line.
        FullEphem E = hostFull();
        double3 ps, vs, pe, ve;
        fullFrameState(E, cfg.sunId, frame, ps, vs);
        fullFrameState(E, cfg.earthId, frame, pe, ve);
        double hill = norm(pe - ps) * cbrt(mass[cfg.earthId] / (3 * mass[cfg.sunId]));
        if (norm(r1) >= hill) {
            n = unit(cross(pe - ps, ve - vs));
            U = unit(pe - ps);
            V = cross(n, U);
            return;
        }
        double3 pt, vt, po, vo;
        fullFrameState(E, cfg.targetId, frame, pt, vt);
        fullFrameState(E, cfg.earthId, frame, po, vo);
        n = unit(cross(pt - po, vt - vo));
    } else {
        // Original Moon rule: through the target's position now and planeLeadSec later.
        int lead = frame + (int)lround(cfg.planeLeadSec / dt);
        if (lead >= numFrames) lead = numFrames - 1;
        double3 r2 = bodyPos(cfg.targetId, lead) - bodyPos(cfg.earthId, lead);
        n = unit(cross(r1, r2));
    }
    U = unit(r1);
    V = cross(n, U);
}

#include "ephemeris.h"
#include "force_model.cuh"
#include <cstdio>
#include <fstream>

bool Ephemeris::load(const std::string& path, const double* h_mass, const double3* h_spin, const MissionConfig& cfg) {
    std::ifstream in(path, std::ios::binary);
    if (!in) { printf("Could not open %s\n", path.c_str()); return false; }
    int nb = 0, nf = 0;
    in.read((char*)&nb, sizeof(int));
    in.read((char*)&nf, sizeof(int));
    if (nb != NUM_BODIES || nf < 3) { printf("%s: unexpected header (%d bodies, %d frames)\n", path.c_str(), nb, nf); return false; }
    numBodies = nb; numFrames = nf; dt = cfg.frameDt;
    pos.resize((size_t)nb * nf);
    in.read((char*)pos.data(), pos.size() * sizeof(double3));
    if (!in) { printf("%s: file is truncated\n", path.c_str()); return false; }
    mass.assign(h_mass, h_mass + nb);
    spin.assign(h_spin, h_spin + nb);
    buildNav(cfg);
    printf("Ephemeris: %s, %d bodies, %d frames (%.2f days)\n", path.c_str(), nb, nf, (nf - 1) * dt / 86400.0);
    return true;
}

void Ephemeris::buildNav(const MissionConfig& cfg) {
    earthId = cfg.earthId; moonId = cfg.moonId; sunId = cfg.sunId;
    FullEphem E = hostFull();
    nav.resize(numFrames);
    const int ids[NB_COUNT] = { sunId, earthId, moonId };
    double mE = mass[earthId], mM = mass[moonId];
    for (int i = 0; i < numFrames; i++) {
        NavFrame& F = nav[i];
        for (int b = 0; b < NB_COUNT; b++) fullFrameState(E, ids[b], i, F.p[b], F.v[b]);
        F.bP = (1.0 / (mE + mM)) * (mE * F.p[NB_EARTH] + mM * F.p[NB_MOON]);
        F.bV = (1.0 / (mE + mM)) * (mE * F.v[NB_EARTH] + mM * F.v[NB_MOON]);
        F.aFar = make_double3(0, 0, 0);
        for (int k = 0; k < 6; k++) F.g[k] = 0.0;
        for (int j = 0; j < numBodies; j++) {
            if (j == sunId || j == earthId || j == moonId) continue;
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
    }
    freeDevice();
}

NavTable Ephemeris::hostNav() const {
    NavTable T;
    T.frames = nav.data(); T.numFrames = numFrames; T.dt = dt;
    const int ids[NB_COUNT] = { sunId, earthId, moonId };
    for (int b = 0; b < NB_COUNT; b++) { T.mass[b] = mass[ids[b]]; T.spin[b] = spin[ids[b]]; }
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
    int lead = frame + cfg.planeLeadFrames;
    if (lead >= numFrames) lead = numFrames - 1;
    double3 r1 = bodyPos(cfg.moonId, frame) - bodyPos(cfg.earthId, frame);
    double3 r2 = bodyPos(cfg.moonId, lead) - bodyPos(cfg.earthId, lead);
    n = unit(cross(r1, r2));
    U = unit(r1);
    V = cross(n, U);
}

// Headless commands: no window, no OpenGL. Run with the project folder as the working directory.
#include "headless.h"
#include "globals.h"
#include "legacy_phase1.cuh"
#include "data_io.h"

#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <filesystem>

#ifdef _DEBUG
static const char* kBuildConfig = "Debug";
#else
static const char* kBuildConfig = "Release";
#endif

static void printUsage() {
    printf("Usage: CudaRuntime1.exe [--headless --bench phase1] [--out-dir DIR]\n"
           "  (no arguments)        windowed viewer, as before\n"
           "  --headless            run without a window\n"
           "  --bench phase1        time the old Phase 1 TLI search, write survivors and porkchop to out/\n"
           "  --grid N              Phase 1 bench grid, N*N threads per pass (default 500)\n");
}

bool parseCli(int argc, char** argv, CliOptions& o) {
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&](std::string& dst) {
            if (i + 1 >= argc) { printf("Missing value after %s\n", a.c_str()); return false; }
            dst = argv[++i]; return true;
        };
        if (a == "--headless") o.headless = true;
        else if (a == "--bench") { if (!next(o.bench)) return false; }
        else if (a == "--check") { if (!next(o.check)) return false; }
        else if (a == "--out-dir") { if (!next(o.outDir)) return false; if (!o.outDir.empty() && o.outDir.back() != '/' && o.outDir.back() != '\\') o.outDir += "/"; }
        else if (a == "--grid") { std::string g; if (!next(g)) return false; o.grid = atoi(g.c_str()); if (o.grid < 2 || o.grid > 500) { printf("--grid must be 2..500\n"); return false; } }
        else if (a == "--help" || a == "-h") { printUsage(); return false; }
        else { printf("Unknown argument: %s\n", a.c_str()); printUsage(); return false; }
    }
    if ((!o.bench.empty() || !o.check.empty()) && !o.headless) {
        printf("--bench and --check need --headless\n");
        return false;
    }
    return true;
}

static uint64_t fnv1a(const void* data, size_t n, uint64_t h = 1469598103934665603ULL) {
    const uint8_t* p = (const uint8_t*)data;
    for (size_t i = 0; i < n; i++) { h ^= p[i]; h *= 1099511628211ULL; }
    return h;
}

static int benchPhase1(const CliOptions& o, GPUResources& res, NavState& s) {
    s.outDir = o.outDir;
    s.legacyTotalSims = o.grid * o.grid;
    searchWorkerPhase1(&s, &res, s.dt);
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) { printf("CUDA error: %s\n", cudaGetErrorString(err)); return 1; }

    // Survivors are appended by atomicAdd, so their order varies run to run. Sort before hashing.
    std::vector<std::pair<double, double>> surv;
    if (FILE* f = fopen((o.outDir + "phase1_survivors.bin").c_str(), "rb")) {
        int n = 0;
        if (fread(&n, sizeof(int), 1, f) == 1 && n > 0) {
            std::vector<double> p(n), y(n);
            fread(p.data(), sizeof(double), n, f);
            fread(y.data(), sizeof(double), n, f);
            for (int i = 0; i < n; i++) surv.push_back({ p[i], y[i] });
        }
        fclose(f);
    }
    std::sort(surv.begin(), surv.end());
    uint64_t survHash = surv.empty() ? 0 : fnv1a(surv.data(), surv.size() * sizeof(surv[0]));

    uint64_t heatHash = 0; size_t heatAlive = 0;
    if (FILE* f = fopen((o.outDir + "phase1_coarse_heatmap.bin").c_str(), "rb")) {
        std::vector<double> h(s.legacyTotalSims);
        size_t got = fread(h.data(), sizeof(double), h.size(), f);
        fclose(f);
        heatHash = fnv1a(h.data(), got * sizeof(double));
        for (size_t i = 0; i < got; i++) if (h[i] < 66.0) heatAlive++;
    }

    char summary[1024];
    snprintf(summary, sizeof(summary),
        "bench phase1 (%s)\n"
        "grid             : %d coarse + %d fine threads, %d frames, dt %.1f s\n"
        "coarse time      : %.2f s\n"
        "coarse survivors : %d (heatmap cells < 66 Mm: %zu)\n"
        "fine time        : %.2f s\n"
        "fine survivors   : %d\n"
        "total time       : %.2f s\n"
        "heatmap hash     : %016llx\n"
        "survivor hash    : %016llx (sorted pairs)\n",
        kBuildConfig, s.legacyTotalSims, s.legacyTotalSims, s.ephemerisFrames, s.dt,
        s.coarseSeconds, s.coarseSurvivorCount, heatAlive,
        s.fineSeconds, s.survivorCount, s.coarseSeconds + s.fineSeconds,
        (unsigned long long)heatHash, (unsigned long long)survHash);
    printf("\n%s", summary);
    std::string path = o.outDir + "bench_phase1_" + kBuildConfig + ".txt";
    if (FILE* f = fopen(path.c_str(), "w")) { fputs(summary, f); fclose(f); printf("--> %s\n", path.c_str()); }
    return 0;
}

int runHeadless(const CliOptions& o, const double* h_mass, const double* h_radius, const double3* h_spin, NavStartFn navStart) {
    std::filesystem::create_directories(o.outDir.empty() ? "." : o.outDir);

    NavState s;
    s.headless = true;
    s.window = nullptr;
    GPUResources res;

    cudaMalloc(&res.d_mass, NUM_BODIES * sizeof(double));
    cudaMalloc(&res.d_radius, NUM_BODIES * sizeof(double));
    cudaMalloc(&res.d_spin, NUM_BODIES * sizeof(double3));
    cudaMalloc(&res.d_history, (size_t)NUM_BODIES * HISTORY_FRAMES * sizeof(double3));
    cudaMemcpy(res.d_mass, h_mass, NUM_BODIES * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(res.d_radius, h_radius, NUM_BODIES * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(res.d_spin, h_spin, NUM_BODIES * sizeof(double3), cudaMemcpyHostToDevice);

    initNavBuffers(res, TOTAL_SIMS, SWARM_SIZE, s.ephemerisFrames);
    loadAndUnpackEphemeris("ephemeris.bin", res, s);
    navStart(res, s);

    int rc = 0;
    if (o.bench == "phase1") rc = benchPhase1(o, res, s);
    else if (!o.bench.empty()) { printf("Unknown bench: %s\n", o.bench.c_str()); rc = 2; }
    else if (!o.check.empty()) { printf("Unknown check: %s\n", o.check.c_str()); rc = 2; }
    else { printf("Nothing to do. Give --bench or --check.\n"); rc = 2; }

    cudaDeviceReset();
    return rc;
}

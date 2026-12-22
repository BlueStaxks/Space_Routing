#include "route_files.h"
#include <cstdio>
#include <memory>

namespace {

struct Closer { void operator()(FILE* f) const { fclose(f); } };
using File = std::unique_ptr<FILE, Closer>;
File open(const std::string& name, const char* mode) { return File(fopen(name.c_str(), mode)); }

template <class T> bool put(FILE* f, const T* v, size_t n) { return fwrite(v, sizeof(T), n, f) == n; }
template <class T> bool get(FILE* f, T* v, size_t n) { return fread(v, sizeof(T), n, f) == n; }

void report(const std::string& file, FILE* f, bool written) {
    if (!written || fflush(f) != 0) printf("Cannot write %s\n", file.c_str());
}

}  // namespace

void writePaths(const std::string& file, const std::vector<DrawnPath>& paths) {
    File f = open(file, "wb");
    const int n = (int)paths.size();
    bool ok = f && put(f.get(), &n, 1);
    for (auto& p : paths) {
        const int points = (int)p.pos.size();
        ok = ok && put(f.get(), &p.kind, 1) && put(f.get(), &points, 1);
        for (int j = 0; ok && j < points; j++) ok = put(f.get(), &p.t[j], 1) && put(f.get(), &p.pos[j], 1);
    }
    report(file, f.get(), ok);
}

std::vector<DrawnPath> readPaths(const std::string& file) {
    std::vector<DrawnPath> paths;
    File f = open(file, "rb");
    int n = 0;
    if (!f || !get(f.get(), &n, 1)) return paths;
    for (int i = 0; i < n; i++) {
        DrawnPath p;
        int points = 0;
        if (!get(f.get(), &p.kind, 1) || !get(f.get(), &points, 1) || points < 0) break;
        double3 pos;
        double t;
        for (int j = 0; j < points && get(f.get(), &t, 1) && get(f.get(), &pos, 1); j++) { p.t.push_back(t); p.pos.push_back(pos); }
        if ((int)p.pos.size() < points) break;   // cut off
        paths.push_back(std::move(p));
    }
    return paths;
}

void writeShipFrames(const std::string& file, const std::vector<double3>& frames) {
    File f = open(file, "wb");
    const int n = (int)frames.size();
    report(file, f.get(), f && put(f.get(), &n, 1) && put(f.get(), frames.data(), frames.size()));
}

bool readShipFrames(const std::string& file, std::vector<double3>& frames) {
    frames.clear();
    File f = open(file, "rb");
    int n = 0;
    if (!f || !get(f.get(), &n, 1) || n < 0) return false;
    frames.resize(n);
    if (get(f.get(), frames.data(), frames.size())) return true;
    frames.clear();
    return false;
}

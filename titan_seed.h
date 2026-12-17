#pragma once
#include <string>
struct BodySet;
// --titan-seed FILE: flies the route designer's Earth-loop seed to Titan in the full force model and
// closes it (see titan_seed.cpp). Writes <outDir>titan_seed.txt.
int runTitanSeed(const std::string& seedPath, const std::string& ephPath, const BodySet& bodies, const std::string& outDir);

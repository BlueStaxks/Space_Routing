#pragma once
// printf into a std::string, for the reports.
#include <cstdarg>
#include <cstdio>
#include <string>

inline std::string vfmt(const char* f, va_list ap) {
    va_list again;
    va_copy(again, ap);
    std::string s(vsnprintf(nullptr, 0, f, ap), '\0');
    vsnprintf(&s[0], s.size() + 1, f, again);
    va_end(again);
    return s;
}

inline std::string fmt(const char* f, ...) {
    va_list ap;
    va_start(ap, f);
    std::string s = vfmt(f, ap);
    va_end(ap);
    return s;
}

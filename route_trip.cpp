#include "route_trip.h"
#include <cctype>

const char* const kBodyNames[NUM_BODIES] = {
    "Sun", "Mercury", "Venus", "Earth", "Mars", "Jupiter", "Saturn", "Uranus", "Neptune", "Moon", "Phobos", "Deimos", "Io", "Europa", "Ganymede",
    "Callisto", "Titan", "Rhea", "Iapetus", "Dione", "Tethys", "Enceladus", "Mimas", "Titania", "Oberon", "Umbriel", "Ariel", "Miranda", "Triton",
};

int bodyByName(const std::string& name) {
    for (int i = 0; i < NUM_BODIES; i++) {
        const std::string b = kBodyNames[i];
        bool same = b.size() == name.size();
        for (size_t k = 0; same && k < b.size(); k++) same = tolower((unsigned char)b[k]) == tolower((unsigned char)name[k]);
        if (same) return i;
    }
    return -1;
}

int parentOf(int body) {
    if (body <= kLastPlanet) return kSunId;
    return body == 9 ? 3 : body <= 11 ? 4 : body <= 15 ? 5 : body <= 22 ? 6 : body <= 27 ? 7 : 8;
}

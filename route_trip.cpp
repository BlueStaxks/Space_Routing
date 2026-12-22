#include "route_trip.h"
#include "text.h"
#include "titan_flight.h"
#include <algorithm>
#include <cctype>
#include <sstream>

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

// ---------------------------------------------------------------------------------------------
// The settings
// ---------------------------------------------------------------------------------------------
namespace {

constexpr double kYear = 365.25 * 86400;
constexpr double kBigMoon = 1e-6;              // GM, Mm^3/s^2, worth a slingshot (Triton 1.4e-6, Titania 0.23e-6)

// Half the long axis of a body's orbit around its parent.
double orbitSize(const BodySet& b, int body) {
    const int p = parentOf(body);
    const double3 r = b.pos[body] - b.pos[p], v = b.vel[body] - b.vel[p];
    return 1 / (2 / norm(r) - dot(v, v) / (G_CONST * (b.mass[body] + b.mass[p])));
}
// The time a moon takes around its planet.
double monthOf(const BodySet& b, int moon) { const double a = orbitSize(b, moon); return 2 * kPi * sqrt(a * a * a / (G_CONST * b.mass[parentOf(moon)])); }
// As far from a body as an orbit around it holds: a part of its Hill sphere.
double holds(const BodySet& b, int body) { return 0.4 * orbitSize(b, body) * cbrt(b.mass[body] / (3 * b.mass[parentOf(body)])); }

// The highest point, up to `most`, of an orbit with this low point that lasts. The parent (the Sun, or a moon's planet)
// pulls the low point of a stretched orbit up and down while the body goes around it, by up to
//     7.5 (body's turning speed / ship's) e^2 sqrt(a low / (1 + e))
// (its pull averaged over a round of the ship). Here that is at most half of the way to the ground.
double lasts(const BodySet& b, int body, double low, double most) {
    const double D = orbitSize(b, body), mu = G_CONST * b.mass[body], turn = sqrt(G_CONST * (b.mass[body] + b.mass[parentOf(body)]) / (D * D * D));
    auto drop = [&](double high) {
        const double a = 0.5 * (low + high), e = (high - low) / (high + low);
        return 7.5 * turn / sqrt(mu / (a * a * a)) * e * e * sqrt(a * low / (1 + e));
    };
    double lo = low, hi = most;
    if (drop(most) <= 0.5 * (low - b.radius[body])) return most;
    for (int i = 0; i < 50; i++) (drop(0.5 * (lo + hi)) <= 0.5 * (low - b.radius[body]) ? lo : hi) = 0.5 * (lo + hi);
    return lo;
}

// The slowest flight between the orbits of two bodies around the trip's centre, half an ellipse from one circle to the
// other: its time, and the ship's speed from the body at both ends. An end at the centre itself is an orbit there, of
// radius low: then its speed is the ship's at that low point.
struct HalfEllipse {
    double time, away[2];
    HalfEllipse(const BodySet& b, int centre, int from, int to, double low) {
        const double mu = G_CONST * b.mass[centre], r[2] = { from == centre ? low : orbitSize(b, from), to == centre ? low : orbitSize(b, to) }, a = 0.5 * (r[0] + r[1]);
        time = kPi * sqrt(a * a * a / mu);
        for (int k = 0; k < 2; k++) away[k] = fabs(sqrt(mu * (2 / r[k] - 1 / a)) - ((k ? to : from) == centre ? 0 : sqrt(mu / r[k])));
    }
};

// Can a trip use this planet for a slingshot? The planets inside the asteroid belt serve every trip that touches them, the
// ones outside it when they lie between the two ends, and a moon's own planet serves the trip from or to the moon.
bool onTheWay(const Trip& t, int p) {
    constexpr int kLastInner = 4;
    if (t.aroundPlanet()) return isMoon(p) && parentOf(p) == t.centre;
    const int a = planetOf(t.from), b = planetOf(t.to), nearer = std::min(a, b), farther = std::max(a, b);
    if ((p == a && isMoon(t.from)) || (p == b && isMoon(t.to))) return true;
    return p <= kLastInner ? nearer <= kLastInner : p > nearer && p < farther;
}

}  // namespace

double highPoint(double mu, double low, double speed) {
    const double left = 2 * mu - speed * speed * low;
    return left > 1e-3 * mu ? speed * speed * low * low / left : 1e300;
}

bool setTripLine(TripSettings& t, const std::string& line) {
    const size_t eq = line.find('=');
    if (eq == std::string::npos) return false;
    const std::string name = line.substr(0, eq), value = line.substr(eq + 1);
    const struct { const char* name; std::string* text; double* number; int* count; } lines[] = {
        { "from", &t.from }, { "to", &t.to }, { "departureWindow", &t.departureWindow }, { "slingshots", &t.slingshots },
        { "fromOrbitKm", nullptr, &t.fromOrbitKm }, { "fromOrbitHighKm", nullptr, &t.fromOrbitHighKm },
        { "toOrbitKm", nullptr, &t.toOrbitKm }, { "toOrbitHighKm", nullptr, &t.toOrbitHighKm },
        { "maxPushKms", nullptr, &t.maxPushKms }, { "maxMiddleKms", nullptr, &t.maxMiddleKms }, { "maxBrakeKms", nullptr, &t.maxBrakeKms },
        { "lowestPassKm", nullptr, &t.lowestPassKm }, { "maxFlightYears", nullptr, &t.maxFlightYears }, { "effort", nullptr, &t.effort },
        { "minSlingshots", nullptr, nullptr, &t.minSlingshots }, { "maxSlingshots", nullptr, nullptr, &t.maxSlingshots }, { "solve", nullptr, nullptr, &t.solve },
    };
    for (auto& l : lines) if (name == l.name) {
        if (l.text) *l.text = value; else if (l.number) *l.number = atof(value.c_str()); else *l.count = atoi(value.c_str());
        return true;
    }
    return false;
}

TripRequest readTrip(const RunSettings& s, const BodySet& start) {
    const TripSettings& T = s.trip;
    TripRequest q;
    Trip& t = q.trip;
    t.bodies = &start;
    auto problem = [&](const std::string& text) { q.problems.push_back(text); };

    // The bodies
    t.from = bodyByName(T.from); t.to = bodyByName(T.to);
    for (int k = 0; k < 2; k++) if ((k ? t.to : t.from) <= 0) {
        std::string names; for (int b = 1; b < NUM_BODIES; b++) names += (b > 1 ? ", " : "") + std::string(kBodyNames[b]);
        problem(fmt("trip.%s \"%s\" must be one of: %s", k ? "to" : "from", (k ? T.to : T.from).c_str(), names.c_str()));
    }
    if (!q.problems.empty()) return q;
    q.name = std::string(kBodyNames[t.from]) + " to " + kBodyNames[t.to];
    if (t.from == t.to) { problem(fmt("trip.from and trip.to are both \"%s\": they must be two bodies", kBodyNames[t.from])); return q; }
    t.centre = centreOf(t.from, t.to);

    // Limits
    if (!(T.maxPushKms > 0 && T.maxPushKms <= 100)) problem("trip.maxPushKms must be above 0 and at most 100 km/s");
    if (!(T.maxMiddleKms >= 0 && T.maxMiddleKms <= 100)) problem("trip.maxMiddleKms must be 0 to 100 km/s");
    if (!(T.maxBrakeKms > 0 && T.maxBrakeKms <= 100)) problem("trip.maxBrakeKms must be above 0 and at most 100 km/s");
    if (!(s.engineAccelMs2 >= 1 && s.engineAccelMs2 <= 100)) problem("engineAccelMs2 must be 1 to 100 m/s^2");
    if (!(T.lowestPassKm >= 10)) problem("trip.lowestPassKm must be at least 10 km");
    if (!(T.maxFlightYears >= 0 && T.maxFlightYears <= 60)) problem("trip.maxFlightYears must be 0 (automatic) to 60");
    if (!(T.effort >= 0.1 && T.effort <= 100)) problem("trip.effort must be 0.1 to 100");
    if (T.solve < 1 || T.solve > 50) problem("trip.solve must be 1 to 50");
    if (!(s.viewParkedDays >= 0 && s.viewParkedDays <= 60)) problem("viewParkedDays must be 0 to 60");
    t.maxPush = T.maxPushKms * 1e-3; t.maxBrake = T.maxBrakeKms * 1e-3;
    t.maxMiddle = fmax(T.maxMiddleKms, 1e-3) * 1e-3;    // 1 m/s: nobody can aim over years without a correction
    t.acc = s.engineAccelMs2 * 1e-6;
    t.passAltitude = T.lowestPassKm * 1e-3;

    // Slingshots
    t.minPasses = T.minSlingshots; t.maxPasses = T.maxSlingshots;
    if (T.maxSlingshots < 0 || T.maxSlingshots > 5) problem("trip.maxSlingshots must be 0 to 5");
    if (T.slingshots == "none") {
        if (T.minSlingshots > 0) problem(fmt("trip.minSlingshots %d asks for a slingshot, but trip.slingshots is \"none\"", T.minSlingshots));
        t.minPasses = t.maxPasses = 0;
    } else if (T.slingshots == "auto" && t.aroundPlanet()) {
        // Small moons bend a flight too little to be worth going there.
        for (int p = kLastPlanet + 1; p < NUM_BODIES; p++) if (onTheWay(t, p) && t.gm(p) > kBigMoon) t.passBodies.push_back(p);
    } else if (T.slingshots == "auto") {
        // So does Mercury.
        for (int p = kFirstPlanet; p <= kLastPlanet; p++) if (onTheWay(t, p) && (p > 1 || planetOf(t.from) == 1 || planetOf(t.to) == 1)) t.passBodies.push_back(p);
    } else {
        std::stringstream list(T.slingshots);
        for (std::string name; std::getline(list, name, ',');) {
            name.erase(std::remove(name.begin(), name.end(), ' '), name.end());
            const int p = bodyByName(name);
            if (p < kFirstPlanet || (p > kLastPlanet && !t.aroundPlanet())) problem("trip.slingshots \"" + T.slingshots + "\" must be \"auto\", \"none\" or planets like \"Venus,Earth\" (around a planet: its moons); " + name + " is none");
            else if (onTheWay(t, p)) t.passBodies.push_back(p);
            else q.notes.push_back(std::string(kBodyNames[p]) + " is not used for slingshots: " + (t.aroundPlanet() ? fmt("it is no moon of %s", kBodyNames[t.centre]) : "it does not lie on the way"));
        }
    }
    if (t.minPasses > 0 && t.passBodies.empty()) problem(fmt("trip.minSlingshots %d asks for a slingshot, but no body of trip.slingshots \"%s\" lies on the way", t.minPasses, T.slingshots.c_str()));
    if (t.minPasses < 0 || t.minPasses > t.maxPasses) problem("trip.minSlingshots must be 0 to trip.maxSlingshots");

    // Dates
    int y0, m0, d0, y1, m1, d1;
    if (sscanf(T.departureWindow.c_str(), "%d-%d-%d,%d-%d-%d", &y0, &m0, &d0, &y1, &m1, &d1) != 6 || m0 < 1 || m0 > 12 || m1 < 1 || m1 > 12 || d0 < 1 || d0 > 31 || d1 < 1 || d1 > 31) {
        problem("trip.departureWindow \"" + T.departureWindow + "\" must look like \"2027-01-01,2027-12-31\"");
        return q;
    }
    q.windowFrom = julianDate(y0, m0, d0); q.windowTo = julianDate(y1, m1, d1) + 1;
    const std::string first = calendarTDB(start.epochJD).substr(0, 10);
    if (q.windowFrom < start.epochJD - 0.01) problem("trip.departureWindow must not start before " + first + " (the start data of the bodies)");
    if (q.windowTo <= q.windowFrom) problem("trip.departureWindow must end after it starts");
    if (q.windowTo - q.windowFrom > 20 * 366) problem("trip.departureWindow must be at most 20 years long");
    if (!q.problems.empty()) return q;

    const int ends[2] = { t.carrier(t.from), t.carrier(t.to) };
    const double lowest = t.radius(t.centre) + 1e-3 * fmax(10.0, t.centre == t.from ? T.fromOrbitKm : T.toOrbitKm);   // of an orbit around the centre itself
    const HalfEllipse half(start, t.centre, ends[0], ends[1], lowest);
    double spare = (t.maxPasses > 0 ? 3 : 0.5) * kYear;    // for slingshots
    if (t.aroundPlanet()) {
        double round = 0;                                  // the longest month there
        for (int b : { t.from, t.to }) if (b != t.centre) round = fmax(round, monthOf(start, b));
        for (int p : t.passBodies) round = fmax(round, monthOf(start, p));
        spare = (t.maxPasses > 0 ? 4 : 0.5) * round;
    }
    const double years = T.maxFlightYears > 0 ? T.maxFlightYears : fmin(20.0, 1.5 * half.time / kYear + spare / kYear);
    t.maxFlight = years * kYear;
    if (!(T.maxFlightYears > 0)) q.notes.push_back(years < 1 ? fmt("Longest flight: %.0f days (s.trip.maxFlightYears = %.2f)", years * 365.25, years) : fmt("Longest flight: %.1f years (s.trip.maxFlightYears sets it)", years));
    q.bodiesFrom = julianDate(y0, 1, 1); q.bodiesTo = q.windowTo + years * 365.25 + kDaysAfterArrival;

    // The two orbits. The start is left at least fast enough for the nearest planet the trip can go to, with help from the
    // pushes on the way; the target is reached a little faster than by the slowest flight.
    double leave = half.away[0];
    if (t.maxPasses > 0) for (int p : t.passBodies) if (p != ends[0]) leave = fmin(leave, HalfEllipse(start, t.centre, ends[0], p, lowest).away[0]);
    const double away[2] = { t.from == t.centre ? leave : fmax(0.0, leave - t.maxMiddle), (t.to == t.centre ? 1.0 : 1.15) * half.away[1] };
    auto leastAt = [&](int k) {                            // the speed at the low point of an orbit around the centre
        double v = half.away[k];
        if (t.maxPasses > 0) for (int p : t.passBodies) v = fmin(v, HalfEllipse(start, t.centre, t.centre, p, lowest).away[0]);
        return v;
    };
    for (int k = 0; k < 2; k++) {
        const int body = k ? t.to : t.from;
        const double lowKm = k ? T.toOrbitKm : T.fromOrbitKm, highKm = k ? T.toOrbitHighKm : T.fromOrbitHighKm;
        const char *end = k ? "to" : "from", *name = kBodyNames[body];
        const double radius = t.radius(body), mu = t.gm(body), low = radius + lowKm * 1e-3, most = holds(start, body);
        if (!(lowKm >= 10)) { problem(fmt("trip.%sOrbitKm must be at least 10 km", end)); continue; }
        if (fmax(low, radius + highKm * 1e-3) >= most) {
            problem(most < radius + 0.01 ? fmt("trip.%s: %s is too small to hold a ship in an orbit", end, name)
                                         : fmt("trip.%sOrbit: %s holds a ship only up to about %.0f km above it", end, name, (most - radius) * 1e3));
            continue;
        }
        const bool atCentre = body == t.centre;
        const double other = atCentre ? orbitSize(start, k ? t.from : t.to) : 0;   // the moon at the other end
        if (atCentre && low > 0.8 * other) {
            problem(fmt("trip.%sOrbitKm %.0f: the orbit around %s must stay well inside the one of %s (at most %.0f km)", end, lowKm, name, kBodyNames[k ? t.from : t.to], (0.8 * other - radius) * 1e3));
            continue;
        }
        if (highKm > 0 && highKm < lowKm) { problem(fmt("trip.%sOrbitHighKm must be 0 or at least trip.%sOrbitKm", end, end)); continue; }
        const double limit = k ? t.maxBrake : t.maxPush, instant = titan::instantPush(mu, low, limit, t.acc), round = sqrt(mu / low);
        double high = radius + highKm * 1e-3;
        if (!(highKm > 0)) {
            // Round if 90% of the limit is enough for that; else stretched by as much as it takes.
            double w = away[k];                            // the flight's speed from the planet, then from its moon
            if (isMoon(body) && !t.aroundPlanet()) {
                const double R = orbitSize(start, body), muP = t.gm(parentOf(body));
                w = fabs(sqrt(w * w + 2 * muP / R) - sqrt((muP + mu) / R));
            }
            const double fast = atCentre ? w : sqrt(w * w + 2 * mu / low), v = fast - (atCentre ? 0.99 : 0.9) * instant;   // (from the centre the speed it takes is known well)
            double widest = k ? lasts(start, body, low, most) : most;   // (the start orbit is left on its next round)
            if (atCentre) widest = fmin(widest, 0.8 * other);
            high = v <= round ? low : fmin(widest, highPoint(mu, low, v));
            (k ? q.toMost : q.fromMost) = widest;
            if (high > low)
                q.notes.push_back(fmt("The orbit around %s is stretched to %.0f x %.0f km: a round one %.0f km up would take a %s of about %.1f km/s (s.trip.%sOrbitHighKm sets it)", name,
                                      lowKm, (high - radius) * 1e3, lowKm, k ? "brake" : "push", titan::timedPush(mu, low, fast - round, t.acc) * 1e3, end));
        }
        // Even a flight that only just comes free of the body (from the centre: that only just gets to a moon) needs this much.
        const double least = (atCentre ? leastAt(k) : sqrt(2 * mu / low)) - t.orbitSpeed(body, low, high);
        if (least > instant) {
            problem(fmt("trip.%s %g is too small to %s %s with an orbit of %.0f x %.0f km: more than %.1f km/s", k ? "maxBrakeKms" : "maxPushKms", limit * 1e3, k ? "stop at" : "leave",
                        name, lowKm, (high - radius) * 1e3, titan::timedPush(mu, low, least, t.acc) * 1e3) + (highKm > 0 ? fmt(" (or a more stretched orbit: trip.%sOrbitHighKm)", end) : ""));
            continue;
        }
        (k ? t.toLow : t.fromLow) = low; (k ? t.toHigh : t.fromHigh) = high;
    }

    // A name for these settings
    auto add = [&](const char* key, const std::string& v) { q.settings += std::string(key) + " " + v + "\n"; };
    auto num = [&](const char* key, double v) { add(key, fmt("%.10g", v)); };
    add("from", kBodyNames[t.from]); add("to", kBodyNames[t.to]);
    num("fromLowKm", (t.fromLow - t.radius(t.from)) * 1e3); num("fromHighKm", (t.fromHigh - t.radius(t.from)) * 1e3);
    num("toLowKm", (t.toLow - t.radius(t.to)) * 1e3); num("toHighKm", (t.toHigh - t.radius(t.to)) * 1e3);
    num("maxPushKms", T.maxPushKms); num("maxMiddleKms", T.maxMiddleKms); num("maxBrakeKms", T.maxBrakeKms); num("engineAccelMs2", s.engineAccelMs2);
    add("departureWindow", T.departureWindow); num("maxFlightYears", years);
    std::string passes; for (int p : t.passBodies) passes += (passes.empty() ? "" : ",") + std::string(kBodyNames[p]);
    add("slingshots", passes.empty() ? "none" : passes); num("minSlingshots", t.minPasses); num("maxSlingshots", t.maxPasses); num("lowestPassKm", T.lowestPassKm);
    num("effort", T.effort); num("solve", T.solve); num("parkedDays", s.viewParkedDays);
    unsigned h = 2166136261u;
    for (unsigned char c : q.settings) { h ^= c; h *= 16777619u; }
    std::string window = T.departureWindow; std::replace(window.begin(), window.end(), ',', '_');
    q.folder = fmt("trip_%s%g_%s%g_push%g_mid%g_brake%g_%s_%08x", kBodyNames[t.from], T.fromOrbitKm, kBodyNames[t.to], T.toOrbitKm, T.maxPushKms, T.maxMiddleKms,
                   T.maxBrakeKms, window.c_str(), h);
    return q;
}

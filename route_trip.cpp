#include "route_trip.h"
#include "text.h"
#include "route_base.h"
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

bool stretchOrbits(Trip& t, const double (&most)[2], const std::vector<std::function<double(const Trip&)>>& ways, double limit) {
    const Trip was = t;
    const double low[2] = { t.fromLow, t.toLow }, high[2] = { t.fromHigh, t.toHigh };
    enum { kNone = 0, kStart = 1, kTarget = 2, kBoth = 3 };
    // The high points up to so many times the low ones.
    auto stretched = [&](int which, double factor) {
        Trip s = was;
        if (which & kStart) s.fromHigh = fmax(high[0], fmin(most[0], factor * low[0]));
        if (which & kTarget) s.toHigh = fmax(high[1], fmin(most[1], factor * low[1]));
        return s;
    };
    const double widest = fmax(1.0, fmax(most[0] / low[0], most[1] / low[1]));
    const int orders[2][2] = { { kNone, kTarget }, { kStart, kBoth } };
    for (const auto& order : orders) for (const auto& need : ways) for (int which : order) {
        if (need(stretched(which, widest)) > limit) continue;
        double lo = 1, hi = widest;                        // too much at lo, enough at hi
        for (int i = 0; which != kNone && i < 40; i++) { const double f = sqrt(lo * hi); (need(stretched(which, f)) > limit ? lo : hi) = f; }
        t = stretched(which, hi);
        return true;
    }
    t = stretched(kBoth, widest);
    return false;
}

double Trip::timed(bool target, double push) const {
    return route::timedPush(gm(target ? to : from), target ? toLow : fromLow, push, ship, target ? maxTotal : 0, target);
}

namespace {
struct Line { const char* name; std::string* text = nullptr; double* number = nullptr; int* count = nullptr; };
bool setLine(const std::vector<Line>& lines, const std::string& line) {
    const size_t eq = line.find('=');
    if (eq == std::string::npos) return false;
    const std::string name = line.substr(0, eq), value = line.substr(eq + 1);
    for (const Line& l : lines) if (name == l.name) {
        if (l.text) *l.text = value; else if (l.number) *l.number = atof(value.c_str()); else *l.count = atoi(value.c_str());
        return true;
    }
    return false;
}
}  // namespace

bool setTripLine(TripSettings& t, const std::string& line) {
    return setLine({
        { "from", &t.from }, { "to", &t.to }, { "departureWindow", &t.departureWindow }, { "slingshots", &t.slingshots },
        { "fromOrbitKm", nullptr, &t.fromOrbitKm }, { "fromOrbitHighKm", nullptr, &t.fromOrbitHighKm },
        { "toOrbitKm", nullptr, &t.toOrbitKm }, { "toOrbitHighKm", nullptr, &t.toOrbitHighKm },
        { "lowestPassKm", nullptr, &t.lowestPassKm }, { "maxFlightYears", nullptr, &t.maxFlightYears }, { "effort", nullptr, &t.effort },
        { "minSlingshots", nullptr, nullptr, &t.minSlingshots }, { "maxSlingshots", nullptr, nullptr, &t.maxSlingshots }, { "solve", nullptr, nullptr, &t.solve },
    }, line);
}

bool setShipLine(ShipSettings& ship, const std::string& line) {
    return setLine({
        { "startTons", nullptr, &ship.startTons }, { "fuelPercent", nullptr, &ship.fuelPercent }, { "ispSeconds", nullptr, &ship.ispSeconds },
        { "thrustMN", nullptr, &ship.thrustMN }, { "maxG", nullptr, &ship.maxG },
    }, line);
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
    const ShipSettings& S = s.ship;
    const double startAccel = S.thrustMN * 1e3 / S.startTons;   // m/s^2
    if (!(S.startTons > 0)) problem("ship.startTons must be above 0");
    else if (!(startAccel >= 1 && startAccel <= 100)) problem(fmt("ship.thrustMN %g: that gives a ship of %g t %.3g m/s^2 at the start; it must be 1 to 100", S.thrustMN, S.startTons, startAccel));
    if (!(S.fuelPercent > 0 && S.fuelPercent <= kMostFuelPercent)) problem(fmt("ship.fuelPercent must be above 0 and at most %g", kMostFuelPercent));
    if (!(S.ispSeconds >= 100 && S.ispSeconds <= 1e6)) problem("ship.ispSeconds must be 100 to 1000000");
    if (!(S.maxG == 0 || S.maxG >= 0.1)) problem("ship.maxG must be 0 (no limit) or at least 0.1");
    if (!(T.lowestPassKm >= 10)) problem("trip.lowestPassKm must be at least 10 km");
    if (!(T.maxFlightYears >= 0 && T.maxFlightYears <= 60)) problem("trip.maxFlightYears must be 0 (automatic) to 60");
    if (!(T.effort >= 0.1 && T.effort <= 100)) problem("trip.effort must be 0.1 to 100");
    if (T.solve < 1 || T.solve > 50) problem("trip.solve must be 1 to 50");
    if (!(s.viewParkedDays >= 0 && s.viewParkedDays <= 60)) problem("viewParkedDays must be 0 to 60");
    t.startTons = S.startTons; t.fuelTons = S.startTons * S.fuelPercent / 100;
    t.ship.first = startAccel * 1e-6;
    t.ship.exhaust = S.ispSeconds * kStandardG;
    t.ship.most = S.maxG > 0 ? S.maxG * kStandardG : 1e300;
    t.maxTotal = kmsOfFuel(t.ship, S.fuelPercent) * 1e-3;
    if (t.maxTotal > 0.2) problem(fmt("the ship's fuel would give it %.0f km/s in all; at most 200 can be flown here (ship.fuelPercent, ship.ispSeconds)", t.maxTotal * 1e3));
    t.passAltitude = T.lowestPassKm * 1e-3;

    // Slingshots
    t.minPasses = T.minSlingshots; t.maxPasses = T.maxSlingshots;
    if (T.maxSlingshots < 0 || T.maxSlingshots > kMostPasses) problem(fmt("trip.maxSlingshots must be 0 to %d", kMostPasses));
    if (T.slingshots == "none") {
        if (T.minSlingshots > 0) problem(fmt("trip.minSlingshots %d asks for a slingshot, but trip.slingshots is \"none\"", T.minSlingshots));
        t.minPasses = t.maxPasses = 0;
    } else if (T.slingshots == "auto" && t.aroundPlanet()) {
        // Small moons bend a flight too little to be worth going there.
        for (int p = kLastPlanet + 1; p < NUM_BODIES; p++) if (onTheWay(t, p) && t.gm(p) > kBigMoon) t.passBodies.push_back(p);
    } else if (T.slingshots == "auto") {
        // So does Mercury.
        for (int p = kFirstPlanet; p <= kLastPlanet; p++) if (onTheWay(t, p) && (p > 1 || planetOf(t.from) == 1 || planetOf(t.to) == 1)) t.passBodies.push_back(p);
        if (t.maxPasses > 0) for (int p = kLastPlanet + 1; p < NUM_BODIES; p++) if ((parentOf(p) == t.from || parentOf(p) == t.to) && t.gm(p) > kBigMoon) t.nearMoons.push_back(p);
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

    // The two orbits, as far as the settings say.
    auto lowKm = [&](int k) { return k ? T.toOrbitKm : T.fromOrbitKm; };
    auto highKm = [&](int k) { return k ? T.toOrbitHighKm : T.fromOrbitHighKm; };
    const int ownBody[2] = { t.from, t.to };
    for (int k = 0; k < 2; k++) {
        const int body = ownBody[k];
        const char *end = k ? "to" : "from", *name = kBodyNames[body];
        const double radius = t.radius(body), low = radius + lowKm(k) * 1e-3, holding = holds(start, body);
        if (!(lowKm(k) >= 10)) { problem(fmt("trip.%sOrbitKm must be at least 10 km", end)); continue; }
        if (fmax(low, radius + highKm(k) * 1e-3) >= holding) {
            problem(holding < radius + 0.01 ? fmt("trip.%s: %s is too small to hold a ship in an orbit", end, name)
                                            : fmt("trip.%sOrbit: %s holds a ship only up to about %.0f km above it", end, name, (holding - radius) * 1e3));
            continue;
        }
        const double other = body == t.centre ? orbitSize(start, ownBody[1 - k]) : 0;   // the moon at the other end
        if (other > 0 && low > 0.8 * other) {
            problem(fmt("trip.%sOrbitKm %.0f: the orbit around %s must stay well inside the one of %s (at most %.0f km)", end, lowKm(k), name, kBodyNames[ownBody[1 - k]], (0.8 * other - radius) * 1e3));
            continue;
        }
        if (highKm(k) > 0 && highKm(k) < lowKm(k)) { problem(fmt("trip.%sOrbitHighKm must be 0 or at least trip.%sOrbitKm", end, end)); continue; }
        (k ? t.toLow : t.fromLow) = low;
        (k ? t.toHigh : t.fromHigh) = highKm(k) > 0 ? radius + highKm(k) * 1e-3 : low;
        if (highKm(k) > 0) continue;
        q.most[k] = k ? lasts(start, body, low, holding) : holding;   // (the start orbit is left on its next round)
        if (other > 0) q.most[k] = fmin(q.most[k], 0.8 * other);
    }
    if (!q.problems.empty()) return q;

    // Where the settings leave the high point open, the orbit is round if the fuel is enough for that, with some to spare; else
    // it is stretched by as much as it takes. Enough for a direct flight, a little faster at the target than the slowest one;
    // or, if no orbit makes that possible, for one that starts to the nearest body it can go to for a slingshot.
    double nearest = half.away[0], slowest[2] = { half.away[0], half.away[1] };
    if (t.maxPasses > 0) for (int p : t.passBodies) {
        if (p != ends[0]) nearest = fmin(nearest, HalfEllipse(start, t.centre, ends[0], p, lowest).away[0]);
        for (double& v : slowest) v = fmin(v, HalfEllipse(start, t.centre, t.centre, p, lowest).away[0]);   // (of an orbit around the centre)
    }
    auto atCentre = [&](int k) { return ownBody[k] == t.centre; };
    // The ship's speed at the orbit's low point if it has the speed v from the planet (at the centre: v itself).
    auto speedAt = [&](int k, double v) {
        const int body = ownBody[k];
        const double mu = t.gm(body), low = k ? t.toLow : t.fromLow;
        if (atCentre(k)) return v;
        if (isMoon(body) && !t.aroundPlanet()) {           // then from its moon
            const double R = orbitSize(start, body), muP = t.gm(parentOf(body));
            v = fabs(sqrt(v * v + 2 * muP / R) - sqrt((muP + mu) / R));
        }
        return sqrt(v * v + 2 * mu / low);
    };
    auto burn = [&](const Trip& o, int k, double speed) {  // from the orbit to that speed or back
        return o.timed(k == 1, fmax(0.0, speed - (k ? o.targetSpeed() : o.startSpeed())));
    };
    std::vector<std::function<double(const Trip&)>> ways;
    auto addWay = [&](double leave, double arrive) {
        const double fast[2] = { speedAt(0, leave), speedAt(1, arrive) };
        ways.push_back([&burn, &atCentre, a = fast[0], b = fast[1]](const Trip& o) {
            return burn(o, 0, a) / (atCentre(0) ? 0.99 : 0.9) + burn(o, 1, b) / (atCentre(1) ? 0.99 : 0.9);   // (from the centre the speed it takes is known well)
        });
    };
    const double arrive = (atCentre(1) ? 1.0 : 1.15) * half.away[1];
    if (t.minPasses == 0) addWay(half.away[0], arrive);
    if (t.maxPasses > 0) addWay(nearest, half.away[1]);
    stretchOrbits(t, q.most, ways, t.maxTotal);
    std::string least;
    double all = 0;
    for (int k = 0; k < 2; k++) {
        const int body = ownBody[k];
        const double low = k ? t.toLow : t.fromLow, high = k ? t.toHigh : t.fromHigh, radius = t.radius(body);
        const std::string orbit = high > low ? fmt("%.0f x %.0f km", lowKm(k), (high - radius) * 1e3) : fmt("%.0f km", lowKm(k));
        if (q.most[k] > 0 && high > low) {
            Trip even = t;
            (k ? even.toHigh : even.fromHigh) = low;
            q.notes.push_back(fmt("The orbit around %s is stretched to %s: a round one %.0f km up would take a %s burn of about %.1f km/s (s.trip.%sOrbitHighKm sets it)", kBodyNames[body], orbit.c_str(), lowKm(k),
                                  k ? "last" : "first", burn(even, k, speedAt(k, k ? arrive : half.away[0])) * 1e3, k ? "to" : "from"));
        }
        // Even a flight that only just comes free of the body (from the centre: that only just gets to a moon) needs this much.
        const double needs = burn(t, k, atCentre(k) ? slowest[k] : sqrt(2 * t.gm(body) / low));
        all += needs;
        least += fmt("%s %s %s an orbit of %s takes at least %.1f km/s", k ? " and to stop at" : "to leave", kBodyNames[body], k ? "in" : "from", orbit.c_str(), needs * 1e3);
    }
    if (all > t.maxTotal) problem(fmt("ship.fuelPercent %g is too small, it gives the ship %.2f km/s in all: ", S.fuelPercent, t.maxTotal * 1e3) + least + (highKm(0) > 0 || highKm(1) > 0 ? " (a more stretched orbit needs less: trip.fromOrbitHighKm, trip.toOrbitHighKm)" : ""));

    // A name for these settings
    auto add = [&](const char* key, const std::string& v) { q.settings += std::string(key) + " " + v + "\n"; };
    auto num = [&](const char* key, double v) { add(key, fmt("%.10g", v)); };
    add("goal", "earliest arrival");                        // (routes saved before 2026-12-25 are the shortest flights)
    add("from", kBodyNames[t.from]); add("to", kBodyNames[t.to]);
    num("fromLowKm", (t.fromLow - t.radius(t.from)) * 1e3); num("fromHighKm", (t.fromHigh - t.radius(t.from)) * 1e3);
    num("toLowKm", (t.toLow - t.radius(t.to)) * 1e3); num("toHighKm", (t.toHigh - t.radius(t.to)) * 1e3);
    num("startTons", S.startTons); num("fuelPercent", S.fuelPercent); num("ispSeconds", S.ispSeconds); num("thrustMN", S.thrustMN); num("maxG", S.maxG);
    add("departureWindow", T.departureWindow); num("maxFlightYears", years);
    std::string passes; for (const auto& some : { t.passBodies, t.nearMoons }) for (int p : some) passes += (passes.empty() ? "" : ",") + std::string(kBodyNames[p]);
    add("slingshots", passes.empty() ? "none" : passes); num("minSlingshots", t.minPasses); num("maxSlingshots", t.maxPasses); num("lowestPassKm", T.lowestPassKm);
    num("effort", T.effort); num("solve", T.solve); num("parkedDays", s.viewParkedDays);
    unsigned h = 2166136261u;
    for (unsigned char c : q.settings) { h ^= c; h *= 16777619u; }
    std::string window = T.departureWindow; std::replace(window.begin(), window.end(), ',', '_');
    q.folder = fmt("trip_%s%g_%s%g_fuel%g_%s_%08x", kBodyNames[t.from], T.fromOrbitKm, kBodyNames[t.to], T.toOrbitKm, S.fuelPercent, window.c_str(), h);
    return q;
}

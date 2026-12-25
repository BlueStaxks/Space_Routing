#pragma once
// For the route planner (route_plan.cpp): every order of slingshots at every date of a timetable, all at once.
//
// Each planet gets a date every few days (the outer ones: every few weeks), and between any two dates of two planets there are
// a few two-body arcs: one of less than a turn around the Sun, and if there is time enough two with every whole turn more.
// The least fuel that puts the ship on an arc after so many slingshots is the least of this sum over all arcs that end where it
// begins: the least fuel for that arc, and the push at the planet that joins the two. So the arcs are gone through once for
// every slingshot, and at the end each last arc knows the best of all orders and dates before it, which are more than anyone
// could try one by one. A planet can also be left for one to three of its years and met again, to turn the flight twice.
//
// The dates are only good to some days. What that can cost is taken off every push, so the routes are drafts: the planner
// works out which of them fit.
#include "vec3.cuh"
#include <functional>
#include <vector>

// How a leg goes: an arc of this kind (LambertArc), or as a loop: into an orbit that comes back after whole years of the
// planet, with a push at its far end.
using LegKind = unsigned char;
constexpr LegKind kArc = 0, kLoop = 1;                     // 2 and more: arcs with whole turns

struct TimetableTrip {
    int from = 0, to = 0;                                  // planets
    std::vector<int> passes;                               // planets that may give a slingshot
    std::function<bool(int planet, int next)> follows;     // may the flight go from this one to that one?
    int least = 0, most = 0;                               // slingshots
    // How many ways there are from the start (to the target) to the space of its planet (from it): 1, or for a moon more, that go
    // by way of the planet and count as one of the slingshots.
    int ways[2] = { 1, 1 };
    double lateStart = 0;                                  // so much after leaveTo the start's planet may still be left (a way that takes long)
    double leaveFrom = 0, leaveTo = 0, latest = 0, longest = 0;   // departure window, last arrival, longest flight, s
    double fuel = 0;                                       // Mm/s
    bool leastFuel = false;                                // the best is what takes the least, not what arrives first
    double muSun = 0;
    double3 pole{};
    std::function<void(int planet, double t, double3& r, double3& v)> at;
    std::function<double(int planet)> gm, lowest, period;
    // Of a leg between them: how long it can take, s. False if there is none of this kind.
    std::function<bool(int planet, int next, LegKind kind, double& least, double& most)> times;
    // The burn at the start or the target for a flight that leaves its planet with w (target: comes to it with -w) at t, Mm/s, with
    // the pushes on that way, and how long the way takes.
    std::function<double(bool target, double t, double3 w, int way, double& time)> burn;
    // From the start's planet out and back to it in the time T, with a push at the far end (its size, or below 0 if there is no
    // such flight): the speeds out and in.
    std::function<double(double t, double T, double3& out, double3& in)> loop;
};
struct TimetableRoute {
    std::vector<int> planets;                              // from the start's to the target's, and when it is at each
    std::vector<double> t;
    std::vector<LegKind> kinds;                            // of the legs
    int ways[2] = { 0, 0 };                                // at the start and at the target, 0 being the first one
    double over = 0;                                       // Mm/s over the fuel, as far as the timetable can tell
};
// The best drafts, the earliest arrival first (what is over the fuel counts as later): at most `count`, which are some weeks
// apart. More than `each` of one order only if there is room left.
std::vector<TimetableRoute> timetableRoutes(const TimetableTrip& trip, int count, int each);

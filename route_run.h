#pragma once
// The general search (Target::TRIP), from a trip to a checked route saved for the viewer.
#include "route_trip.h"

// ephPath: the bodies over the trip's span. Saves route.bin, route_swarm.bin, route_info.txt (for the viewer) and
// route_summary.txt in dir. False, with a message, if no route was found or none passed its check.
bool searchTrip(const RunSettings& s, const TripRequest& request, const std::string& ephPath, const BodySet& bodies, const std::string& dir);

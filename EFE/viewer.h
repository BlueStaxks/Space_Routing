#pragma once
// Shows a saved film in a window: play, pause, rewind, change the speed, move the camera. Nothing is simulated here.
#include "camera.h"

struct ViewSettings {
    Camera camera;
    double speed = 5;             // M of film time per second
    double lightBack = 200;       // how far back light is followed through the film, M (as far as the graphics memory goes)
    int windowWidth = 1600, windowHeight = 900;
    bool fullscreen = false;
    StarField stars, otherSide{ 300000, 2, 0.6, { 1, -0.5, 0.2 } };              // other stars in the other universe behind a wormhole
    std::string sky;              // a picture of the whole sky (.hdr) as background instead of the made-up stars. Only looks: see SkyPicture
    double skyTurn = 0, skyBrightness = 1;
    int videoFps = 30;
};

// The moment to start at: when the first light of the run reaches the camera.
double viewStart(const FilmReader& film, const Camera& camera);
double viewEnd(const FilmReader& film, const Camera& camera);
// The first name of the form <start>_000<end>, <start>_001<end> ... that is not taken.
std::string freeName(const std::string& start, const char* end);

void showFilm(const std::string& path, const ViewSettings& settings);
// The whole film as an MP4 video, at the size, speed and place of the camera in the settings. goOn (if given) hears how much is
// done, from 0 to 1; once it says no, the video ends there.
void filmToVideo(const std::string& film, const std::string& video, const ViewSettings& settings, const std::function<bool(double done)>& goOn = nullptr);

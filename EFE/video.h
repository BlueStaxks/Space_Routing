#pragma once
// Writes an MP4 video (H.264) with the encoder that comes with Windows. What goes wrong is thrown as a std::runtime_error.
#include <string>
#include <vector>

class VideoWriter {
public:
    VideoWriter(const std::string& path, int width, int height, int framesPerSecond);      // width and height: even numbers
    ~VideoWriter();
    VideoWriter(const VideoWriter&) = delete;
    VideoWriter& operator=(const VideoWriter&) = delete;
    void add(const std::vector<unsigned char>& rgba);                                      // rows from the top down
    void finish();                                                                         // without this there is no video
private:
    struct Inside;
    Inside* in;
};

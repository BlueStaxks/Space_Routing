#include "video.h"
#include <cstdio>
#include <stdexcept>
#define NOMINMAX
#include <windows.h>
#include <mfapi.h>
#include <mfidl.h>
#include <mfreadwrite.h>
#include <wrl/client.h>
#pragma comment(lib, "mfplat.lib")
#pragma comment(lib, "mfreadwrite.lib")
#pragma comment(lib, "mfuuid.lib")
#pragma comment(lib, "ole32.lib")
using Microsoft::WRL::ComPtr;

static void need(HRESULT r, const char* what) {
    if (SUCCEEDED(r)) return;
    char text[128];
    snprintf(text, sizeof text, "The video could not be written (%s, error %08lx). Is the disk full, or the file open in another program?", what, (unsigned long)r);
    throw std::runtime_error(text);
}

struct VideoWriter::Inside {
    ComPtr<IMFSinkWriter> writer;
    DWORD stream = 0;
    int width, height;
    LONGLONG length, at = 0;               // in units of 100 ns
};

VideoWriter::VideoWriter(const std::string& path, int width, int height, int fps) : in(new Inside) {
    // The encoder takes 36864 squares of 16 x 16 points. (Asked before the file is made: else an empty one stays.)
    if (((width + 15) / 16) * ((height + 15) / 16) > 36864) throw std::runtime_error("A video can have 4096 x 2304 points at most: make camera.width and camera.height smaller.");
    in->width = width;
    in->height = height;
    in->length = 10000000 / fps;
    CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    need(MFStartup(MF_VERSION), "start");
    std::wstring wide(MultiByteToWideChar(CP_ACP, 0, path.c_str(), -1, nullptr, 0), L'\0');
    MultiByteToWideChar(CP_ACP, 0, path.c_str(), -1, wide.data(), (int)wide.size());
    need(MFCreateSinkWriterFromURL(wide.c_str(), nullptr, nullptr, &in->writer), "file");

    const auto type = [&](const GUID& format) {
        ComPtr<IMFMediaType> t;
        need(MFCreateMediaType(&t), "type");
        t->SetGUID(MF_MT_MAJOR_TYPE, MFMediaType_Video);
        t->SetGUID(MF_MT_SUBTYPE, format);
        t->SetUINT32(MF_MT_INTERLACE_MODE, MFVideoInterlace_Progressive);
        MFSetAttributeSize(t.Get(), MF_MT_FRAME_SIZE, width, height);
        MFSetAttributeRatio(t.Get(), MF_MT_FRAME_RATE, fps, 1);
        MFSetAttributeRatio(t.Get(), MF_MT_PIXEL_ASPECT_RATIO, 1, 1);
        return t;
    };
    const ComPtr<IMFMediaType> out = type(MFVideoFormat_H264), from = type(MFVideoFormat_RGB32);
    out->SetUINT32(MF_MT_AVG_BITRATE, (UINT32)(0.25 * width * height * fps));       // points of light need many bits
    from->SetUINT32(MF_MT_DEFAULT_STRIDE, (UINT32)(4 * width));
    need(in->writer->AddStream(out.Get(), &in->stream), "encoder");
    need(in->writer->SetInputMediaType(in->stream, from.Get(), nullptr), "input");
    need(in->writer->BeginWriting(), "begin");
}

void VideoWriter::add(const std::vector<unsigned char>& rgba) {
    const DWORD bytes = 4 * in->width * in->height;
    ComPtr<IMFMediaBuffer> buffer;
    need(MFCreateMemoryBuffer(bytes, &buffer), "memory");
    BYTE* p = nullptr;
    need(buffer->Lock(&p, nullptr, nullptr), "memory");
    for (DWORD n = 0; n < bytes; n += 4) { p[n] = rgba[n + 2]; p[n + 1] = rgba[n + 1]; p[n + 2] = rgba[n]; p[n + 3] = 255; }
    buffer->Unlock();
    buffer->SetCurrentLength(bytes);
    ComPtr<IMFSample> sample;
    need(MFCreateSample(&sample), "sample");
    sample->AddBuffer(buffer.Get());
    sample->SetSampleTime(in->at);
    sample->SetSampleDuration(in->length);
    need(in->writer->WriteSample(in->stream, sample.Get()), "picture");
    in->at += in->length;
}

void VideoWriter::finish() { need(in->writer->Finalize(), "end"); }

VideoWriter::~VideoWriter() {
    in->writer.Reset();
    MFShutdown();
    delete in;
}

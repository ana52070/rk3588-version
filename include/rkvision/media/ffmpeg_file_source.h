#pragma once

#include <memory>
#include <string>

#include "rkvision/common/video_types.h"

namespace rkvision {

class FfmpegFileSource
{
public:

    FfmpegFileSource();

    ~FfmpegFileSource();


    bool open(
        const std::string& filename
    );


    bool read(
        EncodedPacket& packet
    );


    void close();


    int width() const;

    int height() const;


    VideoCodec codec() const;


private:

    struct Impl;

    std::unique_ptr<Impl> impl_;
};

}
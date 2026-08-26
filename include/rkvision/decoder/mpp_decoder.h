#pragma once

#include <memory>

#include "rkvision/common/image_types.h"
#include "rkvision/common/video_types.h"

namespace rkvision {

class MppDecoder
{
public:
    MppDecoder();
    ~MppDecoder();

    MppDecoder(const MppDecoder&) = delete;
    MppDecoder& operator=(const MppDecoder&) = delete;

    // 初始化 MPP 解码器。
    bool open(VideoCodec codec);

    // 向 MPP 提交一包 H264/H265 压缩数据。
    bool send(const EncodedPacket& packet);

    // 尝试取出一帧已经解码的图像。
    // 当前没有输出帧时返回 false。
    bool receive(DmaFrame& frame);

    // 释放所有 MPP 资源。
    void close();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace rkvision
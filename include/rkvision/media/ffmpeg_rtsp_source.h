#pragma once

#include <memory>
#include <string>

#include "rkvision/common/video_types.h"

namespace rkvision {

/*
 * RTSP 视频源。
 *
 * 职责只有三个：
 * 1. 使用 FFmpeg 连接 RTSP。
 * 2. 找到 H264/H265 视频流。
 * 3. 读取压缩数据并转换为 EncodedPacket。
 *
 * 这里故意不暴露 AVFormatContext、AVPacket 等 FFmpeg 类型，
 * 这样工程中的其他模块不需要依赖 FFmpeg。
 */
class FfmpegRtspSource
{
public:
    FfmpegRtspSource();
    ~FfmpegRtspSource();

    // 禁止复制。FFmpeg 上下文属于独占资源。
    FfmpegRtspSource(const FfmpegRtspSource&) = delete;
    FfmpegRtspSource& operator=(const FfmpegRtspSource&) = delete;

    // 打开 RTSP 地址并寻找视频流。
    bool open(const std::string& url);

    // 读取一个视频压缩包。成功返回 true。
    bool read(EncodedPacket& packet);

    // 关闭 RTSP 并释放资源。
    void close();

    // 当前视频编码类型。
    VideoCodec codec() const;

private:
    /*
     * PImpl：真正的 FFmpeg 数据全部放在 cpp 中。
     * 头文件完全不知道 AVFormatContext 是什么。
     */
    struct Impl;
    std::unique_ptr<Impl> impl_;


    /*
    ffmpeg_rtsp_source.h
        ↓
    只暴露我们的 C++ 接口
            ↓
    不知道 FFmpeg 内部类型

    ffmpeg_rtsp_source.cpp
            ↓
    AVFormatContext
    AVPacket
    AVStream
    AVCodecParameters
    */
};

} // namespace rkvision
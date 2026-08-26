#include "rkvision/media/ffmpeg_rtsp_source.h"

#include <iostream>
#include <vector>

extern "C" {
#include <libavcodec/codec_id.h>
#include <libavformat/avformat.h>
#include <libavutil/error.h>
}

namespace rkvision {

/*
 * FFmpeg 的具体对象全部藏在 Impl 中。
 * 这样公共头文件不会受到 FFmpeg 头文件污染。
 */
struct FfmpegRtspSource::Impl
{
    AVFormatContext* format_ctx = nullptr;
    AVPacket* packet = nullptr;

    int video_stream_index = -1;
    VideoCodec codec = VideoCodec::Unknown;

    std::vector<uint8_t> codec_config;
    bool codec_config_pending = false;
};


/* 把 FFmpeg 的错误码转换成人类可读的字符串。 */
static std::string ffmpegErrorString(int error)
{
    char buffer[AV_ERROR_MAX_STRING_SIZE] = {0};
    av_strerror(error, buffer, sizeof(buffer));
    return buffer;
}


FfmpegRtspSource::FfmpegRtspSource()
    : impl_(std::make_unique<Impl>())
{
}


FfmpegRtspSource::~FfmpegRtspSource()
{
    close();
}


bool FfmpegRtspSource::open(const std::string& url)
{
    close();

    /*
     * 初始化 FFmpeg 网络模块。
     * RTSP、HTTP 等网络协议会使用它。
     */
    avformat_network_init();

    AVDictionary* options = nullptr;

    /*
     * RTSP 强制使用 TCP。
     *
     * UDP 延迟可能稍低，但开发阶段 TCP 更容易排查：
     * 不容易因为局域网丢包导致码流损坏。
     */
    av_dict_set(&options, "rtsp_transport", "tcp", 0);

    int ret = avformat_open_input(
        &impl_->format_ctx,
        url.c_str(),
        nullptr,
        &options
    );

    av_dict_free(&options);

    if (ret < 0) {
        std::cerr << "[FFmpeg] open RTSP failed: "
                  << ffmpegErrorString(ret) << '\n';
        close();
        return false;
    }

    /*
     * 读取媒体流信息，例如：
     * 视频流数量、编码格式、分辨率、time_base 等。
     */
    ret = avformat_find_stream_info(impl_->format_ctx, nullptr);

    if (ret < 0) {
        std::cerr << "[FFmpeg] find stream info failed: "
                  << ffmpegErrorString(ret) << '\n';
        close();
        return false;
    }

    /*
     * 从所有 stream 中寻找最合适的视频流。
     *
     * RTSP 中可能同时存在：
     * stream 0 = video
     * stream 1 = audio
     */
    impl_->video_stream_index = av_find_best_stream(
        impl_->format_ctx,
        AVMEDIA_TYPE_VIDEO,
        -1,
        -1,
        nullptr,
        0
    );

    if (impl_->video_stream_index < 0) {
        std::cerr << "[FFmpeg] no video stream found\n";
        close();
        return false;
    }

    AVStream* stream =
        impl_->format_ctx->streams[impl_->video_stream_index];

    AVCodecParameters* codecpar = stream->codecpar;

    /*
     * FFmpeg 使用 AVCodecID。
     * 我们转换成工程自己的 VideoCodec，
     * 从此以后其他模块不需要认识 AV_CODEC_ID_H264。
     */
    switch (codecpar->codec_id) {
    case AV_CODEC_ID_H264:
        impl_->codec = VideoCodec::H264;
        break;

    case AV_CODEC_ID_HEVC:
        impl_->codec = VideoCodec::H265;
        break;

    default:
        std::cerr << "[FFmpeg] unsupported video codec: "
                  << codecpar->codec_id << '\n';
        close();
        return false;
    }

    /*
     * FFmpeg 会把部分 RTSP/SDP 提供的 SPS/PPS 或 VPS/SPS/PPS 放在
     * codecpar->extradata 中，而不是放进后续 AVPacket 的 data。
     * 保存一份独立副本，并在首个视频包上向下游传递一次。
     */
    impl_->codec_config.clear();
    impl_->codec_config_pending = false;

    if (codecpar->extradata && codecpar->extradata_size > 0) {
        impl_->codec_config.assign(
            codecpar->extradata,
            codecpar->extradata + codecpar->extradata_size
        );
        impl_->codec_config_pending = true;

        std::cout << "[FFmpeg] codec config: "
                  << impl_->codec_config.size()
                  << " bytes\n";
    }

    impl_->packet = av_packet_alloc();

    if (!impl_->packet) {
        std::cerr << "[FFmpeg] av_packet_alloc failed\n";
        close();
        return false;
    }

    std::cout << "[FFmpeg] RTSP opened successfully\n";
    std::cout << "[FFmpeg] video stream index: "
              << impl_->video_stream_index << '\n';
    std::cout << "[FFmpeg] resolution: "
              << codecpar->width << "x" << codecpar->height << '\n';

    if (impl_->codec == VideoCodec::H264)
        std::cout << "[FFmpeg] codec: H264\n";
    else
        std::cout << "[FFmpeg] codec: H265\n";

    return true;
}


bool FfmpegRtspSource::read(EncodedPacket& output)
{
    if (!impl_->format_ctx || !impl_->packet)
        return false;

    // output 可能由调用方复用，避免上一包的配置数据残留。
    output.codec_config.clear();

    while (true) {
        /*
         * av_read_frame() 名字虽然叫 frame，
         * 实际这里拿到的是压缩 AVPacket，
         * 并没有进行 H264/H265 软件解码。
         */
        int ret = av_read_frame(
            impl_->format_ctx,
            impl_->packet
        );

        if (ret < 0) {
            std::cerr << "[FFmpeg] read packet failed: "
                      << ffmpegErrorString(ret) << '\n';
            return false;
        }

        /*
         * RTSP 可能包含音频。
         * 我们现在只处理视频，所以其他 stream 直接跳过。
         */
        if (impl_->packet->stream_index != impl_->video_stream_index) {
            av_packet_unref(impl_->packet);
            continue;
        }

        output.codec = impl_->codec;

        /*
         * 第一版先把 AVPacket 数据复制进 vector。
         * 优点是生命周期简单：
         * av_packet_unref 后 output.data 仍然有效。
         */
        output.data.assign(
            impl_->packet->data,
            impl_->packet->data + impl_->packet->size
        );

        if (impl_->codec_config_pending) {
            output.codec_config = impl_->codec_config;
            impl_->codec_config_pending = false;
        }

        output.pts =
            impl_->packet->pts == AV_NOPTS_VALUE
            ? -1
            : impl_->packet->pts;

        output.dts =
            impl_->packet->dts == AV_NOPTS_VALUE
            ? -1
            : impl_->packet->dts;

        output.key_frame =
            (impl_->packet->flags & AV_PKT_FLAG_KEY) != 0;

        output.eos = false;

        /*
         * output 已经拥有自己的数据副本，
         * 所以这里可以安全释放 AVPacket 当前引用。
         */
        av_packet_unref(impl_->packet);

        return true;
    }
}


void FfmpegRtspSource::close()
{
    if (!impl_)
        return;

    if (impl_->packet) {
        av_packet_free(&impl_->packet);
    }

    if (impl_->format_ctx) {
        avformat_close_input(&impl_->format_ctx);
    }

    impl_->video_stream_index = -1;
    impl_->codec = VideoCodec::Unknown;
    impl_->codec_config.clear();
    impl_->codec_config_pending = false;
}


VideoCodec FfmpegRtspSource::codec() const
{
    return impl_->codec;
}


} // namespace rkvision
#pragma once


/*
FFmpeg世界

AVPacket
AVFormatContext
AVStream
...

      ↓

FfmpegRtspSource

      ↓

==========================
我们自己的世界
==========================

EncodedPacket

      ↓

MppDecoder
*/




/*
 * <cstdint>
 * 这个头文件提供了固定宽度的整数类型，例如：int8_t、uint8_t、int16_t
 * 为什么不直接使用：、int、long呢？
 * 因为 int / long 在不同平台上的长度可能存在差异。
 * 而：int64_t，明确保证是 64 bit。
 * 视频里的 PTS / DTS 通常可能非常大，
 * 所以这里使用 int64_t。
 */
#include <cstdint>

/*
 * std::vector是 C++ 标准库里的动态数组。
 * 这里主要用于保存：H264、H265
 * 压缩码流数据。
 * 例如 FFmpeg 从 RTSP 收到一个视频 packet：
 * 00 00 00 01 65 ...
 * 我们可以把这些二进制字节复制进：
 * std::vector<uint8_t>
 * uint8_t：
 * 一个元素就是一个字节。
 */
#include <vector>


/*
 * 我们自己的命名空间。
 * namespace 的作用是避免名字冲突。
 * 比如：
 * OpenCV 可能有 Frame
 * FFmpeg 可能也有 Frame
 * 其他库也可能有 Frame
 * 所以我们自己的所有类型都放到：
 * rkvision里面。
 * 使用的时候：
 * rkvision::EncodedPacket packet;
 * 而不是：EncodedPacket packet;
 * 这样大型项目会更加清楚。
 */
namespace rkvision {


/*
 * enum class
 * 这是 C++11 之后推荐使用的强类型枚举。
 * VideoCodec 用来表示：
 * 当前压缩视频是什么编码格式。
 * 目前支持：H264、H265
 * 以后如果需要：
 * MJPEG
 * AV1
 * VP9
 * 都可以继续加。
 */
enum class VideoCodec
{
    /*
     * Unknown 表示：
     * 当前不知道是什么编码格式。
     * 把 Unknown 放在第一位非常有意义。
     * 因为如果对象刚创建，还没有初始化，
     * 我们希望它处于一个明确的“未知状态”，
     * 而不是默认误认为 H264。
     */
    Unknown,

    /*
     * H.264 / AVC
     * 常见摄像头和 RTSP 使用的编码格式。
     * 后面 MPP Decoder 会根据这个值决定：
     * MPP_VIDEO_CodingAVC
     */
    H264,

    /*
     * H.265 / HEVC
     * RK3588 很常见。
     * 后面 MPP Decoder 通常映射到：
     * MPP_VIDEO_CodingHEVC
     */
    H265
};


/*
 * EncodedPacket
 * 这是非常重要的一个结构体。
 * 它表示：“一块还没有被解码的压缩视频数据”
 * 整条链路中：
 * Camera
 *   ↓
 * RTSP
 *   ↓
 * FFmpeg
 *   ↓
 * EncodedPacket        ← 就是这里
 *   ↓
 * MPP Decoder
 *   ↓
 * NV12
 * 所以它存在于： FFmpeg和MPP之间。
 */
struct EncodedPacket
{
    /*
     * 当前 packet 的编码格式。
     * 默认值：VideoCodec::Unknown
     * 例如：
     * packet.codec = VideoCodec::H264;
     * 或：
     * packet.codec = VideoCodec::H265;
     * 为什么每一个 packet 都带 codec？
     * 严格来说，如果一个 RTSP session 一直只有一种编码，
     * 确实可以只在 FfmpegRtspSource 对象里保存一次。
     * 但是 packet 自己携带 codec，
     * 会让模块之间更加独立。
     * MppDecoder 收到 packet 时，
     * 不需要知道 packet 来自哪个 source。
     */
    VideoCodec codec = VideoCodec::Unknown;


    /*
     * 编码器初始化配置，例如 H264 的 SPS/PPS、H265 的 VPS/SPS/PPS。
     *
     * FFmpeg 可能把这部分数据放在 AVCodecParameters::extradata，
     * 而不是每个 AVPacket 的 data 中。这里把它作为可选的媒体元数据
     * 传递给下游解码器；为空表示当前源没有独立的 codec config，
     * 解码器继续按原有方式处理码流内自带的参数集。
     */
    std::vector<uint8_t> codec_config;


    /*
     * 真正的 H264/H265 压缩数据。
     * std::vector<uint8_t> 可以理解成：一个动态大小的 byte 数组。
     * 例如：packet.data.size()可能是：1480、5230、90000字节。
     *
     * FFmpeg 的 AVPacket 原本大概是：
     * AVPacket
     * ├── data
     * ├── size
     * ├── pts
     * ├── dts
     * └── flags
     *
     * 我们不希望整个项目都依赖 AVPacket。
     * 所以 FFmpeg 模块内部读取 AVPacket 后，
     * 转换成我们自己的：EncodedPacket
     * 第一版：
     * AVPacket.data
     *      ↓ memcpy
     * std::vector<uint8_t>
     *
     * 这个方案不是最高性能，
     * 但非常安全、非常清楚。
     *
     * 等整个工程跑通以后，
     * 再考虑减少一次拷贝。
     */
    std::vector<uint8_t> data;


    /*
     * PTS
     * Presentation Timestamp
     * 中文一般叫：显示时间戳 它表示：“这一帧应该什么时候被显示”
     * 举个简单例子。
     * 假设视频：30 FPS
     * 那理论上：
     * Frame 0   0 ms
     * Frame 1   33.3 ms
     * Frame 2   66.6 ms
     * Frame 3   100 ms
     *
     * PTS 就是类似这种“播放时间信息”。
     * 注意：PTS 本身不一定直接就是毫秒。
     * FFmpeg 中 PTS 必须结合：
     * AVStream::time_base
     * 才能转换为真实时间。
     * 这里先原样保存。
     * 后面需要的时候，
     * 我们再统一定义时间单位。
     */
    int64_t pts = 0;


    /*
     * DTS
     * Decode Timestamp
     * 中文一般叫：解码时间戳
     * 为什么既有 PTS 又有 DTS？
     * 因为：
     * 解码顺序和 显示顺序不一定一样。
     * 特别是视频里有 B 帧的时候。

     * 举个概念例子：显示顺序：I B B P
     * 但是解码 P 帧的时候，
     * B 帧可能需要参考未来的 P 帧。
     * 所以实际解码顺序可能不同。
     * PTS：什么时候显示
     * DTS：什么时候解码
     * RK3588 实时检测项目第一版里，
     * DTS 可能暂时用不到，
     * 但建议保留。
     */
    int64_t dts = 0;


    /*
     * 是否是关键帧。
     * true：关键帧
     * false：普通帧
     * H264/H265 中常见的关键帧概念包括：IDR Frame
     * 为什么需要知道关键帧？
     * 后面做：
     * RTSP 断线重连
     * Decoder reset
     * 丢帧恢复
     * 录像
     *
     * 都可能需要等待关键帧。
     * 例如：RTSP 断开之后重新连接。
     * 如果从一个普通 P 帧开始解码：P 帧依赖前面的参考帧，可能无法正常解码。
     * 这时候就可能需要：
     * 一直丢 packet
     * ↓
     * 找到 key frame
     * ↓
     * 重新开始解码
     */
    bool key_frame = false;


    /*
     * EOS
     * End Of Stream
     * 是否表示：“码流已经结束”
     *
     * RTSP 实时流正常情况下不会结束，
     * 但是如果：
     * 文件读取结束
     * 程序退出
     * decoder flush
     *
     * 都可能需要一个 EOS 标志。
     * 后面可以通过：packet.eos = true;
     * 告诉 MPP：
     * 后面没有数据了，
     * 请把内部剩余的帧吐出来。
     */
    bool eos = false;
};


} // namespace rkvision
#include "rkvision/decoder/mpp_decoder.h"

#include <iostream>

extern "C" {
#include <rockchip/rk_mpi.h>
}

namespace rkvision {

class MppFrameLease final : public BufferLease
{
public:
    explicit MppFrameLease(MppFrame frame)
        : frame_(frame)
    {
    }

    ~MppFrameLease() override
    {
        if (frame_)
            mpp_frame_deinit(&frame_);
    }

    MppFrameLease(const MppFrameLease&) = delete;
    MppFrameLease& operator=(const MppFrameLease&) = delete;

private:
    MppFrame frame_ = nullptr;
};


struct MppDecoder::Impl
{
    MppCtx ctx = nullptr;
    MppApi* mpi = nullptr;
    MppCodingType coding_type = MPP_VIDEO_CodingUnused;
    bool opened = false;
    bool codec_config_sent = false;
};


MppDecoder::MppDecoder()
    : impl_(std::make_unique<Impl>())
{
}


MppDecoder::~MppDecoder()
{
    close();
}


bool MppDecoder::open(VideoCodec codec)
{
    close();

    // 把我们自己的编码枚举转换成 MPP 的编码类型。
    switch (codec) {
    case VideoCodec::H264:
        impl_->coding_type = MPP_VIDEO_CodingAVC;
        break;

    case VideoCodec::H265:
        impl_->coding_type = MPP_VIDEO_CodingHEVC;
        break;

    default:
        std::cerr << "[MPP] unsupported codec\n";
        return false;
    }

    // 创建一个 MPP 上下文，同时得到对应的 API 函数表。
    MPP_RET ret = mpp_create(&impl_->ctx, &impl_->mpi);

    if (ret != MPP_OK) {
        std::cerr << "[MPP] mpp_create failed, ret=" << ret << '\n';
        close();
        return false;
    }

    /*
     * 开启 split parser。
     * 我们当前传入的是 H264 Annex-B 字节流，MPP 内部负责按 NAL/帧解析。
     *
     * 后续如果确认 FFmpeg 每个 packet 都是完整 access unit，
     * 可以再评估是否关闭，以减少内部解析工作。
     */
    RK_U32 need_split = 1;

    ret = impl_->mpi->control(
        impl_->ctx,
        MPP_DEC_SET_PARSER_SPLIT_MODE,
        &need_split
    );

    if (ret != MPP_OK) {
        std::cerr << "[MPP] set split mode failed, ret=" << ret << '\n';
        close();
        return false;
    }

    // 初始化为解码器，并指定 H264/H265。
    ret = mpp_init(
        impl_->ctx,
        MPP_CTX_DEC,
        impl_->coding_type
    );

    if (ret != MPP_OK) {
        std::cerr << "[MPP] mpp_init failed, ret=" << ret << '\n';
        close();
        return false;
    }

    impl_->opened = true;

    std::cout << "[MPP] decoder opened successfully\n";

    return true;
}


bool MppDecoder::send(const EncodedPacket& packet)
{
    if (!impl_->opened || packet.data.empty())
        return false;

    /*
     * codec_config 是 FFmpeg 从 SDP/容器参数中提取出的初始化数据。
     * MPP 要求这类数据通过 EXTRA_DATA packet 提交，而不是混入普通
     * 视频 packet。只要提交成功一次，后续重试同一个视频 packet 时
     * 不再重复提交；如果 MPP 输入队列暂时繁忙，则保留“未提交”状态
     * 让调用方下次重试。
     */
    if (!packet.codec_config.empty() && !impl_->codec_config_sent) {
        MppPacket config_packet = nullptr;

        MPP_RET config_ret = mpp_packet_init(
            &config_packet,
            const_cast<uint8_t*>(packet.codec_config.data()),
            packet.codec_config.size()
        );

        if (config_ret != MPP_OK) {
            std::cerr << "[MPP] codec config packet init failed, ret="
                      << config_ret << '\n';
            return false;
        }

        config_ret = mpp_packet_set_extra_data(config_packet);

        if (config_ret != MPP_OK) {
            std::cerr << "[MPP] set codec extra data failed, ret="
                      << config_ret << '\n';
            mpp_packet_deinit(&config_packet);
            return false;
        }

        config_ret = impl_->mpi->decode_put_packet(
            impl_->ctx,
            config_packet
        );

        mpp_packet_deinit(&config_packet);

        if (config_ret != MPP_OK)
            return false;

        impl_->codec_config_sent = true;

        std::cout << "[MPP] codec extra data submitted: "
                  << packet.codec_config.size()
                  << " bytes\n";
    }

    MppPacket mpp_packet = nullptr;

    /*
     * 这里暂时让 MppPacket 直接引用 vector 的内存。
     * send() 返回前不会销毁 EncodedPacket，因此当前版本生命周期是安全的。
     */
    MPP_RET ret = mpp_packet_init(
        &mpp_packet,
        const_cast<uint8_t*>(packet.data.data()),
        packet.data.size()
    );

    if (ret != MPP_OK) {
        std::cerr << "[MPP] mpp_packet_init failed, ret=" << ret << '\n';
        return false;
    }

    mpp_packet_set_pts(mpp_packet, packet.pts);

    if (packet.eos)
        mpp_packet_set_eos(mpp_packet);

    ret = impl_->mpi->decode_put_packet(
        impl_->ctx,
        mpp_packet
    );

    mpp_packet_deinit(&mpp_packet);

    if (ret == MPP_OK)
        return true;

    /*
    * MPP 的输入队列暂时忙时，调用方应该先取输出帧，
    * 稍后再重试当前 packet。
    *
    * 这里不打印 error，避免实时运行时刷屏。
    */
    return false;
}


bool MppDecoder::receive(DmaFrame& output)
{
    if (!impl_->opened)
        return false;

    MppFrame frame = nullptr;

    MPP_RET ret = impl_->mpi->decode_get_frame(
        impl_->ctx,
        &frame
    );

    if (ret != MPP_OK) {
        std::cerr << "[MPP] decode_get_frame failed, ret=" << ret << '\n';
        return false;
    }

    // 当前没有可输出的解码帧，这不是错误。
    if (!frame)
        return false;

    /*
     * 第一次解析 SPS/PPS 后，MPP 可能先返回 info_change。
     * 这表示分辨率、stride、buffer size 等信息已经确定。
     */
    if (mpp_frame_get_info_change(frame)) {
        int width = mpp_frame_get_width(frame);
        int height = mpp_frame_get_height(frame);
        int hor_stride = mpp_frame_get_hor_stride(frame);
        int ver_stride = mpp_frame_get_ver_stride(frame);
        size_t buf_size = mpp_frame_get_buf_size(frame);

        std::cout
            << "[MPP] info change: "
            << width << "x" << height
            << ", stride=" << hor_stride << "x" << ver_stride
            << ", buffer=" << buf_size
            << '\n';

        /*
         * 告诉 MPP：应用已经处理完 info_change，
         * 可以继续正常输出解码帧。
         *
         * 第一版使用 MPP 内部默认 buffer 管理。
         */
        impl_->mpi->control(
            impl_->ctx,
            MPP_DEC_SET_INFO_CHANGE_READY,
            nullptr
        );


        return false;
    }

    MppBuffer buffer = mpp_frame_get_buffer(frame);

    if (!buffer) {
        std::cerr << "[MPP] frame has no buffer\n";

        return false;
    }

    output.width = mpp_frame_get_width(frame);
    output.height = mpp_frame_get_height(frame);
    output.hor_stride = mpp_frame_get_hor_stride(frame);
    output.ver_stride = mpp_frame_get_ver_stride(frame);
    output.format = PixelFormat::NV12;
    output.pts = mpp_frame_get_pts(frame);
    output.dma_fd = mpp_buffer_get_fd(buffer);
    output.buffer_size = mpp_buffer_get_size(buffer);

    /*
    * 把 MppFrame 生命周期交给 DmaFrame。
    * 从这一刻开始，receive() 不再手动 deinit frame。
    */
    output.owner = std::make_shared<MppFrameLease>(frame);

    return true;
}


void MppDecoder::close()
{
    if (!impl_)
        return;

    if (impl_->ctx) {
        mpp_destroy(impl_->ctx);
        impl_->ctx = nullptr;
        impl_->mpi = nullptr;
    }

    impl_->opened = false;
    impl_->coding_type = MPP_VIDEO_CodingUnused;
    impl_->codec_config_sent = false;
}

} // namespace rkvision
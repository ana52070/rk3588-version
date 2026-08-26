#include "rkvision/media/ffmpeg_file_source.h"

#include <iostream>

extern "C" {

#include <libavformat/avformat.h>
#include <libavcodec/packet.h>
#include <libavcodec/bsf.h>

}


namespace rkvision {


struct FfmpegFileSource::Impl
{
    AVFormatContext* format_ctx = nullptr;

    int video_stream_index = -1;

    AVStream* video_stream = nullptr;

    VideoCodec codec = VideoCodec::Unknown;

    int width = 0;
    int height = 0;

    bool opened = false;

    AVBSFContext* bsf_ctx = nullptr;
};



FfmpegFileSource::FfmpegFileSource()
    : impl_(std::make_unique<Impl>())
{

}



FfmpegFileSource::~FfmpegFileSource()
{
    close();
}



bool FfmpegFileSource::open(
    const std::string& filename)
{
    close();


    AVFormatContext* ctx = nullptr;


    int ret =
        avformat_open_input(
            &ctx,
            filename.c_str(),
            nullptr,
            nullptr
        );


    if (ret < 0)
    {
        std::cerr
            << "[FFmpeg] open file failed\n";

        return false;
    }


    impl_->format_ctx = ctx;



    ret =
        avformat_find_stream_info(
            ctx,
            nullptr
        );


    if (ret < 0)
    {
        std::cerr
            << "[FFmpeg] find stream info failed\n";

        close();

        return false;
    }



    for (unsigned int i = 0;
         i < ctx->nb_streams;
         i++)
    {
        if (ctx->streams[i]->codecpar->codec_type ==
            AVMEDIA_TYPE_VIDEO)
        {
            impl_->video_stream_index =
                static_cast<int>(i);

            break;
        }
    }


    if (impl_->video_stream_index < 0)
    {
        std::cerr
            << "[FFmpeg] no video stream\n";

        close();

        return false;
    }



    impl_->video_stream =
        ctx->streams[
            impl_->video_stream_index
        ];


    auto codec_id =
        impl_->video_stream->codecpar->codec_id;



    switch(codec_id)
    {

    case AV_CODEC_ID_H264:

        impl_->codec =
            VideoCodec::H264;

        if (impl_->codec == VideoCodec::H264)
        {
            const AVBitStreamFilter* filter =
                av_bsf_get_by_name(
                    "h264_mp4toannexb"
                );


            if (!filter)
            {
                std::cerr
                    << "[FFmpeg] h264_mp4toannexb not found\n";

                close();

                return false;
            }


            int ret =
                av_bsf_alloc(
                    filter,
                    &impl_->bsf_ctx
                );


            if (ret < 0)
            {
                std::cerr
                    << "[FFmpeg] bsf alloc failed\n";

                close();

                return false;
            }


            ret =
                avcodec_parameters_copy(
                    impl_->bsf_ctx->par_in,
                    impl_->video_stream->codecpar
                );


            if (ret < 0)
            {
                std::cerr
                    << "[FFmpeg] bsf parameters copy failed\n";

                close();

                return false;
            }


            impl_->bsf_ctx->time_base_in =
                impl_->video_stream->time_base;


            ret =
                av_bsf_init(
                    impl_->bsf_ctx
                );


            if (ret < 0)
            {
                std::cerr
                    << "[FFmpeg] bsf init failed\n";

                close();

                return false;
            }


            std::cout
                << "[FFmpeg] h264_mp4toannexb enabled\n";
        }
        break;


    case AV_CODEC_ID_HEVC:

        impl_->codec =
            VideoCodec::H265;

        break;


    default:

        std::cerr
            << "[FFmpeg] unsupported codec\n";

        close();

        return false;

    }



    impl_->width =
        impl_->video_stream->codecpar->width;


    impl_->height =
        impl_->video_stream->codecpar->height;



    impl_->opened = true;



    std::cout
        << "[FFmpeg] file opened\n";

    std::cout
        << "[FFmpeg] resolution: "
        << impl_->width
        << "x"
        << impl_->height
        << "\n";


    return true;
}




bool FfmpegFileSource::read(
    EncodedPacket& packet)
{
    if (!impl_->opened)
        return false;



    AVPacket* av_packet =
        av_packet_alloc();



    while(true)
    {

        int ret =
            av_read_frame(
                impl_->format_ctx,
                av_packet
            );


        if (ret < 0)
        {
            av_packet_free(
                &av_packet
            );

            packet.eos = true;

            return false;
        }



        if (av_packet->stream_index ==
            impl_->video_stream_index)
        {
            break;
        }


        av_packet_unref(
            av_packet
        );

    }



    packet.codec =
        impl_->codec;


    if (impl_->bsf_ctx)
    {
        int ret =
            av_bsf_send_packet(
                impl_->bsf_ctx,
                av_packet
            );


        if (ret < 0)
        {
            av_packet_free(&av_packet);
            return false;
        }


        AVPacket* filtered =
            av_packet_alloc();


        ret =
            av_bsf_receive_packet(
                impl_->bsf_ctx,
                filtered
            );


        if (ret < 0)
        {
            av_packet_free(&filtered);
            av_packet_free(&av_packet);
            return false;
        }


        packet.data.assign(
            filtered->data,
            filtered->data + filtered->size
        );


        packet.pts = filtered->pts;
        packet.dts = filtered->dts;

        packet.key_frame =
            filtered->flags & AV_PKT_FLAG_KEY;


        av_packet_free(&filtered);
    }
    else
    {
        packet.data.assign(
            av_packet->data,
            av_packet->data + av_packet->size
        );
    }


    packet.pts =
        av_packet->pts;


    packet.dts =
        av_packet->dts;


    packet.key_frame =
        av_packet->flags &
        AV_PKT_FLAG_KEY;



    av_packet_free(
        &av_packet
    );


    return true;
}



void FfmpegFileSource::close()
{

    if (!impl_)
        return;


    if (impl_->format_ctx)
    {
        avformat_close_input(
            &impl_->format_ctx
        );
    }

    if (impl_->bsf_ctx)
    {
        av_bsf_free(
            &impl_->bsf_ctx
        );
    }


    impl_->opened = false;

}



int FfmpegFileSource::width() const
{
    return impl_->width;
}



int FfmpegFileSource::height() const
{
    return impl_->height;
}



VideoCodec FfmpegFileSource::codec() const
{
    return impl_->codec;
}


}
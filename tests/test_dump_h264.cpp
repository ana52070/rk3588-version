#include <fstream>
#include <iostream>

#include "rkvision/media/ffmpeg_rtsp_source.h"


/*
packet 0
████████

packet 1
████

packet 2
█████

    ↓ 直接一个接一个写

test.h264
█████████████████...
*/



using namespace rkvision;

int main()
{


    std::string rtsp_url = "rtsp://admin:asdqwe123@192.168.4.88/h264/0/main";


    std::string output_path = "test.h264";

    FfmpegRtspSource source;

    if (!source.open(rtsp_url)) {
        std::cerr << "Failed to open RTSP stream\n";
        return 1;
    }

    if (source.codec() != VideoCodec::H264) {
        std::cerr << "Current stream is not H264\n";
        return 1;
    }

    std::ofstream file(output_path, std::ios::binary);

    if (!file.is_open()) {
        std::cerr << "Failed to open output file: " << output_path << '\n';
        return 1;
    }

    constexpr int PACKET_COUNT = 250;

    std::cout << "\nDumping " << PACKET_COUNT << " H264 packets...\n\n";

    size_t total_bytes = 0;

    for (int i = 0; i < PACKET_COUNT; ++i) {
        EncodedPacket packet;

        if (!source.read(packet)) {
            std::cerr << "Failed to read packet\n";
            break;
        }

        if (packet.data.empty())
            continue;

        file.write(
            reinterpret_cast<const char*>(packet.data.data()),
            static_cast<std::streamsize>(packet.data.size())
        );

        total_bytes += packet.data.size();

        std::cout
            << "packet=" << i
            << " size=" << packet.data.size()
            << " key=" << packet.key_frame
            << '\n';
    }

    file.close();
    source.close();

    std::cout << "\nSaved: " << output_path << '\n';
    std::cout << "Total bytes: " << total_bytes << '\n';

    return 0;
}
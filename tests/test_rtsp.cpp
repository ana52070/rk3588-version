#include <iostream>

#include "rkvision/media/ffmpeg_rtsp_source.h"

using namespace rkvision;

int main()
{

    std::string rtsp_url = "rtsp://admin:asdqwe123@192.168.4.88/h264/0/main";


    FfmpegRtspSource source;

    if (!source.open(rtsp_url)) {
        std::cerr << "Failed to open RTSP stream\n";
        return 1;
    }

    std::cout << "\nStart reading packets...\n\n";

    for (int i = 0; i < 100; ++i) {
        EncodedPacket packet;

        if (!source.read(packet)) {
            std::cerr << "Failed to read packet\n";
            return 1;
        }

        std::cout
            << "packet=" << i
            << " size=" << packet.data.size()
            << " pts=" << packet.pts
            << " dts=" << packet.dts
            << " key=" << packet.key_frame
            << '\n';
    }

    source.close();

    std::cout << "\nRTSP test finished successfully\n";

    return 0;
}
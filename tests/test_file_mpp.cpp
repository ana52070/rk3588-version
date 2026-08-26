#include <chrono>
#include <iostream>
#include <thread>

#include "rkvision/media/ffmpeg_file_source.h"
#include "rkvision/decoder/mpp_decoder.h"

using namespace rkvision;


int main(int argc, char* argv[])
{
    if (argc != 2)
    {
        std::cerr
            << "Usage: ./test_file_mpp <video.mp4>\n";

        return 1;
    }


    const std::string filename = argv[1];


    FfmpegFileSource source;


    if (!source.open(filename))
    {
        std::cerr
            << "[TEST] open file failed\n";

        return 1;
    }


    std::cout
        << "[TEST] video info: "
        << source.width()
        << "x"
        << source.height()
        << "\n";


    MppDecoder decoder;


    if (!decoder.open(source.codec()))
    {
        std::cerr
            << "[TEST] open decoder failed\n";

        return 1;
    }


    int packet_count = 0;
    int frame_count = 0;



    while(true)
    {
        EncodedPacket packet;


        bool ret =
            source.read(packet);



        if (!ret)
        {
            if (packet.eos)
            {
                std::cout
                    << "[TEST] end of file\n";
            }

            break;
        }



        packet_count++;


        std::cout
            << "[TEST] packet "
            << packet_count
            << " size="
            << packet.data.size()
            << " key="
            << packet.key_frame
            << "\n";

        if(packet_count == 1)
        {
            printf(
                "first bytes: %02x %02x %02x %02x\n",
                packet.data[0],
                packet.data[1],
                packet.data[2],
                packet.data[3]
            );
        }

        /*
         * MPP 输入队列可能暂时满。
         * 所以失败后先取 frame，再重试。
         */
        while(!decoder.send(packet))
        {
            DmaFrame frame;


            while(decoder.receive(frame))
            {
                frame_count++;

                std::cout
                    << "[TEST] frame "
                    << frame_count
                    << " "
                    << frame.width
                    << "x"
                    << frame.height
                    << " fd="
                    << frame.dma_fd
                    << "\n";
            }


            std::this_thread::sleep_for(
                std::chrono::milliseconds(1)
            );
        }



        /*
         * 当前 packet 输入完成后，
         * 把已经解出来的 frame 全取走。
         */
        while(true)
        {
            DmaFrame frame;


            if(!decoder.receive(frame))
                break;


            frame_count++;


            std::cout
                << "[TEST] frame "
                << frame_count
                << " "
                << frame.width
                << "x"
                << frame.height
                << " fd="
                << frame.dma_fd
                << "\n";
        }


        /*
         * 测试阶段：
         * 解出10帧就停止。
         *
         * 不需要跑完整10分钟视频。
         */
        if(frame_count >= 10)
        {
            break;
        }
    }


    std::cout
        << "\n========== RESULT ==========\n";

    std::cout
        << "packets: "
        << packet_count
        << "\n";

    std::cout
        << "frames: "
        << frame_count
        << "\n";


    return 0;
}
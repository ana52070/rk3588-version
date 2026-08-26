#include <chrono>
#include <fstream>
#include <iostream>
#include <thread>
#include <vector>

#include "rkvision/common/video_types.h"
#include "rkvision/decoder/mpp_decoder.h"

using namespace rkvision;

int main(int argc, char* argv[])
{
    if (argc != 2) {
        std::cerr << "Usage: ./test_mpp <input.h264>\n";
        return 1;
    }

    const std::string input_path = argv[1];

    std::ifstream file(input_path, std::ios::binary);
    if (!file.is_open()) {
        std::cerr << "Failed to open: " << input_path << '\n';
        return 1;
    }

    MppDecoder decoder;

    if (!decoder.open(VideoCodec::H264)) {
        std::cerr << "Failed to open MPP decoder\n";
        return 1;
    }

    /*
     * 官方 mpi_dec_test 也是把文件分块送给 MPP。
     * split_parse 开启后，不要求每个 chunk 正好是一帧。
     */
    constexpr size_t CHUNK_SIZE = 64 * 1024;

    std::vector<uint8_t> buffer(CHUNK_SIZE);

    int frame_count = 0;
    int packet_count = 0;

    while (file) {
        file.read(
            reinterpret_cast<char*>(buffer.data()),
            static_cast<std::streamsize>(buffer.size())
        );

        const std::streamsize bytes_read = file.gcount();

        if (bytes_read <= 0)
            break;

        EncodedPacket packet;
        packet.codec = VideoCodec::H264;

        packet.data.assign(
            buffer.begin(),
            buffer.begin() + bytes_read
        );

        ++packet_count;

        std::cout
            << "[TEST] send packet #" << packet_count
            << ", size=" << packet.data.size()
            << '\n';

        /*
         * 输入队列偶尔可能忙。
         * 第一版测试简单地重试。
         */
        while (!decoder.send(packet)) {
            DmaFrame frame;

            while (decoder.receive(frame)) {
                ++frame_count;

                std::cout
                    << "[TEST] decoded frame #" << frame_count
                    << ", " << frame.width << "x" << frame.height
                    << ", stride=" << frame.hor_stride
                    << "x" << frame.ver_stride
                    << ", fd=" << frame.dma_fd
                    << '\n';
            }

            std::this_thread::sleep_for(
                std::chrono::milliseconds(1)
            );
        }

        /*
         * 每送一块数据，就把当前已经解出的帧全部取走。
         */
        while (true) {
            DmaFrame frame;

            if (!decoder.receive(frame))
                break;

            ++frame_count;

            std::cout
                << "[TEST] decoded frame #" << frame_count
                << ", " << frame.width << "x" << frame.height
                << ", stride=" << frame.hor_stride
                << "x" << frame.ver_stride
                << ", fd=" << frame.dma_fd
                << '\n';
        }
    }

    /*
     * 输入文件已经读完，发送 EOS。
     */
    EncodedPacket eos_packet;
    eos_packet.codec = VideoCodec::H264;
    eos_packet.eos = true;

    /*
     * 当前 send() 不允许空 data，所以暂时放一个字节。
     * 后面我们会把 MppDecoder::send() 的 EOS 逻辑做正规。
     */
    eos_packet.data.push_back(0);

    decoder.send(eos_packet);

    /*
     * EOS 后 MPP 内部可能还有缓存帧。
     * 给硬件一点时间把剩余结果吐出来。
     */
    int idle_count = 0;

    while (idle_count < 100) {
        DmaFrame frame;

        if (decoder.receive(frame)) {
            ++frame_count;
            idle_count = 0;

            std::cout
                << "[TEST] decoded frame #" << frame_count
                << ", " << frame.width << "x" << frame.height
                << ", stride=" << frame.hor_stride
                << "x" << frame.ver_stride
                << ", fd=" << frame.dma_fd
                << '\n';
        } else {
            ++idle_count;

            std::this_thread::sleep_for(
                std::chrono::milliseconds(5)
            );
        }
    }

    decoder.close();

    std::cout << "\n";
    std::cout << "Packets sent: " << packet_count << '\n';
    std::cout << "Frames decoded: " << frame_count << '\n';

    return 0;
}
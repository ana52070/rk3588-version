#include <chrono>
#include <fstream>
#include <iostream>
#include <thread>
#include <vector>

#include "rkvision/common/video_types.h"
#include "rkvision/decoder/mpp_decoder.h"
#include "rkvision/image/rga_preprocessor.h"

using namespace rkvision;


static bool savePpm(
    const std::string& path,
    const TensorImage& image)
{
    if (image.channels != 3 || image.data.empty())
        return false;

    std::ofstream file(path, std::ios::binary);

    if (!file.is_open())
        return false;

    file << "P6\n";
    file << image.width << " " << image.height << "\n";
    file << "255\n";

    file.write(
        reinterpret_cast<const char*>(image.data.data()),
        static_cast<std::streamsize>(image.data.size())
    );

    return file.good();
}


int main(int argc, char* argv[])
{
    if (argc != 3) {
        std::cerr
            << "Usage: ./test_rga <input.h264> <output.ppm>\n";
        return 1;
    }

    std::ifstream file(argv[1], std::ios::binary);

    if (!file.is_open()) {
        std::cerr << "Failed to open input file\n";
        return 1;
    }

    MppDecoder decoder;
    RgaPreprocessor rga;

    if (!decoder.open(VideoCodec::H264)) {
        std::cerr << "Failed to open MPP decoder\n";
        return 1;
    }

    constexpr size_t CHUNK_SIZE = 64 * 1024;
    std::vector<uint8_t> buffer(CHUNK_SIZE);

    /*
     * 我们这次只需要第一张成功解出的 frame。
     */
    while (file) {
        file.read(
            reinterpret_cast<char*>(buffer.data()),
            static_cast<std::streamsize>(buffer.size())
        );

        std::streamsize bytes_read = file.gcount();

        if (bytes_read <= 0)
            break;

        EncodedPacket packet;
        packet.codec = VideoCodec::H264;

        packet.data.assign(
            buffer.begin(),
            buffer.begin() + bytes_read
        );

        /*
         * MPP busy 时，先尝试取输出，再重试当前 packet。
         */
        while (!decoder.send(packet)) {
            DmaFrame frame;

            while (decoder.receive(frame)) {
                TensorImage rgb;

                std::cout
                    << "[TEST] got frame "
                    << frame.width << "x" << frame.height
                    << ", stride="
                    << frame.hor_stride << "x"
                    << frame.ver_stride
                    << ", fd=" << frame.dma_fd
                    << '\n';

                LetterboxInfo info;

                if (!rga.letterboxToRgb(
                        frame,
                        640,
                        640,
                        rgb,
                        info)){
                    std::cerr << "RGA processing failed\n";
                    return 1;
                }


                if (!savePpm(argv[2], rgb)) {
                    std::cerr << "Failed to save PPM\n";
                    return 1;
                }

                std::cout
                << "[TEST] letterbox scale=" << info.scale
                << ", pad_x=" << info.pad_x
                << ", pad_y=" << info.pad_y
                << '\n';

                std::cout
                    << "[TEST] saved RGB image: "
                    << argv[2] << '\n';

                return 0;
            }

            std::this_thread::sleep_for(
                std::chrono::milliseconds(1)
            );
        }

        /*
         * 当前 chunk 被接受后，再取一次 frame。
         */
        while (true) {
            DmaFrame frame;

            if (!decoder.receive(frame))
                break;

            TensorImage rgb;

            std::cout
                << "[TEST] got frame "
                << frame.width << "x" << frame.height
                << ", stride="
                << frame.hor_stride << "x"
                << frame.ver_stride
                << ", fd=" << frame.dma_fd
                << '\n';

            if (!rga.resizeToRgb(
                    frame,
                    640,
                    360,
                    rgb)) {
                std::cerr << "RGA processing failed\n";
                return 1;
            }

            if (!savePpm(argv[2], rgb)) {
                std::cerr << "Failed to save PPM\n";
                return 1;
            }

            std::cout
                << "[TEST] saved RGB image: "
                << argv[2] << '\n';

            return 0;
        }
    }

    std::cerr << "No decoded frame received\n";

    return 1;
}
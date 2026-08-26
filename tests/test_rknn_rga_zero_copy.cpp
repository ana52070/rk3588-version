#include <chrono>
#include <fstream>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

#include "rkvision/common/video_types.h"
#include "rkvision/media/ffmpeg_file_source.h"
#include "rkvision/decoder/mpp_decoder.h"
#include "rkvision/image/rga_preprocessor.h"
#include "rkvision/inference/rknn_runtime.h"

using namespace rkvision;

static bool savePpm(
    const std::string& path,
    const RknnInputBuffer& buffer)
{
    if (!buffer.virt_addr ||
        buffer.width <= 0 ||
        buffer.height <= 0 ||
        buffer.channels != 3) {
        return false;
    }

    std::ofstream file(path, std::ios::binary);

    if (!file)
        return false;

    file
        << "P6\n"
        << buffer.width << " "
        << buffer.height
        << "\n255\n";

    const auto* base =
        static_cast<const uint8_t*>(
            buffer.virt_addr);

    const size_t row_bytes =
        static_cast<size_t>(buffer.width) * 3;

    const size_t stride_bytes =
        static_cast<size_t>(buffer.width_stride) * 3;

    for (int y = 0; y < buffer.height; ++y) {
        file.write(
            reinterpret_cast<const char*>(
                base +
                static_cast<size_t>(y) *
                stride_bytes),
            static_cast<std::streamsize>(
                row_bytes));
    }

    return file.good();
}

int main(int argc, char* argv[])
{
    if (argc != 3) {
        std::cerr
            << "Usage:\n"
            << "./test_rknn_rga_zero_copy "
            << "<model.rknn> <video.mp4>\n";
        return 1;
    }

    RknnRuntime runtime;

    if (!runtime.load(argv[1])) {
        std::cerr << "[TEST] model load failed\n";
        return 1;
    }

    if (!runtime.prepareZeroCopyInput()) {
        std::cerr
            << "[TEST] zero-copy input prepare failed\n";
        return 1;
    }

    if (!runtime.prepareZeroCopyOutputs()) {
        std::cerr
            << "[TEST] zero-copy output prepare failed\n";
        return 1;
    }

    const RknnInputBuffer* input =
        runtime.zeroCopyInputBuffer();

    if (!input) {
        std::cerr
            << "[TEST] zero-copy input unavailable\n";
        return 1;
    }

    if (!runtime.initializeZeroCopyInput(114)) {
        std::cerr
            << "[TEST] input initialization failed\n";
        return 1;
    }

    FfmpegFileSource source;

    if (!source.open(argv[2])) {
        std::cerr << "[TEST] video open failed\n";
        return 1;
    }

    MppDecoder decoder;

    if (!decoder.open(source.codec())) {
        std::cerr << "[TEST] decoder open failed\n";
        return 1;
    }

    RgaPreprocessor rga;
    LetterboxInfo letterbox;

    /*
     * 两条 MPP receive 路径统一调用这里，
     * 避免某个分支只执行 RGA 而漏掉 RKNN。
     */
    auto processFrame = [&](const DmaFrame& frame) -> bool {
        if (!rga.letterboxToRgbDma(
                frame,
                input->fd,
                input->size,
                input->width,
                input->height,
                input->width_stride,
                letterbox)) {
            std::cerr
                << "[TEST] DMA letterbox failed\n";
            return false;
        }

        std::vector<RawTensor> raw_outputs;

        const auto rknn_begin =
            std::chrono::steady_clock::now();

        if (!runtime.runZeroCopy(raw_outputs)) {
            std::cerr
                << "[TEST] zero-copy inference failed\n";
            return false;
        }

        const auto rknn_end =
            std::chrono::steady_clock::now();

        const double rknn_ms =
            std::chrono::duration<double, std::milli>(
                rknn_end - rknn_begin).count();

        std::cout
            << "[TEST] zero-copy inference OK"
            << " outputs=" << raw_outputs.size()
            << " time=" << rknn_ms << " ms\n";

        for (size_t i = 0;
             i < raw_outputs.size();
             ++i) {
            std::cout
                << "[TEST] output[" << i << "]"
                << " size="
                << raw_outputs[i].data.size()
                << '\n';
        }

        return true;
    };

    bool processed = false;

    while (!processed) {
        EncodedPacket packet;

        if (!source.read(packet))
            break;

        /*
         * MPP 暂时无法接收 packet，
         * 先把已经解码完成的 frame 取出来。
         */
        while (!decoder.send(packet)) {
            DmaFrame frame;

            while (decoder.receive(frame)) {
                if (!processFrame(frame))
                    return 1;

                processed = true;
                break;
            }

            if (processed)
                break;

            std::this_thread::sleep_for(
                std::chrono::milliseconds(1));
        }

        if (processed)
            break;

        /*
         * packet 送入成功后，
         * 继续取当前已经完成解码的 frame。
         */
        while (true) {
            DmaFrame frame;

            if (!decoder.receive(frame))
                break;

            if (!processFrame(frame))
                return 1;

            processed = true;
            break;
        }
    }

    if (!processed) {
        std::cerr
            << "[TEST] no decoded frame\n";
        return 1;
    }

    /*
     * 只有这里为了 CPU 保存 PPM 才需要同步。
     * 正式 RGA -> NPU 路径不需要每帧做这个。
     */
    if (!runtime.syncZeroCopyInputFromDevice()) {
        std::cerr
            << "[TEST] memory sync failed\n";
        return 1;
    }

    const std::string output_path =
        "zero_copy_input.ppm";

    if (!savePpm(output_path, *input)) {
        std::cerr
            << "[TEST] save PPM failed\n";
        return 1;
    }

    std::cout
        << "\n========== ZERO-COPY RGA ==========\n"
        << "src             : "
        << letterbox.src_width << "x"
        << letterbox.src_height << '\n'
        << "dst             : "
        << letterbox.dst_width << "x"
        << letterbox.dst_height << '\n'
        << "scale           : "
        << letterbox.scale << '\n'
        << "pad_x           : "
        << letterbox.pad_x << '\n'
        << "pad_y           : "
        << letterbox.pad_y << '\n'
        << "input fd        : "
        << input->fd << '\n'
        << "saved           : "
        << output_path << '\n';

    return 0;
}
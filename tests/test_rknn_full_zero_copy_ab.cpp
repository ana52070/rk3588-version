#include <algorithm>
#include <chrono>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

#include "rkvision/common/image_types.h"
#include "rkvision/common/video_types.h"
#include "rkvision/decoder/mpp_decoder.h"
#include "rkvision/image/rga_preprocessor.h"
#include "rkvision/inference/rknn_runtime.h"
#include "rkvision/media/ffmpeg_file_source.h"

using namespace rkvision;

constexpr int MAX_FRAMES = 100;

struct TensorCompareStat
{
    size_t total_bytes = 0;
    size_t mismatch_bytes = 0;
    int mismatch_frames = 0;
    int first_mismatch_frame = -1;
    size_t first_mismatch_offset = 0;
};

static void copyDmaInputToTensor(
    const RknnInputBuffer& src,
    TensorImage& dst)
{
    dst.width = src.width;
    dst.height = src.height;
    dst.channels = src.channels;

    const size_t row_bytes =
        static_cast<size_t>(src.width) * src.channels;

    const size_t stride_bytes =
        static_cast<size_t>(src.width_stride) * src.channels;

    dst.data.resize(
        static_cast<size_t>(src.width) *
        src.height *
        src.channels);

    const auto* src_ptr =
        static_cast<const uint8_t*>(src.virt_addr);

    for (int y = 0; y < src.height; ++y) {
        std::memcpy(
            dst.data.data() +
                static_cast<size_t>(y) * row_bytes,
            src_ptr +
                static_cast<size_t>(y) * stride_bytes,
            row_bytes);
    }
}

static bool compareOutputs(
    const std::vector<RawTensor>& normal_outputs,
    const std::vector<RawTensor>& zero_outputs,
    std::vector<TensorCompareStat>& stats,
    int frame_index)
{
    if (normal_outputs.size() != zero_outputs.size()) {
        std::cerr
            << "[AB] output count mismatch"
            << " normal=" << normal_outputs.size()
            << " zero=" << zero_outputs.size()
            << '\n';
        return false;
    }

    if (stats.empty())
        stats.resize(normal_outputs.size());

    for (size_t i = 0; i < normal_outputs.size(); ++i) {
        const RawTensor& a = normal_outputs[i];
        const RawTensor& b = zero_outputs[i];

        const size_t a_size = a.byteSize();
        const size_t b_size = b.byteSize();

        if (a_size != b_size) {
            std::cerr
                << "[AB] output[" << i << "] size mismatch"
                << " normal=" << a_size
                << " zero=" << b_size
                << '\n';
            return false;
        }

        const uint8_t* a_ptr = a.bytes();
        const uint8_t* b_ptr = b.bytes();

        if (!a_ptr || !b_ptr) {
            std::cerr
                << "[AB] output[" << i << "] null data\n";
            return false;
        }

        TensorCompareStat& stat = stats[i];
        stat.total_bytes += a_size;

        bool frame_mismatch = false;

        for (size_t j = 0; j < a_size; ++j) {
            if (a_ptr[j] == b_ptr[j])
                continue;

            stat.mismatch_bytes++;

            if (!frame_mismatch) {
                frame_mismatch = true;
                stat.mismatch_frames++;

                if (stat.first_mismatch_frame < 0) {
                    stat.first_mismatch_frame = frame_index;
                    stat.first_mismatch_offset = j;
                }
            }
        }
    }

    return true;
}

int main(int argc, char* argv[])
{
    if (argc != 3) {
        std::cerr
            << "Usage:\n"
            << "./test_rknn_full_zero_copy_ab "
            << "<model.rknn> <video.mp4>\n";
        return 1;
    }

    std::cout
        << std::fixed
        << std::setprecision(3);

    /*
     * Reference:
     * 普通 inputs_set + outputs_get。
     */
    RknnRuntime normal_runtime;

    if (!normal_runtime.load(argv[1])) {
        std::cerr << "[AB] normal runtime load failed\n";
        return 1;
    }

    /*
     * Full Zero-Copy:
     * Input DMA + Output DMA。
     */
    RknnRuntime zero_runtime;

    if (!zero_runtime.load(argv[1])) {
        std::cerr << "[AB] zero runtime load failed\n";
        return 1;
    }

    if (!zero_runtime.prepareZeroCopyInput()) {
        std::cerr << "[AB] zero-copy input prepare failed\n";
        return 1;
    }

    if (!zero_runtime.initializeZeroCopyInput(114)) {
        std::cerr << "[AB] zero-copy input initialization failed\n";
        return 1;
    }

    if (!zero_runtime.prepareZeroCopyOutputs()) {
        std::cerr << "[AB] zero-copy output prepare failed\n";
        return 1;
    }

    const RknnInputBuffer* zero_input =
        zero_runtime.zeroCopyInputBuffer();

    if (!zero_input) {
        std::cerr << "[AB] zero-copy input unavailable\n";
        return 1;
    }

    FfmpegFileSource source;

    if (!source.open(argv[2])) {
        std::cerr << "[AB] video open failed\n";
        return 1;
    }

    MppDecoder decoder;

    if (!decoder.open(source.codec())) {
        std::cerr << "[AB] decoder open failed\n";
        return 1;
    }

    RgaPreprocessor rga;

    std::vector<TensorCompareStat> stats;

    int frame_count = 0;
    int packet_count = 0;

    double normal_sum_ms = 0.0;
    double zero_sum_ms = 0.0;

    using Clock = std::chrono::steady_clock;

    auto processFrame =
        [&](const DmaFrame& frame) -> bool {
            LetterboxInfo letterbox;

            if (!rga.letterboxToRgbDma(
                    frame,
                    zero_input->fd,
                    zero_input->size,
                    zero_input->width,
                    zero_input->height,
                    zero_input->width_stride,
                    letterbox)) {
                std::cerr << "[AB] RGA failed\n";
                return false;
            }

            /*
             * 测试专用：把同一份 DMA RGB 拷给普通 RKNN。
             */
            if (!zero_runtime.syncZeroCopyInputFromDevice()) {
                std::cerr << "[AB] input sync failed\n";
                return false;
            }

            TensorImage cpu_input;
            copyDmaInputToTensor(
                *zero_input,
                cpu_input);

            std::vector<RawTensor> normal_outputs;
            std::vector<RawTensor> zero_outputs;

            const auto normal_begin = Clock::now();

            if (!normal_runtime.run(
                    cpu_input,
                    normal_outputs)) {
                std::cerr << "[AB] normal inference failed\n";
                return false;
            }

            const auto normal_end = Clock::now();

            const auto zero_begin = Clock::now();

            if (!zero_runtime.runZeroCopy(zero_outputs)) {
                std::cerr << "[AB] zero-copy inference failed\n";
                return false;
            }

            const auto zero_end = Clock::now();


            normal_sum_ms +=
                std::chrono::duration<
                    double,
                    std::milli>(
                    normal_end - normal_begin).count();

            zero_sum_ms +=
                std::chrono::duration<
                    double,
                    std::milli>(
                    zero_end - zero_begin).count();

            frame_count++;

            if (!compareOutputs(
                    normal_outputs,
                    zero_outputs,
                    stats,
                    frame_count)) {
                return false;
            }

            if (frame_count <= 3 ||
                frame_count % 10 == 0) {
                size_t mismatch = 0;

                for (const auto& stat : stats)
                    mismatch += stat.mismatch_bytes;

                std::cout
                    << "[AB] frame="
                    << frame_count
                    << " total_mismatch_bytes="
                    << mismatch
                    << '\n';
            }

            return true;
        };

    while (frame_count < MAX_FRAMES) {
        EncodedPacket packet;

        if (!source.read(packet))
            break;

        packet_count++;

        while (!decoder.send(packet)) {
            DmaFrame frame;

            while (decoder.receive(frame)) {
                if (!processFrame(frame))
                    return 1;

                if (frame_count >= MAX_FRAMES)
                    break;
            }

            if (frame_count >= MAX_FRAMES)
                break;

            std::this_thread::sleep_for(
                std::chrono::milliseconds(1));
        }

        if (frame_count >= MAX_FRAMES)
            break;

        while (true) {
            DmaFrame frame;

            if (!decoder.receive(frame))
                break;

            if (!processFrame(frame))
                return 1;

            if (frame_count >= MAX_FRAMES)
                break;
        }
    }

    if (frame_count == 0) {
        std::cerr << "[AB] no decoded frames\n";
        return 1;
    }

    size_t total_bytes = 0;
    size_t mismatch_bytes = 0;
    int mismatch_outputs = 0;

    std::cout
        << "\n========== RAW TENSOR A/B ==========\n"
        << "frames           : "
        << frame_count << '\n'
        << "packets          : "
        << packet_count << '\n';

    for (size_t i = 0; i < stats.size(); ++i) {
        const auto& stat = stats[i];

        total_bytes += stat.total_bytes;
        mismatch_bytes += stat.mismatch_bytes;

        if (stat.mismatch_bytes > 0)
            mismatch_outputs++;

        const double mismatch_rate =
            stat.total_bytes > 0
            ? static_cast<double>(
                  stat.mismatch_bytes) *
                  100.0 /
                  stat.total_bytes
            : 0.0;

        std::cout
            << "output[" << i << "]"
            << " bytes=" << stat.total_bytes
            << " mismatch="
            << stat.mismatch_bytes
            << " rate="
            << mismatch_rate
            << "%";

        if (stat.mismatch_bytes > 0) {
            std::cout
                << " first_frame="
                << stat.first_mismatch_frame
                << " first_offset="
                << stat.first_mismatch_offset;
        }

        std::cout << '\n';
    }

    const double total_mismatch_rate =
        total_bytes > 0
        ? static_cast<double>(
              mismatch_bytes) *
              100.0 /
              total_bytes
        : 0.0;

    std::cout
        << "\n========== SUMMARY ==========\n"
        << "outputs          : "
        << stats.size() << '\n'
        << "mismatch_outputs : "
        << mismatch_outputs << '\n'
        << "total_bytes      : "
        << total_bytes << '\n'
        << "mismatch_bytes   : "
        << mismatch_bytes << '\n'
        << "mismatch_rate    : "
        << total_mismatch_rate << "%\n"
        << "Normal RKNN avg  : "
        << normal_sum_ms / frame_count
        << " ms\n"
        << "Full-ZC RKNN avg : "
        << zero_sum_ms / frame_count
        << " ms\n";

    if (mismatch_bytes == 0) {
        std::cout
            << "\n[AB] PASS: all RKNN output bytes are identical\n";
        return 0;
    }

    std::cout
        << "\n[AB] FAIL: RKNN outputs are not byte-identical\n";

    return 2;
}
#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <string>
#include <thread>

#include "rkvision/common/video_types.h"
#include "rkvision/media/ffmpeg_file_source.h"
#include "rkvision/decoder/mpp_decoder.h"
#include "rkvision/image/rga_preprocessor.h"
#include "rkvision/inference/yolo/yolo_detector.h"

using namespace rkvision;

constexpr int WARMUP_FRAMES = 30;
constexpr int MAX_FRAMES = 300;

struct PerfStat
{
    double sum = 0.0;
    double min = 1e30;
    double max = 0.0;
    int count = 0;

    void add(double v)
    {
        sum += v;
        min = std::min(min, v);
        max = std::max(max, v);
        count++;
    }

    double avg() const
    {
        return count > 0
            ? sum / count
            : 0.0;
    }

    double minValue() const
    {
        return count > 0
            ? min
            : 0.0;
    }

    double maxValue() const
    {
        return count > 0
            ? max
            : 0.0;
    }
};

struct PipelinePerf
{
    PerfStat rga;
    PerfStat rknn;
    PerfStat output_decode;
    PerfStat postprocess;
    PerfStat detector;
    PerfStat process;
    PerfStat rknn_run;
    PerfStat rknn_outputs_get;
    PerfStat rknn_output_copy;
    PerfStat rknn_outputs_release;
    PerfStat rknn_output_view;

    void print() const
    {
        std::cout
            << "\n========== ZERO-COPY PERFORMANCE ==========\n"
            << std::fixed << std::setprecision(3)
            << "samples          : "
            << process.count << '\n'

            << "RGA              : "
            << rga.avg() << " ms"
            << " [" << rga.minValue()
            << ", " << rga.maxValue() << "]\n"

            << "RKNN             : "
            << rknn.avg() << " ms"
            << " [" << rknn.minValue()
            << ", " << rknn.maxValue() << "]\n"

            << "  rknn_run       : "
            << rknn_run.avg() << " ms"
            << " [" << rknn_run.minValue()
            << ", " << rknn_run.maxValue() << "]\n"

            << "  outputs_get    : "
            << rknn_outputs_get.avg() << " ms"
            << " [" << rknn_outputs_get.minValue()
            << ", " << rknn_outputs_get.maxValue() << "]\n"

            << "  RawTensor copy : "
            << rknn_output_copy.avg() << " ms"
            << " [" << rknn_output_copy.minValue()
            << ", " << rknn_output_copy.maxValue() << "]\n"

            << "  output release : "
            << rknn_outputs_release.avg() << " ms"
            << " [" << rknn_outputs_release.minValue()
            << ", " << rknn_outputs_release.maxValue() << "]\n"

            << "  Output view    : "
            << rknn_output_view.avg() << " ms"
            << " [" << rknn_output_view.minValue()
            << ", " << rknn_output_view.maxValue() << "]\n"

            << "YOLO decode      : "
            << output_decode.avg() << " ms"
            << " [" << output_decode.minValue()
            << ", " << output_decode.maxValue() << "]\n"

            << "Postprocess/NMS  : "
            << postprocess.avg() << " ms"
            << " [" << postprocess.minValue()
            << ", " << postprocess.maxValue() << "]\n"

            << "Detector total   : "
            << detector.avg() << " ms\n"

            << "Process total    : "
            << process.avg() << " ms\n"

            << "Processing FPS   : "
            << (
                process.avg() > 0.0
                ? 1000.0 / process.avg()
                : 0.0
            )
            << '\n';
    }
};

static bool processFrame(
    const DmaFrame& frame,
    RgaPreprocessor& rga,
    YoloDetector& detector,
    const RknnInputBuffer& input,
    PipelinePerf& perf,
    int frame_index)
{
    using Clock =
        std::chrono::steady_clock;

    const auto frame_begin =
        Clock::now();

    LetterboxInfo letterbox;

    const auto rga_begin =
        Clock::now();

    if (!rga.letterboxToRgbDma(
            frame,
            input.fd,
            input.size,
            input.width,
            input.height,
            input.width_stride,
            letterbox)) {
        std::cerr
            << "[TEST] zero-copy RGA failed\n";
        return false;
    }

    const auto rga_end =
        Clock::now();

    YoloDetectionResult result;
    YoloTiming timing;

    if (!detector.detectZeroCopy(
            letterbox,
            result,
            &timing)) {
        std::cerr
            << "[TEST] zero-copy detect failed\n";
        return false;
    }

    const auto frame_end =
        Clock::now();

    if (frame_index > WARMUP_FRAMES) {
        const double rga_ms =
            std::chrono::duration<
                double,
                std::milli>(
                rga_end - rga_begin).count();

        const double process_ms =
            std::chrono::duration<
                double,
                std::milli>(
                frame_end - frame_begin).count();


        perf.rga.add(rga_ms);
        perf.rknn.add(timing.rknn_ms);

        perf.rknn_run.add(
            timing.rknn_run_ms);

        perf.rknn_outputs_get.add(
            timing.rknn_outputs_get_ms);

        perf.rknn_output_copy.add(
            timing.rknn_output_copy_ms);

        perf.rknn_outputs_release.add(
            timing.rknn_outputs_release_ms);

        perf.output_decode.add(
            timing.output_decode_ms);

     
        perf.postprocess.add(
            timing.postprocess_ms);
        perf.detector.add(
            timing.total_ms);
        perf.process.add(
            process_ms);

        perf.rknn_output_view.add(
            timing.rknn_output_view_ms);

            
    }

    return true;
}

int main(int argc, char* argv[])
{
    if (argc < 4 || argc > 5) {
        std::cerr
            << "Usage:\n"
            << "./test_yolo_zero_copy_detector "
            << "<model.rknn> "
            << "<video.mp4> "
            << "<hbb|obb> "
            << "[threshold]\n";
        return 1;
    }

    const float threshold =
        argc == 5
        ? std::stof(argv[4])
        : 0.25f;

    const std::string task_name =
        argv[3];

    YoloTask task;

    if (task_name == "hbb")
        task = YoloTask::HBB;
    else if (task_name == "obb")
        task = YoloTask::OBB;
    else {
        std::cerr
            << "[TEST] task must be hbb or obb\n";
        return 1;
    }

    std::cout
        << std::fixed
        << std::setprecision(3);

    YoloModelConfig config;
    config.model_path = argv[1];
    config.version = YoloVersion::YOLOv11;
    config.task = task;
    config.output_type =
        YoloOutputType::NoHead;
    config.schema =
        YoloOutputSchema::Auto;
    config.reg_max = 16;
    config.confidence_threshold =
        threshold;

    config.nms_threshold =
        task == YoloTask::OBB
        ? 0.10f
        : 0.45f;

    YoloDetector detector;

    if (!detector.load(config)) {
        std::cerr
            << "[TEST] detector load failed\n";
        return 1;
    }


    

    if (!detector.prepareZeroCopyIO(114)) {
        std::cerr
           << "[TEST] zero-copy IO prepare failed\n";
        return 1;
    }

    const RknnInputBuffer* input =
        detector.zeroCopyInputBuffer();

    if (!input) {
        std::cerr
            << "[TEST] zero-copy input unavailable\n";
        return 1;
    }

    const auto& descriptor =
        detector.descriptor();

    std::cout
        << "[TEST] YOLO zero-copy ready\n"
        << "[TEST] input="
        << descriptor.input_width << "x"
        << descriptor.input_height << "x"
        << descriptor.input_channels << '\n'
        << "[TEST] input_fd="
        << input->fd
        << " size="
        << input->size
        << " w_stride="
        << input->width_stride
        << '\n'
        << "[TEST] classes="
        << descriptor.class_count
        << " reg_max="
        << descriptor.reg_max
        << " scales="
        << descriptor.scales.size()
        << '\n';

    FfmpegFileSource source;

    if (!source.open(argv[2])) {
        std::cerr
            << "[TEST] open video failed\n";
        return 1;
    }

    MppDecoder decoder;

    if (!decoder.open(source.codec())) {
        std::cerr
            << "[TEST] MPP decoder open failed\n";
        return 1;
    }

    RgaPreprocessor rga;
    PipelinePerf perf;

    int frame_count = 0;
    int packet_count = 0;

    using Clock =
        std::chrono::steady_clock;

    bool e2e_started = false;
    Clock::time_point e2e_begin;
    Clock::time_point e2e_end;
    int e2e_frames = 0;

    auto handleFrame =
        [&](const DmaFrame& frame) -> bool {
            frame_count++;

            if (!processFrame(
                    frame,
                    rga,
                    detector,
                    *input,
                    perf,
                    frame_count)) {
                return false;
            }

            const auto now =
                Clock::now();

            if (frame_count ==
                WARMUP_FRAMES) {
                e2e_begin = now;
                e2e_started = true;
            }
            else if (
                frame_count >
                WARMUP_FRAMES) {
                e2e_end = now;
                e2e_frames++;
            }

            return true;
        };

    while (true) {
        EncodedPacket packet;

        if (!source.read(packet))
            break;

        packet_count++;

        while (!decoder.send(packet)) {
            DmaFrame frame;

            while (decoder.receive(frame)) {
                if (!handleFrame(frame))
                    goto finish;

                if (frame_count >=
                    MAX_FRAMES)
                    goto finish;
            }

            std::this_thread::sleep_for(
                std::chrono::milliseconds(1));
        }

        while (true) {
            DmaFrame frame;

            if (!decoder.receive(frame))
                break;

            if (!handleFrame(frame))
                goto finish;

            if (frame_count >=
                MAX_FRAMES)
                goto finish;
        }
    }

finish:

    perf.print();

    if (e2e_started &&
        e2e_frames > 0) {
        const double wall_ms =
            std::chrono::duration<
                double,
                std::milli>(
                e2e_end -
                e2e_begin).count();

        const double frame_ms =
            wall_ms /
            e2e_frames;

        const double fps =
            e2e_frames *
            1000.0 /
            wall_ms;

        std::cout
            << "\n========== END-TO-END ==========\n"
            << std::fixed
            << std::setprecision(3)
            << "samples          : "
            << e2e_frames << '\n'
            << "Wall time        : "
            << wall_ms << " ms\n"
            << "Frame average    : "
            << frame_ms << " ms\n"
            << "End-to-End FPS   : "
            << fps << '\n';
    }

    std::cout
        << "\n========== RESULT ==========\n"
        << "packets="
        << packet_count << '\n'
        << "frames="
        << frame_count << '\n';

    return 0;
}
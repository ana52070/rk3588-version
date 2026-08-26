#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <string>
#include <thread>

#include "rkvision/common/video_types.h"
#include "rkvision/decoder/mpp_decoder.h"
#include "rkvision/image/rga_preprocessor.h"
#include "rkvision/inference/yolo/yolo_detector.h"
#include "rkvision/media/ffmpeg_rtsp_source.h"
#include "rkvision/pipeline/latest_frame.h"

using namespace rkvision;

constexpr int WARMUP_FRAMES = 30;
constexpr int MAX_INFERENCE_FRAMES = 300;

struct PerfStat
{
    double sum = 0.0;
    double min = 1e30;
    double max = 0.0;
    uint64_t count = 0;

    void add(double v)
    {
        sum += v;
        min = std::min(min, v);
        max = std::max(max, v);
        count++;
    }

    double avg() const
    {
        return count > 0 ? sum / count : 0.0;
    }

    double minValue() const
    {
        return count > 0 ? min : 0.0;
    }

    double maxValue() const
    {
        return count > 0 ? max : 0.0;
    }
};

struct PipelinePerf
{
    PerfStat mailbox_wait;
    PerfStat frame_age;

    PerfStat rga;
    PerfStat rknn;
    PerfStat rknn_run;
    PerfStat output_view;

    PerfStat output_decode;
    PerfStat postprocess;
    PerfStat detector;
    PerfStat process;

    uint64_t skipped_sequences = 0;
    uint64_t max_sequence_gap = 0;

    void print() const
    {
        std::cout
            << "\n========== INFERENCE PERFORMANCE ==========\n"
            << std::fixed << std::setprecision(3)
            << "samples          : " << process.count << '\n'

            << "Mailbox wait     : "
            << mailbox_wait.avg() << " ms"
            << " [" << mailbox_wait.minValue()
            << ", " << mailbox_wait.maxValue() << "]\n"

            << "Frame age        : "
            << frame_age.avg() << " ms"
            << " [" << frame_age.minValue()
            << ", " << frame_age.maxValue() << "]\n"

            << "RGA              : "
            << rga.avg() << " ms"
            << " [" << rga.minValue()
            << ", " << rga.maxValue() << "]\n"

            << "RKNN             : "
            << rknn.avg() << " ms"
            << " [" << rknn.minValue()
            << ", " << rknn.maxValue() << "]\n"

            << "  rknn_run       : "
            << rknn_run.avg() << " ms\n"

            << "  Output view    : "
            << output_view.avg() << " ms\n"

            << "YOLO decode      : "
            << output_decode.avg() << " ms\n"

            << "Postprocess/NMS  : "
            << postprocess.avg() << " ms\n"

            << "Detector total   : "
            << detector.avg() << " ms\n"

            << "Process total    : "
            << process.avg() << " ms\n"

            << "Compute FPS      : "
            << (process.avg() > 0.0
                ? 1000.0 / process.avg()
                : 0.0)
            << '\n'

            << "Skipped sequence : "
            << skipped_sequences << '\n'

            << "Max sequence gap : "
            << max_sequence_gap << '\n';
    }
};

int main(int argc, char* argv[])
{
    if (argc < 4 || argc > 5) {
        std::cerr
            << "Usage:\n"
            << "./test_rtsp_latest_frame_detector "
            << "<model.rknn> <rtsp_url> <hbb|obb> [threshold]\n";
        return 1;
    }

    const float threshold =
        argc == 5 ? std::stof(argv[4]) : 0.25f;

    const std::string task_name = argv[3];

    YoloTask task;

    if (task_name == "hbb")
        task = YoloTask::HBB;
    else if (task_name == "obb")
        task = YoloTask::OBB;
    else {
        std::cerr << "[TEST] task must be hbb or obb\n";
        return 1;
    }

    std::cout
        << std::fixed
        << std::setprecision(3);

    YoloModelConfig config;
    config.model_path = argv[1];
    config.version = YoloVersion::YOLOv11;
    config.task = task;
    config.output_type = YoloOutputType::NoHead;
    config.schema = YoloOutputSchema::Auto;
    config.reg_max = 16;
    config.confidence_threshold = threshold;
    config.nms_threshold =
        task == YoloTask::OBB ? 0.10f : 0.45f;

    YoloDetector detector;

    if (!detector.load(config)) {
        std::cerr << "[TEST] detector load failed\n";
        return 1;
    }

    if (!detector.prepareZeroCopyIO(114)) {
        std::cerr << "[TEST] zero-copy IO prepare failed\n";
        return 1;
    }

    const RknnInputBuffer* input =
        detector.zeroCopyInputBuffer();

    if (!input) {
        std::cerr << "[TEST] zero-copy input unavailable\n";
        return 1;
    }

    const auto& descriptor = detector.descriptor();

    std::cout
        << "[TEST] detector ready"
        << " input=" << descriptor.input_width
        << "x" << descriptor.input_height
        << " classes=" << descriptor.class_count
        << '\n';

    FfmpegRtspSource source;

    if (!source.open(argv[2])) {
        std::cerr << "[TEST] RTSP open failed\n";
        return 1;
    }

    MppDecoder decoder;

    if (!decoder.open(source.codec())) {
        std::cerr << "[TEST] MPP decoder open failed\n";
        return 1;
    }

    LatestFrameBuffer mailbox;
    RgaPreprocessor rga;
    PipelinePerf perf;

    std::atomic<bool> stop_requested {false};
    std::atomic<bool> producer_failed {false};

    std::atomic<uint64_t> packet_count {0};
    std::atomic<uint64_t> decoded_count {0};

    uint64_t inference_count = 0;
    uint64_t last_sequence = 0;

    using Clock = std::chrono::steady_clock;

    const auto pipeline_begin = Clock::now();

    bool e2e_started = false;
    Clock::time_point e2e_begin;
    Clock::time_point e2e_end;
    uint64_t e2e_frames = 0;

    std::thread producer([&] {
        auto publishFrame =
            [&](DmaFrame&& frame) -> bool {
                decoded_count.fetch_add(
                    1,
                    std::memory_order_relaxed);

                return mailbox.publish(
                    std::move(frame));
            };

        while (!stop_requested.load(
            std::memory_order_relaxed)) {
            EncodedPacket packet;

            if (!source.read(packet)) {
                if (!stop_requested.load(
                        std::memory_order_relaxed)) {
                    std::cerr
                        << "[PRODUCER] RTSP read stopped\n";
                    producer_failed.store(true);
                }
                break;
            }

            packet_count.fetch_add(
                1,
                std::memory_order_relaxed);

            while (!stop_requested.load(
                       std::memory_order_relaxed) &&
                   !decoder.send(packet)) {
                bool received = false;

                while (true) {
                    DmaFrame frame;

                    if (!decoder.receive(frame))
                        break;

                    received = true;

                    if (!publishFrame(
                            std::move(frame))) {
                        break;
                    }
                }

                if (stop_requested.load(
                        std::memory_order_relaxed)) {
                    break;
                }

                if (!received) {
                    std::this_thread::sleep_for(
                        std::chrono::milliseconds(1));
                }
            }

            if (stop_requested.load(
                    std::memory_order_relaxed)) {
                break;
            }

            while (true) {
                DmaFrame frame;

                if (!decoder.receive(frame))
                    break;

                if (!publishFrame(
                        std::move(frame))) {
                    break;
                }
            }
        }

        mailbox.stop();
    });

    std::thread consumer([&] {
        while (inference_count <
               MAX_INFERENCE_FRAMES) {
            LatestFrameItem item;

            const auto wait_begin =
                Clock::now();

            if (!mailbox.waitAndTake(item))
                break;

            const auto take_time =
                Clock::now();

            inference_count++;

            const double wait_ms =
                std::chrono::duration<
                    double,
                    std::milli>(
                    take_time -
                    wait_begin).count();

            const double age_ms =
                std::chrono::duration<
                    double,
                    std::milli>(
                    take_time -
                    item.publish_time).count();

            uint64_t sequence_gap = 0;

            if (last_sequence != 0 &&
                item.sequence > last_sequence + 1) {
                sequence_gap =
                    item.sequence -
                    last_sequence -
                    1;
            }

            last_sequence = item.sequence;

            const auto process_begin =
                Clock::now();

            LetterboxInfo letterbox;

            const auto rga_begin =
                Clock::now();

            if (!rga.letterboxToRgbDma(
                    item.frame,
                    input->fd,
                    input->size,
                    input->width,
                    input->height,
                    input->width_stride,
                    letterbox)) {
                std::cerr
                    << "[CONSUMER] RGA failed\n";
                producer_failed.store(true);
                break;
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
                    << "[CONSUMER] inference failed\n";
                producer_failed.store(true);
                break;
            }

            const auto process_end =
                Clock::now();

            if (inference_count >
                WARMUP_FRAMES) {
                const double rga_ms =
                    std::chrono::duration<
                        double,
                        std::milli>(
                        rga_end -
                        rga_begin).count();

                const double process_ms =
                    std::chrono::duration<
                        double,
                        std::milli>(
                        process_end -
                        process_begin).count();

                perf.mailbox_wait.add(wait_ms);
                perf.frame_age.add(age_ms);

                perf.rga.add(rga_ms);
                perf.rknn.add(timing.rknn_ms);
                perf.rknn_run.add(
                    timing.rknn_run_ms);
                perf.output_view.add(
                    timing.rknn_output_view_ms);

                perf.output_decode.add(
                    timing.output_decode_ms);
                perf.postprocess.add(
                    timing.postprocess_ms);
                perf.detector.add(
                    timing.total_ms);
                perf.process.add(
                    process_ms);

                perf.skipped_sequences +=
                    sequence_gap;

                perf.max_sequence_gap =
                    std::max(
                        perf.max_sequence_gap,
                        sequence_gap);
            }

            if (inference_count ==
                WARMUP_FRAMES) {
                e2e_begin = process_end;
                e2e_started = true;
            }
            else if (
                inference_count >
                WARMUP_FRAMES) {
                e2e_end = process_end;
                e2e_frames++;
            }

            if (inference_count % 50 == 0) {
                std::cout
                    << "[CONSUMER] inference="
                    << inference_count
                    << " sequence="
                    << item.sequence
                    << " age="
                    << age_ms
                    << " ms\n";
            }
        }

        stop_requested.store(
            true,
            std::memory_order_relaxed);

        mailbox.stop();
    });

    consumer.join();

    stop_requested.store(
        true,
        std::memory_order_relaxed);

    mailbox.stop();

    producer.join();

    const auto pipeline_end = Clock::now();

    perf.print();

    const uint64_t packets =
        packet_count.load(
            std::memory_order_relaxed);

    const uint64_t decoded =
        decoded_count.load(
            std::memory_order_relaxed);

    const uint64_t published =
        mailbox.published();

    const uint64_t consumed =
        mailbox.consumed();

    const uint64_t dropped =
        mailbox.dropped();

    const double total_wall_ms =
        std::chrono::duration<
            double,
            std::milli>(
            pipeline_end -
            pipeline_begin).count();

    const double decode_fps =
        total_wall_ms > 0.0
        ? decoded * 1000.0 /
          total_wall_ms
        : 0.0;

    const double inference_fps =
        total_wall_ms > 0.0
        ? inference_count * 1000.0 /
          total_wall_ms
        : 0.0;

    const double drop_rate =
        published > 0
        ? static_cast<double>(dropped) *
          100.0 /
          published
        : 0.0;

    std::cout
        << "\n========== REALTIME PIPELINE ==========\n"
        << "Wall time        : "
        << total_wall_ms << " ms\n"
        << "RTSP packets     : "
        << packets << '\n'
        << "Decoded frames   : "
        << decoded << '\n'
        << "Published frames : "
        << published << '\n'
        << "Inference frames : "
        << inference_count << '\n'
        << "Consumed frames  : "
        << consumed << '\n'
        << "Dropped frames   : "
        << dropped << '\n'
        << "Drop rate        : "
        << drop_rate << " %\n"
        << "Decode FPS       : "
        << decode_fps << '\n'
        << "Inference FPS    : "
        << inference_fps << '\n';

    if (e2e_started &&
        e2e_frames > 0) {
        const double wall_ms =
            std::chrono::duration<
                double,
                std::milli>(
                e2e_end -
                e2e_begin).count();

        std::cout
            << "\n========== POST-WARMUP WALL ==========\n"
            << "samples          : "
            << e2e_frames << '\n'
            << "Wall time        : "
            << wall_ms << " ms\n"
            << "Output FPS       : "
            << e2e_frames *
               1000.0 /
               wall_ms
            << '\n';
    }

    if (producer_failed.load())
        return 1;

    return 0;
}
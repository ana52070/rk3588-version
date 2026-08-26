#include <chrono>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "rkvision/pipeline/realtime_vision_pipeline.h"

using namespace rkvision;

struct StreamTest
{
    std::string url;
    std::unique_ptr<RealtimeVisionPipeline> pipeline;
    RealtimePipelineStats before;
    RealtimePipelineStats after;
};

static double metricDeltaAvg(
    const RealtimeMetric& before,
    const RealtimeMetric& after)
{
    if (after.count <= before.count)
        return 0.0;

    const double before_sum =
        before.avg * before.count;

    const double after_sum =
        after.avg * after.count;

    return
        (after_sum - before_sum) /
        static_cast<double>(
            after.count - before.count);
}

static uint64_t delta(
    uint64_t before,
    uint64_t after)
{
    return after >= before
        ? after - before
        : 0;
}

int main(int argc, char* argv[])
{
    if (argc < 8) {
        std::cerr
            << "Usage:\n"
            << "./test_multi_realtime_window "
            << "<model.rknn> <hbb|obb> <threshold> "
            << "<warmup_sec> <test_sec> <auto|split> "
            << "<rtsp1> [rtsp2 ...]\n";
        return 1;
    }

    const std::string model_path = argv[1];
    const std::string task_name = argv[2];
    const float threshold = std::stof(argv[3]);
    const int warmup_sec = std::stoi(argv[4]);
    const int test_sec = std::stoi(argv[5]);
    const std::string core_mode = argv[6];

    if (core_mode != "auto" &&
        core_mode != "split") {
        std::cerr
            << "[TEST] core mode must be auto or split\n";
        return 1;
    }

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

    if (warmup_sec < 0 || test_sec <= 0) {
        std::cerr
            << "[TEST] invalid test duration\n";
        return 1;
    }

    std::vector<StreamTest> streams;

    for (int i = 7; i < argc; ++i) {
        StreamTest stream;
        stream.url = argv[i];
        stream.pipeline =
            std::make_unique<RealtimeVisionPipeline>();

        streams.push_back(std::move(stream));
    }

    std::cout
        << "[MULTI] streams="
        << streams.size()
        << " task=" << task_name
        << " core=" << core_mode
        << " warmup=" << warmup_sec << "s"
        << " test=" << test_sec << "s\n";

    for (size_t i = 0; i < streams.size(); ++i) {
        RealtimePipelineConfig config;

        config.rtsp_url = streams[i].url;
        config.warmup_frames = 0;
        config.max_inference_frames = 0;

        config.yolo.model_path = model_path;
        config.yolo.version = YoloVersion::YOLOv11;
        config.yolo.task = task;

        if (core_mode == "auto") {
            config.yolo.core = RknnCore::Auto;
        }
        else {
            switch (i % 3) {
            case 0:
                config.yolo.core = RknnCore::Core0;
                break;

            case 1:
                config.yolo.core = RknnCore::Core1;
                break;

            default:
                config.yolo.core = RknnCore::Core2;
                break;
            }
        }

        config.yolo.output_type =
            YoloOutputType::NoHead;
        config.yolo.schema =
            YoloOutputSchema::Auto;
        config.yolo.reg_max = 16;
        config.yolo.confidence_threshold =
            threshold;

        config.yolo.nms_threshold =
            task == YoloTask::OBB
            ? 0.10f
            : 0.45f;

        std::cout
            << "[MULTI] starting stream "
            << i << '\n';

        if (!streams[i].pipeline->start(config)) {
            std::cerr
                << "[MULTI] stream "
                << i
                << " start failed\n";

            for (auto& stream : streams)
                stream.pipeline->requestStop();

            for (auto& stream : streams)
                stream.pipeline->wait();

            return 1;
        }
    }

    std::cout
        << "[MULTI] all streams running\n"
        << "[MULTI] warmup...\n";

    std::this_thread::sleep_for(
        std::chrono::seconds(warmup_sec));

    for (auto& stream : streams)
        stream.before = stream.pipeline->stats();

    using Clock = std::chrono::steady_clock;

    const auto test_begin = Clock::now();

    std::cout
        << "[MULTI] measurement started\n";

    std::this_thread::sleep_for(
        std::chrono::seconds(test_sec));

    const auto test_end = Clock::now();

    for (auto& stream : streams)
        stream.after = stream.pipeline->stats();

    std::cout
        << "[MULTI] measurement finished\n";

    for (auto& stream : streams)
        stream.pipeline->requestStop();

    for (auto& stream : streams)
        stream.pipeline->wait();

    const double wall_ms =
        std::chrono::duration<double, std::milli>(
            test_end - test_begin).count();

    bool failed = false;

    double total_decode_fps = 0.0;
    double total_output_fps = 0.0;

    double rk_sum = 0.0;
    double process_sum = 0.0;
    double age_sum = 0.0;

    uint64_t total_decoded = 0;
    uint64_t total_inference = 0;
    uint64_t total_published = 0;
    uint64_t total_dropped = 0;
    uint64_t total_skipped = 0;

    std::cout
        << std::fixed
        << std::setprecision(3);

    for (size_t i = 0; i < streams.size(); ++i) {
        const auto& a = streams[i].before;
        const auto& b = streams[i].after;

        if (streams[i].pipeline->failed())
            failed = true;

        const uint64_t decoded =
            delta(
                a.decoded_frames,
                b.decoded_frames);

        const uint64_t published =
            delta(
                a.published_frames,
                b.published_frames);

        const uint64_t inference =
            delta(
                a.inference_frames,
                b.inference_frames);

        const uint64_t dropped =
            delta(
                a.dropped_frames,
                b.dropped_frames);

        const uint64_t skipped =
            delta(
                a.skipped_sequences,
                b.skipped_sequences);

        const double decode_fps =
            wall_ms > 0.0
            ? decoded * 1000.0 / wall_ms
            : 0.0;

        const double output_fps =
            wall_ms > 0.0
            ? inference * 1000.0 / wall_ms
            : 0.0;

        const double drop_rate =
            published > 0
            ? static_cast<double>(dropped) *
              100.0 /
              published
            : 0.0;

        const double mailbox_wait =
            metricDeltaAvg(
                a.mailbox_wait,
                b.mailbox_wait);

        const double frame_age =
            metricDeltaAvg(
                a.frame_age,
                b.frame_age);

        const double rga_ms =
            metricDeltaAvg(
                a.rga,
                b.rga);

        const double rknn_ms =
            metricDeltaAvg(
                a.rknn,
                b.rknn);

        const double process_ms =
            metricDeltaAvg(
                a.process,
                b.process);

        const double compute_fps =
            process_ms > 0.0
            ? 1000.0 / process_ms
            : 0.0;

        std::cout
            << "\n========== STREAM "
            << i << " ==========\n"

            << "Decoded          : "
            << decoded << '\n'

            << "Published        : "
            << published << '\n'

            << "Inference        : "
            << inference << '\n'

            << "Dropped          : "
            << dropped << '\n'

            << "Drop rate        : "
            << drop_rate << " %\n"

            << "Skipped sequence : "
            << skipped << '\n'

            << "Decode FPS       : "
            << decode_fps << '\n'

            << "Output FPS       : "
            << output_fps << '\n'

            << "Mailbox wait     : "
            << mailbox_wait << " ms\n"

            << "Frame age        : "
            << frame_age << " ms\n"

            << "RGA              : "
            << rga_ms << " ms\n"

            << "RKNN             : "
            << rknn_ms << " ms\n"

            << "Process          : "
            << process_ms << " ms\n"

            << "Compute FPS      : "
            << compute_fps << '\n';

        total_decoded += decoded;
        total_published += published;
        total_inference += inference;
        total_dropped += dropped;
        total_skipped += skipped;

        total_decode_fps += decode_fps;
        total_output_fps += output_fps;

        rk_sum += rknn_ms;
        process_sum += process_ms;
        age_sum += frame_age;
    }

    const double n =
        static_cast<double>(streams.size());

    const double aggregate_drop_rate =
        total_published > 0
        ? static_cast<double>(
              total_dropped) *
              100.0 /
              total_published
        : 0.0;

    std::cout
        << "\n========== AGGREGATE ==========\n"

        << "Streams          : "
        << streams.size() << '\n'

        << "Window           : "
        << wall_ms / 1000.0 << " s\n"

        << "Decoded          : "
        << total_decoded << '\n'

        << "Published        : "
        << total_published << '\n'

        << "Inference        : "
        << total_inference << '\n'

        << "Dropped          : "
        << total_dropped << '\n'

        << "Drop rate        : "
        << aggregate_drop_rate << " %\n"

        << "Skipped sequence : "
        << total_skipped << '\n'

        << "Total decode FPS : "
        << total_decode_fps << '\n'

        << "Total output FPS : "
        << total_output_fps << '\n'

        << "Per-stream output: "
        << total_output_fps / n
        << " FPS\n"

        << "Avg RKNN         : "
        << rk_sum / n
        << " ms\n"

        << "Avg process      : "
        << process_sum / n
        << " ms\n"

        << "Avg frame age    : "
        << age_sum / n
        << " ms\n";

    return failed ? 1 : 0;
}

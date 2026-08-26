#include <iomanip>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "rkvision/pipeline/realtime_vision_pipeline.h"

using namespace rkvision;

struct StreamTest
{
    std::string url;
    std::unique_ptr<RealtimeVisionPipeline> pipeline;
    RealtimePipelineStats stats;
};

int main(int argc, char* argv[])
{
    if (argc < 6) {
        std::cerr
            << "Usage:\n"
            << "./test_multi_realtime_pipeline "
            << "<model.rknn> <hbb|obb> <threshold> "
            << "<max_frames> <rtsp1> [rtsp2 ...]\n";
        return 1;
    }

    const std::string model_path = argv[1];
    const std::string task_name = argv[2];
    const float threshold = std::stof(argv[3]);
    const uint64_t max_frames =
        static_cast<uint64_t>(
            std::stoull(argv[4]));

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

    std::vector<StreamTest> streams;

    for (int i = 5; i < argc; ++i) {
        StreamTest stream;
        stream.url = argv[i];
        stream.pipeline =
            std::make_unique<RealtimeVisionPipeline>();

        streams.push_back(std::move(stream));
    }

    std::cout
        << "[MULTI] streams="
        << streams.size()
        << " task="
        << task_name
        << " max_frames="
        << max_frames
        << '\n';

    for (size_t i = 0; i < streams.size(); ++i) {
        RealtimePipelineConfig config;

        config.rtsp_url = streams[i].url;
        config.warmup_frames = 30;
        config.max_inference_frames =
            max_frames;

        config.yolo.model_path =
            model_path;
        config.yolo.version =
            YoloVersion::YOLOv11;
        config.yolo.task =
            task;
        config.yolo.output_type =
            YoloOutputType::NoHead;
        config.yolo.schema =
            YoloOutputSchema::Auto;
        config.yolo.reg_max =
            16;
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

            for (auto& stream : streams) {
                if (stream.pipeline)
                    stream.pipeline->requestStop();
            }

            for (auto& stream : streams) {
                if (stream.pipeline)
                    stream.pipeline->wait();
            }

            return 1;
        }
    }

    std::cout
        << "[MULTI] all pipelines started\n";

    for (auto& stream : streams)
        stream.pipeline->wait();

    bool failed = false;

    for (auto& stream : streams) {
        stream.stats =
            stream.pipeline->stats();

        if (stream.pipeline->failed())
            failed = true;
    }

    double total_decode_fps = 0.0;
    double total_output_fps = 0.0;

    double total_compute_fps = 0.0;
    double total_rknn_ms = 0.0;
    double total_frame_age_ms = 0.0;

    uint64_t total_decoded = 0;
    uint64_t total_inference = 0;
    uint64_t total_dropped = 0;
    uint64_t total_skipped = 0;

    std::cout
        << std::fixed
        << std::setprecision(3);

    for (size_t i = 0; i < streams.size(); ++i) {
        const auto& s =
            streams[i].stats;

        const double compute_fps =
            s.process.avg > 0.0
            ? 1000.0 / s.process.avg
            : 0.0;

        std::cout
            << "\n========== STREAM "
            << i
            << " ==========\n"

            << "Decoded frames   : "
            << s.decoded_frames << '\n'

            << "Inference frames : "
            << s.inference_frames << '\n'

            << "Dropped frames   : "
            << s.dropped_frames << '\n'

            << "Drop rate        : "
            << s.drop_rate << " %\n"

            << "Decode FPS       : "
            << s.decode_fps << '\n'

            << "Output FPS       : "
            << s.output_fps << '\n'

            << "Frame age        : "
            << s.frame_age.avg
            << " ms ["
            << s.frame_age.min
            << ", "
            << s.frame_age.max
            << "]\n"

            << "RGA              : "
            << s.rga.avg
            << " ms\n"

            << "RKNN             : "
            << s.rknn.avg
            << " ms\n"

            << "Process          : "
            << s.process.avg
            << " ms\n"

            << "Compute FPS      : "
            << compute_fps
            << '\n'

            << "Skipped sequence : "
            << s.skipped_sequences
            << '\n'

            << "Max sequence gap : "
            << s.max_sequence_gap
            << '\n';

        total_decode_fps +=
            s.decode_fps;

        total_output_fps +=
            s.output_fps;

        total_compute_fps +=
            compute_fps;

        total_rknn_ms +=
            s.rknn.avg;

        total_frame_age_ms +=
            s.frame_age.avg;

        total_decoded +=
            s.decoded_frames;

        total_inference +=
            s.inference_frames;

        total_dropped +=
            s.dropped_frames;

        total_skipped +=
            s.skipped_sequences;
    }

    const double n =
        static_cast<double>(
            streams.size());

    std::cout
        << "\n========== AGGREGATE ==========\n"
        << "Streams          : "
        << streams.size() << '\n'

        << "Decoded frames   : "
        << total_decoded << '\n'

        << "Inference frames : "
        << total_inference << '\n'

        << "Dropped frames   : "
        << total_dropped << '\n'

        << "Skipped sequence : "
        << total_skipped << '\n'

        << "Total decode FPS : "
        << total_decode_fps << '\n'

        << "Total output FPS : "
        << total_output_fps << '\n'

        << "Total compute FPS: "
        << total_compute_fps << '\n'

        << "Avg RKNN         : "
        << total_rknn_ms / n
        << " ms\n"

        << "Avg frame age    : "
        << total_frame_age_ms / n
        << " ms\n"

        << "Per-stream output: "
        << total_output_fps / n
        << " FPS\n";

    return failed ? 1 : 0;
}

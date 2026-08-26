#include <iomanip>
#include <iostream>
#include <string>

#include "rkvision/pipeline/realtime_vision_pipeline.h"

using namespace rkvision;

int main(int argc, char* argv[])
{
    if (argc < 4 || argc > 5) {
        std::cerr
            << "Usage:\n"
            << "./test_realtime_pipeline "
            << "<model.rknn> <rtsp_url> <hbb|obb> [threshold]\n";
        return 1;
    }

    const std::string task_name = argv[3];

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

    const float threshold =
        argc == 5
        ? std::stof(argv[4])
        : 0.25f;

    RealtimePipelineConfig config;
    config.rtsp_url = argv[2];
    config.warmup_frames = 30;
    config.max_inference_frames = 300;

    config.yolo.model_path = argv[1];
    config.yolo.version = YoloVersion::YOLOv11;
    config.yolo.task = task;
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

    RealtimeVisionPipeline pipeline;

    if (!pipeline.start(config)) {
        std::cerr
            << "[TEST] pipeline start failed\n";
        return 1;
    }

    pipeline.wait();

    const RealtimePipelineStats s =
        pipeline.stats();

    std::cout
        << std::fixed
        << std::setprecision(3)

        << "\n========== REALTIME PIPELINE ==========\n"
        << "Runtime          : "
        << s.runtime_ms << " ms\n"
        << "RTSP packets     : "
        << s.packets << '\n'
        << "Decoded frames   : "
        << s.decoded_frames << '\n'
        << "Published frames : "
        << s.published_frames << '\n'
        << "Inference frames : "
        << s.inference_frames << '\n'
        << "Consumed frames  : "
        << s.consumed_frames << '\n'
        << "Dropped frames   : "
        << s.dropped_frames << '\n'
        << "Drop rate        : "
        << s.drop_rate << " %\n"
        << "Decode FPS       : "
        << s.decode_fps << '\n'
        << "Inference FPS    : "
        << s.inference_fps << '\n'
        << "Output FPS       : "
        << s.output_fps << '\n'

        << "\n========== LATENCY ==========\n"
        << "Mailbox wait     : "
        << s.mailbox_wait.avg << " ms\n"
        << "Frame age        : "
        << s.frame_age.avg << " ms"
        << " ["
        << s.frame_age.min << ", "
        << s.frame_age.max << "]\n"
        << "Skipped sequence : "
        << s.skipped_sequences << '\n'
        << "Max sequence gap : "
        << s.max_sequence_gap << '\n'

        << "\n========== COMPUTE ==========\n"
        << "RGA              : "
        << s.rga.avg << " ms\n"
        << "RKNN             : "
        << s.rknn.avg << " ms\n"
        << "  rknn_run       : "
        << s.rknn_run.avg << " ms\n"
        << "  Output view    : "
        << s.output_view.avg << " ms\n"
        << "YOLO decode      : "
        << s.yolo_decode.avg << " ms\n"
        << "Postprocess/NMS  : "
        << s.postprocess.avg << " ms\n"
        << "Detector total   : "
        << s.detector.avg << " ms\n"
        << "Process total    : "
        << s.process.avg << " ms\n"
        << "Compute FPS      : "
        << (
            s.process.avg > 0.0
            ? 1000.0 / s.process.avg
            : 0.0
        )
        << '\n';

    return pipeline.failed() ? 1 : 0;
}

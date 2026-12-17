#include "rkvision/inference/yolo/yolo_detector.h"

#include <chrono>
#include <iostream>
#include <string>
#include <vector>

#include "rkvision/inference/yolo/yolo_model_inspector.h"
#include "rkvision/inference/yolo/yolov11_adapter.h"
#include "rkvision/inference/yolo/yolov26_adapter.h"

namespace rkvision {

YoloDetector::YoloDetector() = default;

YoloDetector::~YoloDetector()
{
    close();
}

bool YoloDetector::load(const YoloModelConfig& config)
{
    close();

    if (!runtime_.load(config.model_path)) {
        std::cerr
            << "[YOLO] RKNN model load failed: "
            << config.model_path << '\n';
        return false;
    }

    if (!runtime_.setCore(config.core)) {
        std::cerr << "[YOLO] RKNN core setup failed\n";
        close();
        return false;
    }

    config_ = config;

    
    std::string error;

    if (!YoloModelInspector::inspect(
            config_,
            runtime_.modelInfo(),
            descriptor_,
            error)) {
        std::cerr
            << "[YOLO] model inspection failed: "
            << error << '\n';
        close();
        return false;
    }

    switch (descriptor_.version) {
    case YoloVersion::YOLOv11:
        decoder_ = std::make_unique<YoloV11Adapter>();
        break;

    case YoloVersion::YOLOv26:
        decoder_ = std::make_unique<YoloV26Adapter>();
        break;

    default:
        std::cerr
            << "[YOLO] unsupported YOLO version\n";
        close();
        return false;
    }

    loaded_ = true;

    std::cout
        << "[YOLO] detector loaded"
        << " input=" << descriptor_.input_width
        << "x" << descriptor_.input_height
        << " classes=" << descriptor_.class_count
        << " schema=" << static_cast<int>(descriptor_.schema)
        << " nms=" << (descriptor_.nms_required ? "on" : "off")
        << '\n';


    return true;
}

void YoloDetector::close()
{
    decoder_.reset();
    runtime_.close();

    descriptor_ = {};
    config_ = {};
    loaded_ = false;
}

bool YoloDetector::isLoaded() const
{
    return loaded_;
}

const YoloModelDescriptor& YoloDetector::descriptor() const
{
    return descriptor_;
}

bool YoloDetector::prepareZeroCopyIO(
    uint8_t padding_value)
{
    if (!prepareZeroCopyInput(
            padding_value)) {
        return false;
    }

    if (!runtime_.prepareZeroCopyOutputs()) {
        std::cerr
            << "[YOLO] prepare zero-copy outputs failed\n";
        close();
        return false;
    }

    return true;
}


bool YoloDetector::prepareZeroCopyInput(
    uint8_t padding_value)
{
    if (!loaded_) {
        std::cerr
            << "[YOLO] detector is not loaded\n";
        return false;
    }

    if (!runtime_.prepareZeroCopyInput()) {
        std::cerr
            << "[YOLO] prepare zero-copy input failed\n";
        return false;
    }

    if (!runtime_.initializeZeroCopyInput(
            padding_value)) {
        std::cerr
            << "[YOLO] initialize zero-copy input failed\n";
        return false;
    }

    return true;
}

const RknnInputBuffer*
YoloDetector::zeroCopyInputBuffer() const
{
    return runtime_.zeroCopyInputBuffer();
}

bool YoloDetector::processOutputs(
    const std::vector<RawTensor>& raw_outputs,
    const LetterboxInfo& letterbox,
    YoloDetectionResult& result,
    double rknn_ms,
    YoloTiming* timing)
{
    using Clock = std::chrono::steady_clock;

    const auto t1 = Clock::now();

    std::vector<YoloCandidate> candidates;
    std::string error;

    if (!decoder_->decode(
            descriptor_,
            raw_outputs,
            config_.confidence_threshold,
            candidates,
            error)) {
        std::cerr
            << "[YOLO] output decode failed: "
            << error << '\n';
        return false;
    }

    const auto t2 = Clock::now();

    YoloPostprocessConfig post_cfg;
    post_cfg.conf_threshold =
        config_.confidence_threshold;
    post_cfg.nms_threshold =
        config_.nms_threshold;
    post_cfg.max_detections = 300;
    /* YOLO26 one2one 头不需要 NMS，Inspector 会把它标成 false。 */
    post_cfg.apply_nms = descriptor_.nms_required;

    result.task = descriptor_.task;

    if (descriptor_.task == YoloTask::OBB) {
        result.obb =
            YoloPostprocessor::processObb(
                candidates,
                letterbox,
                post_cfg);
    }
    else if (descriptor_.task == YoloTask::HBB) {
        result.hbb =
            YoloPostprocessor::processHbb(
                candidates,
                letterbox,
                post_cfg);
    }
    else {
        std::cerr
            << "[YOLO] unsupported task\n";
        return false;
    }

    const auto t3 = Clock::now();

    if (timing) {
        auto ms = [](auto a, auto b) {
            return std::chrono::duration<
                double,
                std::milli>(b - a).count();
        };

        timing->rknn_ms = rknn_ms;
        timing->output_decode_ms = ms(t1, t2);
        timing->postprocess_ms = ms(t2, t3);

        timing->total_ms =
            rknn_ms +
            timing->output_decode_ms +
            timing->postprocess_ms;
    }

    return true;
}

bool YoloDetector::detect(
    const TensorImage& input,
    const LetterboxInfo& letterbox,
    YoloDetectionResult& result,
    YoloTiming* timing)
{
    using Clock = std::chrono::steady_clock;

    if (timing)
        *timing = {};

    result.clear();

    if (!loaded_ || !decoder_) {
        std::cerr
            << "[YOLO] detector is not loaded\n";
        return false;
    }

    std::vector<RawTensor> raw_outputs;

    const auto begin = Clock::now();

    if (!runtime_.run(input, raw_outputs)) {
        std::cerr
            << "[YOLO] RKNN inference failed\n";
        return false;
    }

    const auto end = Clock::now();

    const double rknn_ms =
        std::chrono::duration<double, std::milli>(
            end - begin).count();

    return processOutputs(
        raw_outputs,
        letterbox,
        result,
        rknn_ms,
        timing);
}


bool YoloDetector::detectZeroCopy(
    const LetterboxInfo& letterbox,
    YoloDetectionResult& result,
    YoloTiming* timing)
{
    if (timing)
        *timing = {};

    result.clear();

    if (!loaded_ || !decoder_) {
        std::cerr << "[YOLO] detector is not loaded\n";
        return false;
    }

    if (!runtime_.zeroCopyInputReady()) {
        std::cerr << "[YOLO] zero-copy input is not ready\n";
        return false;
    }

    std::vector<RawTensor> raw_outputs;
    RknnRuntime::RknnRunTiming rknn_timing;

    if (!runtime_.runZeroCopy(
            raw_outputs,
            &rknn_timing)) {
        std::cerr
            << "[YOLO] zero-copy RKNN inference failed\n";
        return false;
    }

    if (!processOutputs(
            raw_outputs,
            letterbox,
            result,
            rknn_timing.total_ms,
            timing)) {
        return false;
    }

    if (timing) {
        timing->rknn_run_ms =
            rknn_timing.run_ms;

        timing->rknn_outputs_get_ms =
            rknn_timing.outputs_get_ms;

        timing->rknn_output_copy_ms =
            rknn_timing.output_copy_ms;

        timing->rknn_outputs_release_ms =
            rknn_timing.outputs_release_ms;

        timing->rknn_output_view_ms =
            rknn_timing.output_view_ms;
    }

    return true;
}


} // namespace rkvision
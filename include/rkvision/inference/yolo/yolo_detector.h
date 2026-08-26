#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "rkvision/common/image_types.h"
#include "rkvision/inference/model_types.h"
#include "rkvision/inference/rknn_runtime.h"
#include "rkvision/inference/yolo/yolo_detection_result.h"
#include "rkvision/inference/yolo/yolo_output_decoder.h"
#include "rkvision/inference/yolo/yolo_postprocessor.h"
#include "rkvision/inference/yolo/yolo_timing.h"

namespace rkvision {

class YoloDetector {
public:
    YoloDetector();
    ~YoloDetector();

    bool load(const YoloModelConfig& config);
    void close();

    bool isLoaded() const;

    bool detect(
        const TensorImage& input,
        const LetterboxInfo& letterbox,
        YoloDetectionResult& result,
        YoloTiming* timing = nullptr);

    bool prepareZeroCopyInput(uint8_t padding_value = 114);

    const RknnInputBuffer* zeroCopyInputBuffer() const;

    bool detectZeroCopy(
        const LetterboxInfo& letterbox,
        YoloDetectionResult& result,
        YoloTiming* timing = nullptr);

    const YoloModelDescriptor& descriptor() const;

    bool prepareZeroCopyIO(
    uint8_t padding_value = 114);

private:
    bool processOutputs(
        const std::vector<RawTensor>& raw_outputs,
        const LetterboxInfo& letterbox,
        YoloDetectionResult& result,
        double rknn_ms,
        YoloTiming* timing);

    RknnRuntime runtime_;
    YoloModelConfig config_;
    YoloModelDescriptor descriptor_;
    std::unique_ptr<IYoloOutputDecoder> decoder_;
    bool loaded_ = false;
};

} // namespace rkvision
#pragma once

#include <vector>

#include "rkvision/common/detection_types.h"
#include "rkvision/common/image_types.h"
#include "rkvision/inference/yolo/yolo_types.h"

namespace rkvision {

struct YoloPostprocessConfig
{
    float conf_threshold = 0.25f;
    float nms_threshold = 0.45f;
    int max_detections = 300;
};

class YoloPostprocessor
{
public:
    static std::vector<HbbDetection> processHbb(
        const std::vector<YoloCandidate>& candidates,
        const LetterboxInfo& letterbox,
        const YoloPostprocessConfig& config);

    static std::vector<ObbDetection> processObb(
        const std::vector<YoloCandidate>& candidates,
        const LetterboxInfo& letterbox,
        const YoloPostprocessConfig& config);
};

} // namespace rkvision
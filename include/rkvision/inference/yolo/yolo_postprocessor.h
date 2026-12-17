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

    /*
     * 是否执行 NMS。
     * YOLO26 是 one2one 检测头，模型自己完成了一对一分配，
     * 再做 NMS 只会删掉本来正确的框（同一目标不会被重复输出）。
     */
    bool apply_nms = true;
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
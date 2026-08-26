#pragma once

#include <vector>
#include "rkvision/common/detection_types.h"
#include "rkvision/inference/model_types.h"

namespace rkvision {

struct YoloDetectionResult {
    YoloTask task = YoloTask::HBB;
    std::vector<HbbDetection> hbb;
    std::vector<ObbDetection> obb;

    void clear()
    {
        hbb.clear();
        obb.clear();
    }

    size_t size() const
    {
        return task == YoloTask::OBB ? obb.size() : hbb.size();
    }
};

}
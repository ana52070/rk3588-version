#pragma once

#include <string>
#include <vector>

#include "rkvision/inference/model_types.h"
#include "rkvision/inference/yolo/yolo_types.h"

namespace rkvision {

class IYoloOutputDecoder
{
public:
    virtual ~IYoloOutputDecoder() = default;

    virtual bool decode(
        const YoloModelDescriptor& descriptor,
        const std::vector<RawTensor>& outputs,
        float confidence_threshold,
        std::vector<YoloCandidate>& candidates,
        std::string& error
    ) const = 0;
};

} // namespace rkvision
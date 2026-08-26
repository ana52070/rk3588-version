#pragma once

#include "rkvision/inference/yolo/yolo_output_decoder.h"

namespace rkvision {

class YoloV11Adapter final : public IYoloOutputDecoder
{
public:
    bool decode(
        const YoloModelDescriptor& descriptor,
        const std::vector<RawTensor>& outputs,
        float confidence_threshold,
        std::vector<YoloCandidate>& candidates,
        std::string& error
    ) const override;

private:
    bool decodeSplitDflClassAngle(
        const YoloModelDescriptor& descriptor,
        const std::vector<RawTensor>& outputs,
        float confidence_threshold,
        std::vector<YoloCandidate>& candidates,
        std::string& error
    ) const;
};

} // namespace rkvision
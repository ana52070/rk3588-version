#pragma once

#include <string>
#include <vector>

#include "rkvision/common/image_types.h"
#include "rkvision/inference/yolo/yolo_detection_result.h"

namespace rkvision {

struct VisualizeConfig
{
    int line_width = 2;
    double font_scale = 0.6;
    bool draw_label = true;
    bool draw_score = true;
};

class DetectionVisualizer
{
public:
    static bool draw(
        TensorImage& image,
        const YoloDetectionResult& result,
        const std::vector<std::string>& class_names = {},
        const VisualizeConfig& config = {});

    static bool save(
        const TensorImage& image,
        const std::string& path);
};

} // namespace rkvision
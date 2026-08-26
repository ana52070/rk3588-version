#pragma once

#include <string>

#include "rkvision/inference/model_types.h"


/*
RKNN tensor shapes
       ↓
识别模型输出结构
       ↓
YoloModelDescriptor
*/

namespace rkvision {

class YoloModelInspector
{
public:
    static bool inspect(
        const YoloModelConfig& config,
        const RknnModelInfo& model,
        YoloModelDescriptor& descriptor,
        std::string& error
    );
};

} // namespace rkvision
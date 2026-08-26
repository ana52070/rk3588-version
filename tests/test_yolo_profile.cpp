#include <iostream>
#include <string>

#include "rkvision/inference/rknn_runtime.h"
#include "rkvision/inference/yolo/yolo_model_inspector.h"

using namespace rkvision;

static const char* schemaName(YoloOutputSchema schema)
{
    switch (schema) {
    case YoloOutputSchema::DecodedSingleTensor:
        return "DecodedSingleTensor";
    case YoloOutputSchema::SplitDflClass:
        return "SplitDflClass";
    case YoloOutputSchema::SplitDflClassAngle:
        return "SplitDflClassAngle";
    case YoloOutputSchema::PackedDflClassAngle:
        return "PackedDflClassAngle";
    default:
        return "Unknown";
    }
}

int main(int argc, char* argv[])
{
    if (argc != 4) {
        std::cerr
            << "Usage: ./test_yolo_profile "
            << "<model.rknn> <hbb|obb> <head|nohead>\n";
        return 1;
    }

    YoloModelConfig config;
    config.model_path = argv[1];
    config.version = YoloVersion::YOLOv11;
    config.reg_max = 16;

    const std::string task = argv[2];
    const std::string output = argv[3];

    if (task == "hbb")
        config.task = YoloTask::HBB;
    else if (task == "obb")
        config.task = YoloTask::OBB;
    else {
        std::cerr << "Invalid task\n";
        return 1;
    }

    if (output == "head")
        config.output_type = YoloOutputType::WithHead;
    else if (output == "nohead")
        config.output_type = YoloOutputType::NoHead;
    else {
        std::cerr << "Invalid output type\n";
        return 1;
    }

    RknnRuntime runtime;

    if (!runtime.load(config.model_path))
        return 1;

    YoloModelDescriptor descriptor;
    std::string error;

    if (!YoloModelInspector::inspect(
            config,
            runtime.modelInfo(),
            descriptor,
            error)) {
        std::cerr << "[YOLO] inspect failed: "
                  << error << '\n';
        return 1;
    }

    std::cout << "\nYOLO MODEL PROFILE\n";
    std::cout << "input: "
              << descriptor.input_width << "x"
              << descriptor.input_height << "x"
              << descriptor.input_channels << '\n';

    std::cout << "schema: "
              << schemaName(descriptor.schema) << '\n';

    std::cout << "classes: "
              << descriptor.class_count << '\n';

    std::cout << "reg_max: "
              << descriptor.reg_max << '\n';

    std::cout << "candidates: "
              << descriptor.candidate_count << '\n';

    std::cout << "scales: "
              << descriptor.scales.size() << '\n';

    for (size_t i = 0;
         i < descriptor.scales.size();
         ++i) {
        const auto& s = descriptor.scales[i];

        std::cout
            << "  scale[" << i << "] "
            << s.grid_width << "x"
            << s.grid_height
            << " stride=" << s.stride
            << " box=" << s.box_output
            << " cls=" << s.class_output
            << " angle=" << s.angle_output
            << " packed=" << s.box_class_packed
            << '\n';
    }

    return 0;
}
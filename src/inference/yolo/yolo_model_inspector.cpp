#include "rkvision/inference/yolo/yolo_model_inspector.h"

namespace rkvision {
namespace {

bool getInputShape(
    const TensorInfo& input,
    int& width,
    int& height,
    int& channels)
{
    if (input.dims.size() != 4)
        return false;

    if (input.layout == TensorLayout::NHWC) {
        height = input.dims[1];
        width = input.dims[2];
        channels = input.dims[3];
        return true;
    }

    if (input.layout == TensorLayout::NCHW) {
        channels = input.dims[1];
        height = input.dims[2];
        width = input.dims[3];
        return true;
    }

    return false;
}

bool getNchw(
    const TensorInfo& tensor,
    int& channels,
    int& height,
    int& width)
{
    if (tensor.layout != TensorLayout::NCHW ||
        tensor.dims.size() != 4)
        return false;

    channels = tensor.dims[1];
    height = tensor.dims[2];
    width = tensor.dims[3];

    return true;
}

bool sameGrid(
    const TensorInfo& a,
    const TensorInfo& b)
{
    if (a.dims.size() != 4 || b.dims.size() != 4)
        return false;

    return a.dims[2] == b.dims[2] &&
           a.dims[3] == b.dims[3];
}

int getStride(
    int input_width,
    int input_height,
    int grid_width,
    int grid_height)
{
    if (grid_width <= 0 || grid_height <= 0)
        return 0;

    if (input_width % grid_width != 0 ||
        input_height % grid_height != 0)
        return 0;

    const int sx = input_width / grid_width;
    const int sy = input_height / grid_height;

    return sx == sy ? sx : 0;
}

bool inspectDecoded(
    const YoloModelConfig& config,
    const RknnModelInfo& model,
    YoloModelDescriptor& d,
    std::string& error)
{
    if (model.outputs.size() != 1)
        return false;

    const auto& out = model.outputs[0];

    if (out.dims.size() != 3 || out.dims[0] != 1)
        return false;

    int channels = 0;
    int candidates = 0;

    if (out.dims[1] < out.dims[2]) {
        channels = out.dims[1];
        candidates = out.dims[2];
    } else {
        channels = out.dims[2];
        candidates = out.dims[1];
    }

    int extra = 4;

    if (config.task == YoloTask::OBB)
        extra += 1;

    const int classes = channels - extra;

    if (classes <= 0) {
        error = "invalid decoded YOLO11 channel count";
        return false;
    }

    d.schema = YoloOutputSchema::DecodedSingleTensor;
    d.output_type = YoloOutputType::WithHead;
    d.class_count = classes;
    d.candidate_count = candidates;

    return true;
}

bool inspectHbbNoHead(
    const YoloModelConfig& config,
    const RknnModelInfo& model,
    YoloModelDescriptor& d,
    std::string& error)
{
    if (model.outputs.empty() ||
        model.outputs.size() % 2 != 0)
        return false;

    int class_count = -1;
    int reg_max = -1;

    for (size_t i = 0; i < model.outputs.size(); i += 2) {
        const auto& box = model.outputs[i];
        const auto& cls = model.outputs[i + 1];

        int box_c, h, w;
        int cls_c, cls_h, cls_w;

        if (!getNchw(box, box_c, h, w) ||
            !getNchw(cls, cls_c, cls_h, cls_w))
            return false;

        if (!sameGrid(box, cls) || box_c % 4 != 0)
            return false;

        const int current_reg_max = box_c / 4;

        if (reg_max < 0)
            reg_max = current_reg_max;

        if (class_count < 0)
            class_count = cls_c;

        if (reg_max != current_reg_max ||
            class_count != cls_c)
            return false;

        YoloScaleInfo scale;
        scale.grid_width = w;
        scale.grid_height = h;
        scale.stride = getStride(
            d.input_width,
            d.input_height,
            w,
            h
        );
        scale.box_output = static_cast<int>(i);
        scale.class_output = static_cast<int>(i + 1);

        if (scale.stride == 0) {
            error = "invalid YOLO feature-map stride";
            return false;
        }

        d.scales.push_back(scale);
    }

    d.schema = YoloOutputSchema::SplitDflClass;
    d.output_type = YoloOutputType::NoHead;
    d.class_count = class_count;
    d.reg_max = reg_max;

    return true;
}

bool inspectObbSplit(
    const RknnModelInfo& model,
    YoloModelDescriptor& d,
    std::string& error)
{
    if (model.outputs.empty() ||
        model.outputs.size() % 3 != 0)
        return false;

    int class_count = -1;
    int reg_max = -1;

    for (size_t i = 0; i < model.outputs.size(); i += 3) {
        const auto& box = model.outputs[i];
        const auto& cls = model.outputs[i + 1];
        const auto& angle = model.outputs[i + 2];

        int box_c, h, w;
        int cls_c, cls_h, cls_w;
        int angle_c, angle_h, angle_w;

        if (!getNchw(box, box_c, h, w) ||
            !getNchw(cls, cls_c, cls_h, cls_w) ||
            !getNchw(angle, angle_c, angle_h, angle_w))
            return false;

        if (!sameGrid(box, cls) ||
            !sameGrid(box, angle) ||
            box_c % 4 != 0 ||
            angle_c != 1)
            return false;

        const int current_reg_max = box_c / 4;

        if (reg_max < 0)
            reg_max = current_reg_max;

        if (class_count < 0)
            class_count = cls_c;

        if (reg_max != current_reg_max ||
            class_count != cls_c)
            return false;

        YoloScaleInfo scale;
        scale.grid_width = w;
        scale.grid_height = h;
        scale.stride = getStride(
            d.input_width,
            d.input_height,
            w,
            h
        );
        scale.box_output = static_cast<int>(i);
        scale.class_output = static_cast<int>(i + 1);
        scale.angle_output = static_cast<int>(i + 2);

        if (scale.stride == 0) {
            error = "invalid YOLO feature-map stride";
            return false;
        }

        d.scales.push_back(scale);
    }

    d.schema = YoloOutputSchema::SplitDflClassAngle;
    d.output_type = YoloOutputType::NoHead;
    d.class_count = class_count;
    d.reg_max = reg_max;

    return true;
}

bool inspectObbPacked(
    const YoloModelConfig& config,
    const RknnModelInfo& model,
    YoloModelDescriptor& d,
    std::string& error)
{
    if (model.outputs.empty() ||
        model.outputs.size() % 2 != 0)
        return false;

    const int reg_channels = config.reg_max * 4;
    int class_count = -1;

    for (size_t i = 0; i < model.outputs.size(); i += 2) {
        const auto& packed = model.outputs[i];
        const auto& angle = model.outputs[i + 1];

        int packed_c, h, w;
        int angle_c, angle_h, angle_w;

        if (!getNchw(packed, packed_c, h, w) ||
            !getNchw(angle, angle_c, angle_h, angle_w))
            return false;

        if (!sameGrid(packed, angle) ||
            angle_c != 1 ||
            packed_c <= reg_channels)
            return false;

        const int current_classes =
            packed_c - reg_channels;

        if (class_count < 0)
            class_count = current_classes;

        if (class_count != current_classes)
            return false;

        YoloScaleInfo scale;
        scale.grid_width = w;
        scale.grid_height = h;
        scale.stride = getStride(
            d.input_width,
            d.input_height,
            w,
            h
        );
        scale.box_output = static_cast<int>(i);
        scale.angle_output = static_cast<int>(i + 1);
        scale.box_class_packed = true;

        if (scale.stride == 0) {
            error = "invalid YOLO feature-map stride";
            return false;
        }

        d.scales.push_back(scale);
    }

    d.schema = YoloOutputSchema::PackedDflClassAngle;
    d.output_type = YoloOutputType::NoHead;
    d.class_count = class_count;
    d.reg_max = config.reg_max;

    return true;
}

} // namespace


bool YoloModelInspector::inspect(
    const YoloModelConfig& config,
    const RknnModelInfo& model,
    YoloModelDescriptor& descriptor,
    std::string& error)
{
    descriptor = {};
    error.clear();

    if (model.inputs.size() != 1) {
        error = "YOLO model must have exactly one input";
        return false;
    }

    descriptor.version = config.version;
    descriptor.task = config.task;

    if (!getInputShape(
            model.inputs[0],
            descriptor.input_width,
            descriptor.input_height,
            descriptor.input_channels)) {
        error = "unsupported YOLO input layout";
        return false;
    }

    if (model.outputs.size() == 1)
        return inspectDecoded(config, model, descriptor, error);

    if (config.version != YoloVersion::YOLOv11) {
        error = "NoHead inspector currently supports YOLOv11 only";
        return false;
    }

    if (config.task == YoloTask::HBB) {
        if (inspectHbbNoHead(
                config, model, descriptor, error))
            return true;
    }

    if (config.task == YoloTask::OBB) {
        if (inspectObbSplit(model, descriptor, error))
            return true;

        descriptor.scales.clear();

        if (inspectObbPacked(
                config, model, descriptor, error))
            return true;
    }

    error = "unsupported or unrecognized YOLO output schema";
    return false;
}

} // namespace rkvision
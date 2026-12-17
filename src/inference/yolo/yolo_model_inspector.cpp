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

    /*
     * YOLO26 端到端输出：(1, 300, 6)，每行 (x1, y1, x2, y2, score, class)。
     * 必须先认出来，否则会被当成 channels=6 的 v11 输出去解。
     */
    if (config.version == YoloVersion::YOLOv26) {
        const bool last_is_six =
            out.dims[2] == 6 && out.dims[1] != 6;

        const bool mid_is_six =
            out.dims[1] == 6 && out.dims[2] != 6;

        if (last_is_six || mid_is_six) {
            d.schema = YoloOutputSchema::End2EndDetections;
            d.output_type = YoloOutputType::WithHead;
            d.class_count =
                config.class_count > 0 ? config.class_count : 1;
            d.candidate_count = static_cast<int>(
                last_is_six ? out.dims[1] : out.dims[2]);
            d.nms_required = false;

            return true;
        }

        return false;
    }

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

/*
 * YOLO26 one2one 的截断双分支（见 yolov26_adapter.h 的说明）：
 *   scores: (1, nc, N)   模型内已做完 sigmoid
 *   boxes : (1, 4,  N)   x1, y1, x2, y2（模型输入坐标系，像素）
 * 恰好 2 个输出，N 相同（640x640 时 N = 8400）。
 *
 * 单类模型时 scores 是 (1, 1, 8400)，也照样能认出来。
 */
bool inspectYolo26OneToOne(
    const YoloModelConfig& config,
    const RknnModelInfo& model,
    YoloModelDescriptor& d,
    std::string& error)
{
    if (model.outputs.size() != 2)
        return false;

    const auto& t0 = model.outputs[0];
    const auto& t1 = model.outputs[1];

    if (t0.dims.size() != 3 || t1.dims.size() != 3 ||
        t0.dims[0] != 1 || t1.dims[0] != 1)
        return false;

    /*
     * 通道维可能在 dims[1]（NCHW 风格）也可能在 dims[2]（NHWC 风格），
     * 这里把两个输出各自的两种解释都试一遍，找出
     *   anchor 数一致 + 一个通道数是 4 + 另一个通道数合法
     * 的那组解释。
     */
    struct Candidate
    {
        int box_output = -1;
        int class_output = -1;
        int class_count = 0;
    };

    Candidate best;
    bool found = false;

    const std::vector<uint32_t>* outs[2] = { &t0.dims, &t1.dims };

    for (int axis0 = 1; axis0 <= 2 && !found; ++axis0) {
        for (int axis1 = 1; axis1 <= 2 && !found; ++axis1) {
            const int c0 = static_cast<int>((*outs[0])[axis0]);
            const int n0 = static_cast<int>(
                (*outs[0])[axis0 == 1 ? 2 : 1]);
            const int c1 = static_cast<int>((*outs[1])[axis1]);
            const int n1 = static_cast<int>(
                (*outs[1])[axis1 == 1 ? 2 : 1]);

            if (n0 != n1 || n0 <= 0)
                continue;

            int box_out = -1;
            int cls_out = -1;
            int cls_count = 0;

            if (c0 == 4 && c1 != 4) {
                box_out = 0;
                cls_out = 1;
                cls_count = c1;
            }
            else if (c1 == 4 && c0 != 4) {
                box_out = 1;
                cls_out = 0;
                cls_count = c0;
            }
            else {
                continue;
            }

            if (cls_count <= 0)
                continue;

            if (config.class_count > 0 &&
                cls_count != config.class_count)
                continue;

            best.box_output = box_out;
            best.class_output = cls_out;
            best.class_count = cls_count;

            found = true;
        }
    }

    if (!found) {
        error = "outputs do not match YOLO26 one2one "
                "(expect (1,nc,N) scores + (1,4,N) boxes)";
        return false;
    }

    /*
     * 截断输出已经没有 3 个尺度的特征图，grid/stride 不再有意义，
     * 这里只保留输出索引映射。
     */
    YoloScaleInfo scale;
    scale.grid_width = 0;
    scale.grid_height = 0;
    scale.stride = 0;
    scale.box_output = best.box_output;
    scale.class_output = best.class_output;

    d.scales.clear();
    d.scales.push_back(scale);

    d.schema = YoloOutputSchema::OneToOneScoreBox;
    d.output_type = YoloOutputType::WithHead;
    d.class_count = best.class_count;
    d.reg_max = 0;
    d.candidate_count = config.max_candidates > 0
        ? config.max_candidates
        : 300;

    /* YOLO26 是 one2one 头，模型内已完成一对一分配，不需要 NMS。 */
    d.nms_required = false;

    return true;
}

/*
 * 按 RKNN 输出的真实 shape 猜测 YOLO 版本，用于 config.version = Unknown 时。
 * 只做「明显是 YOLO26」的判定，其余一律交回原有 YOLOv11 分支。
 */
YoloVersion detectVersion(
    const YoloModelConfig& config,
    const RknnModelInfo& model)
{
    (void)config;

    if (model.outputs.size() == 2) {
        const auto& a = model.outputs[0];
        const auto& b = model.outputs[1];

        if (a.dims.size() != 3 || b.dims.size() != 3)
            return YoloVersion::Unknown;

        const int a1 = static_cast<int>(a.dims[1]);
        const int a2 = static_cast<int>(a.dims[2]);
        const int b1 = static_cast<int>(b.dims[1]);
        const int b2 = static_cast<int>(b.dims[2]);

        /* 一个分支 4 通道（框），另一个分支是类别分数；anchor 数要一致。 */
        if ((a1 == 4 && a2 != 4) || (a2 == 4 && a1 != 4) ||
            (b1 == 4 && b2 != 4) || (b2 == 4 && b1 != 4)) {
            const int anchors_a = a2 == 4 ? a1 : a2;
            const int anchors_b = b2 == 4 ? b1 : b2;

            if (anchors_a == anchors_b)
                return YoloVersion::YOLOv26;
        }
    }

    return YoloVersion::Unknown;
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

    /*
     * version == Unknown 时按输出结构自动判断：
     *   1 个输出且最后一维是 6        -> YOLOv26 端到端
     *   2 个输出，一个通道 4、另一个通道 nc
     *     且两者 anchor 数相同       -> YOLOv26 one2one 截断模型
     * 其余交给下面的 YOLOv11 分支。
     */
    if (config.version == YoloVersion::Unknown)
        descriptor.version = detectVersion(config, model);

    if (model.outputs.size() == 1) {
        const auto& out = model.outputs[0];
        const bool end2end_shape =
            out.dims.size() == 3 &&
            (out.dims[2] == 6 || out.dims[1] == 6);

        if (end2end_shape &&
            descriptor.version == YoloVersion::Unknown)
            descriptor.version = YoloVersion::YOLOv26;

        if (descriptor.version == YoloVersion::YOLOv26)
            descriptor.task = YoloTask::HBB;

        return inspectDecoded(config, model, descriptor, error);
    }

    /*
     * YOLO26 one2one：先按截断双分支（scores + boxes）去认。
     * YOLO26 是 HBB 检测头，目前只支持 HBB。
     */
    if (descriptor.version == YoloVersion::YOLOv26) {
        descriptor.task = YoloTask::HBB;

        if (inspectYolo26OneToOne(
                config, model, descriptor, error))
            return true;

        error = "unsupported YOLO26 output layout: "
                "expect 2 outputs: (1,nc,N) class scores "
                "and (1,4,N) boxes (truncated model)";
        return false;
    }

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
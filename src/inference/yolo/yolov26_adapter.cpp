#include "rkvision/inference/yolo/yolov26_adapter.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <vector>

namespace rkvision {

namespace {

float fp16ToFloat(uint16_t h)
{
    const uint32_t sign = (h & 0x8000u) << 16;
    uint32_t exponent = (h >> 10) & 0x1fu;
    uint32_t mantissa = h & 0x03ffu;
    uint32_t bits = 0;

    if (exponent == 0) {
        if (mantissa == 0) {
            bits = sign;
        }
        else {
            exponent = 1;

            while ((mantissa & 0x0400u) == 0) {
                mantissa <<= 1;
                --exponent;
            }

            mantissa &= 0x03ffu;
            exponent += 127 - 15;

            bits = sign | (exponent << 23) | (mantissa << 13);
        }
    }
    else if (exponent == 31) {
        bits = sign | 0x7f800000u | (mantissa << 13);
    }
    else {
        exponent += 127 - 15;
        bits = sign | (exponent << 23) | (mantissa << 13);
    }

    float value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

/*
 * 按 tensor 的量化参数把第 index 个元素读成 float。
 * 支持 INT8 / UINT8 / FP16 / FP32 四种输出类型。
 */
float tensorValue(const RawTensor& tensor, size_t index)
{
    const auto& info = tensor.info;

    switch (info.data_type) {
    case TensorDataType::Int8: {
        const auto* p =
            reinterpret_cast<const int8_t*>(tensor.bytes());

        return
            (static_cast<int>(p[index]) - info.zero_point) *
            info.scale;
    }

    case TensorDataType::UInt8: {
        const auto* p =
            reinterpret_cast<const uint8_t*>(tensor.bytes());

        return
            (static_cast<int>(p[index]) - info.zero_point) *
            info.scale;
    }

    case TensorDataType::Float16: {
        const auto* p =
            reinterpret_cast<const uint16_t*>(tensor.bytes());

        return fp16ToFloat(p[index]);
    }

    case TensorDataType::Float32: {
        const auto* p =
            reinterpret_cast<const float*>(tensor.bytes());

        return p[index];
    }

    default:
        return std::numeric_limits<float>::quiet_NaN();
    }
}

/*
 * 把一个 3 维输出理解为 [1, major, minor] 的二维矩阵，
 * 返回 (major 是否是通道维)。
 *
 * YOLO26 截断输出的两种常见形态：
 *   scores: (1, nc, N)  或 (1, N, nc)
 *   boxes : (1, 4,  N)  或 (1, N, 4)
 * RKNN 有时会把最后一维挪到前面，所以两种都要认。
 */
struct MatrixView
{
    int major = 0;   // 第一段长度（通道数）
    int minor = 0;   // 第二段长度（anchor 数）
    bool channel_major = true;

    // 以 (channel, anchor) 取下标
    size_t at(int channel, int anchor) const
    {
        return channel_major
            ? static_cast<size_t>(channel) * minor + anchor
            : static_cast<size_t>(anchor) * major + channel;
    }
};

bool makeMatrixView(
    const TensorInfo& info,
    int expected_channels,
    MatrixView& view)
{
    if (info.dims.size() != 3 || info.dims[0] != 1)
        return false;

    const int d1 = static_cast<int>(info.dims[1]);
    const int d2 = static_cast<int>(info.dims[2]);

    if (d1 == expected_channels && d2 != expected_channels) {
        view.major = d1;
        view.minor = d2;
        view.channel_major = true;
        return true;
    }

    if (d2 == expected_channels && d1 != expected_channels) {
        view.major = d2;
        view.minor = d1;
        view.channel_major = false;
        return true;
    }

    /*
     * 单类模型时 scores 的 dims 可能是 (1, 1, 8400)：
     * d1 == 1 == nc 且 d2 = 8400，上面第一个分支已经处理。
     * 这里只兜底「两维相等」的病态情况，按 anchor 多的那一维当 minor。
     */
    if (d1 == expected_channels && d2 == expected_channels)
        return false;

    return false;
}

} // namespace

bool YoloV26Adapter::decode(
    const YoloModelDescriptor& descriptor,
    const std::vector<RawTensor>& outputs,
    float confidence_threshold,
    std::vector<YoloCandidate>& candidates,
    std::string& error) const
{
    candidates.clear();
    error.clear();

    if (descriptor.version != YoloVersion::YOLOv26) {
        error = "YoloV26Adapter received non YOLO26 model";
        return false;
    }

    switch (descriptor.schema) {
    case YoloOutputSchema::OneToOneScoreBox:
        return decodeOneToOneScoreBox(
            descriptor,
            outputs,
            confidence_threshold,
            candidates,
            error);

    case YoloOutputSchema::End2EndDetections:
        return decodeEnd2End(
            descriptor,
            outputs,
            confidence_threshold,
            candidates,
            error);

    default:
        error =
            "unsupported YOLO26 schema " +
            std::to_string(static_cast<int>(descriptor.schema));
        return false;
    }
}

/*
 * 截断双分支解码：scores (1, nc, N) + boxes (1, 4, N)。
 *
 * 流程（与 rknn_model_zoo/examples/yolo26 的 post_process 一致）：
 *   1. 每个 anchor 取最大类别分数与其类别
 *   2. 分数 < 阈值就丢掉
 *   3. 剩下的按分数从高到低排序
 *   —— 不 NMS，YOLO26 的 one2one 头已经是一对一分配。
 */
bool YoloV26Adapter::decodeOneToOneScoreBox(
    const YoloModelDescriptor& descriptor,
    const std::vector<RawTensor>& outputs,
    float confidence_threshold,
    std::vector<YoloCandidate>& candidates,
    std::string& error) const
{
    if (descriptor.class_count <= 0) {
        error = "invalid YOLO26 class_count";
        return false;
    }

    if (descriptor.scales.empty()) {
        error = "YOLO26 descriptor has no output mapping";
        return false;
    }

    const auto& scale = descriptor.scales.front();

    if (scale.box_output < 0 || scale.class_output < 0 ||
        scale.box_output >= static_cast<int>(outputs.size()) ||
        scale.class_output >= static_cast<int>(outputs.size())) {
        error = "invalid YOLO26 output index";
        return false;
    }

    const auto& boxes = outputs[scale.box_output];
    const auto& scores = outputs[scale.class_output];

    MatrixView box_view;
    MatrixView score_view;

    if (!makeMatrixView(boxes.info, 4, box_view)) {
        error = "YOLO26 box tensor has unexpected shape";
        return false;
    }

    if (!makeMatrixView(scores.info, descriptor.class_count, score_view)) {
        error = "YOLO26 score tensor has unexpected shape";
        return false;
    }

    if (box_view.minor != score_view.minor) {
        error = "YOLO26 box/score anchor count mismatch";
        return false;
    }

    const int anchor_count = box_view.minor;

    struct Ranked
    {
        float score = 0.0f;
        int class_id = -1;
        int anchor = 0;
    };

    std::vector<Ranked> ranked;
    ranked.reserve(64);

    for (int i = 0; i < anchor_count; ++i) {
        float best_score = -std::numeric_limits<float>::infinity();
        int best_class = -1;

        for (int c = 0; c < descriptor.class_count; ++c) {
            const float score =
                tensorValue(scores, score_view.at(c, i));

            if (score > best_score) {
                best_score = score;
                best_class = c;
            }
        }

        if (best_class < 0 || !(best_score >= confidence_threshold))
            continue;

        ranked.push_back({ best_score, best_class, i });
    }

    std::sort(
        ranked.begin(),
        ranked.end(),
        [](const Ranked& a, const Ranked& b) {
            return a.score > b.score;
        });

    const int limit = descriptor.candidate_count > 0
        ? descriptor.candidate_count
        : static_cast<int>(ranked.size());

    const int count =
        std::min<int>(static_cast<int>(ranked.size()), limit);

    candidates.reserve(static_cast<size_t>(count));

    for (int k = 0; k < count; ++k) {
        const auto& r = ranked[static_cast<size_t>(k)];

        const float x1 = tensorValue(boxes, box_view.at(0, r.anchor));
        const float y1 = tensorValue(boxes, box_view.at(1, r.anchor));
        const float x2 = tensorValue(boxes, box_view.at(2, r.anchor));
        const float y2 = tensorValue(boxes, box_view.at(3, r.anchor));

        if (!(x2 > x1) || !(y2 > y1))
            continue;

        YoloCandidate candidate;

        candidate.class_id = r.class_id;
        candidate.score = r.score;
        candidate.cx = (x1 + x2) * 0.5f;
        candidate.cy = (y1 + y2) * 0.5f;
        candidate.width = x2 - x1;
        candidate.height = y2 - y1;
        candidate.angle = 0.0f;

        candidates.push_back(candidate);
    }

    return true;
}

/*
 * 端到端输出解码：(1, N, 6)，每行 (x1, y1, x2, y2, score, class_id)。
 *
 * 这是 YOLO26 ONNX 的原始输出形态（模型内部已完成 TopK）。
 * RKNN 目前无法转换这条路径（TopK/GatherElements/Mod/Range），
 * 保留它是为了「同一份 ONNX 用 onnxruntime 跑对照」时能直接复用板端代码。
 */
bool YoloV26Adapter::decodeEnd2End(
    const YoloModelDescriptor& descriptor,
    const std::vector<RawTensor>& outputs,
    float confidence_threshold,
    std::vector<YoloCandidate>& candidates,
    std::string& error) const
{
    if (outputs.size() != 1) {
        error = "end2end YOLO26 expects exactly one output";
        return false;
    }

    const auto& out = outputs.front();

    if (out.info.dims.size() != 3) {
        error = "end2end YOLO26 output must be 3-D";
        return false;
    }

    int rows = 0;
    int cols = 0;

    if (out.info.dims[2] == 6) {
        rows = static_cast<int>(out.info.dims[1]);
        cols = 6;
    }
    else if (out.info.dims[1] == 6) {
        rows = static_cast<int>(out.info.dims[2]);
        cols = 6;
    }
    else {
        error = "end2end YOLO26 output must have 6 columns";
        return false;
    }

    (void)cols;

    candidates.reserve(32);

    for (int r = 0; r < rows; ++r) {
        const size_t base = static_cast<size_t>(r) * 6;

        const float x1 = tensorValue(out, base + 0);
        const float y1 = tensorValue(out, base + 1);
        const float x2 = tensorValue(out, base + 2);
        const float y2 = tensorValue(out, base + 3);
        const float score = tensorValue(out, base + 4);
        const float cls = tensorValue(out, base + 5);

        if (!(score >= confidence_threshold))
            continue;

        if (!(x2 > x1) || !(y2 > y1))
            continue;

        YoloCandidate candidate;

        candidate.class_id = static_cast<int>(std::lround(cls));
        candidate.score = score;
        candidate.cx = (x1 + x2) * 0.5f;
        candidate.cy = (y1 + y2) * 0.5f;
        candidate.width = x2 - x1;
        candidate.height = y2 - y1;
        candidate.angle = 0.0f;

        candidates.push_back(candidate);
    }

    (void)descriptor;

    return true;
}

} // namespace rkvision

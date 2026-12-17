#pragma once

#include "rkvision/inference/yolo/yolo_output_decoder.h"

namespace rkvision {

/*
 * YOLO26 输出解码器。
 *
 * YOLO26 用的是 one2one 检测头，模型自己就完成了候选框挑选（TopK），
 * 因此**不需要 NMS**，也不需要 YOLOv8/v11 那套 DFL 回归。
 *
 * 支持两种输出形态：
 *
 * 1) OneToOneScoreBox —— 推荐形态。
 *    板端 RKNN 无法直接转换 YOLO26 ONNX 末尾的 TopK / GatherElements / Mod
 *    等算子，所以转换时（见 tools/convert_yolo26_rknn.py）把模型截断成两个分支：
 *
 *        scores: (1, nc, N)   类别分数（模型内已做完 sigmoid）
 *        boxes : (1, 4,  N)   x1, y1, x2, y2（模型输入坐标系，单位像素）
 *
 *    其中 N = 8400（640x640 输入时 80x80 + 40x40 + 20x20）。
 *    解码 = 每个 anchor 取最大类别分数 → 阈值过滤 → 按分数排序取 TopK。
 *
 * 2) End2End —— ONNX 原始输出 (1, 300, 6)，每行是
 *    (x1, y1, x2, y2, score, class_id)，已经是最终结果。
 *    仅用于对照验证或将来 RKNN 支持该算子图时直接使用。
 */
class YoloV26Adapter final : public IYoloOutputDecoder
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
    bool decodeOneToOneScoreBox(
        const YoloModelDescriptor& descriptor,
        const std::vector<RawTensor>& outputs,
        float confidence_threshold,
        std::vector<YoloCandidate>& candidates,
        std::string& error
    ) const;

    bool decodeEnd2End(
        const YoloModelDescriptor& descriptor,
        const std::vector<RawTensor>& outputs,
        float confidence_threshold,
        std::vector<YoloCandidate>& candidates,
        std::string& error
    ) const;
};

} // namespace rkvision

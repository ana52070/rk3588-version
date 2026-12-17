#pragma once

#include <cstdint>
#include <string>
#include <vector>
#include <cstddef>

namespace rkvision {

// YOLO 模型版本。以后可以继续扩展 YOLOv6、v7、v9 等。
enum class YoloVersion
{
    Unknown,
    YOLOv5,
    YOLOv8,
    YOLOv11,
    // YOLO26: one2one 检测头, 端到端输出, 无需 NMS
    YOLOv26
};

// 检测任务类型。
enum class YoloTask
{
    HBB,    // Horizontal Bounding Box，普通水平框
    OBB     // Oriented Bounding Box，旋转框
};

// 模型输出是否包含检测 head。
enum class YoloOutputType
{
    Unknown,
    WithHead,
    NoHead
};

// 模型精度。
enum class ModelPrecision
{
    Unknown,
    FP32,
    FP16,
    INT8,
    UINT8
};

enum class RknnCore
{
    Auto,
    Core0,
    Core1,
    Core2,
    Core01,
    Core012
};

// Tensor 数据排列格式。
enum class TensorLayout
{
    Unknown,
    NCHW,
    NHWC,
    NC1HWC2
};

// Tensor 数据类型。
enum class TensorDataType
{
    Unknown,
    Float32,
    Float16,
    Int8,
    UInt8,
    Int16,
    UInt16,
    Int32,
    UInt32
};

// Tensor 量化方式。
enum class TensorQuantType
{
    Unknown,
    None,
    DFP,
    AffineAsymmetric
};


enum class YoloOutputSchema
{
    Auto,
    Unknown,

    // 模型已经完成 DFL/decode，输出 [1,C,N]。
    DecodedSingleTensor,

    // 每尺度：box DFL + class。
    SplitDflClass,

    // 每尺度：box DFL + class + angle。
    SplitDflClassAngle,

    // 每尺度：(box DFL + class) + angle。
    PackedDflClassAngle,

    // YOLO26 one2one：截断后的双分支
    //   scores (1, nc, N)  +  boxes (1, 4, N)
    // 没有 DFL、没有 objectness，且不需要 NMS。
    OneToOneScoreBox,

    // YOLO26 端到端输出：(1, 300, 6)，每行 (x1, y1, x2, y2, score, cls)。
    End2EndDetections
};

struct YoloScaleInfo
{
    int grid_width = 0;
    int grid_height = 0;

    int stride = 0;

    int box_output = -1;
    int class_output = -1;
    int angle_output = -1;

    bool box_class_packed = false;
};

struct YoloModelDescriptor
{
    YoloVersion version = YoloVersion::Unknown;
    YoloTask task = YoloTask::HBB;
    YoloOutputType output_type = YoloOutputType::Unknown;
    YoloOutputSchema schema = YoloOutputSchema::Unknown;

    int input_width = 0;
    int input_height = 0;
    int input_channels = 0;

    int class_count = 0;
    int reg_max = 0;

    int candidate_count = 0;

    std::vector<YoloScaleInfo> scales;

    /*
     * 该模型是否还需要 NMS。
     * YOLOv5/v8/v11 是 one-to-many 头，必须 NMS；
     * YOLO26 是 one2one 头（模型内 TopK 一对一分配），**不需要 NMS**。
     */
    bool nms_required = true;
};

/*
 * 从 RKNN Runtime 实际查询得到的 tensor 信息。
 * 注意：这不是配置，而是模型真正告诉我们的信息。
 */
struct TensorInfo
{
    uint32_t index = 0;
    std::string name;

    std::vector<uint32_t> dims;

    uint32_t element_count = 0;
    uint32_t size_bytes = 0;

    TensorLayout layout = TensorLayout::Unknown;
    TensorDataType data_type = TensorDataType::Unknown;
    TensorQuantType quant_type = TensorQuantType::Unknown;

    int32_t zero_point = 0;
    float scale = 1.0f;

    uint32_t width_stride = 0;
    uint32_t size_with_stride = 0;
};

/*
 * 整个 RKNN 模型的运行时信息。
 *
 * 以后 YoloDetector 加载模型后，会拿这份信息检查：
 * 配置文件写的 input size 是否和真实模型一致。
 */
struct RknnModelInfo
{
    std::string sdk_version;
    std::string driver_version;

    std::vector<TensorInfo> inputs;
    std::vector<TensorInfo> outputs;
};

/*
 * YOLO 模型的人为配置。
 *
 * 和 RknnModelInfo 不一样：
 * RknnModelInfo 是模型实际查询出来的；
 * YoloModelConfig 是我们告诉程序“应该如何解释这个模型”。
 */
struct YoloModelConfig
{
    std::string model_path;

    YoloVersion version = YoloVersion::Unknown;
    YoloTask task = YoloTask::HBB;
    YoloOutputType output_type = YoloOutputType::Unknown;
    ModelPrecision precision = ModelPrecision::Unknown;

    int input_width = 0;
    int input_height = 0;
    int input_channels = 3;

    int class_count = 0;

    float confidence_threshold = 0.25f;
    float nms_threshold = 0.45f;

    YoloOutputSchema schema = YoloOutputSchema::Auto;

    // YOLOv8/v11 DFL 默认通常是 16。
    // 对特殊模型可以通过配置覆盖。
    int reg_max = 16;


    RknnCore core = RknnCore::Auto;

    /*
     * YOLO26 one2one 头部最多保留多少个候选（TopK 上限）。
     * 对应 ONNX 里 TopK 的 K，官方 300。
     */
    int max_candidates = 300;
};



/*
YoloModelConfig
= 用户告诉程序希望怎么解释

YoloModelDescriptor
= Inspector 根据真实 RKNN tensor 得出的结果
*/



struct RawTensor
{
    TensorInfo info;
    std::vector<uint8_t> data;

    const uint8_t* external_data = nullptr;
    size_t external_size = 0;

    const uint8_t* bytes() const
    {
        return external_data
            ? external_data
            : data.data();
    }

    size_t byteSize() const
    {
        return external_data
            ? external_size
            : data.size();
    }

    bool isView() const
    {
        return external_data != nullptr;
    }
};

} // namespace rkvision
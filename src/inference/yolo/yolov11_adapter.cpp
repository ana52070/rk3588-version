#include "rkvision/inference/yolo/yolov11_adapter.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <cstring>



namespace rkvision {

namespace {

constexpr float PI =
    3.14159265358979323846f;


float sigmoid(float x)
{
    if (x >= 0.0f)
        return 1.0f /
            (1.0f + std::exp(-x));


    const float e =
        std::exp(x);


    return e /
        (1.0f + e);
}



bool validNchw(
    const RawTensor& tensor)
{
    return tensor.info.layout ==
               TensorLayout::NCHW &&
           tensor.info.dims.size() == 4 &&
           tensor.info.dims[0] == 1;
}




float readInt8Nchw(
    const RawTensor& tensor,
    int channel,
    int y,
    int x)
{
    const int height =
        tensor.info.dims[2];


    const int width =
        tensor.info.dims[3];


    const size_t index =
        (
            static_cast<size_t>(channel)
            *
            height
            +
            y
        )
        *
        width
        +
        x;


    const auto* data =
        reinterpret_cast<const int8_t*>(
            tensor.bytes()
        );


    const int q =
        static_cast<int>(
            data[index]
        );


    return
        (
            q -
            tensor.info.zero_point
        )
        *
        tensor.info.scale;
}





float decodeDfl(
    const RawTensor& box,
    int side,
    int reg_max,
    int y,
    int x)
{
    const int base_channel =
        side * reg_max;



    float max_logit =
        -std::numeric_limits<float>::infinity();



    for(int i = 0;
        i < reg_max;
        i++)
    {
        float value =
            readInt8Nchw(
                box,
                base_channel + i,
                y,
                x
            );


        max_logit =
            std::max(
                max_logit,
                value
            );
    }




    float sum = 0.0f;

    float weighted_sum = 0.0f;



    for(int i = 0;
        i < reg_max;
        i++)
    {
        float value =
            readInt8Nchw(
                box,
                base_channel + i,
                y,
                x
            );


        float probability =
            std::exp(
                value - max_logit
            );


        sum += probability;


        weighted_sum +=
            probability * i;
    }



    if(sum <= 0.0f)
        return 0.0f;



    return weighted_sum / sum;
}


static float hbbSigmoid(float x)
{
    return 1.0f / (1.0f + std::exp(-x));
}


static float fp16ToFloat(uint16_t h)
{
    const uint32_t sign = (h & 0x8000u) << 16;
    uint32_t exponent = (h >> 10) & 0x1fu;
    uint32_t mantissa = h & 0x03ffu;
    uint32_t bits;

    if (exponent == 0) {
        if (mantissa == 0) {
            bits = sign;
        } else {
            exponent = 1;
            while ((mantissa & 0x0400u) == 0) {
                mantissa <<= 1;
                --exponent;
            }

            mantissa &= 0x03ffu;
            exponent += 127 - 15;

            bits =
                sign |
                (exponent << 23) |
                (mantissa << 13);
        }
    }
    else if (exponent == 31) {
        bits =
            sign |
            0x7f800000u |
            (mantissa << 13);
    }
    else {
        exponent += 127 - 15;

        bits =
            sign |
            (exponent << 23) |
            (mantissa << 13);
    }

    float value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}


static float hbbTensorValue(
    const RawTensor& tensor,
    size_t index)
{
    const auto& info = tensor.info;

    switch (info.data_type) {
    case TensorDataType::Int8: {
        const auto* p =
            reinterpret_cast<const int8_t*>(
                tensor.bytes());

        return
            (static_cast<int>(p[index]) -
             info.zero_point) *
            info.scale;
    }

    case TensorDataType::UInt8: {
        const auto* p =
            reinterpret_cast<const uint8_t*>(
                tensor.bytes());

        return
            (static_cast<int>(p[index]) -
             info.zero_point) *
            info.scale;
    }

    case TensorDataType::Float16: {
        const auto* p =
            reinterpret_cast<const uint16_t*>(
                tensor.bytes());

        return fp16ToFloat(p[index]);
    }

    case TensorDataType::Float32: {
        const auto* p =
            reinterpret_cast<const float*>(
                tensor.bytes());

        return p[index];
    }

    default:
        return std::numeric_limits<float>::quiet_NaN();
    }
}


static float hbbDflExpectation(
    const RawTensor& box,
    int side,
    int reg_max,
    int grid_x,
    int grid_y,
    int grid_width,
    int grid_height)
{
    float max_logit =
        -std::numeric_limits<float>::infinity();

    for (int i = 0; i < reg_max; ++i) {
        const int channel = side * reg_max + i;

        const size_t index =
            (static_cast<size_t>(channel) * grid_height + grid_y)
            * grid_width + grid_x;

        max_logit = std::max(
            max_logit,
            hbbTensorValue(box, index));
    }

    float sum = 0.0f;
    float weighted = 0.0f;

    for (int i = 0; i < reg_max; ++i) {
        const int channel = side * reg_max + i;

        const size_t index =
            (static_cast<size_t>(channel) * grid_height + grid_y)
            * grid_width + grid_x;

        const float e = std::exp(
            hbbTensorValue(box, index) - max_logit);

        sum += e;
        weighted += e * static_cast<float>(i);
    }

    return sum > 0.0f ? weighted / sum : 0.0f;
}


static bool decodeHbbSplitDflClass(
    const YoloModelDescriptor& descriptor,
    const std::vector<RawTensor>& outputs,
    float threshold,
    std::vector<YoloCandidate>& candidates,
    std::string& error)
{
    if (descriptor.task != YoloTask::HBB) {
        error = "SplitDflClass requires HBB task";
        return false;
    }

    if (descriptor.reg_max <= 0 ||
        descriptor.class_count <= 0) {
        error = "invalid reg_max or class_count";
        return false;
    }

    for (const auto& scale : descriptor.scales) {
        if (scale.box_output < 0 ||
            scale.class_output < 0 ||
            scale.box_output >= static_cast<int>(outputs.size()) ||
            scale.class_output >= static_cast<int>(outputs.size())) {
            error = "invalid HBB output index";
            return false;
        }

        const auto& box =
            outputs[scale.box_output];

        const auto& cls =
            outputs[scale.class_output];

        const int gw = scale.grid_width;
        const int gh = scale.grid_height;
        const int stride = scale.stride;

        if (gw <= 0 || gh <= 0 || stride <= 0) {
            error = "invalid HBB scale";
            return false;
        }

        for (int y = 0; y < gh; ++y) {
            for (int x = 0; x < gw; ++x) {
                int best_class = -1;
                float best_score = 0.0f;

                for (int c = 0;
                     c < descriptor.class_count;
                     ++c) {
                    const size_t index =
                        (static_cast<size_t>(c) * gh + y)
                        * gw + x;

                    const float raw =
                        hbbTensorValue(cls, index);

                    const float score =
                        hbbSigmoid(raw);

                    if (score > best_score) {
                        best_score = score;
                        best_class = c;
                    }
                }

                if (best_class < 0 ||
                    best_score < threshold)
                    continue;

                const float left =
                    hbbDflExpectation(
                        box, 0, descriptor.reg_max,
                        x, y, gw, gh);

                const float top =
                    hbbDflExpectation(
                        box, 1, descriptor.reg_max,
                        x, y, gw, gh);

                const float right =
                    hbbDflExpectation(
                        box, 2, descriptor.reg_max,
                        x, y, gw, gh);

                const float bottom =
                    hbbDflExpectation(
                        box, 3, descriptor.reg_max,
                        x, y, gw, gh);

                const float anchor_x =
                    static_cast<float>(x) + 0.5f;

                const float anchor_y =
                    static_cast<float>(y) + 0.5f;

                const float x1 =
                    (anchor_x - left) * stride;

                const float y1 =
                    (anchor_y - top) * stride;

                const float x2 =
                    (anchor_x + right) * stride;

                const float y2 =
                    (anchor_y + bottom) * stride;

                YoloCandidate candidate;

                candidate.class_id = best_class;
                candidate.score = best_score;

                candidate.cx =
                    (x1 + x2) * 0.5f;

                candidate.cy =
                    (y1 + y2) * 0.5f;

                candidate.width =
                    x2 - x1;

                candidate.height =
                    y2 - y1;

                candidate.angle = 0.0f;

                candidates.push_back(candidate);
            }
        }
    }

    return true;
}


}

bool YoloV11Adapter::decode(
    const YoloModelDescriptor& descriptor,
    const std::vector<RawTensor>& outputs,
    float confidence_threshold,
    std::vector<YoloCandidate>& candidates,
    std::string& error) const
{
    candidates.clear();
    error.clear();

    if (descriptor.version != YoloVersion::YOLOv11) {
        error = "YoloV11Adapter received non YOLO11 model";
        return false;
    }

    switch (descriptor.schema) {
    case YoloOutputSchema::SplitDflClass:
        return decodeHbbSplitDflClass(
            descriptor,
            outputs,
            confidence_threshold,
            candidates,
            error);

    case YoloOutputSchema::SplitDflClassAngle:
        return decodeSplitDflClassAngle(
            descriptor,
            outputs,
            confidence_threshold,
            candidates,
            error);

    default:
        error =
            "unsupported YOLO11 schema " +
            std::to_string(
                static_cast<int>(descriptor.schema));
        return false;
    }
}


bool YoloV11Adapter::decodeSplitDflClassAngle(
    const YoloModelDescriptor& descriptor,
    const std::vector<RawTensor>& outputs,
    float confidence_threshold,
    std::vector<YoloCandidate>& candidates,
    std::string& error) const
{


    if(descriptor.reg_max <= 0 ||
       descriptor.class_count <= 0)
    {
        error =
            "invalid YOLO11 descriptor";

        return false;
    }

    for(const auto& scale :
        descriptor.scales)
    {

        if(scale.box_output < 0 ||
           scale.class_output < 0 ||
           scale.angle_output < 0)
        {
            error =
                "invalid output mapping";

            return false;
        }



        const RawTensor& box =
            outputs[
                scale.box_output
            ];


        const RawTensor& cls =
            outputs[
                scale.class_output
            ];


        const RawTensor& angle =
            outputs[
                scale.angle_output
            ];



        if(!validNchw(box) ||
           !validNchw(cls) ||
           !validNchw(angle))
        {
            error =
                "output is not NCHW";

            return false;
        }



        const int height =
            scale.grid_height;


        const int width =
            scale.grid_width;


        const int stride =
            scale.stride;



        for(int y = 0;
            y < height;
            y++)
        {

            for(int x = 0;
                x < width;
                x++)
            {


                int best_class = -1;


                float best_score = 0.0f;



                for(int c = 0;
                    c < descriptor.class_count;
                    c++)
                {

                    float raw =
                        readInt8Nchw(
                            cls,
                            c,
                            y,
                            x
                        );


                    float score =
                        sigmoid(raw);


                    if(score >
                       best_score)
                    {
                        best_score = score;

                        best_class = c;
                    }
                }

                if(best_score <
                   confidence_threshold)
                    continue;




                float raw_angle =
                    readInt8Nchw(
                        angle,
                        0,
                        y,
                        x
                    );



                /* 角度解码与官方 Rockchip demo 保持一致：
                 *   theta = (raw - 0.25) * PI
                 * 官方 process_obb_fp32 不做 sigmoid（该模型的 angle 输出
                 * 在模型内已按此约定训练，实测范围约 [-1.4, 1.1]）。
                 * 之前这里先做了 sigmoid，导致旋转框朝向错误。 */
                float theta =
                    (
                        raw_angle
                        -
                        0.25f
                    )
                    *
                    PI;





                float left =
                    decodeDfl(
                        box,
                        0,
                        descriptor.reg_max,
                        y,
                        x
                    );


                float top =
                    decodeDfl(
                        box,
                        1,
                        descriptor.reg_max,
                        y,
                        x
                    );


                float right =
                    decodeDfl(
                        box,
                        2,
                        descriptor.reg_max,
                        y,
                        x
                    );


                float bottom =
                    decodeDfl(
                        box,
                        3,
                        descriptor.reg_max,
                        y,
                        x
                    );




                float anchor_x =
                    x + 0.5f;


                float anchor_y =
                    y + 0.5f;




                float offset_x =
                    (right-left)
                    *
                    0.5f;


                float offset_y =
                    (bottom-top)
                    *
                    0.5f;




                float cos_a =
                    std::cos(theta);


                float sin_a =
                    std::sin(theta);




                YoloCandidate candidate;



                candidate.class_id =
                    best_class;


                candidate.score =
                    best_score;




                candidate.cx =
                    (
                        offset_x*cos_a
                        -
                        offset_y*sin_a
                        +
                        anchor_x
                    )
                    *
                    stride;




                candidate.cy =
                    (
                        offset_x*sin_a
                        +
                        offset_y*cos_a
                        +
                        anchor_y
                    )
                    *
                    stride;




                candidate.width =
                    (
                        left + right
                    )
                    *
                    stride;



                candidate.height =
                    (
                        top + bottom
                    )
                    *
                    stride;



                candidate.angle =
                    theta;



                candidates.push_back(
                    candidate
                );

            }
        }
    }




    return true;
}


} // namespace rkvision
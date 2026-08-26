#pragma once

#include <cstddef>
#include <cstdint>

#include "rkvision/common/image_types.h"

namespace rkvision {

class RgaPreprocessor
{
public:
    RgaPreprocessor() = default;
    ~RgaPreprocessor() = default;

    // 普通 resize + NV12 -> RGB。
    bool resizeToRgb(
        const DmaFrame& src,
        int dst_width,
        int dst_height,
        TensorImage& dst
    );

    // 保持宽高比 resize，并补边到模型输入尺寸。
    bool letterboxToRgb(
        const DmaFrame& src,
        int model_width,
        int model_height,
        TensorImage& dst,
        LetterboxInfo& info
    );

    bool toRgb(
    const DmaFrame& input,
    TensorImage& output);


    bool letterboxToRgbDma(
        const DmaFrame& src,
        int dst_fd,
        size_t dst_buffer_size,
        int dst_width,
        int dst_height,
        int dst_width_stride,
        LetterboxInfo& info);


};

} // namespace rkvision
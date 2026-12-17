#include "rkvision/image/rga_preprocessor.h"

#include <iostream>
#include <cstring>
#include <rga/im2d.h>
#include <algorithm>

namespace rkvision {



bool RgaPreprocessor::letterboxToRgbDma(
    const DmaFrame& src,
    int dst_fd,
    size_t dst_buffer_size,
    int dst_width,
    int dst_height,
    int dst_width_stride,
    LetterboxInfo& info)
{
    if (src.dma_fd < 0 ||
        src.format != PixelFormat::NV12 ||
        src.buffer_size == 0 ||
        src.width <= 0 ||
        src.height <= 0 ||
        dst_fd < 0 ||
        dst_buffer_size == 0 ||
        dst_width <= 0 ||
        dst_height <= 0 ||
        dst_width_stride < dst_width) {
        std::cerr << "[RGA] invalid DMA letterbox input\n";
        return false;
    }

    const float scale_x =
        static_cast<float>(dst_width) /
        static_cast<float>(src.width);

    const float scale_y =
        static_cast<float>(dst_height) /
        static_cast<float>(src.height);

    const float scale = std::min(scale_x, scale_y);

    int resized_width =
        static_cast<int>(src.width * scale);

    int resized_height =
        static_cast<int>(src.height * scale);

    resized_width &= ~1;
    resized_height &= ~1;

    const int pad_x =
        (dst_width - resized_width) / 2;

    const int pad_y =
        (dst_height - resized_height) / 2;

    rga_buffer_handle_t src_handle =
        importbuffer_fd(
            src.dma_fd,
            static_cast<int>(src.buffer_size));

    if (!src_handle) {
        std::cerr << "[RGA] import source fd failed: "
                  << imStrError() << '\n';
        return false;
    }

    rga_buffer_handle_t dst_handle =
        importbuffer_fd(
            dst_fd,
            static_cast<int>(dst_buffer_size));

    if (!dst_handle) {
        std::cerr << "[RGA] import destination fd failed: "
                  << imStrError() << '\n';

        releasebuffer_handle(src_handle);
        return false;
    }

    rga_buffer_t src_buffer = wrapbuffer_handle(
        src_handle,
        src.width,
        src.height,
        RK_FORMAT_YCbCr_420_SP,
        src.hor_stride,
        src.ver_stride);

    rga_buffer_t dst_buffer = wrapbuffer_handle(
        dst_handle,
        dst_width,
        dst_height,
        RK_FORMAT_RGB_888,
        dst_width_stride,
        dst_height);

    im_rect src_rect = {
        0, 0,
        src.width, src.height
    };

    im_rect dst_rect = {
        pad_x,
        pad_y,
        resized_width,
        resized_height
    };

    IM_STATUS status = imcheck(
        src_buffer,
        dst_buffer,
        src_rect,
        dst_rect);

    if (status != IM_STATUS_NOERROR) {
        std::cerr << "[RGA] DMA letterbox imcheck failed: "
                  << imStrError(status) << '\n';

        releasebuffer_handle(dst_handle);
        releasebuffer_handle(src_handle);
        return false;
    }

    status = improcess(
        src_buffer,
        dst_buffer,
        {},
        src_rect,
        dst_rect,
        {},
        IM_SYNC);

    releasebuffer_handle(dst_handle);
    releasebuffer_handle(src_handle);

    if (status != IM_STATUS_SUCCESS) {
        std::cerr << "[RGA] DMA letterbox failed: "
                  << imStrError(status) << '\n';
        return false;
    }

    info.scale = scale;
    info.pad_x = static_cast<float>(pad_x);
    info.pad_y = static_cast<float>(pad_y);

    info.src_width = src.width;
    info.src_height = src.height;

    info.dst_width = dst_width;
    info.dst_height = dst_height;

    return true;
}

bool RgaPreprocessor::resizeToRgb(
    const DmaFrame& src,
    int dst_width,
    int dst_height,
    TensorImage& dst)
{
    if (src.dma_fd < 0) {
        std::cerr << "[RGA] invalid dma fd\n";
        return false;
    }

    if (src.format != PixelFormat::NV12) {
        std::cerr << "[RGA] only NV12 input is supported\n";
        return false;
    }

    if (src.width <= 0 || src.height <= 0 ||
        dst_width <= 0 || dst_height <= 0) {
        std::cerr << "[RGA] invalid image size\n";
        return false;
    }

    if (src.buffer_size == 0) {
        std::cerr << "[RGA] invalid source buffer size\n";
        return false;
    }

    // 准备 RGB888 CPU 输出内存。
    dst.width = dst_width;
    dst.height = dst_height;
    dst.channels = 3;

    const size_t dst_buffer_size =
        static_cast<size_t>(dst_width) *
        static_cast<size_t>(dst_height) * 3;

    dst.data.resize(dst_buffer_size);

    /*
     * 输入是 MPP 的 DMA-BUF fd。
     * 先导入 RGA，获得一个 RGA handle。
     */
    rga_buffer_handle_t src_handle =
        importbuffer_fd(
            src.dma_fd,
            static_cast<int>(src.buffer_size)
        );

    if (!src_handle) {
        std::cerr << "[RGA] import source fd failed: "
                  << imStrError() << '\n';
        return false;
    }

    /*
     * 输出虽然是 std::vector 的 CPU virtual address，
     * 但也必须先 import 成 RGA handle。
     *
     * 这样 src 和 dst 两边都使用 handle，
     * 避免 handle / virtualaddr 混用。
     */
    rga_buffer_handle_t dst_handle =
        importbuffer_virtualaddr(
            dst.data.data(),
            static_cast<int>(dst_buffer_size)
        );

    if (!dst_handle) {
        std::cerr << "[RGA] import destination virtual address failed: "
                  << imStrError() << '\n';

        releasebuffer_handle(src_handle);
        return false;
    }

    /*
     * src:
     * 实际图像 1920x1080
     * 内存 stride 1920x1088
     */
    rga_buffer_t src_buffer = wrapbuffer_handle(
        src_handle,
        src.width,
        src.height,
        RK_FORMAT_YCbCr_420_SP,
        src.hor_stride,
        src.ver_stride
    );

    /*
     * dst:
     * RGB888 640x360
     * 当前没有额外 stride，所以 stride == width/height。
     */
    rga_buffer_t dst_buffer = wrapbuffer_handle(
        dst_handle,
        dst_width,
        dst_height,
        RK_FORMAT_RGB_888
    );

    /*
     * 先让 librga 检查参数。
     * 这个很有用，后面遇到 format/stride/alignment 问题时容易定位。
     */
    im_rect src_rect = {};
    im_rect dst_rect = {};

    IM_STATUS status = imcheck(
        src_buffer,
        dst_buffer,
        src_rect,
        dst_rect
    );

    if (status != IM_STATUS_NOERROR) {
        std::cerr << "[RGA] imcheck failed: "
                  << imStrError(status) << '\n';

        releasebuffer_handle(dst_handle);
        releasebuffer_handle(src_handle);
        return false;
    }

    /*
     * 一次完成：
     * 1920x1080 NV12
     *      ↓
     * resize
     *      ↓
     * 640x360 RGB888
     */
    status = improcess(
        src_buffer,
        dst_buffer,
        {},
        {},
        {},
        {},
        IM_SYNC
    );

    if (status != IM_STATUS_SUCCESS) {
        std::cerr << "[RGA] improcess failed: "
                  << imStrError(status) << '\n';

        releasebuffer_handle(dst_handle);
        releasebuffer_handle(src_handle);
        return false;
    }

    /*
     * releasebuffer_handle 只是解除 RGA 对这块内存的映射。
     *
     * dst.data 本身仍然属于 std::vector，
     * 所以 RGB 数据不会因为这里 release 而消失。
     */
    releasebuffer_handle(dst_handle);
    releasebuffer_handle(src_handle);

    return true;
}


bool RgaPreprocessor::letterboxToRgb(
    const DmaFrame& src,
    int model_width,
    int model_height,
    TensorImage& dst,
    LetterboxInfo& info)
{
    if (src.dma_fd < 0 || src.format != PixelFormat::NV12 ||
        src.width <= 0 || src.height <= 0 ||
        model_width <= 0 || model_height <= 0 ||
        src.buffer_size == 0) {
        std::cerr << "[RGA] invalid letterbox input\n";
        return false;
    }

    const float scale_x = static_cast<float>(model_width) / src.width;
    const float scale_y = static_cast<float>(model_height) / src.height;
    const float scale = std::min(scale_x, scale_y);

    int resized_width = static_cast<int>(src.width * scale);
    int resized_height = static_cast<int>(src.height * scale);
    resized_width &= ~1;
    resized_height &= ~1;

    const int pad_x = (model_width - resized_width) / 2;
    const int pad_y = (model_height - resized_height) / 2;

    dst.width = model_width;
    dst.height = model_height;
    dst.channels = 3;

    const size_t dst_size =
        static_cast<size_t>(model_width) *
        static_cast<size_t>(model_height) * 3;

    dst.data.resize(dst_size);

    rga_buffer_handle_t src_handle =
        importbuffer_fd(src.dma_fd, static_cast<int>(src.buffer_size));

    if (!src_handle) {
        std::cerr << "[RGA] import source fd failed: "
                  << imStrError() << '\n';
        return false;
    }

    rga_buffer_handle_t dst_handle =
        importbuffer_virtualaddr(
            dst.data.data(),
            static_cast<int>(dst_size));

    if (!dst_handle) {
        std::cerr << "[RGA] import destination failed: "
                  << imStrError() << '\n';
        releasebuffer_handle(src_handle);
        return false;
    }

    rga_buffer_t src_buffer = wrapbuffer_handle(
        src_handle,
        src.width,
        src.height,
        RK_FORMAT_YCbCr_420_SP,
        src.hor_stride,
        src.ver_stride);

    rga_buffer_t dst_buffer = wrapbuffer_handle(
        dst_handle,
        model_width,
        model_height,
        RK_FORMAT_RGB_888);

    IM_STATUS status;

    if (pad_x > 0 || pad_y > 0) {
        /*
         * 某些板子的 RGA 驱动（v1.3.7 / librga 2.1.0）不支持 COLORFILL
         * 这类 job，会报 "no core match" / Invalid argument。
         * 探测一次就知道，之后不必每次都试（否则每帧刷一堆驱动日志）。
         */
        static bool imfill_supported = true;

        im_rect fill_rect = {
            0, 0,
            model_width,
            model_height
        };

        status = imfill_supported
            ? imfill(dst_buffer, fill_rect, 0x00727272)
            : IM_STATUS_FAILED;

        if (status != IM_STATUS_SUCCESS) {
            if (imfill_supported) {
                imfill_supported = false;

                std::cerr
                    << "[RGA] imfill unsupported on this board ("
                    << imStrError(status)
                    << ") -> CPU padding fallback\n";
            }

            /*
             * 目标 buffer 本来就在 CPU 内存里，
             * 只有 pad 那几行需要 memset，代价很小。
             */
            const size_t row_bytes =
                static_cast<size_t>(model_width) * 3;

            uint8_t* base = dst.data.data();

            /* 上补边 */
            for (int y = 0; y < pad_y; ++y) {
                std::memset(
                    base + static_cast<size_t>(y) * row_bytes,
                    0x72,
                    row_bytes);
            }

            /* 下补边 */
            for (int y = pad_y + resized_height;
                 y < model_height;
                 ++y) {
                std::memset(
                    base + static_cast<size_t>(y) * row_bytes,
                    0x72,
                    row_bytes);
            }

            /* 中间区域左右补边 */
            for (int y = pad_y;
                 y < pad_y + resized_height;
                 ++y) {
                uint8_t* row =
                    base + static_cast<size_t>(y) * row_bytes;

                if (pad_x > 0) {
                    std::memset(
                        row,
                        0x72,
                        static_cast<size_t>(pad_x) * 3);
                }

                const int right_pad =
                    model_width - pad_x - resized_width;

                if (right_pad > 0) {
                    std::memset(
                        row +
                            static_cast<size_t>(
                                pad_x + resized_width) * 3,
                        0x72,
                        static_cast<size_t>(right_pad) * 3);
                }
            }

            status = IM_STATUS_SUCCESS;
        }
    }

    im_rect src_rect = {
        0, 0,
        src.width,
        src.height
    };

    im_rect dst_rect = {
        pad_x,
        pad_y,
        resized_width,
        resized_height
    };

    status = imcheck(
        src_buffer,
        dst_buffer,
        src_rect,
        dst_rect);

    if (status != IM_STATUS_NOERROR) {
        std::cerr << "[RGA] letterbox imcheck failed: "
                  << imStrError(status) << '\n';
        releasebuffer_handle(dst_handle);
        releasebuffer_handle(src_handle);
        return false;
    }

    status = improcess(
        src_buffer,
        dst_buffer,
        {},
        src_rect,
        dst_rect,
        {},
        IM_SYNC);

    if (status != IM_STATUS_SUCCESS) {
        std::cerr << "[RGA] letterbox improcess failed: "
                  << imStrError(status) << '\n';
        releasebuffer_handle(dst_handle);
        releasebuffer_handle(src_handle);
        return false;
    }

    releasebuffer_handle(dst_handle);
    releasebuffer_handle(src_handle);

    info.scale = scale;
    info.pad_x = static_cast<float>(pad_x);
    info.pad_y = static_cast<float>(pad_y);
    info.src_width = src.width;
    info.src_height = src.height;
    info.dst_width = model_width;
    info.dst_height = model_height;

    return true;
}

bool RgaPreprocessor::toRgb(
    const DmaFrame& input,
    TensorImage& output)
{
    LetterboxInfo dummy;

    return letterboxToRgb(
        input,
        input.width,
        input.height,
        output,
        dummy);
}



} // namespace rkvision
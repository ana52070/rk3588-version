#pragma once

#include <cstdint>
#include <memory>
#include <vector>
#include <cstddef>



namespace rkvision {


class BufferLease
{
public:
    virtual ~BufferLease() = default;
};


/*
 * PixelFormat
 * 用来表示一块图像内存的像素格式。
 * 同一张图片可以使用不同方式存储。
 * 比如：
 * RGB888   每一个像素：R G B   3 个 byte。
 * 而 NV12 则完全不同：
 * Y 平面 + UV 交错平面
 * 所以后面的模块必须知道：
 * 这个 buffer 到底是什么格式。
 */
enum class PixelFormat
{
    /*
     * 未知格式。
     * 默认状态。
     */
    Unknown,


    /*
     * NV12
     * RK3588 视频硬件解码之后非常常见的输出格式。
     * NV12 是一种 YUV 4:2:0 格式。
     * 假设：
     * width  = 4
     * height = 4
     * Y 平面大概：
     * Y Y Y Y
     * Y Y Y Y
     * Y Y Y Y
     * Y Y Y Y
     *
     * 然后 UV：
     *
     * U V U V
     * U V U V
     * 总大小通常约为：
     *
     * width * height * 1.5
     *
     * 比如：1920 × 1080 大约需要：1920 × 1080 × 3 / 2 字节。
     * MPP 解码：
     * H264/H265
     *      ↓
     * NV12
     *
     * 后面 RGA 会负责：
     * NV12
     *   ↓
     * RGB
     */
    NV12,


    /*
     * RGB888
     * 一个像素占三个 byte： R G B 比如一个红色像素：255 0 0
     * RKNN 的很多模型输入是 RGB。
     */
    RGB888,


    /*
     * BGR888
     * OpenCV 默认经常使用 BGR。一个像素：B G R
     * 比如红色： 0 0 255
     * 所以：RGB和BGR不能混淆。
     * 这是图像 AI 项目里非常经典的坑。
     */
    BGR888
};


/*
 * DmaFrame 这是整个 RK3588 项目里最重要的数据结构之一。
 * 它代表：“MPP 硬件解码出来的一帧图像”
 * 但是注意：它不是：std::vector<uint8_t>
 * 也不是：cv::Mat
 * 它主要表示：一块硬件 buffer。
 * 数据链：
 *
 * MPP
 *  ↓
 * MppBuffer
 *  ↓
 * DMA-BUF fd
 *  ↓
 * DmaFrame
 *  ↓
 * RGA
 *
 * 这样 CPU 就不用：
 * memcpy 一整张 1920x1080 图片。
 */
struct DmaFrame
{
    /*
     * dma_fd
     * 这是 Linux 文件描述符。
     * fd = file descriptor
     * 你以前可能见过：
     * int fd = open(...);
     * Linux 中：文件、socket、device、DMA-BUF
     * 都可以通过 fd 表示。
     * 这里这个 fd 不一定代表“普通文件”。
     * 它代表：一块 DMA-BUF 内存。
     * 举个概念：
     * MPP 解码得到：
     * MppBuffer buffer;
     * 然后：int fd = mpp_buffer_get_fd(buffer);
     * 我们就可以：
     * frame.dma_fd = fd;
     * 然后传给 RGA。
     * RGA 不需要 CPU 把数据复制出来。
     * 它直接：
     * fd
     * ↓
     * DMA
     * ↓
     * hardware
     * 默认 -1。
     * 因为 Linux 中合法 fd 通常 >= 0。
     * 所以：-1很适合表示：无效 fd。
     */
    int dma_fd = -1;


    /*
     * 图像实际宽度。比如：1920
     */
    int width = 0;


    /*
     * 图像实际高度。比如：1080
     */
    int height = 0;


    /*
     * horizontal stride
     * 横向步长。这个非常重要。
     * 初学图像处理时容易认为： width就等于：每一行占用的宽度。
     * 但硬件 buffer 不一定如此。
     * 假设图像实际：
     * width = 1920
     * 硬件为了内存对齐，
     * 可能分配：
     * hor_stride = 1920
     * 也可能：
     * hor_stride = 2048
     * 可以理解为：
     *
     *      有效图像
     * |----------------|
     * ##################
     *
     *      实际内存一行
     * |----------------------|
     * ##################......
     * 后面的点：
     * ......
     * 是 padding。
     * RGA 等硬件模块通常必须知道 stride，
     * 否则可能：
     * 花屏
     * 错位
     * 颜色错误
     * 访问越界
     */
    int hor_stride = 0;


    /*
     * vertical stride  纵向步长。
     * 同样的：height不一定等于：ver_stride
     * 比如：height = 1080
     * 为了硬件对齐：
     * ver_stride = 1088
     * 所以一块 buffer 的真实内存布局，
     * 不能只看：width × height
     * 必须看：stride。
     */
    int ver_stride = 0;

    
    // MPP 实际分配的底层 buffer 大小，单位：byte。
    size_t buffer_size = 0;


    /*
     * 当前 buffer 的像素格式。
     * MPP 解码后通常：PixelFormat::NV12
     */
    PixelFormat format = PixelFormat::Unknown;


    /*
     * 这一帧对应的视频 PTS。
     * 为什么解码以后还保存 PTS？
     * 因为后面可能需要：
     * 显示同步
     * FPS分析
     * 延迟分析
     * 检测结果对应视频帧
     * 保存录像
     * 从：EncodedPacket
     * 进入 MPP，
     * 解码后：
     * DmaFrame
     * 最好继续保留时间信息。
     */
    int64_t pts = 0;


    /*
     * owner
     * 这一项非常关键。
     * dma_fd 只是一个数字。
     *
     * 它并不自动保证背后的内存一直存在。
     * 举个危险例子：
     *
     * MPP：
     * MppFrame frame;
     * 获取：
     * fd = 12;
     * 然后我们保存：
     * DmaFrame.dma_fd = 12;
     * 如果这时：
     * mpp_frame_deinit(&frame);
     * 把 MPP frame 释放掉，
     * 那 fd 对应的 buffer 有可能已经不能继续安全使用。
     * 但是：
     * RGA
     * 可能还没处理。
     * 所以需要一个东西保证：
     * “只要 DmaFrame 还活着，
     *  底层 MPP buffer 就不能被释放。”
     * owner 就是干这个事情的。
     * std::shared_ptr
     * 是 C++ 智能指针。
     * 它会进行引用计数。
     * 假设：
     * DmaFrame A
     *    |
     *    └── owner
     *
     * DmaFrame B
     *    |
     *    └── owner
     * 都指向同一个底层对象。
     * shared_ptr 会记住：
     * reference_count = 2
     * A 销毁：
     * reference_count = 1
     * B 销毁：
     * reference_count = 0
     * ↓
     * 自动释放底层资源

    /*
     * 持有底层硬件 buffer 的生命周期。
     * 只要 DmaFrame 还存在，底层 buffer 就不能被释放。
     */
    std::shared_ptr<BufferLease> owner;
};


/*
 * TensorImage
 * 这个结构表示：
 * “已经处理好，准备交给 AI 模型的图片”
 * 例如：
 * 原始视频：
 * 1920 x 1080 NV12
 *
 *       ↓
 * RGA
 * resize + colorspace
 *       ↓
 * 640 x 640 RGB
 *       ↓
 * TensorImage
 *
 *       ↓
 * RKNN
 *
 *
 * 注意：
 *
 * 这是第一版简单实现。
 *
 * 它使用 CPU std::vector 保存数据。
 * 后期我们会优化成：
 * RGA
 * ↓
 * RKNN DMA buffer
 *
 * 直接写入 RKNN 的 input tensor。
 * 也就是说：TensorImage 以后可能会升级。
 */
struct TensorImage
{
    /*
     * 模型输入宽度。比如：640
     */
    int width = 0;


    /*
     * 模型输入高度。比如：640
     */
    int height = 0;


    /*
     * 通道数。RGB：
     * channels = 3
     * 灰度：
     * channels = 1
     */
    int channels = 0;


    /*
     * 图像数据。
     * 假设：
     * width = 640
     * height = 640
     * channels = 3
     * 那理论数据量：
     * 640 × 640 × 3 = 1,228,800 bytes
     * 大约 1.17 MB。
     * 第一版为了简单：
     * RGA
     * ↓
     * CPU memory
     * ↓
     * TensorImage.data
     * ↓
     * RKNN
     *
     * 后期优化时，
     * 这块很可能变成 DMA-BUF。
     */
    std::vector<uint8_t> data;
};


/*
 * LetterboxInfo
 * 这是 YOLO 项目里非常重要的一个结构。
 * 先理解为什么需要 letterbox。
 * 原始摄像头：
 * 1920 × 1080
 * 比例：16 : 9
 * 模型输入：640 × 640
 * 比例：1 : 1
 * 如果直接：
 * resize
 * 1920×1080
 * ↓
 * 640×640
 * 那图片会被强行拉伸，
 * 人和物体都会变形。
 * 所以 YOLO 通常使用：
 * letterbox
 * 类似：
 * 1920 × 1080
 *       ↓
 * 640 × 360
 *       ↓
 * 上下补边
 *       ↓
 * 640 × 640
 *
 * 模型检测出来的坐标：是基于 640×640。
 * 但是最后你要画框：是画在 1920×1080 上。
 * 所以必须记住：当初缩放了多少，补了多少边
 * LetterboxInfo 就是用来记录这些信息。
 */
struct LetterboxInfo
{
    /*
     * resize 缩放比例。
     * 假设：
     * source：1920 × 1080
     * destination：640 × 640
     * 需要保持比例：
     * scale_x: 640 / 1920 = 0.3333
     * scale_y:640 / 1080 = 0.5926
     * 为了保证整张图都放进去，
     * 一般取：min(scale_x, scale_y) = 0.3333
     * 所以：
     * scale = 0.3333
     */
    float scale = 1.0f;


    /*
     * 水平方向 padding。
     * 比如图片左右补边时，
     * 就需要这个值。
     * 对 1920×1080 → 640×640 来说：
     * 实际 resize 后：
     * 640×360
     * 宽正好 640，
     * 所以：
     * pad_x = 0
     */
    float pad_x = 0.0f;


    /*
     * 垂直方向 padding。
     * 上面的例子：
     * resize 后：
     * 640 × 360
     * 目标：640 × 640
     * 还差：
     * 640 - 360 = 280
     * 如果上下平均补：140
     * 那：pad_y = 140
     */
    float pad_y = 0.0f;


    /*
     * 原始图片宽度。
     * 例如：1920
     */
    int src_width = 0;


    /*
     * 原始图片高度。
     *例如：1080
     */
    int src_height = 0;


    /*
     * 模型输入宽度。
     * 例如：640
     */
    int dst_width = 0;


    /*
     * 模型输入高度。
     * 例如：640
     */
    int dst_height = 0;
};


} // namespace rkvision
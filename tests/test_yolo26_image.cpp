/*
 * YOLO26 单张图片验证程序（板端）。
 *
 * 作用：不依赖视频/RTSP，直接把一张图片喂给 RKNN 跑一遍 YOLO26，
 * 打印检测框、耗时，并把画好框的结果存成图片，方便和 PC 端 ONNX 结果对比。
 *
 * 用法：
 *   ./test_yolo26_image <model.rknn> <image> [threshold] [out.png] [names.txt] [repeat] [core]
 *
 * 例：
 *   ./test_yolo26_image model/yolo26s_int8.rknn image/OIP.png 0.25 out.png names.txt 50 core012
 */
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "rkvision/common/image_types.h"
#include "rkvision/inference/yolo/yolo_detector.h"
#include "rkvision/visualization/detection_visualizer.h"

using namespace rkvision;

namespace {

/*
 * 与 ultralytics / RGA 预处理一致的 letterbox：
 * 等比缩放 + 居中填充 114 灰边。
 * 这里的 LetterboxInfo 用于把模型坐标还原回原图坐标。
 */
bool letterboxImage(
    const cv::Mat& bgr,
    int dst_width,
    int dst_height,
    TensorImage& out,
    LetterboxInfo& info)
{
    if (bgr.empty())
        return false;

    out.width = dst_width;
    out.height = dst_height;
    out.channels = 3;

    const float scale = std::min(
        static_cast<float>(dst_width) / bgr.cols,
        static_cast<float>(dst_height) / bgr.rows);

    int resized_w = static_cast<int>(bgr.cols * scale);
    int resized_h = static_cast<int>(bgr.rows * scale);
    resized_w &= ~1;
    resized_h &= ~1;

    const int pad_x = (dst_width - resized_w) / 2;
    const int pad_y = (dst_height - resized_h) / 2;

    cv::Mat resized;
    cv::resize(bgr, resized, cv::Size(resized_w, resized_h),
               0, 0, cv::INTER_LINEAR);

    cv::Mat canvas(dst_height, dst_width, CV_8UC3,
                   cv::Scalar(114, 114, 114));

    resized.copyTo(canvas(cv::Rect(pad_x, pad_y, resized_w, resized_h)));

    cv::Mat rgb;
    cv::cvtColor(canvas, rgb, cv::COLOR_BGR2RGB);

    out.data.assign(rgb.data, rgb.data + rgb.total() * 3);

    info.scale = scale;
    info.pad_x = static_cast<float>(pad_x);
    info.pad_y = static_cast<float>(pad_y);
    info.src_width = bgr.cols;
    info.src_height = bgr.rows;
    info.dst_width = dst_width;
    info.dst_height = dst_height;

    return true;
}

std::vector<std::string> loadNames(const std::string& path)
{
    std::vector<std::string> names;
    if (path.empty())
        return names;

    std::ifstream file(path);
    if (!file.is_open())
        return names;

    std::string line;
    while (std::getline(file, line)) {
        if (!line.empty() && line.back() == '\r')
            line.pop_back();

        /* 有些编辑器会写 UTF-8 BOM，OpenCV 的 putText 画不出来，去掉 */
        if (names.empty() &&
            line.size() >= 3 &&
            static_cast<unsigned char>(line[0]) == 0xEF &&
            static_cast<unsigned char>(line[1]) == 0xBB &&
            static_cast<unsigned char>(line[2]) == 0xBF) {
            line.erase(0, 3);
        }

        names.push_back(line);
    }

    return names;
}

RknnCore parseCore(const std::string& name)
{
    if (name == "core0")   return RknnCore::Core0;
    if (name == "core1")   return RknnCore::Core1;
    if (name == "core2")   return RknnCore::Core2;
    if (name == "core01")  return RknnCore::Core01;
    if (name == "core012") return RknnCore::Core012;
    return RknnCore::Auto;
}

} // namespace

int main(int argc, char* argv[])
{
    if (argc < 3) {
        std::cerr
            << "Usage:\n"
            << "  " << argv[0]
            << " <model.rknn> <image>"
            << " [threshold=0.25] [out.png]"
            << " [names.txt] [repeat=20] [core=auto]\n";
        return 1;
    }

    const std::string model_path = argv[1];
    const std::string image_path = argv[2];
    const float threshold = argc > 3 ? std::stof(argv[3]) : 0.25f;
    const std::string out_path = argc > 4 ? argv[4] : "yolo26_result.png";
    const std::string names_path = argc > 5 ? argv[5] : "";
    const int repeat = argc > 6 ? std::stoi(argv[6]) : 20;
    const std::string core_name = argc > 7 ? argv[7] : "auto";

    cv::Mat bgr = cv::imread(image_path, cv::IMREAD_COLOR);
    if (bgr.empty()) {
        std::cerr << "[TEST] failed to read image: " << image_path << '\n';
        return 1;
    }

    std::cout << "[TEST] image " << image_path
              << " " << bgr.cols << "x" << bgr.rows << '\n';

    YoloModelConfig config;
    config.model_path = model_path;
    /*
     * YOLOv26 传 Unknown 即可：Inspector 会按 RKNN 输出 shape
     * （scores (1,nc,N) + boxes (1,4,N)）自动识别成 YOLO26。
     */
    config.version = YoloVersion::YOLOv26;
    config.task = YoloTask::HBB;
    config.output_type = YoloOutputType::WithHead;
    config.schema = YoloOutputSchema::Auto;
    config.class_count = 0;            // 0 = 由模型输出 shape 决定
    config.confidence_threshold = threshold;
    config.core = parseCore(core_name);

    YoloDetector detector;
    if (!detector.load(config)) {
        std::cerr << "[TEST] detector load failed\n";
        return 1;
    }

    const auto& descriptor = detector.descriptor();

    std::cout
        << "[TEST] input=" << descriptor.input_width
        << "x" << descriptor.input_height
        << "x" << descriptor.input_channels
        << " classes=" << descriptor.class_count
        << " schema=" << static_cast<int>(descriptor.schema)
        << " nms=" << (descriptor.nms_required ? "on" : "off")
        << " candidates=" << descriptor.candidate_count
        << '\n';

    TensorImage input;
    LetterboxInfo letterbox;

    if (!letterboxImage(
            bgr,
            descriptor.input_width,
            descriptor.input_height,
            input,
            letterbox)) {
        std::cerr << "[TEST] letterbox failed\n";
        return 1;
    }

    std::cout << "[TEST] letterbox scale=" << letterbox.scale
              << " pad_x=" << letterbox.pad_x
              << " pad_y=" << letterbox.pad_y << '\n';

    YoloDetectionResult result;
    YoloTiming timing;

    if (!detector.detect(input, letterbox, result, &timing)) {
        std::cerr << "[TEST] detect failed\n";
        return 1;
    }

    std::cout << "\n========== DETECTIONS ==========\n";
    std::cout << std::fixed << std::setprecision(3)
              << "count = " << result.hbb.size() << '\n';

    for (size_t i = 0; i < result.hbb.size(); ++i) {
        const auto& d = result.hbb[i];
        std::cout << "  #" << i
                  << " cls=" << d.class_id
                  << " score=" << d.score
                  << " box=(" << d.x1 << ", " << d.y1
                  << ", " << d.x2 << ", " << d.y2 << ")"
                  << '\n';
    }

    std::cout << "\n========== TIMING (single shot) ==========\n"
              << "RKNN run        : " << timing.rknn_ms << " ms\n"
              << "YOLO decode     : " << timing.output_decode_ms << " ms\n"
              << "Postprocess     : " << timing.postprocess_ms << " ms\n"
              << "Total           : " << timing.total_ms << " ms\n";

    if (repeat > 0) {
        using Clock = std::chrono::steady_clock;

        double sum_rknn = 0.0, sum_total = 0.0;

        for (int i = 0; i < repeat; ++i) {
            YoloDetectionResult r2;
            YoloTiming t2;

            if (!detector.detect(input, letterbox, r2, &t2)) {
                std::cerr << "[TEST] repeat detect failed\n";
                return 1;
            }

            if (i >= 2) {   // 前两次当 warmup
                sum_rknn += t2.rknn_ms;
                sum_total += t2.total_ms;
            }
        }

        const int samples = std::max(1, repeat - 2);

        std::cout << "\n========== TIMING (" << samples << " samples) ==========\n"
                  << "avg RKNN run    : " << sum_rknn / samples << " ms\n"
                  << "avg detector    : " << sum_total / samples << " ms\n"
                  << "avg FPS(approx) : "
                  << (1000.0 / (sum_total / samples)) << '\n';
    }

    /* 把结果画到原图上并保存 */
    const auto names = loadNames(names_path);

    cv::Mat rgb;
    cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);

    TensorImage canvas;
    canvas.width = rgb.cols;
    canvas.height = rgb.rows;
    canvas.channels = 3;
    canvas.data.assign(rgb.data, rgb.data + rgb.total() * 3);

    if (!DetectionVisualizer::draw(canvas, result, names)) {
        std::cerr << "[TEST] draw failed\n";
        return 1;
    }

    if (!DetectionVisualizer::save(canvas, out_path)) {
        std::cerr << "[TEST] save failed\n";
        return 1;
    }

    std::cout << "[TEST] result image saved: " << out_path << '\n';

    return 0;
}

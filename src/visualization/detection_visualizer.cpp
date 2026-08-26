#include "rkvision/visualization/detection_visualizer.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <sstream>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace rkvision {
namespace {

std::string makeLabel(
    int class_id,
    float score,
    const std::vector<std::string>& class_names,
    const VisualizeConfig& config)
{
    std::ostringstream ss;

    if (config.draw_label) {
        if (class_id >= 0 &&
            class_id < static_cast<int>(class_names.size()))
            ss << class_names[class_id];
        else
            ss << "class_" << class_id;
    }

    if (config.draw_score) {
        if (config.draw_label)
            ss << ' ';

        ss << std::fixed << std::setprecision(2) << score;
    }

    return ss.str();
}

void drawText(
    cv::Mat& image,
    const std::string& text,
    int x,
    int y,
    const VisualizeConfig& config)
{
    if (text.empty())
        return;

    int baseline = 0;
    const int thickness = 1;

    const cv::Size size = cv::getTextSize(
        text,
        cv::FONT_HERSHEY_SIMPLEX,
        config.font_scale,
        thickness,
        &baseline);

    x = std::clamp(x, 0, std::max(0, image.cols - size.width));
    y = std::clamp(y, size.height + baseline, image.rows - 1);

    cv::rectangle(
        image,
        cv::Point(x, y - size.height - baseline),
        cv::Point(x + size.width, y + baseline),
        cv::Scalar(0, 255, 0),
        cv::FILLED);

    cv::putText(
        image,
        text,
        cv::Point(x, y),
        cv::FONT_HERSHEY_SIMPLEX,
        config.font_scale,
        cv::Scalar(0, 0, 0),
        thickness,
        cv::LINE_AA);
}

void drawHbb(
    cv::Mat& image,
    const HbbDetection& d,
    const std::vector<std::string>& class_names,
    const VisualizeConfig& config)
{
    const int x1 = std::clamp(
        static_cast<int>(std::round(d.x1)), 0, image.cols - 1);
    const int y1 = std::clamp(
        static_cast<int>(std::round(d.y1)), 0, image.rows - 1);
    const int x2 = std::clamp(
        static_cast<int>(std::round(d.x2)), 0, image.cols - 1);
    const int y2 = std::clamp(
        static_cast<int>(std::round(d.y2)), 0, image.rows - 1);

    cv::rectangle(
        image,
        cv::Point(x1, y1),
        cv::Point(x2, y2),
        cv::Scalar(0, 255, 0),
        config.line_width,
        cv::LINE_AA);

    const std::string label =
        makeLabel(d.class_id, d.score, class_names, config);

    drawText(image, label, x1, std::max(y1 - 4, 0), config);
}

void drawObb(
    cv::Mat& image,
    const ObbDetection& d,
    const std::vector<std::string>& class_names,
    const VisualizeConfig& config)
{
    const float hw = d.width * 0.5f;
    const float hh = d.height * 0.5f;
    const float c = std::cos(d.angle);
    const float s = std::sin(d.angle);

    const float local[4][2] = {
        {-hw, -hh},
        { hw, -hh},
        { hw,  hh},
        {-hw,  hh}
    };

    std::vector<cv::Point> points;
    points.reserve(4);

    float min_x = d.cx;
    float min_y = d.cy;

    for (int i = 0; i < 4; ++i) {
        const float x =
            d.cx + local[i][0] * c - local[i][1] * s;
        const float y =
            d.cy + local[i][0] * s + local[i][1] * c;

        min_x = std::min(min_x, x);
        min_y = std::min(min_y, y);

        points.emplace_back(
            static_cast<int>(std::round(x)),
            static_cast<int>(std::round(y)));
    }

    cv::polylines(
        image,
        points,
        true,
        cv::Scalar(0, 255, 0),
        config.line_width,
        cv::LINE_AA);

    const std::string label =
        makeLabel(d.class_id, d.score, class_names, config);

    drawText(
        image,
        label,
        static_cast<int>(std::round(min_x)),
        static_cast<int>(std::round(min_y)) - 4,
        config);
}

} // namespace

bool DetectionVisualizer::draw(
    TensorImage& image,
    const YoloDetectionResult& result,
    const std::vector<std::string>& class_names,
    const VisualizeConfig& config)
{
    if (image.width <= 0 || image.height <= 0) {
        std::cerr << "[VIS] invalid image size\n";
        return false;
    }

    const size_t expected =
        static_cast<size_t>(image.width) *
        image.height * 3;

    if (image.data.size() < expected) {
        std::cerr << "[VIS] invalid RGB buffer\n";
        return false;
    }

    cv::Mat mat(
        image.height,
        image.width,
        CV_8UC3,
        image.data.data());

    if (result.task == YoloTask::HBB) {
        for (const auto& d : result.hbb)
            drawHbb(mat, d, class_names, config);
    }
    else if (result.task == YoloTask::OBB) {
        for (const auto& d : result.obb)
            drawObb(mat, d, class_names, config);
    }
    else {
        std::cerr << "[VIS] unsupported detection task\n";
        return false;
    }

    return true;
}

bool DetectionVisualizer::save(
    const TensorImage& image,
    const std::string& path)
{
    if (image.width <= 0 || image.height <= 0)
        return false;

    const size_t expected =
        static_cast<size_t>(image.width) *
        image.height * 3;

    if (image.data.size() < expected)
        return false;

    cv::Mat rgb(
        image.height,
        image.width,
        CV_8UC3,
        const_cast<uint8_t*>(image.data.data()));

    cv::Mat bgr;
    cv::cvtColor(rgb, bgr, cv::COLOR_RGB2BGR);

    if (!cv::imwrite(path, bgr)) {
        std::cerr << "[VIS] failed to save: " << path << '\n';
        return false;
    }

    std::cout << "[VIS] saved: " << path << '\n';
    return true;
}

} // namespace rkvisions
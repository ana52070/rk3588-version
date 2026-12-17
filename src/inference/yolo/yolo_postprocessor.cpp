#include "rkvision/inference/yolo/yolo_postprocessor.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace rkvision {
namespace {

struct Point
{
    float x = 0.0f;
    float y = 0.0f;
};

float cross(const Point& a, const Point& b, const Point& c)
{
    return (b.x - a.x) * (c.y - a.y) -
           (b.y - a.y) * (c.x - a.x);
}

float signedArea(const std::vector<Point>& p)
{
    if (p.size() < 3) return 0.0f;

    float sum = 0.0f;

    for (size_t i = 0; i < p.size(); ++i) {
        const Point& a = p[i];
        const Point& b = p[(i + 1) % p.size()];
        sum += a.x * b.y - b.x * a.y;
    }

    return sum * 0.5f;
}

float polygonArea(const std::vector<Point>& p)
{
    return std::fabs(signedArea(p));
}

Point lineIntersection(
    const Point& p1,
    const Point& p2,
    const Point& q1,
    const Point& q2)
{
    const float rx = p2.x - p1.x;
    const float ry = p2.y - p1.y;
    const float sx = q2.x - q1.x;
    const float sy = q2.y - q1.y;

    const float denom = rx * sy - ry * sx;

    if (std::fabs(denom) < 1e-6f)
        return p2;

    const float qpx = q1.x - p1.x;
    const float qpy = q1.y - p1.y;
    const float t = (qpx * sy - qpy * sx) / denom;

    return {
        p1.x + t * rx,
        p1.y + t * ry
    };
}

std::vector<Point> obbCorners(const YoloCandidate& b)
{
    const float hw = b.width * 0.5f;
    const float hh = b.height * 0.5f;
    const float c = std::cos(b.angle);
    const float s = std::sin(b.angle);

    const Point local[4] = {
        {-hw, -hh},
        { hw, -hh},
        { hw,  hh},
        {-hw,  hh}
    };

    std::vector<Point> out(4);

    for (int i = 0; i < 4; ++i) {
        out[i].x = b.cx + local[i].x * c - local[i].y * s;
        out[i].y = b.cy + local[i].x * s + local[i].y * c;
    }

    return out;
}

std::vector<Point> convexIntersection(
    std::vector<Point> subject,
    const std::vector<Point>& clip)
{
    if (subject.empty() || clip.size() < 3)
        return {};

    const bool ccw = signedArea(clip) >= 0.0f;

    for (size_t i = 0; i < clip.size(); ++i) {
        const Point a = clip[i];
        const Point b = clip[(i + 1) % clip.size()];

        std::vector<Point> input = subject;
        subject.clear();

        if (input.empty())
            break;

        auto inside = [&](const Point& p) {
            const float v = cross(a, b, p);
            return ccw ? v >= -1e-5f : v <= 1e-5f;
        };

        Point prev = input.back();
        bool prev_inside = inside(prev);

        for (const Point& curr : input) {
            const bool curr_inside = inside(curr);

            if (curr_inside) {
                if (!prev_inside)
                    subject.push_back(
                        lineIntersection(prev, curr, a, b));

                subject.push_back(curr);
            }
            else if (prev_inside) {
                subject.push_back(
                    lineIntersection(prev, curr, a, b));
            }

            prev = curr;
            prev_inside = curr_inside;
        }
    }

    return subject;
}

float obbIou(
    const YoloCandidate& a,
    const YoloCandidate& b)
{
    if (a.width <= 0.0f || a.height <= 0.0f ||
        b.width <= 0.0f || b.height <= 0.0f)
        return 0.0f;

    const auto pa = obbCorners(a);
    const auto pb = obbCorners(b);
    const auto inter_poly = convexIntersection(pa, pb);

    const float inter = polygonArea(inter_poly);
    const float area_a = a.width * a.height;
    const float area_b = b.width * b.height;
    const float uni = area_a + area_b - inter;

    return uni > 0.0f ? inter / uni : 0.0f;
}

float hbbIou(
    const YoloCandidate& a,
    const YoloCandidate& b)
{
    const float ax1 = a.cx - a.width * 0.5f;
    const float ay1 = a.cy - a.height * 0.5f;
    const float ax2 = a.cx + a.width * 0.5f;
    const float ay2 = a.cy + a.height * 0.5f;

    const float bx1 = b.cx - b.width * 0.5f;
    const float by1 = b.cy - b.height * 0.5f;
    const float bx2 = b.cx + b.width * 0.5f;
    const float by2 = b.cy + b.height * 0.5f;

    const float ix1 = std::max(ax1, bx1);
    const float iy1 = std::max(ay1, by1);
    const float ix2 = std::min(ax2, bx2);
    const float iy2 = std::min(ay2, by2);

    const float iw = std::max(0.0f, ix2 - ix1);
    const float ih = std::max(0.0f, iy2 - iy1);

    const float inter = iw * ih;
    const float area_a = a.width * a.height;
    const float area_b = b.width * b.height;
    const float uni = area_a + area_b - inter;

    return uni > 0.0f ? inter / uni : 0.0f;
}

HbbDetection restoreHbb(
    const YoloCandidate& c,
    const LetterboxInfo& lb)
{
    HbbDetection d;

    const float x1 = c.cx - c.width * 0.5f;
    const float y1 = c.cy - c.height * 0.5f;
    const float x2 = c.cx + c.width * 0.5f;
    const float y2 = c.cy + c.height * 0.5f;

    d.class_id = c.class_id;
    d.score = c.score;

    d.x1 = (x1 - lb.pad_x) / lb.scale;
    d.y1 = (y1 - lb.pad_y) / lb.scale;
    d.x2 = (x2 - lb.pad_x) / lb.scale;
    d.y2 = (y2 - lb.pad_y) / lb.scale;

    return d;
}

ObbDetection restoreObb(
    const YoloCandidate& c,
    const LetterboxInfo& lb)
{
    ObbDetection d;

    d.class_id = c.class_id;
    d.score = c.score;
    d.cx = (c.cx - lb.pad_x) / lb.scale;
    d.cy = (c.cy - lb.pad_y) / lb.scale;
    d.width = c.width / lb.scale;
    d.height = c.height / lb.scale;
    d.angle = c.angle;

    return d;
}

template<typename IouFunc>
std::vector<YoloCandidate> nms(
    const std::vector<YoloCandidate>& candidates,
    const YoloPostprocessConfig& config,
    IouFunc iou)
{
    std::vector<YoloCandidate> filtered;

    for (const auto& c : candidates) {
        if (c.score >= config.conf_threshold &&
            c.width > 0.0f &&
            c.height > 0.0f) {
            filtered.push_back(c);
        }
    }

    std::sort(
        filtered.begin(),
        filtered.end(),
        [](const YoloCandidate& a, const YoloCandidate& b) {
            return a.score > b.score;
        });

    /*
     * YOLO26 这类 one2one 头的模型不需要 NMS：
     * 模型自己已经做了 TopK 一对一选择，分数已经排好，
     * 再按 IoU 抑制会把相邻集装箱等真实目标误删。
     * 这里只做「分数过滤 + 截断到 max_detections」。
     */
    if (!config.apply_nms) {
        if (static_cast<int>(filtered.size()) > config.max_detections)
            filtered.resize(
                static_cast<size_t>(config.max_detections));

        return filtered;
    }

    std::vector<YoloCandidate> kept;

    for (const auto& candidate : filtered) {
        bool suppressed = false;

        // for (const auto& selected : kept) {
        //     if (candidate.class_id != selected.class_id)
        //         continue;

        //     if (iou(candidate, selected) > config.nms_threshold) {
        //         suppressed = true;
        //         break;
        //     }
        // }
        for (const auto& selected : kept) {
            if (iou(candidate, selected) > config.nms_threshold) {
                suppressed = true;
                break;
            }
        }

        if (!suppressed) {
            kept.push_back(candidate);

            if (static_cast<int>(kept.size()) >=
                config.max_detections) {
                break;
            }
        }
    }

    return kept;
}

} // namespace

std::vector<HbbDetection> YoloPostprocessor::processHbb(
    const std::vector<YoloCandidate>& candidates,
    const LetterboxInfo& letterbox,
    const YoloPostprocessConfig& config)
{
    const auto kept = nms(
        candidates,
        config,
        hbbIou);

    std::vector<HbbDetection> detections;
    detections.reserve(kept.size());

    for (const auto& c : kept)
        detections.push_back(
            restoreHbb(c, letterbox));

    return detections;
}

std::vector<ObbDetection> YoloPostprocessor::processObb(
    const std::vector<YoloCandidate>& candidates,
    const LetterboxInfo& letterbox,
    const YoloPostprocessConfig& config)
{
    const auto kept = nms(
        candidates,
        config,
        obbIou);

    std::vector<ObbDetection> detections;
    detections.reserve(kept.size());

    for (const auto& c : kept)
        detections.push_back(
            restoreObb(c, letterbox));

    return detections;
}

} // namespace rkvision
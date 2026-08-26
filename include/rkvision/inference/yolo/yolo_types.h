#pragma once

namespace rkvision {

struct YoloCandidate
{
    int class_id = -1;
    float score = 0.0f;

    float cx = 0.0f;
    float cy = 0.0f;
    float width = 0.0f;
    float height = 0.0f;

    // OBB 使用弧度；HBB 保持 0。
    float angle = 0.0f;
};

} // namespace rkvision
#pragma once

namespace rkvision {

struct HbbDetection {
    int class_id = -1;
    float score = 0.0f;
    float x1 = 0.0f;
    float y1 = 0.0f;
    float x2 = 0.0f;
    float y2 = 0.0f;
};

struct ObbDetection {
    int class_id = -1;
    float score = 0.0f;
    float cx = 0.0f;
    float cy = 0.0f;
    float width = 0.0f;
    float height = 0.0f;
    float angle = 0.0f;  // radians
};

}
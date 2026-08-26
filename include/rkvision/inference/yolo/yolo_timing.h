#pragma once

namespace rkvision {

struct YoloTiming
{
    double rknn_ms = 0.0;

    double rknn_run_ms = 0.0;
    double rknn_outputs_get_ms = 0.0;
    double rknn_output_copy_ms = 0.0;
    double rknn_outputs_release_ms = 0.0;

    double output_decode_ms = 0.0;
    double postprocess_ms = 0.0;
    double total_ms = 0.0;
    double rknn_output_view_ms = 0.0;
};

} // namespace rkvision
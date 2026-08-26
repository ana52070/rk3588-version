#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <memory>

#include "rkvision/decoder/mpp_decoder.h"
#include "rkvision/image/rga_preprocessor.h"
#include "rkvision/inference/yolo/yolo_detector.h"
#include "rkvision/media/ffmpeg_rtsp_source.h"
#include "rkvision/pipeline/latest_frame.h"

namespace rkvision {

struct RealtimeMetric
{
    double avg = 0.0;
    double min = 0.0;
    double max = 0.0;
    uint64_t count = 0;
};

struct RealtimePipelineStats
{
    uint64_t packets = 0;
    uint64_t decoded_frames = 0;
    uint64_t published_frames = 0;
    uint64_t consumed_frames = 0;
    uint64_t inference_frames = 0;
    uint64_t dropped_frames = 0;
    uint64_t skipped_sequences = 0;
    uint64_t max_sequence_gap = 0;

    double drop_rate = 0.0;
    double runtime_ms = 0.0;
    double decode_fps = 0.0;
    double inference_fps = 0.0;
    double output_fps = 0.0;

    RealtimeMetric mailbox_wait;
    RealtimeMetric frame_age;
    RealtimeMetric rga;
    RealtimeMetric rknn;
    RealtimeMetric rknn_run;
    RealtimeMetric output_view;
    RealtimeMetric yolo_decode;
    RealtimeMetric postprocess;
    RealtimeMetric detector;
    RealtimeMetric process;
};

struct RealtimePipelineConfig
{
    std::string rtsp_url;
    YoloModelConfig yolo;

    uint8_t padding_value = 114;
    uint64_t warmup_frames = 30;

    // 0 = 一直运行
    uint64_t max_inference_frames = 0;
};

struct RealtimeDetectionFrame
{
    uint64_t inference_index = 0;
    uint64_t source_sequence = 0;
    double frame_age_ms = 0.0;

    YoloDetectionResult result;
    YoloTiming timing;
};

using RealtimeResultCallback =
    std::function<void(const RealtimeDetectionFrame&)>;

class RealtimeVisionPipeline
{
public:
    RealtimeVisionPipeline();
    ~RealtimeVisionPipeline();

    bool start(
        const RealtimePipelineConfig& config,
        RealtimeResultCallback callback = {});

    void requestStop();
    void wait();

    bool running() const;
    bool failed() const;

    RealtimePipelineStats stats() const;

private:
    void producerLoop();
    void consumerLoop();

    RealtimePipelineConfig config_;
    RealtimeResultCallback callback_;

    FfmpegRtspSource source_;
    MppDecoder decoder_;
    RgaPreprocessor rga_;
    YoloDetector detector_;

    const RknnInputBuffer* input_ = nullptr;

    LatestFrameBuffer mailbox_;

    std::thread producer_thread_;
    std::thread consumer_thread_;

    std::atomic<bool> running_ {false};
    std::atomic<bool> stop_requested_ {false};
    std::atomic<bool> failed_ {false};

    std::atomic<uint64_t> packet_count_ {0};
    std::atomic<uint64_t> decoded_count_ {0};
    std::atomic<uint64_t> inference_count_ {0};

    mutable std::mutex stats_mutex_;

    struct ImplStats;
    std::unique_ptr<ImplStats> stats_;

    std::chrono::steady_clock::time_point start_time_;
    std::chrono::steady_clock::time_point end_time_;

    bool started_ = false;
};

} // namespace rkvision

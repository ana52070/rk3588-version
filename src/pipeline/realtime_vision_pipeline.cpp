#include "rkvision/pipeline/realtime_vision_pipeline.h"

#include <algorithm>
#include <iostream>
#include <utility>

namespace rkvision {

using Clock = std::chrono::steady_clock;

namespace {

struct MetricAccumulator
{
    double sum = 0.0;
    double min = 1e30;
    double max = 0.0;
    uint64_t count = 0;

    void add(double value)
    {
        sum += value;
        min = std::min(min, value);
        max = std::max(max, value);
        count++;
    }

    RealtimeMetric snapshot() const
    {
        RealtimeMetric result;
        result.count = count;

        if (count == 0)
            return result;

        result.avg = sum / count;
        result.min = min;
        result.max = max;
        return result;
    }
};

double ms(Clock::time_point begin, Clock::time_point end)
{
    return std::chrono::duration<double, std::milli>(
        end - begin).count();
}

} // namespace

struct RealtimeVisionPipeline::ImplStats
{
    MetricAccumulator mailbox_wait;
    MetricAccumulator frame_age;
    MetricAccumulator rga;
    MetricAccumulator rknn;
    MetricAccumulator rknn_run;
    MetricAccumulator output_view;
    MetricAccumulator yolo_decode;
    MetricAccumulator postprocess;
    MetricAccumulator detector;
    MetricAccumulator process;

    uint64_t skipped_sequences = 0;
    uint64_t max_sequence_gap = 0;

    Clock::time_point output_begin;
    Clock::time_point output_end;
    uint64_t output_frames = 0;
    bool output_started = false;
};

RealtimeVisionPipeline::RealtimeVisionPipeline()
    : stats_(std::make_unique<ImplStats>())
{
}

RealtimeVisionPipeline::~RealtimeVisionPipeline()
{
    requestStop();
    wait();
}

bool RealtimeVisionPipeline::start(
    const RealtimePipelineConfig& config,
    RealtimeResultCallback callback)
{
    if (started_) {
        std::cerr << "[PIPELINE] already started\n";
        return false;
    }

    if (config.rtsp_url.empty()) {
        std::cerr << "[PIPELINE] RTSP URL is empty\n";
        return false;
    }

    config_ = config;
    callback_ = std::move(callback);

    if (!detector_.load(config_.yolo)) {
        std::cerr << "[PIPELINE] detector load failed\n";
        return false;
    }

    if (!detector_.prepareZeroCopyIO(
            config_.padding_value)) {
        std::cerr
            << "[PIPELINE] zero-copy IO prepare failed\n";
        return false;
    }

    input_ = detector_.zeroCopyInputBuffer();

    if (!input_) {
        std::cerr
            << "[PIPELINE] zero-copy input unavailable\n";
        return false;
    }

    if (!source_.open(config_.rtsp_url)) {
        std::cerr << "[PIPELINE] RTSP open failed\n";
        return false;
    }

    if (!decoder_.open(source_.codec())) {
        std::cerr << "[PIPELINE] decoder open failed\n";
        return false;
    }

    stop_requested_.store(false);
    failed_.store(false);
    packet_count_.store(0);
    decoded_count_.store(0);
    inference_count_.store(0);

    start_time_ = Clock::now();
    started_ = true;
    running_.store(true);

    producer_thread_ =
        std::thread(
            &RealtimeVisionPipeline::producerLoop,
            this);

    consumer_thread_ =
        std::thread(
            &RealtimeVisionPipeline::consumerLoop,
            this);

    return true;
}

void RealtimeVisionPipeline::requestStop()
{
    if (!started_)
        return;

    stop_requested_.store(
        true,
        std::memory_order_relaxed);

    mailbox_.stop();
}

void RealtimeVisionPipeline::wait()
{
    if (!started_)
        return;

    if (consumer_thread_.joinable())
        consumer_thread_.join();

    stop_requested_.store(
        true,
        std::memory_order_relaxed);

    mailbox_.stop();

    if (producer_thread_.joinable())
        producer_thread_.join();

    end_time_ = Clock::now();
    running_.store(false);
}

bool RealtimeVisionPipeline::running() const
{
    return running_.load();
}

bool RealtimeVisionPipeline::failed() const
{
    return failed_.load();
}

void RealtimeVisionPipeline::producerLoop()
{
    auto publishFrame =
        [&](DmaFrame&& frame) -> bool {
            decoded_count_.fetch_add(
                1,
                std::memory_order_relaxed);

            return mailbox_.publish(
                std::move(frame));
        };

    while (!stop_requested_.load(
        std::memory_order_relaxed)) {
        EncodedPacket packet;

        if (!source_.read(packet)) {
            if (!stop_requested_.load(
                    std::memory_order_relaxed)) {
                std::cerr
                    << "[PIPELINE] RTSP read stopped\n";
                failed_.store(true);
            }
            break;
        }

        packet_count_.fetch_add(
            1,
            std::memory_order_relaxed);

        while (!stop_requested_.load(
                   std::memory_order_relaxed) &&
               !decoder_.send(packet)) {
            bool received = false;

            while (true) {
                DmaFrame frame;

                if (!decoder_.receive(frame))
                    break;

                received = true;

                if (!publishFrame(std::move(frame)))
                    break;
            }

            if (stop_requested_.load(
                    std::memory_order_relaxed)) {
                break;
            }

            if (!received) {
                std::this_thread::sleep_for(
                    std::chrono::milliseconds(1));
            }
        }

        if (stop_requested_.load(
                std::memory_order_relaxed)) {
            break;
        }

        while (true) {
            DmaFrame frame;

            if (!decoder_.receive(frame))
                break;

            if (!publishFrame(std::move(frame)))
                break;
        }
    }

    mailbox_.stop();
}

void RealtimeVisionPipeline::consumerLoop()
{
    uint64_t last_sequence = 0;

    while (!stop_requested_.load(
        std::memory_order_relaxed)) {
        LatestFrameItem item;

        const auto wait_begin = Clock::now();

        if (!mailbox_.waitAndTake(item))
            break;

        const auto take_time = Clock::now();

        const uint64_t inference_index =
            inference_count_.fetch_add(
                1,
                std::memory_order_relaxed) + 1;

        const double wait_ms =
            ms(wait_begin, take_time);

        const double age_ms =
            ms(item.publish_time, take_time);

        uint64_t sequence_gap = 0;

        if (last_sequence != 0 &&
            item.sequence > last_sequence + 1) {
            sequence_gap =
                item.sequence -
                last_sequence -
                1;
        }

        last_sequence = item.sequence;

        const auto process_begin =
            Clock::now();

        LetterboxInfo letterbox;

        const auto rga_begin =
            Clock::now();

        if (!rga_.letterboxToRgbDma(
                item.frame,
                input_->fd,
                input_->size,
                input_->width,
                input_->height,
                input_->width_stride,
                letterbox)) {
            std::cerr << "[PIPELINE] RGA failed\n";
            failed_.store(true);
            break;
        }

        const auto rga_end = Clock::now();

        YoloDetectionResult result;
        YoloTiming timing;

        if (!detector_.detectZeroCopy(
                letterbox,
                result,
                &timing)) {
            std::cerr << "[PIPELINE] inference failed\n";
            failed_.store(true);
            break;
        }

        const auto process_end = Clock::now();

        if (inference_index >
            config_.warmup_frames) {
            const double rga_ms =
                ms(rga_begin, rga_end);

            const double process_ms =
                ms(process_begin, process_end);

            std::lock_guard<std::mutex> lock(
                stats_mutex_);

            stats_->mailbox_wait.add(wait_ms);
            stats_->frame_age.add(age_ms);
            stats_->rga.add(rga_ms);
            stats_->rknn.add(timing.rknn_ms);
            stats_->rknn_run.add(
                timing.rknn_run_ms);
            stats_->output_view.add(
                timing.rknn_output_view_ms);
            stats_->yolo_decode.add(
                timing.output_decode_ms);
            stats_->postprocess.add(
                timing.postprocess_ms);
            stats_->detector.add(
                timing.total_ms);
            stats_->process.add(
                process_ms);

            stats_->skipped_sequences +=
                sequence_gap;

            stats_->max_sequence_gap =
                std::max(
                    stats_->max_sequence_gap,
                    sequence_gap);

            if (!stats_->output_started) {
                stats_->output_begin =
                    process_begin;
                stats_->output_started = true;
            }

            stats_->output_end = process_end;
            stats_->output_frames++;
        }

        if (callback_) {
            RealtimeDetectionFrame frame_result;
            frame_result.inference_index =
                inference_index;
            frame_result.source_sequence =
                item.sequence;
            frame_result.frame_age_ms =
                age_ms;
            frame_result.result =
                std::move(result);
            frame_result.timing = timing;

            callback_(frame_result);
        }

        if (config_.max_inference_frames > 0 &&
            inference_index >=
                config_.max_inference_frames) {
            break;
        }
    }

    stop_requested_.store(
        true,
        std::memory_order_relaxed);

    mailbox_.stop();
}

RealtimePipelineStats
RealtimeVisionPipeline::stats() const
{
    RealtimePipelineStats result;

    result.packets =
        packet_count_.load(
            std::memory_order_relaxed);

    result.decoded_frames =
        decoded_count_.load(
            std::memory_order_relaxed);

    result.published_frames =
        mailbox_.published();

    result.consumed_frames =
        mailbox_.consumed();

    result.inference_frames =
        inference_count_.load(
            std::memory_order_relaxed);

    result.dropped_frames =
        mailbox_.dropped();

    if (result.published_frames > 0) {
        result.drop_rate =
            static_cast<double>(
                result.dropped_frames) *
            100.0 /
            result.published_frames;
    }

    const auto end =
        running_.load()
        ? Clock::now()
        : end_time_;

    if (started_) {
        result.runtime_ms =
            ms(start_time_, end);
    }

    if (result.runtime_ms > 0.0) {
        result.decode_fps =
            result.decoded_frames *
            1000.0 /
            result.runtime_ms;

        result.inference_fps =
            result.inference_frames *
            1000.0 /
            result.runtime_ms;
    }

    std::lock_guard<std::mutex> lock(
        stats_mutex_);

    result.mailbox_wait =
        stats_->mailbox_wait.snapshot();
    result.frame_age =
        stats_->frame_age.snapshot();
    result.rga =
        stats_->rga.snapshot();
    result.rknn =
        stats_->rknn.snapshot();
    result.rknn_run =
        stats_->rknn_run.snapshot();
    result.output_view =
        stats_->output_view.snapshot();
    result.yolo_decode =
        stats_->yolo_decode.snapshot();
    result.postprocess =
        stats_->postprocess.snapshot();
    result.detector =
        stats_->detector.snapshot();
    result.process =
        stats_->process.snapshot();

    result.skipped_sequences =
        stats_->skipped_sequences;

    result.max_sequence_gap =
        stats_->max_sequence_gap;

    if (stats_->output_started &&
        stats_->output_frames > 1) {
        const double output_wall_ms =
            ms(
                stats_->output_begin,
                stats_->output_end);

        if (output_wall_ms > 0.0) {
            result.output_fps =
                (stats_->output_frames - 1) *
                1000.0 /
                output_wall_ms;
        }
    }

    return result;
}

} // namespace rkvision

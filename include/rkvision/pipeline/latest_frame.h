#pragma once

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <utility>

#include "rkvision/common/image_types.h"

namespace rkvision {

struct LatestFrameItem
{
    DmaFrame frame;
    uint64_t sequence = 0;
    std::chrono::steady_clock::time_point publish_time;
};

class LatestFrameBuffer
{
public:
    bool publish(DmaFrame&& frame)
    {
        bool should_notify = false;

        {
            std::lock_guard<std::mutex> lock(mutex_);

            if (stopped_)
                return false;

            should_notify = !has_frame_;

            if (has_frame_)
                dropped_++;

            latest_.frame = std::move(frame);
            latest_.sequence = ++sequence_;
            latest_.publish_time =
                std::chrono::steady_clock::now();

            has_frame_ = true;
            published_++;
        }

        if (should_notify)
            cv_.notify_one();

        return true;
    }

    bool waitAndTake(LatestFrameItem& out)
    {
        std::unique_lock<std::mutex> lock(mutex_);

        cv_.wait(lock, [&] {
            return has_frame_ || stopped_;
        });

        if (!has_frame_)
            return false;

        out = std::move(latest_);
        has_frame_ = false;
        consumed_++;

        return true;
    }

    void stop()
    {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopped_ = true;
        }

        cv_.notify_all();
    }

    uint64_t published() const
    {
        std::lock_guard<std::mutex> lock(mutex_);
        return published_;
    }

    uint64_t consumed() const
    {
        std::lock_guard<std::mutex> lock(mutex_);
        return consumed_;
    }

    uint64_t dropped() const
    {
        std::lock_guard<std::mutex> lock(mutex_);
        return dropped_;
    }

private:
    mutable std::mutex mutex_;
    std::condition_variable cv_;

    LatestFrameItem latest_;

    bool has_frame_ = false;
    bool stopped_ = false;

    uint64_t sequence_ = 0;
    uint64_t published_ = 0;
    uint64_t consumed_ = 0;
    uint64_t dropped_ = 0;
};

} // namespace rkvision
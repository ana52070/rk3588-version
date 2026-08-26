#include <algorithm>
#include <atomic>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "rkvision/common/image_types.h"
#include "rkvision/common/video_types.h"
#include "rkvision/decoder/mpp_decoder.h"
#include "rkvision/media/ffmpeg_rtsp_source.h"

using namespace rkvision;
using Clock = std::chrono::steady_clock;

struct Worker
{
    std::string url;
    std::thread thread;

    std::atomic<uint64_t> packets {0};
    std::atomic<uint64_t> frames {0};

    std::atomic<bool> ready {false};
    std::atomic<bool> failed {false};
};

static void decodeLoop(
    Worker& worker,
    std::atomic<bool>& stop)
{
    FfmpegRtspSource source;
    MppDecoder decoder;

    if (!source.open(worker.url)) {
        std::cerr << "[MPP TEST] RTSP open failed\n";
        worker.failed.store(true);
        worker.ready.store(true);
        return;
    }

    if (!decoder.open(source.codec())) {
        std::cerr << "[MPP TEST] decoder open failed\n";
        worker.failed.store(true);
        worker.ready.store(true);
        return;
    }

    worker.ready.store(true);

    auto drain = [&]() {
        bool received = false;

        while (true) {
            DmaFrame frame;

            if (!decoder.receive(frame))
                break;

            worker.frames.fetch_add(
                1,
                std::memory_order_relaxed);

            received = true;
        }

        return received;
    };

    while (!stop.load(std::memory_order_relaxed)) {
        EncodedPacket packet;

        if (!source.read(packet)) {
            if (!stop.load(std::memory_order_relaxed)) {
                std::cerr
                    << "[MPP TEST] RTSP read stopped\n";
                worker.failed.store(true);
            }
            break;
        }

        worker.packets.fetch_add(
            1,
            std::memory_order_relaxed);

        while (!stop.load(std::memory_order_relaxed) &&
               !decoder.send(packet)) {
            const bool received = drain();

            if (!received) {
                std::this_thread::sleep_for(
                    std::chrono::milliseconds(1));
            }
        }

        drain();
    }
}

int main(int argc, char* argv[])
{
    if (argc < 5) {
        std::cerr
            << "Usage:\n"
            << "./test_multi_rtsp_mpp "
            << "<warmup_sec> <test_sec> <expected_fps> "
            << "<rtsp1> [rtsp2 ...]\n";
        return 1;
    }

    const int warmup_sec = std::stoi(argv[1]);
    const int test_sec = std::stoi(argv[2]);
    const double expected_fps = std::stod(argv[3]);

    if (warmup_sec < 0 ||
        test_sec <= 0 ||
        expected_fps <= 0.0) {
        std::cerr << "[MPP TEST] invalid arguments\n";
        return 1;
    }

    std::vector<std::unique_ptr<Worker>> workers;

    for (int i = 4; i < argc; ++i) {
        auto worker = std::make_unique<Worker>();
        worker->url = argv[i];
        workers.push_back(std::move(worker));
    }

    std::atomic<bool> stop {false};

    std::cout
        << "[MPP TEST] streams="
        << workers.size()
        << " warmup="
        << warmup_sec
        << "s test="
        << test_sec
        << "s expected="
        << expected_fps
        << " FPS\n";

    for (auto& worker : workers) {
        worker->thread = std::thread(
            decodeLoop,
            std::ref(*worker),
            std::ref(stop));
    }

    while (true) {
        size_t ready_count = 0;

        for (const auto& worker : workers) {
            if (worker->ready.load())
                ready_count++;
        }

        if (ready_count == workers.size())
            break;

        std::this_thread::sleep_for(
            std::chrono::milliseconds(10));
    }

    for (const auto& worker : workers) {
        if (worker->failed.load()) {
            stop.store(true);

            for (auto& w : workers) {
                if (w->thread.joinable())
                    w->thread.join();
            }

            return 1;
        }
    }

    std::cout << "[MPP TEST] all streams ready\n";
    std::cout << "[MPP TEST] warmup...\n";

    std::this_thread::sleep_for(
        std::chrono::seconds(warmup_sec));

    std::vector<uint64_t> packet_before(
        workers.size());

    std::vector<uint64_t> frame_before(
        workers.size());

    for (size_t i = 0; i < workers.size(); ++i) {
        packet_before[i] =
            workers[i]->packets.load();

        frame_before[i] =
            workers[i]->frames.load();
    }

    const auto begin = Clock::now();

    std::cout
        << "[MPP TEST] measurement started\n";

    std::this_thread::sleep_for(
        std::chrono::seconds(test_sec));

    const auto end = Clock::now();

    std::vector<uint64_t> packet_after(
        workers.size());

    std::vector<uint64_t> frame_after(
        workers.size());

    for (size_t i = 0; i < workers.size(); ++i) {
        packet_after[i] =
            workers[i]->packets.load();

        frame_after[i] =
            workers[i]->frames.load();
    }

    stop.store(true);

    for (auto& worker : workers) {
        if (worker->thread.joinable())
            worker->thread.join();
    }

    const double wall_sec =
        std::chrono::duration<double>(
            end - begin).count();

    double total_decode_fps = 0.0;
    double min_decode_fps = 1e30;

    uint64_t total_packets = 0;
    uint64_t total_frames = 0;

    bool failed = false;

    std::cout
        << std::fixed
        << std::setprecision(3);

    for (size_t i = 0; i < workers.size(); ++i) {
        const uint64_t packets =
            packet_after[i] -
            packet_before[i];

        const uint64_t frames =
            frame_after[i] -
            frame_before[i];

        const double packet_fps =
            packets / wall_sec;

        const double decode_fps =
            frames / wall_sec;

        const double completeness =
            decode_fps /
            expected_fps *
            100.0;

        std::cout
            << "\n========== STREAM "
            << i
            << " ==========\n"
            << "Packets          : "
            << packets << '\n'
            << "Decoded frames   : "
            << frames << '\n'
            << "Packet FPS       : "
            << packet_fps << '\n'
            << "Decode FPS       : "
            << decode_fps << '\n'
            << "Completeness     : "
            << completeness
            << " %\n";

        total_packets += packets;
        total_frames += frames;

        total_decode_fps += decode_fps;
        min_decode_fps =
            std::min(
                min_decode_fps,
                decode_fps);

        if (workers[i]->failed.load())
            failed = true;
    }

    const double expected_total =
        expected_fps *
        workers.size();

    const double total_completeness =
        expected_total > 0.0
        ? total_decode_fps /
          expected_total *
          100.0
        : 0.0;

    std::cout
        << "\n========== AGGREGATE ==========\n"
        << "Streams          : "
        << workers.size() << '\n'
        << "Window           : "
        << wall_sec << " s\n"
        << "Packets          : "
        << total_packets << '\n'
        << "Decoded frames   : "
        << total_frames << '\n'
        << "Expected FPS     : "
        << expected_total << '\n'
        << "Total decode FPS : "
        << total_decode_fps << '\n'
        << "Min stream FPS   : "
        << min_decode_fps << '\n'
        << "Completeness     : "
        << total_completeness
        << " %\n";

    return failed ? 1 : 0;
}

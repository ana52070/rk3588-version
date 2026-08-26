#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "rkvision/decoder/mpp_decoder.h"
#include "rkvision/media/ffmpeg_rtsp_source.h"
#include "rkvision/pipeline/realtime_vision_pipeline.h"

using namespace rkvision;
using Clock = std::chrono::steady_clock;

struct DecodeWorker
{
    std::string url;
    std::thread thread;

    std::atomic<uint64_t> packets {0};
    std::atomic<uint64_t> frames {0};

    std::atomic<bool> ready {false};
    std::atomic<bool> failed {false};
};

struct Args
{
    std::string url;
    std::string model;
    std::string task = "obb";

    int streams = 0;
    int infer_streams = 0;
    int warmup_sec = 5;
    int duration_sec = 15;

    double expected_fps = 25.0;
    double min_infer_fps = 0.0;
    float threshold = 0.25f;
};

static void printUsage(const char* program)
{
    std::cerr
        << "Usage:\n"
        << program
        << " --url <rtsp>"
        << " --streams <X>"
        << " --infer-streams <Y>"
        << " [--model <model.rknn>]"
        << " [--task obb|hbb]"
        << " [--threshold <value>]"
        << " [--warmup <sec>]"
        << " [--duration <sec>]"
        << " [--expected-fps <value>]"
        << " [--min-infer-fps <value>]\n";
}

static bool readValue(
    int& index,
    int argc,
    char* argv[],
    std::string& value)
{
    if (index + 1 >= argc)
        return false;

    value = argv[++index];
    return true;
}

static bool parseArgs(int argc, char* argv[], Args& args)
{
    for (int i = 1; i < argc; ++i) {
        const std::string name = argv[i];
        std::string value;

        if (name == "--url") {
            if (!readValue(i, argc, argv, args.url))
                return false;
        }
        else if (name == "--model") {
            if (!readValue(i, argc, argv, args.model))
                return false;
        }
        else if (name == "--task") {
            if (!readValue(i, argc, argv, args.task))
                return false;
        }
        else if (name == "--streams") {
            if (!readValue(i, argc, argv, value))
                return false;
            args.streams = std::stoi(value);
        }
        else if (name == "--infer-streams") {
            if (!readValue(i, argc, argv, value))
                return false;
            args.infer_streams = std::stoi(value);
        }
        else if (name == "--threshold") {
            if (!readValue(i, argc, argv, value))
                return false;
            args.threshold = std::stof(value);
        }
        else if (name == "--warmup") {
            if (!readValue(i, argc, argv, value))
                return false;
            args.warmup_sec = std::stoi(value);
        }
        else if (name == "--duration") {
            if (!readValue(i, argc, argv, value))
                return false;
            args.duration_sec = std::stoi(value);
        }
        else if (name == "--expected-fps") {
            if (!readValue(i, argc, argv, value))
                return false;
            args.expected_fps = std::stod(value);
        }
        else if (name == "--min-infer-fps") {
            if (!readValue(i, argc, argv, value))
                return false;
            args.min_infer_fps = std::stod(value);
        }
        else {
            std::cerr << "[CAPACITY] unknown argument: "
                      << name << '\n';
            return false;
        }
    }

    if (args.url.empty() ||
        args.streams < 1 ||
        args.infer_streams < 0 ||
        args.infer_streams > args.streams ||
        args.warmup_sec < 0 ||
        args.duration_sec <= 0 ||
        args.expected_fps <= 0.0 ||
        args.min_infer_fps < 0.0 ||
        (args.infer_streams > 0 && args.model.empty())) {
        return false;
    }

    if (args.task != "obb" && args.task != "hbb")
        return false;

    return true;
}

static void decodeLoop(
    DecodeWorker& worker,
    std::atomic<bool>& stop)
{
    FfmpegRtspSource source;
    MppDecoder decoder;

    if (!source.open(worker.url)) {
        worker.failed.store(true);
        worker.ready.store(true);
        return;
    }

    if (!decoder.open(source.codec())) {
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
            if (!stop.load(std::memory_order_relaxed))
                worker.failed.store(true);
            break;
        }

        worker.packets.fetch_add(
            1,
            std::memory_order_relaxed);

        while (!stop.load(std::memory_order_relaxed) &&
               !decoder.send(packet)) {
            if (!drain())
                std::this_thread::sleep_for(
                    std::chrono::milliseconds(1));
        }

        drain();
    }
}

static void stopDecodeWorkers(
    std::vector<std::unique_ptr<DecodeWorker>>& workers,
    std::atomic<bool>& stop)
{
    stop.store(true, std::memory_order_relaxed);

    for (auto& worker : workers) {
        if (worker->thread.joinable())
            worker->thread.join();
    }
}

static double secondsBetween(
    Clock::time_point begin,
    Clock::time_point end)
{
    return std::chrono::duration<double>(end - begin).count();
}

int main(int argc, char* argv[])
{
    Args args;

    try {
        if (!parseArgs(argc, argv, args)) {
            printUsage(argv[0]);
            return 1;
        }
    }
    catch (const std::exception& error) {
        std::cerr << "[CAPACITY] invalid argument: "
                  << error.what() << '\n';
        printUsage(argv[0]);
        return 1;
    }

    const YoloTask task =
        args.task == "obb" ? YoloTask::OBB : YoloTask::HBB;

    std::cout
        << std::fixed << std::setprecision(3)
        << "[CAPACITY] streams=" << args.streams
        << " infer_streams=" << args.infer_streams
        << " warmup=" << args.warmup_sec
        << " duration=" << args.duration_sec
        << " expected_fps=" << args.expected_fps
        << " min_infer_fps=" << args.min_infer_fps
        << '\n';

    std::atomic<bool> stop_decode {false};
    std::vector<std::unique_ptr<DecodeWorker>> decode_workers;

    const int decode_only_count =
        args.streams - args.infer_streams;

    for (int i = 0; i < decode_only_count; ++i) {
        auto worker = std::make_unique<DecodeWorker>();
        worker->url = args.url;
        worker->thread = std::thread(
            decodeLoop,
            std::ref(*worker),
            std::ref(stop_decode));
        decode_workers.push_back(std::move(worker));
    }

    std::vector<std::unique_ptr<RealtimeVisionPipeline>> pipelines;

    auto stopPipelines = [&]() {
        for (auto& pipeline : pipelines)
            pipeline->requestStop();

        for (auto& pipeline : pipelines)
            pipeline->wait();
    };

    for (int i = 0; i < args.infer_streams; ++i) {
        auto pipeline =
            std::make_unique<RealtimeVisionPipeline>();

        RealtimePipelineConfig config;
        config.rtsp_url = args.url;
        config.warmup_frames = 30;
        config.max_inference_frames = 0;
        config.yolo.model_path = args.model;
        config.yolo.version = YoloVersion::YOLOv11;
        config.yolo.task = task;
        config.yolo.output_type = YoloOutputType::NoHead;
        config.yolo.schema = YoloOutputSchema::Auto;
        config.yolo.reg_max = 16;
        config.yolo.confidence_threshold = args.threshold;
        config.yolo.nms_threshold =
            task == YoloTask::OBB ? 0.10f : 0.45f;
        config.yolo.core = RknnCore::Auto;

        if (!pipeline->start(config)) {
            std::cerr << "[CAPACITY] inference pipeline "
                      << i << " start failed\n";
            stopPipelines();
            stopDecodeWorkers(decode_workers, stop_decode);
            return 1;
        }

        pipelines.push_back(std::move(pipeline));
    }

    while (true) {
        size_t ready = 0;

        for (const auto& worker : decode_workers) {
            if (worker->ready.load(std::memory_order_relaxed))
                ++ready;
        }

        if (ready == decode_workers.size())
            break;

        std::this_thread::sleep_for(
            std::chrono::milliseconds(10));
    }

    for (const auto& worker : decode_workers) {
        if (worker->failed.load(std::memory_order_relaxed)) {
            std::cerr << "[CAPACITY] decode worker start failed\n";
            stopPipelines();
            stopDecodeWorkers(decode_workers, stop_decode);
            return 1;
        }
    }

    std::cout << "[CAPACITY] all pipelines started\n";
    std::cout << "[CAPACITY] warmup_started\n";

    std::this_thread::sleep_for(
        std::chrono::seconds(args.warmup_sec));

    std::vector<uint64_t> decode_packets_before;
    std::vector<uint64_t> decode_frames_before;

    for (const auto& worker : decode_workers) {
        decode_packets_before.push_back(
            worker->packets.load(std::memory_order_relaxed));
        decode_frames_before.push_back(
            worker->frames.load(std::memory_order_relaxed));
    }

    std::vector<RealtimePipelineStats> infer_before;

    for (const auto& pipeline : pipelines)
        infer_before.push_back(pipeline->stats());

    const auto measurement_begin = Clock::now();

    std::cout << "[CAPACITY] measurement_started\n";

    std::this_thread::sleep_for(
        std::chrono::seconds(args.duration_sec));

    const auto measurement_end = Clock::now();

    std::vector<uint64_t> decode_packets_after;
    std::vector<uint64_t> decode_frames_after;

    for (const auto& worker : decode_workers) {
        decode_packets_after.push_back(
            worker->packets.load(std::memory_order_relaxed));
        decode_frames_after.push_back(
            worker->frames.load(std::memory_order_relaxed));
    }

    std::vector<RealtimePipelineStats> infer_after;

    for (const auto& pipeline : pipelines)
        infer_after.push_back(pipeline->stats());

    std::cout << "[CAPACITY] measurement_finished\n";

    stopPipelines();
    stopDecodeWorkers(decode_workers, stop_decode);

    const double wall_sec =
        secondsBetween(measurement_begin, measurement_end);

    double total_decode_fps = 0.0;
    double min_decode_fps =
        std::numeric_limits<double>::max();
    double total_infer_fps = 0.0;
    double min_infer_fps =
        std::numeric_limits<double>::max();

    bool failed = false;

    for (int i = 0; i < args.infer_streams; ++i) {
        const auto& before = infer_before[i];
        const auto& after = infer_after[i];

        const uint64_t decoded =
            after.decoded_frames >= before.decoded_frames
            ? after.decoded_frames - before.decoded_frames
            : 0;

        const double decode_fps =
            wall_sec > 0.0 ? decoded / wall_sec : 0.0;

        const double output_fps = after.output_fps;

        total_decode_fps += decode_fps;
        min_decode_fps =
            std::min(min_decode_fps, decode_fps);
        total_infer_fps += output_fps;
        min_infer_fps =
            std::min(min_infer_fps, output_fps);

        if (pipelines[i]->failed())
            failed = true;

        std::cout
            << "[CAPACITY][INFER] index=" << i
            << " decoded=" << decoded
            << " decode_fps=" << decode_fps
            << " output_fps=" << output_fps
            << " rga_ms=" << after.rga.avg
            << " rknn_ms=" << after.rknn.avg
            << " yolo_decode_ms=" << after.yolo_decode.avg
            << " postprocess_ms=" << after.postprocess.avg
            << " process_ms=" << after.process.avg
            << " frame_age_ms=" << after.frame_age.avg
            << " dropped=" << after.dropped_frames
            << " skipped=" << after.skipped_sequences
            << " failed=" << (pipelines[i]->failed() ? 1 : 0)
            << '\n';
    }

    for (int i = 0; i < decode_only_count; ++i) {
        const uint64_t packets =
            decode_packets_after[i] >= decode_packets_before[i]
            ? decode_packets_after[i] - decode_packets_before[i]
            : 0;

        const uint64_t frames =
            decode_frames_after[i] >= decode_frames_before[i]
            ? decode_frames_after[i] - decode_frames_before[i]
            : 0;

        const double packet_fps =
            wall_sec > 0.0 ? packets / wall_sec : 0.0;
        const double decode_fps =
            wall_sec > 0.0 ? frames / wall_sec : 0.0;

        total_decode_fps += decode_fps;
        min_decode_fps =
            std::min(min_decode_fps, decode_fps);

        if (decode_workers[i]->failed.load(std::memory_order_relaxed))
            failed = true;

        std::cout
            << "[CAPACITY][DECODE] index="
            << args.infer_streams + i
            << " packets=" << packets
            << " frames=" << frames
            << " packet_fps=" << packet_fps
            << " decode_fps=" << decode_fps
            << " failed="
            << (decode_workers[i]->failed.load(std::memory_order_relaxed) ? 1 : 0)
            << '\n';
    }

    if (min_decode_fps ==
        std::numeric_limits<double>::max()) {
        min_decode_fps = 0.0;
    }

    if (min_infer_fps ==
        std::numeric_limits<double>::max()) {
        min_infer_fps = 0.0;
    }

    const double decode_completeness =
        min_decode_fps / args.expected_fps * 100.0;

    const bool decode_pass =
        min_decode_fps >= args.expected_fps * 0.99 &&
        min_decode_fps >= 24.5;

    const bool infer_pass =
        args.infer_streams == 0 ||
        args.min_infer_fps <= 0.0 ||
        min_infer_fps >= args.min_infer_fps;

    const bool passed =
        !failed && decode_pass && infer_pass;

    std::cout
        << "[CAPACITY][AGGREGATE] wall_sec=" << wall_sec
        << " total_decode_fps=" << total_decode_fps
        << " min_decode_fps=" << min_decode_fps
        << " decode_completeness=" << decode_completeness
        << " total_infer_fps=" << total_infer_fps
        << " min_infer_fps=" << min_infer_fps
        << " decode_pass=" << (decode_pass ? 1 : 0)
        << " infer_pass=" << (infer_pass ? 1 : 0)
        << " result=" << (passed ? "PASS" : "FAIL")
        << '\n';

    return passed ? 0 : 1;
}

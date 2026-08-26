#include <iostream>

#include "rkvision/inference/rknn_runtime.h"

using namespace rkvision;

int main(int argc, char* argv[])
{
    if (argc != 2) {
        std::cerr
            << "Usage: ./test_rknn_zero_copy_io_bind <model.rknn>\n";
        return 1;
    }

    RknnRuntime runtime;

    if (!runtime.load(argv[1])) {
        std::cerr << "[TEST] model load failed\n";
        return 1;
    }

    if (!runtime.prepareZeroCopyInput()) {
        std::cerr << "[TEST] input bind failed\n";
        return 1;
    }

    if (!runtime.prepareZeroCopyOutputs()) {
        std::cerr
            << "[TEST] zero-copy output prepare failed\n";
        return 1;
    }

    if (!runtime.prepareZeroCopyOutputs()) {
        std::cerr << "[TEST] output bind failed\n";
        return 1;
    }

    const auto& outputs =
        runtime.zeroCopyOutputBuffers();

    std::cout
        << "\n========== ZERO-COPY IO BIND ==========\n"
        << "outputs          : "
        << outputs.size() << '\n';

    for (const auto& output : outputs) {
        std::cout
            << "[" << output.index << "]"
            << " fd=" << output.fd
            << " logical_size="
            << output.logical_size
            << " allocated_size="
            << output.allocated_size
            << '\n';
    }

    return 0;
}
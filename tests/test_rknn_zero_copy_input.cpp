#include <iostream>

#include "rkvision/inference/rknn_runtime.h"

using namespace rkvision;

int main(int argc, char* argv[])
{
    if (argc != 2) {
        std::cerr
            << "Usage: ./test_rknn_zero_copy_input <model.rknn>\n";
        return 1;
    }

    RknnRuntime runtime;

    if (!runtime.load(argv[1])) {
        std::cerr << "[TEST] model load failed\n";
        return 1;
    }



    if (!runtime.prepareZeroCopyInput()) {
        std::cerr << "[TEST] prepare zero-copy input failed\n";
        return 1;
    
    }

    if (!runtime.prepareZeroCopyOutputs()) {
        std::cerr
            << "[TEST] zero-copy output prepare failed\n";
        return 1;
    }

    const RknnInputBuffer* buffer =
        runtime.zeroCopyInputBuffer();

    if (!buffer) {
        std::cerr << "[TEST] input buffer unavailable\n";
        return 1;
    }

    std::cout
        << "\n========== ZERO-COPY INPUT ==========\n"
        << "fd              : " << buffer->fd << '\n'
        << "virt_addr       : " << buffer->virt_addr << '\n'
        << "size            : " << buffer->size << '\n'
        << "width           : " << buffer->width << '\n'
        << "height          : " << buffer->height << '\n'
        << "channels        : " << buffer->channels << '\n'
        << "width_stride    : " << buffer->width_stride << '\n'
        << "height_stride   : " << buffer->height_stride << '\n';

    return 0;
}
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <limits>
#include <vector>

#include "rkvision/common/image_types.h"
#include "rkvision/inference/rknn_runtime.h"

using namespace rkvision;


static void printInt8Range(
    const RawTensor& tensor)
{
    if (tensor.data.empty())
        return;

    const int8_t* data =
        reinterpret_cast<const int8_t*>(
            tensor.data.data()
        );

    const size_t count =
        tensor.data.size();

    int min_value = 127;
    int max_value = -128;

    for (size_t i = 0; i < count; ++i) {
        min_value =
            std::min(min_value, static_cast<int>(data[i]));

        max_value =
            std::max(max_value, static_cast<int>(data[i]));
    }

    std::cout
        << " raw_int8_range=["
        << min_value << ", "
        << max_value << "]";
}


int main(int argc, char* argv[])
{
    if (argc != 2) {
        std::cerr
            << "Usage: ./test_rknn_run <model.rknn>\n";
        return 1;
    }

    RknnRuntime runtime;

    if (!runtime.load(argv[1]))
        return 1;

    const auto& model = runtime.modelInfo();

    if (model.inputs.size() != 1 ||
        model.inputs[0].dims.size() != 4 ||
        model.inputs[0].layout != TensorLayout::NHWC) {
        std::cerr
            << "This test expects one NHWC image input\n";
        return 1;
    }

    const auto& dims = model.inputs[0].dims;

    const int height = dims[1];
    const int width = dims[2];
    const int channels = dims[3];

    TensorImage input;
    input.width = width;
    input.height = height;
    input.channels = channels;

    /*
     * 先用纯灰色图测试 NPU 通路。
     * 114 同时也是我们 letterbox 使用的 padding 值。
     */
    input.data.assign(
        static_cast<size_t>(width) *
        static_cast<size_t>(height) *
        static_cast<size_t>(channels),
        114
    );

    std::vector<RawTensor> outputs;

    if (!runtime.run(input, outputs)) {
        std::cerr << "RKNN inference failed\n";
        return 1;
    }

    std::cout << "\nRKNN RUN SUCCESS\n";
    std::cout << "input: "
              << width << "x"
              << height << "x"
              << channels << '\n';

    std::cout << "outputs: "
              << outputs.size() << '\n';

    for (size_t i = 0; i < outputs.size(); ++i) {
        const RawTensor& output = outputs[i];

        std::cout
            << "output[" << i << "]"
            << " bytes=" << output.data.size()
            << " expected=" << output.info.size_bytes
            << " stride_size="
            << output.info.size_with_stride;

        if (output.info.data_type ==
            TensorDataType::Int8) {
            printInt8Range(output);
        }

        std::cout
        << " zp="
        << output.info.zero_point
        << " scale="
        << output.info.scale;

        std::cout << '\n';
    }

    return 0;
}
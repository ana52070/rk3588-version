#include <iostream>
#include <string>

#include "rkvision/inference/model_types.h"
#include "rkvision/inference/rknn_runtime.h"

using namespace rkvision;


static const char* layoutString(TensorLayout value)
{
    switch (value) {
    case TensorLayout::NCHW:    return "NCHW";
    case TensorLayout::NHWC:    return "NHWC";
    case TensorLayout::NC1HWC2: return "NC1HWC2";
    default:                    return "Unknown";
    }
}


static const char* dataTypeString(TensorDataType value)
{
    switch (value) {
    case TensorDataType::Float32: return "FP32";
    case TensorDataType::Float16: return "FP16";
    case TensorDataType::Int8:    return "INT8";
    case TensorDataType::UInt8:   return "UINT8";
    case TensorDataType::Int16:   return "INT16";
    case TensorDataType::UInt16:  return "UINT16";
    case TensorDataType::Int32:   return "INT32";
    case TensorDataType::UInt32:  return "UINT32";
    default:                      return "Unknown";
    }
}


static const char* quantTypeString(TensorQuantType value)
{
    switch (value) {
    case TensorQuantType::None:
        return "None";

    case TensorQuantType::DFP:
        return "DFP";

    case TensorQuantType::AffineAsymmetric:
        return "AffineAsymmetric";

    default:
        return "Unknown";
    }
}


static void printTensor(
    const char* prefix,
    const TensorInfo& tensor)
{
    std::cout
        << prefix
        << "[" << tensor.index << "] "
        << tensor.name
        << '\n';

    std::cout << "    shape: [";

    for (size_t i = 0; i < tensor.dims.size(); ++i) {
        std::cout << tensor.dims[i];

        if (i + 1 != tensor.dims.size())
            std::cout << ", ";
    }

    std::cout << "]\n";

    std::cout
        << "    layout: " << layoutString(tensor.layout)
        << '\n';

    std::cout
        << "    type: " << dataTypeString(tensor.data_type)
        << '\n';

    std::cout
        << "    quant: " << quantTypeString(tensor.quant_type)
        << '\n';

    std::cout
        << "    elements: " << tensor.element_count
        << '\n';

    std::cout
        << "    size: " << tensor.size_bytes
        << " bytes\n";

    std::cout
        << "    w_stride: " << tensor.width_stride
        << '\n';

    std::cout
        << "    size_with_stride: "
        << tensor.size_with_stride
        << " bytes\n";

    if (tensor.quant_type ==
        TensorQuantType::AffineAsymmetric) {
        std::cout
            << "    zero_point: " << tensor.zero_point
            << '\n';

        std::cout
            << "    scale: " << tensor.scale
            << '\n';
    }
}


int main(int argc, char* argv[])
{
    if (argc != 2) {
        std::cerr
            << "Usage: ./test_rknn_info <model.rknn>\n";
        return 1;
    }

    RknnRuntime runtime;

    if (!runtime.load(argv[1])) {
        std::cerr << "Failed to load RKNN model\n";
        return 1;
    }

    const RknnModelInfo& info = runtime.modelInfo();

    std::cout << "\n"
              << "========================================\n"
              << " RKNN MODEL INFO\n"
              << "========================================\n";

    std::cout
        << "RKNN API:    " << info.sdk_version << '\n';

    std::cout
        << "NPU Driver:  " << info.driver_version << '\n';

    std::cout
        << "Inputs:      " << info.inputs.size() << '\n';

    std::cout
        << "Outputs:     " << info.outputs.size() << '\n';

    std::cout
        << "\n--------------- INPUTS -----------------\n";

    for (const auto& tensor : info.inputs)
        printTensor("Input ", tensor);

    std::cout
        << "\n--------------- OUTPUTS ----------------\n";

    for (const auto& tensor : info.outputs)
        printTensor("Output ", tensor);

    std::cout
        << "========================================\n";



    return 0;
}
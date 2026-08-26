#include "rkvision/inference/rknn_runtime.h"

#include <cstring>
#include <fstream>
#include <iostream>
#include <vector>
#include <chrono>

#include <rknn_api.h>

namespace rkvision {

struct RknnRuntime::Impl
{
    rknn_context ctx = 0;
    bool loaded = false;

    RknnModelInfo model_info;

    std::vector<rknn_tensor_attr> input_attrs;
    std::vector<rknn_tensor_attr> output_attrs;

    rknn_tensor_attr zero_copy_input_attr {};
    rknn_tensor_mem* zero_copy_input_mem = nullptr;

    RknnInputBuffer zero_copy_input_buffer;

    std::vector<rknn_tensor_mem*> zero_copy_output_mems;
    std::vector<RknnOutputBuffer> zero_copy_output_buffers;
};


static TensorLayout convertLayout(rknn_tensor_format format)
{
    switch (format) {
    case RKNN_TENSOR_NCHW:
        return TensorLayout::NCHW;

    case RKNN_TENSOR_NHWC:
        return TensorLayout::NHWC;

    case RKNN_TENSOR_NC1HWC2:
        return TensorLayout::NC1HWC2;

    default:
        return TensorLayout::Unknown;
    }
}


static TensorDataType convertDataType(rknn_tensor_type type)
{
    switch (type) {
    case RKNN_TENSOR_FLOAT32:
        return TensorDataType::Float32;

    case RKNN_TENSOR_FLOAT16:
        return TensorDataType::Float16;

    case RKNN_TENSOR_INT8:
        return TensorDataType::Int8;

    case RKNN_TENSOR_UINT8:
        return TensorDataType::UInt8;

    case RKNN_TENSOR_INT16:
        return TensorDataType::Int16;

    case RKNN_TENSOR_UINT16:
        return TensorDataType::UInt16;

    case RKNN_TENSOR_INT32:
        return TensorDataType::Int32;

    case RKNN_TENSOR_UINT32:
        return TensorDataType::UInt32;

    default:
        return TensorDataType::Unknown;
    }
}


static TensorQuantType convertQuantType(rknn_tensor_qnt_type type)
{
    switch (type) {
    case RKNN_TENSOR_QNT_NONE:
        return TensorQuantType::None;

    case RKNN_TENSOR_QNT_DFP:
        return TensorQuantType::DFP;

    case RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC:
        return TensorQuantType::AffineAsymmetric;

    default:
        return TensorQuantType::Unknown;
    }
}


static TensorInfo convertTensorInfo(const rknn_tensor_attr& attr)
{
    TensorInfo info;

    info.index = attr.index;
    info.name = attr.name;

    for (uint32_t i = 0; i < attr.n_dims; ++i)
        info.dims.push_back(attr.dims[i]);

    info.element_count = attr.n_elems;
    info.size_bytes = attr.size;

    info.layout = convertLayout(attr.fmt);
    info.data_type = convertDataType(attr.type);
    info.quant_type = convertQuantType(attr.qnt_type);

    info.zero_point = attr.zp;
    info.scale = attr.scale;

    /*
     * 较新的 RKNPU2 API 中有 stride 信息。
     * 你当前板子的 rknn_api.h 后面如果没有这些字段，
     * 编译器会直接告诉我们，再按实际版本调整。
     */
    info.width_stride = attr.w_stride;
    info.size_with_stride = attr.size_with_stride;

    return info;
}


static bool loadFile(
    const std::string& path,
    std::vector<uint8_t>& data)
{
    std::ifstream file(
        path,
        std::ios::binary | std::ios::ate
    );

    if (!file.is_open())
        return false;

    const std::streamsize size = file.tellg();

    if (size <= 0)
        return false;

    file.seekg(0, std::ios::beg);

    data.resize(static_cast<size_t>(size));

    return file.read(
        reinterpret_cast<char*>(data.data()),
        size
    ).good();
}


RknnRuntime::RknnRuntime()
    : impl_(std::make_unique<Impl>())
{
}


RknnRuntime::~RknnRuntime()
{
    close();
}

/*
rknn_init
↓
RKNN_QUERY_SDK_VERSION
↓
RKNN_QUERY_IN_OUT_NUM
↓
RKNN_QUERY_INPUT_ATTR
↓
RKNN_QUERY_OUTPUT_ATTR
*/
bool RknnRuntime::load(const std::string& model_path)
{
    close();

    std::vector<uint8_t> model_data;

    if (!loadFile(model_path, model_data)) {
        std::cerr << "[RKNN] failed to read model: "
                  << model_path << '\n';
        return false;
    }

    std::cout << "[RKNN] model size: "
              << model_data.size()
              << " bytes\n";

    /*
     * rknn_init 会根据 RKNN 模型数据创建运行时 context。
     */
    int ret = rknn_init(
        &impl_->ctx,
        model_data.data(),
        static_cast<uint32_t>(model_data.size()),
        0,
        nullptr
    );

    if (ret != RKNN_SUCC) {
        std::cerr << "[RKNN] rknn_init failed, ret="
                  << ret << '\n';

        impl_->ctx = 0;
        return false;
    }

    /*
     * 查询 RKNN Runtime 和 NPU driver 版本。
     */
    rknn_sdk_version sdk_version {};
    ret = rknn_query(
        impl_->ctx,
        RKNN_QUERY_SDK_VERSION,
        &sdk_version,
        sizeof(sdk_version)
    );

    if (ret != RKNN_SUCC) {
        std::cerr << "[RKNN] query SDK version failed, ret="
                  << ret << '\n';
        close();
        return false;
    }

    impl_->model_info.sdk_version = sdk_version.api_version;
    impl_->model_info.driver_version = sdk_version.drv_version;

    /*
     * 查询模型有几个 input 和 output。
     */
    rknn_input_output_num io_num {};

    ret = rknn_query(
        impl_->ctx,
        RKNN_QUERY_IN_OUT_NUM,
        &io_num,
        sizeof(io_num)
    );

    if (ret != RKNN_SUCC) {
        std::cerr << "[RKNN] query IO number failed, ret="
                  << ret << '\n';
        close();
        return false;
    }

    /*
     * 查询所有 input tensor。
     */
    for (uint32_t i = 0; i < io_num.n_input; ++i) {
        rknn_tensor_attr attr {};
        attr.index = i;

        ret = rknn_query(
            impl_->ctx,
            RKNN_QUERY_INPUT_ATTR,
            &attr,
            sizeof(attr)
        );

        if (ret != RKNN_SUCC) {
            std::cerr << "[RKNN] query input "
                      << i
                      << " failed, ret="
                      << ret << '\n';

            close();
            return false;
        }

            impl_->input_attrs.push_back(attr);

            impl_->model_info.inputs.push_back(
                convertTensorInfo(attr)
            );


            std::cout
            << "[RKNN] input raw:"
            << " size=" << attr.size
            << " size_with_stride=" << attr.size_with_stride
            << " w_stride=" << attr.w_stride
            << " type=" << attr.type
            << " fmt=" << attr.fmt
            << '\n';
    }



    /*
     * 查询所有 output tensor。
     */
    for (uint32_t i = 0; i < io_num.n_output; ++i) {
        rknn_tensor_attr attr {};
        attr.index = i;

        ret = rknn_query(
            impl_->ctx,
            RKNN_QUERY_OUTPUT_ATTR,
            &attr,
            sizeof(attr)
        );

        if (ret != RKNN_SUCC) {
            std::cerr << "[RKNN] query output "
                      << i
                      << " failed, ret="
                      << ret << '\n';

            close();
            return false;
        }

        impl_->output_attrs.push_back(attr);

        impl_->model_info.outputs.push_back(
            convertTensorInfo(attr)
        );


        std::cout
        << "[RKNN] output raw[" << i << "]"
        << " size=" << attr.size
        << " size_with_stride=" << attr.size_with_stride
        << " w_stride=" << attr.w_stride
        << " type=" << attr.type
        << " fmt=" << attr.fmt
        << '\n';
    }

    impl_->loaded = true;

    std::cout << "[RKNN] model loaded successfully\n";

    return true;
}


bool RknnRuntime::setCore(RknnCore core)
{
    if (!impl_->loaded || !impl_->ctx) {
        std::cerr << "[RKNN] model is not loaded\n";
        return false;
    }

    rknn_core_mask mask = RKNN_NPU_CORE_AUTO;
    const char* name = "AUTO";

    switch (core) {
    case RknnCore::Auto:
        mask = RKNN_NPU_CORE_AUTO;
        name = "AUTO";
        break;

    case RknnCore::Core0:
        mask = RKNN_NPU_CORE_0;
        name = "CORE_0";
        break;

    case RknnCore::Core1:
        mask = RKNN_NPU_CORE_1;
        name = "CORE_1";
        break;

    case RknnCore::Core2:
        mask = RKNN_NPU_CORE_2;
        name = "CORE_2";
        break;

    case RknnCore::Core01:
        mask = RKNN_NPU_CORE_0_1;
        name = "CORE_0_1";
        break;

    case RknnCore::Core012:
        mask = RKNN_NPU_CORE_0_1_2;
        name = "CORE_0_1_2";
        break;

    default:
        std::cerr << "[RKNN] invalid core mask\n";
        return false;
    }

    const int ret =
        rknn_set_core_mask(
            impl_->ctx,
            mask);

    if (ret != RKNN_SUCC) {
        std::cerr
            << "[RKNN] set core mask failed"
            << " core=" << name
            << " ret=" << ret
            << '\n';
        return false;
    }

    std::cout
        << "[RKNN] core mask: "
        << name
        << '\n';

    return true;
}




void RknnRuntime::close()
{
    if (!impl_)
        return;

    if (impl_->ctx) {
        for (auto* mem : impl_->zero_copy_output_mems) {
            if (mem)
                rknn_destroy_mem(impl_->ctx, mem);
        }

        impl_->zero_copy_output_mems.clear();
        impl_->zero_copy_output_buffers.clear();

        if (impl_->zero_copy_input_mem) {
            rknn_destroy_mem(
                impl_->ctx,
                impl_->zero_copy_input_mem);

            impl_->zero_copy_input_mem = nullptr;
        }

        rknn_destroy(impl_->ctx);
        impl_->ctx = 0;
    }

    impl_->loaded = false;

    impl_->model_info = {};
    impl_->input_attrs.clear();
    impl_->output_attrs.clear();

    impl_->zero_copy_input_attr = {};
    impl_->zero_copy_input_buffer = {};

    impl_->zero_copy_output_mems.clear();
    impl_->zero_copy_output_buffers.clear();
}


bool RknnRuntime::prepareZeroCopyInput()
{
    if (!impl_->loaded || !impl_->ctx) {
        std::cerr << "[RKNN] model is not loaded\n";
        return false;
    }

    if (impl_->zero_copy_input_mem)
        return true;

    if (impl_->input_attrs.size() != 1) {
        std::cerr << "[RKNN] zero-copy currently supports single input only\n";
        return false;
    }

    const rknn_tensor_attr& native_attr =
        impl_->input_attrs[0];

    if (native_attr.n_dims != 4) {
        std::cerr << "[RKNN] zero-copy requires 4D input\n";
        return false;
    }

    if (native_attr.fmt != RKNN_TENSOR_NHWC) {
        std::cerr << "[RKNN] zero-copy currently requires NHWC model input\n";
        return false;
    }

    const int height =
        static_cast<int>(native_attr.dims[1]);

    const int width =
        static_cast<int>(native_attr.dims[2]);

    const int channels =
        static_cast<int>(native_attr.dims[3]);

    if (width <= 0 || height <= 0 || channels != 3) {
        std::cerr << "[RKNN] unsupported zero-copy input shape\n";
        return false;
    }

    rknn_tensor_attr io_attr = native_attr;

    /*
     * RGA 后续写入的是 RGB888 UINT8。
     * pass_through=0 让 RKNN Runtime/NPU 完成模型需要的输入转换。
     */
    io_attr.type = RKNN_TENSOR_UINT8;
    io_attr.fmt = RKNN_TENSOR_NHWC;
    io_attr.pass_through = 0;
    io_attr.h_stride = 0;

    const uint32_t alloc_size =
        io_attr.size_with_stride > 0
        ? io_attr.size_with_stride
        : io_attr.size;

    if (alloc_size == 0) {
        std::cerr << "[RKNN] invalid zero-copy input size\n";
        return false;
    }

    rknn_tensor_mem* mem =
        rknn_create_mem(
            impl_->ctx,
            alloc_size);

    if (!mem) {
        std::cerr << "[RKNN] rknn_create_mem failed\n";
        return false;
    }

    const int ret =
        rknn_set_io_mem(
            impl_->ctx,
            mem,
            &io_attr);

    if (ret != RKNN_SUCC) {
        std::cerr
            << "[RKNN] rknn_set_io_mem(input) failed, ret="
            << ret << '\n';

        rknn_destroy_mem(
            impl_->ctx,
            mem);

        return false;
    }

    impl_->zero_copy_input_mem = mem;
    impl_->zero_copy_input_attr = io_attr;

    RknnInputBuffer& buffer =
        impl_->zero_copy_input_buffer;

    buffer.fd = mem->fd;
    buffer.virt_addr = mem->virt_addr;
    buffer.size = mem->size;

    buffer.width = width;
    buffer.height = height;
    buffer.channels = channels;

    buffer.width_stride =
        native_attr.w_stride > 0
        ? static_cast<int>(native_attr.w_stride)
        : width;

    buffer.height_stride = height;

    std::cout
        << "[RKNN] zero-copy input ready"
        << " fd=" << buffer.fd
        << " size=" << buffer.size
        << " shape="
        << buffer.width << "x"
        << buffer.height << "x"
        << buffer.channels
        << " w_stride=" << buffer.width_stride
        << " native_type=" << native_attr.type
        << '\n';

    return true;
}

bool RknnRuntime::zeroCopyInputReady() const
{
    return
        impl_ &&
        impl_->zero_copy_input_mem != nullptr;
}


const RknnInputBuffer*
RknnRuntime::zeroCopyInputBuffer() const
{
    if (!zeroCopyInputReady())
        return nullptr;

    return &impl_->zero_copy_input_buffer;
}



bool RknnRuntime::syncZeroCopyInputFromDevice()
{
    if (!impl_ ||
        !impl_->ctx ||
        !impl_->zero_copy_input_mem) {
        return false;
    }

    const int ret = rknn_mem_sync(
        impl_->ctx,
        impl_->zero_copy_input_mem,
        RKNN_MEMORY_SYNC_FROM_DEVICE);

    if (ret != RKNN_SUCC) {
        std::cerr
            << "[RKNN] input memory sync failed, ret="
            << ret << '\n';
        return false;
    }

    return true;
}

bool RknnRuntime::runZeroCopy(
    std::vector<RawTensor>& raw_outputs,
    RknnRunTiming* timing)
{
    using Clock = std::chrono::steady_clock;

    if (timing)
        *timing = {};

    if (!impl_->loaded || !impl_->ctx) {
        std::cerr << "[RKNN] model is not loaded\n";
        return false;
    }

    if (!impl_->zero_copy_input_mem) {
        std::cerr << "[RKNN] zero-copy input is not ready\n";
        return false;
    }

    if (!zeroCopyOutputsReady()) {
        std::cerr << "[RKNN] zero-copy outputs are not ready\n";
        return false;
    }

    auto ms = [](auto a, auto b) {
        return std::chrono::duration<
            double,
            std::milli>(b - a).count();
    };

    const auto total_begin = Clock::now();

    const auto run_begin = Clock::now();

    const int ret =
        rknn_run(impl_->ctx, nullptr);

    const auto run_end = Clock::now();

    if (ret != RKNN_SUCC) {
        std::cerr
            << "[RKNN] zero-copy rknn_run failed, ret="
            << ret << '\n';
        return false;
    }

    const auto view_begin = Clock::now();

    raw_outputs.clear();
    raw_outputs.reserve(
        impl_->zero_copy_output_buffers.size());

    for (size_t i = 0;
         i < impl_->zero_copy_output_buffers.size();
         ++i) {
        const auto& buffer =
            impl_->zero_copy_output_buffers[i];

        if (!buffer.virt_addr ||
            buffer.logical_size == 0 ||
            buffer.logical_size > buffer.allocated_size) {
            std::cerr
                << "[RKNN] invalid zero-copy output "
                << i << '\n';
            return false;
        }

        RawTensor tensor;
        tensor.info =
            impl_->model_info.outputs[i];

        tensor.external_data =
            static_cast<const uint8_t*>(
                buffer.virt_addr);

        tensor.external_size =
            buffer.logical_size;

        raw_outputs.push_back(
            std::move(tensor));
    }

    const auto view_end = Clock::now();
    const auto total_end = Clock::now();

    if (timing) {
        timing->run_ms =
            ms(run_begin, run_end);

        timing->outputs_get_ms = 0.0;
        timing->output_copy_ms = 0.0;
        timing->outputs_release_ms = 0.0;

        timing->output_view_ms =
            ms(view_begin, view_end);

        timing->total_ms =
            ms(total_begin, total_end);
    }

    return true;
}

bool RknnRuntime::prepareZeroCopyOutputs()
{
    if (!impl_->loaded || !impl_->ctx) {
        std::cerr << "[RKNN] model is not loaded\n";
        return false;
    }

    if (!impl_->zero_copy_output_mems.empty())
        return true;

    if (impl_->output_attrs.empty()) {
        std::cerr << "[RKNN] model has no outputs\n";
        return false;
    }

    impl_->zero_copy_output_mems.reserve(
        impl_->output_attrs.size());

    impl_->zero_copy_output_buffers.reserve(
        impl_->output_attrs.size());

    for (size_t i = 0;
         i < impl_->output_attrs.size();
         ++i) {
        const rknn_tensor_attr& attr =
            impl_->output_attrs[i];

        /*
         * 这里故意使用逻辑 size，而不是 size_with_stride。
         *
         * 我们绑定的是 RKNN_QUERY_OUTPUT_ATTR 返回的
         * 逻辑 NCHW 输出，不是 native output。
         */
        const uint32_t alloc_size = attr.size;

        if (alloc_size == 0) {
            std::cerr
                << "[RKNN] invalid output size, index="
                << i << '\n';
            close();
            return false;
        }

        rknn_tensor_mem* mem =
            rknn_create_mem(
                impl_->ctx,
                alloc_size);

        if (!mem) {
            std::cerr
                << "[RKNN] create output memory failed, index="
                << i << '\n';
            close();
            return false;
        }

        impl_->zero_copy_output_mems.push_back(mem);

        const int ret =
            rknn_set_io_mem(
                impl_->ctx,
                mem,
                &impl_->output_attrs[i]);

        if (ret != RKNN_SUCC) {
            std::cerr
                << "[RKNN] bind output failed"
                << " index=" << i
                << " ret=" << ret
                << " size=" << attr.size
                << " size_with_stride="
                << attr.size_with_stride
                << " fmt=" << attr.fmt
                << " type=" << attr.type
                << '\n';

            /*
             * 前面的 output 可能已经绑定进 context。
             * 发生失败直接关闭整个 context，避免留下半绑定状态。
             */
            close();
            return false;
        }

        RknnOutputBuffer buffer;
        buffer.index = static_cast<int>(i);
        buffer.fd = mem->fd;
        buffer.virt_addr = mem->virt_addr;
        buffer.logical_size = attr.size;
        buffer.allocated_size = mem->size;

        impl_->zero_copy_output_buffers.push_back(
            buffer);

        std::cout
            << "[RKNN] zero-copy output ready"
            << " index=" << i
            << " fd=" << buffer.fd
            << " logical_size=" << buffer.logical_size
            << " allocated_size=" << buffer.allocated_size
            << " fmt=" << attr.fmt
            << " type=" << attr.type
            << '\n';
    }

    return true;
}


bool RknnRuntime::zeroCopyOutputsReady() const
{
    return
        impl_ &&
        !impl_->zero_copy_output_mems.empty() &&
        impl_->zero_copy_output_mems.size() ==
            impl_->output_attrs.size();
}

const std::vector<RknnOutputBuffer>&
RknnRuntime::zeroCopyOutputBuffers() const
{
    return impl_->zero_copy_output_buffers;
}



bool RknnRuntime::run(
    const TensorImage& input,
    std::vector<RawTensor>& raw_outputs)
{
    if (!impl_->loaded || !impl_->ctx) {
        std::cerr << "[RKNN] model is not loaded\n";
        return false;
    }

    if (impl_->zero_copy_input_mem) {
        std::cerr
            << "[RKNN] standard run cannot be used while "
            << "zero-copy input is bound\n";
        return false;
    }


    if (impl_->model_info.inputs.size() != 1) {
        std::cerr << "[RKNN] only single-input models are supported\n";
        return false;
    }

    const TensorInfo& input_info =
        impl_->model_info.inputs[0];

    if (input.channels != 3 || input.data.empty()) {
        std::cerr << "[RKNN] invalid RGB input image\n";
        return false;
    }

    int model_width = 0;
    int model_height = 0;
    int model_channels = 0;

    if (input_info.dims.size() != 4) {
        std::cerr << "[RKNN] unsupported input dimensions\n";
        return false;
    }

    if (input_info.layout == TensorLayout::NHWC) {
        model_height = input_info.dims[1];
        model_width = input_info.dims[2];
        model_channels = input_info.dims[3];
    }
    else if (input_info.layout == TensorLayout::NCHW) {
        model_channels = input_info.dims[1];
        model_height = input_info.dims[2];
        model_width = input_info.dims[3];
    }
    else {
        std::cerr << "[RKNN] unsupported input layout\n";
        return false;
    }

    if (input.width != model_width ||
        input.height != model_height ||
        input.channels != model_channels) {
        std::cerr
            << "[RKNN] input shape mismatch: got "
            << input.width << "x"
            << input.height << "x"
            << input.channels
            << ", model expects "
            << model_width << "x"
            << model_height << "x"
            << model_channels << '\n';

        return false;
    }

    const size_t expected_size =
        static_cast<size_t>(input.width) *
        static_cast<size_t>(input.height) *
        static_cast<size_t>(input.channels);

    if (input.data.size() != expected_size) {
        std::cerr
            << "[RKNN] input buffer size mismatch: got "
            << input.data.size()
            << ", expected "
            << expected_size << '\n';

        return false;
    }



    rknn_input rknn_input_data {};
    rknn_input_data.index = 0;
    rknn_input_data.buf =
        const_cast<uint8_t*>(input.data.data());

    rknn_input_data.size =
        static_cast<uint32_t>(input.data.size());

    rknn_input_data.pass_through = 0;
    rknn_input_data.type = RKNN_TENSOR_UINT8;
    rknn_input_data.fmt = RKNN_TENSOR_NHWC;

    int ret = rknn_inputs_set(
        impl_->ctx,
        1,
        &rknn_input_data
    );

    if (ret != RKNN_SUCC) {
        std::cerr
            << "[RKNN] rknn_inputs_set failed, ret="
            << ret << '\n';
        return false;
    }

    ret = rknn_run(
        impl_->ctx,
        nullptr
    );

    if (ret != RKNN_SUCC) {
        std::cerr
            << "[RKNN] rknn_run failed, ret="
            << ret << '\n';
        return false;
    }

    const size_t output_count =
        impl_->model_info.outputs.size();

    std::vector<rknn_output> outputs(output_count);

    for (size_t i = 0; i < output_count; ++i) {
        outputs[i] = {};
        outputs[i].index = static_cast<uint32_t>(i);

        /*
         * 保留模型原始输出类型：
         * INT8 -> INT8
         * FP16 -> FP16
         */
        outputs[i].want_float = 0;
        outputs[i].is_prealloc = 0;
    }

    ret = rknn_outputs_get(
        impl_->ctx,
        static_cast<uint32_t>(output_count),
        outputs.data(),
        nullptr
    );

    if (ret != RKNN_SUCC) {
        std::cerr
            << "[RKNN] rknn_outputs_get failed, ret="
            << ret << '\n';
        return false;
    }

    raw_outputs.clear();
    raw_outputs.reserve(output_count);

    bool success = true;

    for (size_t i = 0; i < output_count; ++i) {
        if (!outputs[i].buf || outputs[i].size == 0) {
            std::cerr
                << "[RKNN] invalid output "
                << i << '\n';

            success = false;
            break;
        }

        RawTensor tensor;
        tensor.info = impl_->model_info.outputs[i];

        const uint8_t* begin =
            static_cast<const uint8_t*>(
                outputs[i].buf
            );

        tensor.data.assign(
            begin,
            begin + outputs[i].size
        );

        raw_outputs.push_back(
            std::move(tensor)
        );
    }



    /*
     * outputs_get() 的 buffer 属于 RKNN Runtime。
     * 我们已经复制进 RawTensor，所以这里立即释放。
     */
    rknn_outputs_release(
        impl_->ctx,
        static_cast<uint32_t>(output_count),
        outputs.data()
    );

    if (!success)
        raw_outputs.clear();

    return success;
}


bool RknnRuntime::isLoaded() const
{
    return impl_->loaded;
}


const RknnModelInfo& RknnRuntime::modelInfo() const
{
    return impl_->model_info;
}


bool RknnRuntime::initializeZeroCopyInput(uint8_t value)
{
    if (!impl_ || !impl_->ctx || !impl_->zero_copy_input_mem) {
        std::cerr << "[RKNN] zero-copy input is not ready\n";
        return false;
    }

    RknnInputBuffer& buffer = impl_->zero_copy_input_buffer;

    if (!buffer.virt_addr ||
        buffer.width <= 0 ||
        buffer.height <= 0 ||
        buffer.width_stride < buffer.width) {
        std::cerr << "[RKNN] invalid zero-copy input buffer\n";
        return false;
    }

    const size_t rgb_bytes =
        static_cast<size_t>(buffer.width_stride) *
        static_cast<size_t>(buffer.height_stride) * 3;

    if (rgb_bytes > buffer.size) {
        std::cerr << "[RKNN] zero-copy RGB size exceeds buffer\n";
        return false;
    }

    std::memset(
        buffer.virt_addr,
        value,
        rgb_bytes);

    const int ret = rknn_mem_sync(
        impl_->ctx,
        impl_->zero_copy_input_mem,
        RKNN_MEMORY_SYNC_TO_DEVICE);

    if (ret != RKNN_SUCC) {
        std::cerr
            << "[RKNN] input memory sync to device failed, ret="
            << ret << '\n';
        return false;
    }

    return true;
}

} // namespace rkvision
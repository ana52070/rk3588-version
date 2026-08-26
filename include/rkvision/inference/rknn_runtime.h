#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <vector>
#include <cstdint>

#include "rkvision/inference/model_types.h"
#include "rkvision/common/image_types.h"

namespace rkvision {

struct RknnInputBuffer
{
    int fd = -1;
    void* virt_addr = nullptr;
    size_t size = 0;

    int width = 0;
    int height = 0;
    int channels = 0;

    int width_stride = 0;
    int height_stride = 0;
};

struct RknnOutputBuffer
{
    int index = -1;
    int fd = -1;
    void* virt_addr = nullptr;

    size_t logical_size = 0;
    size_t allocated_size = 0;
};



class RknnRuntime
{
public:
    RknnRuntime();
    ~RknnRuntime();

    RknnRuntime(const RknnRuntime&) = delete;
    RknnRuntime& operator=(const RknnRuntime&) = delete;

    bool load(const std::string& model_path);
    bool setCore(RknnCore core);
    void close();

    bool isLoaded() const;
    const RknnModelInfo& modelInfo() const;

    bool run(
        const TensorImage& input,
        std::vector<RawTensor>& outputs);

    bool prepareZeroCopyInput();
    bool zeroCopyInputReady() const;
    const RknnInputBuffer* zeroCopyInputBuffer() const;

    struct RknnRunTiming
    {
        double run_ms = 0.0;
        double outputs_get_ms = 0.0;
        double output_copy_ms = 0.0;
        double outputs_release_ms = 0.0;
        double total_ms = 0.0;
        double output_view_ms = 0.0;
    };


    bool initializeZeroCopyInput(uint8_t value);

    bool syncZeroCopyInputFromDevice();

    bool runZeroCopy(
        std::vector<RawTensor>& outputs,
        RknnRunTiming* timing = nullptr);


    bool prepareZeroCopyOutputs();
    bool zeroCopyOutputsReady() const;

    const std::vector<RknnOutputBuffer>&
    zeroCopyOutputBuffers() const;


private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace rkvision
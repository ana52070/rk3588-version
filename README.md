# rk3588-vision

基于 **Rockchip RK3588** 的边缘端实时视觉检测框架（C++17）。利用板载 **NPU（RKNN）** 进行 YOLO 目标检测推理，配合 **MPP 硬解码 / RGA 图形加速 / 零拷贝 DMA** 等 Rockchip 硬件加速，面向多路实时视频流（RTSP / 本地文件），打通从**视频来源 → 解码 → 预处理 → 推理 → 后处理 → 可视化/媒体输出**的完整链路。

> 命名空间 `rkvision`，工程名 `rk3588_vision`。当前版本 `0.1.0`。

---

## 🧩 本项目与普通 YOLO 例程的区别

网上有大量「用 RKNN 跑 YOLO 推理」的官方例程或复制粘贴代码，它们通常是**把整个流程压缩在一个 demo main 里**，一上来就 `rknn_init` → `rknn_inputs_set` → `rknn_run` → 解析输出。

本项目**不是这样一个单一例程**，而是一个**可复用的分层框架**。核心差异在于：

- **分层架构、每层解耦**：从视频源到检测结果被切分成多个**职责单一、接口清晰**的层次，层与层之间只通过**自定义的中间类型**（`EncodedPacket` / `DmaFrame` / `TensorImage` / `RawTensor` / `YoloCandidate` / 检测结果）传递数据，互相**不依赖彼此的第三方库类型**。
- **每层可插拔、可拼接**：每一层都是**可替换的组件**，你可以只复用某一层，也可以把多段在 `pipeline` 里自由拼接，组合出新的处理链。
- **硬解 / 软解并存**：解码既可以用 **MPP 硬件解码**，也可以用 **FFmpeg 软解**；预处理用 **RGA 硬件加速**；推理用 **NPU（RKNN）**；并支持 **DMA 零拷贝**路径。
- **可扩展的模型适配策略**：模型输出解码通过**接口 `IYoloOutputDecoder`** 抽象，新增一种模型（YOLOv5/8/11、HBB/OBB、with-head/no-head）只需新增一个 adapter，无需改动推理核心。

下面几节把「分层架构」讲清楚。

---

## 🏗️ 分层架构总览

整条链路被抽象为一条**单向数据流管道**，每一层把上一层的输出转换成**下一层能直接消费的数据**，而各层对彼此的实现细节一无所知。

```
┌─────────────────────────────────────────────────────────────────────────────┐
│  ① 视频来源 (Source)                                                          │
│     FfmpegRtspSource (RTSP)  /  FfmpegFileSource (本地文件)                   │
│     -- FFmpeg 软解/连接, 读取压缩码流 --                                        │
└──────────────────────────────┬──────────────────────────────────────────────┘
                               │  EncodedPacket  (H264/H265 压缩包 + codec + PTS/DTS)
                               ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  ② 解码 (Decoder)                                                            │
│     MppDecoder  -- MPP 硬件解码 (H264/H265 → NV12, DMABUF fd)                │
│     (也可替换为 FFmpeg 软解)                                                  │
└──────────────────────────────┬──────────────────────────────────────────────┘
                               │  DmaFrame  (dma_fd + width/height/stride + owner 生命周期)
                               ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  ③ 预处理 (Preprocess)                                                       │
│     RgaPreprocessor  -- RGA 硬件加速: resize / letterbox / NV12→RGB          │
│                        (支持直接写入 RKNN 的 DMA 输入 buffer, 零拷贝)          │
└──────────────────────────────┬──────────────────────────────────────────────┘
                               │  TensorImage  (RGB, 模型输入尺寸) + LetterboxInfo
                               ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  ④ 推理 (Inference)                                                          │
│     RknnRuntime  -- NPU 推理 (RKNN), 多核绑核, zero-copy input/output        │
│     YoloDetector -- 组合 RknnRuntime + 模型适配器 + 后处理器                   │
└──────────────────────────────┬──────────────────────────────────────────────┘
                               │  RawTensor  (RKNN 原始输出)
                               ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  ⑤ 输出解码 (Model Adapter)  === 策略接口, 可插拔 ===                          │
│     IYoloOutputDecoder (接口)                                                 │
│       ├── YoloV11Adapter   (YOLOv11: DFL + cls + angle / split 输出)          │
│       ├── YoloV26Adapter   (YOLO26: one2one, scores+boxes, 无需 NMS)          │
│       └── (新增 YOLOv5/v8 等 → 实现同一个接口即可)                              │
└──────────────────────────────┬──────────────────────────────────────────────┘
                               │  YoloCandidate  (候选框, 模型坐标系)
                               ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  ⑥ 后处理 (Postprocess)                                                      │
│     YoloPostprocessor  -- NMS / conf 过滤 / box 解码                           │
│                          HBB(水平框) or OBB(旋转框)                            │
│                          坐标从模型输入尺寸还原回原始图像尺寸                    │
└──────────────────────────────┬──────────────────────────────────────────────┘
                               │  HbbDetection / ObbDetection  (检测结果)
                               ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  ⑦ 可视化 / 输出 (Visualization & Output)                                    │
│     DetectionVisualizer (OpenCV 绘制)  /  RTSP / MediaMTX 推流 / 录像        │
└─────────────────────────────────────────────────────────────────────────────┘
```
### 每层职责一览

| 层 | 模块 | 硬件 | 职责 | 输入 → 输出 |
|----|------|------|------|-------------|
| **① 来源** | `FfmpegRtspSource` / `FfmpegFileSource` | 软解（FFmpeg） | 连接 RTSP / 打开文件，读取 H264/H265 码流 | 网络/文件 → `EncodedPacket` |
| **② 解码** | `MppDecoder` | **硬解（MPP）** | 将压缩码流解码为 NV12 帧，交由 DMABUF | `EncodedPacket` → `DmaFrame` |
| **③ 预处理** | `RgaPreprocessor` | **硬加速（RGA）** | resize / letterbox / 色彩空间转换，写入推理输入 | `DmaFrame` → `TensorImage` + `LetterboxInfo` |
| **④ 推理** | `RknnRuntime` + `YoloDetector` | **NPU（RKNN）** | 加载模型、绑核、推理、zero-copy IO、编排上面几层 | `TensorImage` → `RawTensor` |
| **⑤ 输出解码** | `IYoloOutputDecoder` (`YoloV11Adapter` …) | CPU | 把 RKNN 原始张量解析为候选框 | `RawTensor` → `YoloCandidate` |
| **⑥ 后处理** | `YoloPostprocessor` | CPU | NMS / 过滤 / 坐标还原，HBB 或 OBB | `YoloCandidate` → `HbbDetection` / `ObbDetection` |
| **⑦ 可视化/输出** | `DetectionVisualizer` / 媒体输出 | CPU (OpenCV) | 绘制检测框、推流、保存 | 检测结果 → 画面 / RTSP / 文件 |

---

## 🔌 为什么「可插拔、可拼接」

### 1. 层间边界只认「自定义类型」，不认第三方类型

每一层都通过 **PImpl 手法** 把第三方实现（FFmpeg / MPP / RGA / RKNN）隐藏在 `.cpp` 里，头文件里**完全不暴露** `AVFormatContext`、`AVPacket`、`MppFrame`、`rknn_context` 等类型。

以 `FfmpegRtspSource` 为例（`include/rkvision/media/ffmpeg_rtsp_source.h` 中的注释原话）：

> 这里故意不暴露 AVFormatContext、AVPacket 等 FFmpeg 类型，这样工程中的其他模块不需要依赖 FFmpeg。
>
> ```
> ffmpeg_rtsp_source.h     → 只暴露我们的 C++ 接口, 不知道 FFmpeg 内部类型
> ffmpeg_rtsp_source.cpp   → AVFormatContext, AVPacket, AVStream ...
> ```

层与层之间传递的是工程自己的类型：`EncodedPacket`、`DmaFrame`、`TensorImage`、`RawTensor`、`YoloCandidate`、`HbbDetection` / `ObbDetection`。

**好处**：任一层被替换，其余层不需要改动，也不需要重新编译、不需要引入被替换层的第三方依赖。

### 2. 数据模型自带约束，语义完整

- `EncodedPacket` 自带 `codec`（H264/H265）、`pts`/`dts`、`key_frame`、`eos`，因此**下游解码器不需要知道它来自哪个源**。
- `DmaFrame` 用 `dma_fd` + `hor_stride`/`ver_stride` + `owner`（`BufferLease` 生命周期管理）表示一块**硬件 buffer**，保证在图像被消费前底层内存不会被释放，也不用 CPU memcpy。
- `LetterboxInfo` 记录缩放比例与补边，**把「模型坐标系」和「原始图像坐标系」的映射关系随身携带**，供后处理还原坐标。

### 3. 模型适配是「策略模式」

`YoloDetector` 通过接口 `IYoloOutputDecoder` 调用输出解码器，而不是把 YOLO 版本写死在推理核心：

```cpp
class IYoloOutputDecoder {           // 接口
    virtual bool decode(...) const = 0;
};

class YoloV11Adapter : public IYoloOutputDecoder { ... };  // 实现

class YoloDetector {
    std::unique_ptr<IYoloOutputDecoder> decoder_;  // 运行时替换哪个模型适配器
};
```

**新增一种模型**（YOLOv5 / v8 / v9 / v11，HBB / OBB，with-head / no-head）只需要：
1. 实现 `IYoloOutputDecoder`（新增一个 adapter）；
2. 在 `YoloModelConfig` 中描述该模型的输出结构（`YoloOutputSchema`）。

推理、预处理、后处理全部无需改动。这就是「可插拔」的模型层。

### 4. pipeline 是「分层拼装」的示例

`RealtimeVisionPipeline` 就是把这些层**拼装**起来的示例：它内部持有 `source_`、`decoder_`、`rga_`、`detector_`，用两个线程（producer 解码 / consumer 推理）+ **latest-frame 信箱**将它们串联成实时流水线。你可以基于同样的分层，自由地：

- **只拼其中几段**：例如只用「来源+硬解+拿帧」，不需要推理；或只用「解码+预处理+推理」，不接可视化。
- **替换某一段**：把 `source_` 换成文件源、把 `decoder_` 换成软解、把 `detector_` 换成你自己的检测器。
- **组合成新链**：多路视频各自跑 pipeline，或新增检测器输出到新的消费端。
---

## 🎛️ 硬解 / 软解

本项目**明确区分**硬件加速与软件实现，并在解码与预处理环节都保留了选择：

| 环节 | 硬件路径（默认/推荐） | 软件路径 |
|------|----------------------|----------|
| **解码** | **MPP 硬解码**（`MppDecoder`）：H264/H265 → NV12，输出 DMABUF fd，零 CPU 拷贝 | FFmpeg 软解（`FfmpegRtspSource` / 文件源）可作对照或兜底 |
| **预处理** | **RGA 硬加速**（`RgaPreprocessor`）：resize / letterbox / 色彩空间转换，可直写 RKNN DMA 输入 buffer | 软件 resize / 色彩转换（`cv::resize` 等）可作对照 |
| **推理** | **NPU（RKNN）**：RK3588 多核（Core0/1/2/多核绑核） | CPU（很少在主链路上使用） |

**零拷贝（zero-copy）路径**：
- `RknnRuntime` 提供 `prepareZeroCopyInput()` / `prepareZeroCopyOutputs()`，把 RGA 输出直接写入 RKNN 的 DMA 输入 buffer，省去 `memcpy`。
- `RknnRuntime` 支持 `runZeroCopy()`，跳过输入/输出的 CPU 拷贝。
- 该方向在 `test_rknn_zero_copy_*`、`test_yolo_zero_copy_*` 等多个测试中有单独的基准与验证。

> 说明：`RgaPreprocessor::letterboxToRgbDma()` 会把结果直接写进传入的 `dst_fd`（即 RKNN 的输入 DMA buffer），正是「解码 → 预处理 → 推理」全链路零拷贝的关键一环。

---

## ✨ 核心特性

- **端侧 NPU 推理**：基于 RKNN Runtime，支持 RK3588 多核（Core0 / Core1 / Core2 / 多核绑核）调度。
- **YOLO 模型适配**：支持 **YOLOv5 / YOLOv8 / YOLOv11 / YOLO26**，兼容 `with-head` 与 `no-head（无检测头）` 两种输出；支持 **HBB（水平框）** 与 **OBB（旋转框）** 两种任务。YOLO26 是 one2one 端到端检测头，**不需要 NMS**，走 `YoloV26Adapter`（截断双分支 `scores (1,nc,N)` + `boxes (1,4,N)`），详见 [docs/yolo26_board_adapter.md](docs/yolo26_board_adapter.md)。
- **多精度**：FP32 / FP16 / INT8 / UINT8 量化模型，附带 `model_info` 可用于查看模型结构。
- **实时 pipeline**：单路与多路 `realtime_vision_pipeline`，支持最新帧机制（`latest_frame.h`）、零拷贝输入、drop/丢帧统计。
- **丰富的测试与基准**：几十个可执行测试（RTSP / MPP / RGA / YOLO / zero-copy / 多路 pipeline），以及 Python 性能基准脚本（`tools/benchmark_*.py`）。

---

## 🏗️ 目录结构

```
rk3588_yolo/
├── src/                     # 源码实现（与 include 分层一一对应）
│   ├── main.cpp             # 入口
│   ├── media/               # ① 来源：FFmpeg 文件源 / RTSP 源
│   ├── decoder/             # ② 解码：MPP 硬件解码
│   ├── image/               # ③ 预处理：RGA
│   ├── inference/           # ④ 推理：RKNN runtime + YOLO
│   │   └── yolo/            # ⑤⑥ 模型适配器(接口) + 后处理
│   ├── pipeline/            # 分层拼装：实时视觉 pipeline
│   ├── visualization/       # ⑦ 可视化：OpenCV 绘制
│   └── output/              # ⑦ 媒体输出
├── include/rkvision/        # 公有头文件（common / decoder / image /
│                            #   inference / media / pipeline / visualization）
├── 3rdparty/rknpu2/         # RKNN Runtime（librknnrt + rknn_api.h）
├── tools/                   # MediaMTX 配置、Python 基准脚本
├── model_info/              # 模型信息（YOLOv5m / YOLOv11 等）
├── docs/                    # 文档（如 yolov5m OBB 板端适配指南）
├── tests/                   # 可执行测试
├── config/                  # 配置
├── cmake/                   # CMake 模块
├── CMakeLists.txt           # 构建脚本
└── dataset/                 # 测试视频（已忽略，见 .gitignore）
```

> 说明：`.rknn` 模型权重与 `dataset/` 测试视频体积较大，已被 `.gitignore` 排除，不入库。`3rdparty/` 下的 RKNN Runtime 库随仓库提供。

---

## 🔧 依赖

- **Rockchip RK3588 板卡**（Linux，aarch64）及 NPU 驱动
- **CMake** ≥ 3.16，**C++17** 编译器
- **FFmpeg**（`libavformat` / `libavcodec` / `libavutil`）
- **Rockchip RGA**（`librga`）
- **Rockchip MPP**（`rockchip_mpp`，头文件 `rk_mpi.h`）
- **RKNN Runtime**（本仓库 `3rdparty/rknpu2` 已包含）
- **OpenCV**（`opencv_core` / `opencv_imgproc` / `opencv_imgcodecs`）

---

## 🛠️ 构建

```bash
mkdir -p build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j"$(nproc)"
```

生成的可执行程序：

- `rk3588_vision` — 主程序
- `test_*` — 各模块测试（`test_rtsp`、`test_mpp`、`test_rga`、`test_yolo_detector`、`test_realtime_pipeline`、`test_multi_realtime_pipeline`、`test_rknn_*` 等）

---

## 🚀 运行示例

```bash
# 运行 RTSP 实时目标检测
./test_rtsp_yolo_detector --source rtsp://... --model models/yolov11m_640_obb.rknn

# 运行实时视觉 pipeline
./test_realtime_pipeline --source rtsp://... --model models/xxx.rknn

# 查看模型信息
./test_rknn_info --model models/xxx.rknn
```

### YOLO26（one2one 端到端，无 NMS）

```bash
# 单图验证：打印检测框 + 耗时，并把画好框的结果存成图片
./test_yolo26_image models/yolo26_int8.rknn models/yolo26_val_sample.png \
    0.25 out.png models/yolo26_cfd_hbb_640_names.txt 20 core012

# 视频（MPP 硬解 + RGA + NPU），最后一个是版本参数 v26
./test_yolo_detector models/yolo26_int8.rknn image/oip_720p.h264 hbb 0.25 v26
```

> YOLO26 的 `.rknn` 必须由**截断后的** ONNX 转出来（`tools/convert_yolo26_rknn.py`），
> 直接转原始 end2end ONNX 会得到错误框坐标。详见 [docs/yolo26_board_adapter.md](docs/yolo26_board_adapter.md)。

> 具体参数请以各测试的 `main` 实现为准。

---

## 🧪 基准与工具

- `tools/benchmark_mpp.py` — MPP 解码性能基准
- `tools/benchmark_system.py` — 系统性能基准
- `tools/mediamtx.yml` — MediaMTX（RTSP 推流服务）配置
- `tools/convert_yolo26_rknn.py` — YOLO26 ONNX → RKNN 转换（截断双分支，支持 fp/i8）
- `tools/make_yolo26_calib.py` — 生成 YOLO26 INT8 量化用的标定集列表

---

## 📄 版本与适配

- 当前模型适配：YOLOv5m-OBB、YOLOv11（HBB / OBB，with-head / no-head）、YOLO26（HBB，one2one 端到端）
- 参考 `docs/yolov5m_obb_board_adapter.md` 了解如何将新训练的 YOLOv5m-CSL-OBB 模型适配到板端
- 参考 `docs/yolo26_board_adapter.md` 了解 YOLO26 的转换（必须截断输出）与板端解码细节

---

## 🔒 说明

本项目为 RK3588 板端视觉推理相关代码，依赖板端硬件与环境。完整可运行需要 RK3588 开发板及对应的 Rockchip 软件栈。
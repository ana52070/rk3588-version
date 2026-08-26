# rk3588-vision

基于 **Rockchip RK3588** 的边缘端实时视觉检测框架（C++17）。利用板载 **NPU（RKNN）** 进行 YOLO 目标检测推理，配合 Rockchip 硬件加速面向多路实时视频流（RTSP / 本地文件），实现从解码、预处理、推理、后处理到可视化与媒体输出的完整链路。

> 命名空间 `rkvision`，工程名 `rk3588_vision`。当前版本 `0.1.0`。

---

## ✨ 特性

- **端侧 NPU 推理**：基于 RKNN Runtime，支持 RK3588 多核（Core0 / Core1 / Core2 / 多核绑核）调度。
- **YOLO 模型适配**：支持 **YOLOv5 / YOLOv8 / YOLOv11**，兼容 `with-head` 与 `no-head（无检测头）` 两种输出；支持 **HBB（水平框）** 与 **OBB（旋转框）** 两种任务。
- **多精度**：FP32 / FP16 / INT8 / UINT8 量化模型，附带 `model_info` 可用于查看模型结构。
- **全硬件流水线**：
  - 解码：Rockchip **MPP** 硬解码，FFmpeg 文件 / RTSP 源
  - 预处理：Rockchip **RGA** 图形加速（缩放 / 裁剪 / letterbox）
  - 推理：Rockchip **NPU（RKNN）**
  - 后处理：YOLO 输出解析（含 CSL OBB 角量、DFL 解码等）
  - 可视化：OpenCV 绘制；媒体输出：FFmpeg / MediaMTX 推流
- **实时 pipeline**：单路与多路 `realtime_vision_pipeline`，支持最新帧机制（`latest_frame.h`）、零拷贝（zero-copy）输入。
- **丰富的测试与基准**：几十个可执行测试（RTSP / MPP / RGA / YOLO / zero-copy / 多路 pipeline），以及 Python 性能基准脚本（`tools/benchmark_*.py`）。

---

## 🏗️ 目录结构

```
rk3588_yolo/
├── src/                     # 源码实现
│   ├── main.cpp             # 入口
│   ├── decoder/             # MPP / FFmpeg 解码
│   ├── image/               # RGA 图像预处理
│   ├── inference/           # RKNN 推理运算 + YOLO 适配/后处理
│   ├── media/               # FFmpeg 文件源 / RTSP 源
│   ├── pipeline/            # 实时视觉 pipeline
│   ├── visualization/       # OpenCV 检测可视化
│   └── output/              # 媒体输出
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

> 具体参数请以各测试的 `main` 实现为准。

---

## 🧪 基准与工具

- `tools/benchmark_mpp.py` — MPP 解码性能基准
- `tools/benchmark_system.py` — 系统性能基准
- `tools/mediamtx.yml` — MediaMTX（RTSP 推流服务）配置

---

## 📄 版本与适配

- 当前模型适配：YOLOv5m-OBB、YOLOv11（HBB / OBB，with-head / no-head）
- 参考 `docs/yolov5m_obb_board_adapter.md` 了解如何将新训练的 YOLOv5m-CSL-OBB 模型适配到板端。

---

## 📦 目录结构说明（供开发参考）

| 目录 | 作用 |
|------|------|
| `include/rkvision/` | 对外 API 头文件，命名空间 `rkvision` |
| `src/` | 各模块实现 |
| `3rdparty/` | 第三方 / 板端 SDK（RKNN Runtime） |
| `tools/` | 部署与性能工具 |

---

## 🔒 说明

本项目为 RK3588 板端视觉推理相关代码，依赖板端硬件与环境。完整可运行需要 RK3588 开发板及对应的 Rockchip 软件栈。
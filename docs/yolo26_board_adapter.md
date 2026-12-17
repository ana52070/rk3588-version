# YOLO26 板端适配指南（RK3588 / LubanCat4）

> 目标：把 Ultralytics **YOLO26**（one2one 检测头、`end2end=True`）的 ONNX 模型
> 转成 RKNN 并在本工程的 C++ 框架里跑起来。
>
> 实测环境：RK3588s（鲁班猫 4 / LubanCat4）、Ubuntu 22.04 aarch64、
> `librknnrt 2.3.2`、NPU driver `0.9.8`、librga 2.1.0、rockchip_mpp。

---

## 1. 为什么不能直接换 .rknn 文件

| 项目 | YOLOv11（原有） | **YOLO26（新）** |
|---|---|---|
| 检测头 | one-to-many + DFL 回归 | **one2one，端到端** |
| 是否需要 NMS | 需要（45 个候选 → NMS） | **不需要**（模型内 TopK 一对一） |
| box 编码 | DFL 分布（4×reg_max 通道）→ 距 anchor 的 l/t/r/b | **直接 xyxy 像素坐标** |
| 类别分数 | logits，需自己 sigmoid | **模型内已 sigmoid** |
| 原始 ONNX 输出 | 每尺度 2 个张量（box+cls / +angle） | **单个 `(1,300,6)` = xyxy,score,cls** |
| RKNN 可用输出 | 各尺度原始张量 | **截断后的 2 个分支**（见下） |

所以只换模型文件必然解错。需要三处改动：
新增 `YoloV26Adapter`、Inspector 认 YOLO26 的输出 shape、后处理跳过 NMS。

---

## 2. 关键结论：RKNN 转不了 YOLO26 的端到端输出

YOLO26 的 ONNX 末尾是一串端到端后处理：
`TopK → GatherElements → Expand → Concat → …`（400+ 节点中的最后 20 个）。

实测（`rknn_toolkit2 2.3.2`）：

* `rknn.load_onnx()` + `rknn.build()` **返回 0**，但日志里有
  `E RKNN: Unkown op target: 0`；
* 模型能 load、能 run，**分类分数完全正确**（0.964 / 0.538 与 ONNX 一致），
  但**框坐标全错**（得到 `(201, 13, 209, 18)` 这类小碎框）。

结论：**必须用 `load_onnx(outputs=[...])` 截断模型**，和
[rknn_model_zoo/examples/yolo26](https://github.com/airockchip/rknn_model_zoo/tree/main/examples/yolo26) 的做法一致。

截断后模型只剩 2 个输出（**已用 onnxruntime 验证与 (1,300,6) 端到端结果逐位一致**）：

| 输出节点 | shape | 含义 |
|---|---|---|
| `/model.23/Sigmoid_output_0` | `(1, nc, 8400)` | 类别分数，**已 sigmoid** |
| `/model.23/Mul_2_output_0` | `(1, 4, 8400)` | **xyxy**（模型输入坐标系，像素） |

`nc` 是类别数；单类模型时 scores 是 `(1, 1, 8400)`。

板端要做的后处理非常轻（**无 NMS、无 DFL**）：
每个 anchor 取类别分数最大值 → 阈值过滤 → 按分数排序取 TopK。

> 实测耗时：`YOLO decode` 0.19 ms、后处理 0.002 ms，可忽略。

---

## 3. 模型转换

### 3.1 环境

只下自己需要的 whl（不要 clone 整个 SDK）：

```bash
# 与板端 librknnrt 版本保持一致（板端是 2.3.2，NPU driver 0.9.8）
pip install rknn_toolkit2-2.3.2-cp310-cp310-manylinux_2_17_x86_64.manylinux2014_x86_64.whl
```

依赖注意（踩过的坑）：

* `onnx` 必须 `==1.16.1`：新版 `onnx` 移除了 `onnx.mapping`，toolkit 2.3.2 会报
  `AttributeError: module 'onnx' has no attribute 'mapping'`；
* `numpy` 必须 `<2`：toolkit 的 `.so` 是用 numpy 1.x 编的；
* `torch` 必须装（即使不转 pt 模型）：`rknn/api/rknn_utils.py` 里 import 了它；
* 缺 `pkg_resources` 时补装 `setuptools<70`。

### 3.2 转换

```bash
python tools/convert_yolo26_rknn.py <model.onnx> rk3588 fp yolo26_fp16.rknn
python tools/convert_yolo26_rknn.py <model.onnx> rk3588 i8 yolo26_int8.rknn calib/dataset.txt
```

`convert_yolo26_rknn.py` 就是本工程自带的转换脚本，做的两件事：
① 截断输出到 `Sigmoid_output_0` + `Mul_2_output_0`；
② `mean=[0,0,0] / std=[255,255,255]`，与 C++ 端的
`pass_through=0 + UINT8 NHWC` 输入约定对齐（归一化交给 NPU 做）。

### 3.3 INT8 标定集（**重要**）

`i8` 量化需要 dataset.txt（每行一张图路径）。目前现场照片还没拿到，
只能用 **1 张验证图 + 12 张增广（翻转/亮度/模糊/缩放/旋转/裁切）** 拼了 13 张做标定。

实测效果（同一张验证图）：

| 模型 | 尺寸 | #0 score | #1 score | RKNN 耗时 | FPS |
|---|---|---|---|---|---|
| ONNX (PC) | — | 0.965 | 0.560 | — | — |
| RKNN FP16 | 21.8 MB | 0.964 | 0.538 | 81 ms | ~12 |
| RKNN INT8 | 12.0 MB | 0.966 | **0.314** | 41 ms | ~22 |

INT8 把第二个框的分数从 0.54 压到 0.31，**是标定集太小造成的量化损失**。
等现场验证图到手后，应该用真实照片重做标定（`calib/dataset.txt` 换成真实图）。

---

## 4. C++ 端改动

### 4.1 新增 / 修改的文件

| 文件 | 改动 |
|---|---|
| `include/rkvision/inference/model_types.h` | `YoloVersion::YOLOv26`；`YoloOutputSchema::OneToOneScoreBox`、`End2EndDetections`；`YoloModelDescriptor::nms_required`；`YoloModelConfig::max_candidates` |
| `include/rkvision/inference/yolo/yolov26_adapter.h` / `src/.../yolov26_adapter.cpp` | **新增** YOLO26 解码器 |
| `src/inference/yolo/yolo_model_inspector.cpp` | 认 YOLO26 两种输出（截断双分支 / 端到端）、`version=Unknown` 时自动识别 |
| `src/inference/yolo/yolo_detector.cpp` | 版本分支加 YOLOv26；`apply_nms = descriptor_.nms_required` |
| `include/.../yolo_postprocessor.h` / `src/.../yolo_postprocessor.cpp` | `YoloPostprocessConfig::apply_nms`，false 时跳过 NMS |
| `src/image/rga_preprocessor.cpp` | `imfill` 失败时 CPU 补边兜底（见 §5） |
| `tests/test_yolo26_image.cpp` | **新增** 单图验证程序 |
| `tests/test_yolo_detector.cpp` | 多一个可选参数 `v11|v26` |
| `CMakeLists.txt` | 编译新 adapter，新增 `test_yolo26_image` 目标 |

### 4.2 解码流程（OneToOneScoreBox）

```
rknn_run
  ├─ scores (1, nc, 8400)  已 sigmoid
  └─ boxes  (1, 4,  8400)  xyxy 像素
        ↓ 每个 anchor 取 argmax(scores)
        ↓ score >= conf_threshold
        ↓ 按 score 降序排序，取前 max_candidates(300)
        ↓ 跳过 x2<=x1 / y2<=y1 的退化框
     YoloCandidate 列表
        ↓ Postprocess：apply_nms = false → 只做 conf 过滤 + 截断
        ↓ restoreHbb：减去 letterbox padding、除以 scale
     HbbDetection（原图坐标）
```

**注意 NMS 已经关掉**：YOLO26 的 one2one 头一个目标只出一个框；
再按 IoU 抑制反而会删掉相邻集装箱等真实目标。日志里会打印 `nms=off`。

### 4.3 用法

```bash
# 单图验证（板端）
./test_yolo26_image <model.rknn> <image.png> [threshold] [out.png] [names.txt] [repeat] [core]

# 视频（MPP 硬解 + RGA + NPU）
./test_yolo_detector <model.rknn> <video.h264> hbb [threshold] v26
```

`YoloModelConfig` 里：

```cpp
config.version = YoloVersion::YOLOv26;   // 也可以选 Unknown，Inspector 会按输出 shape 自动识别
config.class_count = 0;                  // 0 = 让 Inspector 从输出 shape 推断（单类模型 = 1）
config.nms_threshold  // YOLO26 不用，被忽略
```

---

## 5. 顺带修掉的一个坑：RGA imfill 在板子上不支持

板子（librga 2.1.0 + RGA 驱动 v1.3.7）执行
`imfill()`（letterbox 补灰边）会失败：

```
RgaCollorFill(1833) RGA_COLORFILL fail: Invalid argument
rga: ID[1]: no core match / job assign failed
[RGA] imfill failed
```

**任何非正方形输入**（1920×1080 相机就是）都会走 letterbox，所以这条链路本来必然是断的
（改动前的 `test_letterbox` 也会失败）。

修法：`RgaPreprocessor::letterboxToRgb()` 里 `imfill` 失败后**降到 CPU 补边**
（目标 buffer 本来就在 CPU 内存里，只 memset 补边的几行），并缓存探测结果，
后续帧不再尝试 `imfill`、也不刷日志。

实测：RGA 这一层 1.9–2.9 ms/帧，不影响吞吐。

---

## 6. 实测结果（鲁班猫 4 / RK3588s）

输入画面：验证图 `models/yolo26_val_sample.png`（474×474，4 个集装箱里的 2 个被检出）
和由它生成的 1280×720 H.264 视频（走 MPP 硬解）。

### 单图（`test_yolo26_image`，core012，20 次平均）

| 模型 | #0 | #1 | RKNN avg | 约 FPS |
|---|---|---|---|---|
| **FP16** | 0.964 `(21.8, 12.5, 208.9, 229.4)` | 0.538 `(2.8, 240.0, 90.4, 463.6)` | **81 ms** | 12 |
| **INT8** | 0.966 `(17.4, 17.4, 201.3, 233.6)` | 0.314 `(0, 243.5, 84.5, 469.7)` | **41 ms** | 24 |

坐标是 474×474 原图坐标。FP16 与 PC 端 onnxruntime 的结果
（0.965 `(29.6, 17.1, 282.1, 309.6)` / 0.560 `(3.7, 324.4, 122.2, 626.2)`，按
letterbox scale 1.3502 换算后）**误差 < 1 px**。

### 视频全链路（`test_yolo_detector ... v26`，1280×720 → 640×640）

| 模型 | RGA | RKNN | decode | post | 端到端 |
|---|---|---|---|---|---|
| INT8 | 2.75 ms | 42.4 ms | 0.20 ms | 0.001 ms | **21.8 FPS** |
| FP16 | 1.95 ms | 81.1 ms | 0.07 ms | 0.001 ms | **12.0 FPS** |

解码/后处理开销可以忽略，瓶颈全在 RKNN。

---

## 7. 现场图到手后要做的两件事

1. **用真实照片重做 INT8 标定**（现在只有 1 张图 + 增广，量化偏差明显）；
   重新转 `i8` 时把 `calib/dataset.txt` 换成真实图片路径即可。
2. 用真实机位的分辨率复核 `letterbox` 行为与置信度阈值
   （模型训练时 conf=0.25，板端可先按 0.25 起步，实测后下调）。

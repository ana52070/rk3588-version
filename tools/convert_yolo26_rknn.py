#!/usr/bin/env python3
"""
YOLO26 (one2one, end2end) ONNX -> RKNN 转换脚本

与 rknn_model_zoo/examples/yolo26/python/convert.py 保持一致的思路：
YOLO26 的 ONNX 末尾是 TopK / GatherElements / Concat 组成的端到端后处理，
RKNN(NPU) 无法正确转换这部分算子（build 会返回 0，但日志里有
"Unkown op target: 0"，跑起来分数对、框坐标全错），
所以这里用 load_onnx(outputs=[...]) 把模型**截断**成两个分支：

    /model.23/Sigmoid_output_0  -> (1, NC, 8400)  类别分数（已 sigmoid）
    /model.23/Mul_2_output_0    -> (1, 4,  8400)  xyxy 框坐标（模型输入坐标系）

板端 postprocess 再自己做 TopK，**不需要 NMS**。

用法：
    python convert_yolo26_rknn.py <onnx> <platform> <i8|fp> <out.rknn> [dataset.txt]

注意：
  * 板端 librknnrt 是 2.3.2，请用 rknn_toolkit2 2.3.2 转换（版本要匹配）
  * 依赖里 onnx 必须 ==1.16.1（新版移除了 onnx.mapping）、numpy <2、torch 必装
  * i8 的 dataset.txt 用 tools/make_yolo26_calib.py 生成
"""
import sys
from rknn.api import RKNN

YOLO26_OUTPUTS = ['/model.23/Sigmoid_output_0', '/model.23/Mul_2_output_0']


def main():
    if len(sys.argv) < 5:
        print(__doc__)
        return 1

    model_path = sys.argv[1]
    platform = sys.argv[2]
    dtype = sys.argv[3]
    output_path = sys.argv[4]
    dataset = sys.argv[5] if len(sys.argv) > 5 else None

    if dtype not in ('i8', 'fp'):
        print('dtype must be i8 or fp')
        return 1

    do_quant = (dtype == 'i8')

    rknn = RKNN(verbose=False)

    print('--> Config model')
    # 与 C++ 端一致的预处理约定：输入 uint8 RGB NHWC，
    # 归一化 (x - 0) / 255 交给 Runtime 做（pass_through=0）。
    rknn.config(
        mean_values=[[0, 0, 0]],
        std_values=[[255, 255, 255]],
        target_platform=platform,
        optimization_level=3,
    )
    print('done')

    print('--> Loading model (truncated outputs: %s)' % YOLO26_OUTPUTS)
    ret = rknn.load_onnx(model=model_path, outputs=YOLO26_OUTPUTS)
    if ret != 0:
        print('Load model failed! ret=%d' % ret)
        return ret
    print('done')

    print('--> Building model (do_quantization=%s)' % do_quant)
    if do_quant:
        if not dataset:
            print('i8 quantization needs a dataset list file')
            return 1
        ret = rknn.build(do_quantization=True, dataset=dataset)
    else:
        ret = rknn.build(do_quantization=False)
    if ret != 0:
        print('Build model failed! ret=%d' % ret)
        return ret
    print('done')

    print('--> Export rknn model -> %s' % output_path)
    ret = rknn.export_rknn(output_path)
    if ret != 0:
        print('Export rknn model failed! ret=%d' % ret)
        return ret
    print('done')

    rknn.release()
    print('OK')
    return 0


if __name__ == '__main__':
    sys.exit(main())

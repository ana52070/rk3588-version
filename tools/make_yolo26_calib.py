#!/usr/bin/env python3
"""
为 YOLO26 的 INT8 量化生成标定集（数据集列表 dataset.txt）。

RKNN 的 i8 量化需要一份「和现场分布接近」的图片列表。
现场照片还没到手时，可以先用少量样本做增广凑数（翻/亮度/模糊/缩放/旋转/裁切），
但**量化精度会明显下降**，现场图到手后请直接用真实照片重跑本脚本。

用法：
    python tools/make_yolo26_calib.py <图片目录或单张图片> <输出目录>

输出：
    <输出目录>/calib_XX.jpg  +  <输出目录>/dataset.txt（绝对路径，每行一张）
"""
import os
import sys

import cv2
import numpy as np


def read_bgr(path):
    """cv2.imread 不支持中文路径，这里走 imdecode。"""
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def write_bgr(path, image):
    ext = os.path.splitext(path)[1] or ".jpg"
    ok, buf = cv2.imencode(ext, image)
    if ok:
        buf.tofile(path)
    return ok


def augment(bgr):
    """一套最小增广。返回 list[ndarray]。"""
    h, w = bgr.shape[:2]
    out = [bgr]

    out.append(cv2.flip(bgr, 1))
    out.append(cv2.convertScaleAbs(bgr, alpha=0.8, beta=0))
    out.append(cv2.convertScaleAbs(bgr, alpha=1.2, beta=10))
    out.append(cv2.GaussianBlur(bgr, (5, 5), 0))

    for s in (0.75, 0.9, 1.1, 1.25):
        out.append(cv2.resize(bgr, (int(w * s), int(h * s))))

    for ang in (-8, 8):
        m = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
        out.append(cv2.warpAffine(bgr, m, (w, h),
                                  borderValue=(114, 114, 114)))

    band = int(h * 0.08)
    if band > 0:
        out.append(bgr[band:, :])
        out.append(bgr[:h - band, :])

    return out


def collect(src):
    exts = (".jpg", ".jpeg", ".png", ".bmp")
    if os.path.isfile(src):
        return [src]

    files = []
    for name in sorted(os.listdir(src)):
        if name.lower().endswith(exts):
            files.append(os.path.join(src, name))

    return files


def main():
    if len(sys.argv) != 3:
        print(__doc__)
        return 1

    src = sys.argv[1]
    out_dir = sys.argv[2]

    files = collect(src)
    if not files:
        print("no images found in", src)
        return 1

    os.makedirs(out_dir, exist_ok=True)

    paths = []
    idx = 0

    for f in files:
        bgr = read_bgr(f)
        if bgr is None:
            print("skip unreadable:", f)
            continue

        for img in augment(bgr):
            p = os.path.join(out_dir, "calib_%02d.jpg" % idx)
            if write_bgr(p, img):
                paths.append(os.path.abspath(p).replace("\\", "/"))
                idx += 1

    list_path = os.path.join(out_dir, "dataset.txt")
    with open(list_path, "w", encoding="utf-8") as fp:
        fp.write("\n".join(paths) + "\n")

    print("wrote %d calib images -> %s" % (len(paths), list_path))
    print("NOTE: 真实照片到位后请用真实图重跑，增广图只能算占位。")
    return 0


if __name__ == "__main__":
    sys.exit(main())

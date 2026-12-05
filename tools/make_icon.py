# coding: utf-8
"""从 res/DeadEye.png 裁出瞄准镜圆形徽记，生成 res/deadeye_icon.png。

用 Hough 圆检测定位瞄准镜本体（不手量坐标），裁成正方形后套圆形透明遮罩。
用法：python tools/make_icon.py
"""
from __future__ import annotations

import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from deadeye import paths  # noqa: E402

SOURCE = paths.res_path('DeadEye.png')
TARGET = paths.res_path('deadeye_icon.png')
SIZE = 256


def find_scope_circle(gray: np.ndarray) -> tuple[float, float, float]:
    height, width = gray.shape
    blurred = cv2.GaussianBlur(gray, (9, 9), 2)
    min_radius = int(min(width, height) * 0.18)
    max_radius = int(min(width, height) * 0.48)
    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=1.5,
        minDist=min(width, height) * 0.4,
        param1=120,
        param2=60,
        minRadius=min_radius,
        maxRadius=max_radius,
    )
    if circles is None:
        raise SystemExit('未检出圆形，请调整 Hough 参数或手动指定裁剪框')
    candidates = circles[0]
    # 取最靠近画面中心、且半径最大的圆（瞄准镜本体）
    center_x, center_y = width / 2.0, height / 2.0
    best = max(
        candidates,
        key=lambda c: c[2] - 0.6 * np.hypot(c[0] - center_x, c[1] - center_y),
    )
    return float(best[0]), float(best[1]), float(best[2])


def main() -> None:
    source = Image.open(SOURCE).convert('RGB')
    gray = cv2.cvtColor(np.array(source), cv2.COLOR_RGB2GRAY)
    cx, cy, radius = find_scope_circle(gray)
    print(f'检出圆：center=({cx:.1f}, {cy:.1f}) radius={radius:.1f}  源图={source.size}')

    # 圆遮罩要正好落在瞄准镜外缘上：多留一点就会在徽记里露出一圈原图背景
    half = radius * 0.995
    box = (int(round(cx - half)), int(round(cy - half)), int(round(cx + half)), int(round(cy + half)))
    badge = source.crop(box).resize((SIZE, SIZE), Image.LANCZOS)

    mask = Image.new('L', (SIZE, SIZE), 0)
    ImageDraw.Draw(mask).ellipse((0, 0, SIZE - 1, SIZE - 1), fill=255)
    badge.putalpha(mask)
    badge.save(TARGET)
    print('已生成', TARGET)


if __name__ == '__main__':
    main()

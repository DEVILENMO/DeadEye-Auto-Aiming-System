# coding: utf-8
# cython: language_level=3
r"""辅助瞄准的逐帧调试录像：画面 + 状态叠加，退出时落盘。

给「到底有没有吸附」一个可看的答案：每一帧都写进视频。画面上标出检测框、
当前瞄准目标、准星位置、这一帧注入了多少位移；右侧是状态文本；底部是
「准星到目标的距离」趋势线——线往下走就是吸附，往上走就是没吸住。

配色取自深色主题令牌（与 ``deadeye/ui/theme.py`` 的 dark 一致）。这里是视频
渲染，不参与 Qt 界面着色，因此自带一份副本。
"""
from __future__ import annotations

import os
from collections import deque
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

__all__ = ['AimDebugRecorder']

# 画布与版面
# 抓取区默认就是 320×320，所以画面按原始尺寸贴（不缩放），省掉每帧的重采样开销；
# 抓取区变大时按比例缩到 VIDEO_SIZE 以内。
CANVAS_W, CANVAS_H = 700, 360
VIDEO_X, VIDEO_Y, VIDEO_SIZE = 12, 12, 320
PANEL_X, PANEL_Y, PANEL_W, PANEL_H = 344, 12, 344, 336
TREND_POINTS = 180      # 距离趋势保留的帧数
TRAIL_POINTS = 48       # 准星轨迹保留的帧数
MOVE_MEMORY = 12        # 「最近若干帧内有输出」= 正在吸附

PALETTE = {
    'bg': (0x12, 0x14, 0x1A),
    'panel': (0x1B, 0x1E, 0x25),
    'panel_alt': (0x23, 0x27, 0x2F),
    'border': (0x2E, 0x33, 0x3D),
    'border_strong': (0x3D, 0x44, 0x50),
    'text': (0xE6, 0xE9, 0xEF),
    'muted': (0x8B, 0x93, 0xA1),
    'accent': (0x3B, 0x82, 0xF6),
    'ok': (0x3F, 0xB9, 0x50),
    'warn': (0xD2, 0x99, 0x22),
    'err': (0xF8, 0x51, 0x49),
}

_FONT_CANDIDATES = (
    r'C:\Windows\Fonts\msyh.ttc',
    r'C:\Windows\Fonts\simhei.ttf',
)


class AimDebugRecorder:
    """把每一帧连同当时的瞄准状态写成一个视频。"""

    def __init__(self, path: str, fps: float = 60.0):
        self._path = path
        self._fps = float(fps)
        self._writer = None
        self._canvas: Image.Image | None = None
        self._draw: ImageDraw.ImageDraw | None = None
        self._font_title: ImageFont.FreeTypeFont | None = None
        self._font_body: ImageFont.FreeTypeFont | None = None
        self._font_small: ImageFont.FreeTypeFont | None = None
        self._cjk = True
        self._distance_history: deque[float] = deque(maxlen=TREND_POINTS)
        self._trail: deque[tuple[float, float]] = deque(maxlen=TRAIL_POINTS)
        self._last_move_frame = -10 ** 6
        self._frame_index = 0
        self._last_mouse: tuple[float, float] | None = None
        self._last_out: tuple[float, float] = (0.0, 0.0)
        self._load_fonts()

    # ------------------------------------------------------------ 资源
    def _load_fonts(self) -> None:
        for path in _FONT_CANDIDATES:
            if os.path.isfile(path):
                try:
                    self._font_title = ImageFont.truetype(path, 16)
                    self._font_body = ImageFont.truetype(path, 14)
                    self._font_small = ImageFont.truetype(path, 12)
                    return
                except OSError:
                    continue
        # 没有中文字体：退回 ASCII 文案
        self._cjk = False
        self._font_title = ImageFont.load_default()
        self._font_body = ImageFont.load_default()
        self._font_small = ImageFont.load_default()

    def _ensure_writer(self, size: tuple[int, int]) -> None:
        if self._writer is not None:
            return
        import cv2

        os.makedirs(os.path.dirname(os.path.abspath(self._path)), exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        self._writer = cv2.VideoWriter(self._path, fourcc, self._fps,
                                       (CANVAS_W, CANVAS_H))
        if not self._writer.isOpened():
            raise RuntimeError(f'无法创建调试视频写入器: {self._path}')
        self._canvas = Image.new('RGB', (CANVAS_W, CANVAS_H), PALETTE['bg'])
        self._draw = ImageDraw.Draw(self._canvas)

    # ------------------------------------------------------------ 文案
    def _t(self, zh: str, en: str) -> str:
        return zh if self._cjk else en

    # ------------------------------------------------------------ 记录
    def record(self, image, targets: list, state: dict[str, Any]) -> None:
        """写入一帧。``image`` 为抓到的 RGB 帧，``targets`` 为本帧检测到的目标。"""
        if image is None:
            return
        frame = np.ascontiguousarray(image)
        if frame.dtype != np.uint8:
            frame = np.clip(frame, 0, 255).astype(np.uint8)
        if frame.ndim != 3 or frame.shape[2] < 3:
            return

        self._frame_index += 1
        self._ensure_writer((frame.shape[1], frame.shape[0]))

        canvas = self._canvas
        draw = self._draw
        assert canvas is not None and draw is not None

        draw.rectangle([0, 0, CANVAS_W - 1, CANVAS_H - 1], fill=PALETTE['bg'])
        self._draw_video_area(frame, targets, state)
        self._draw_panel(state)

        import cv2

        rgb = np.asarray(canvas)
        self._writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

    # ------------------------------------------------------------ 画面区
    def _draw_video_area(self, frame: np.ndarray, targets: list, state: dict) -> None:
        draw = self._draw
        assert draw is not None

        h, w = frame.shape[:2]
        scale = min(VIDEO_SIZE / w, VIDEO_SIZE / h)
        if scale >= 1.0:
            # 原始尺寸就放得下：不缩放（省掉每帧重采样）
            vw, vh = w, h
        else:
            vw, vh = max(1, int(w * scale)), max(1, int(h * scale))
        ox = VIDEO_X + (VIDEO_SIZE - vw) // 2
        oy = VIDEO_Y + (VIDEO_SIZE - vh) // 2

        image = Image.fromarray(frame[:, :, :3])
        if (vw, vh) != (w, h):
            image = image.resize((vw, vh), Image.Resampling.BILINEAR)
        self._canvas.paste(image, (ox, oy))
        draw.rectangle([VIDEO_X, VIDEO_Y, VIDEO_X + VIDEO_SIZE, VIDEO_Y + VIDEO_SIZE],
                       outline=PALETTE['border_strong'], width=1)

        def to_view(p: tuple[float, float]) -> tuple[float, float]:
            # 准星可能在抓取区外（鼠标跑到屏幕别处），夹到画面边缘，别画到画布外
            vx = ox + p[0] * scale
            vy = oy + p[1] * scale
            vx = min(max(vx, VIDEO_X), VIDEO_X + VIDEO_SIZE)
            vy = min(max(vy, VIDEO_Y), VIDEO_Y + VIDEO_SIZE)
            return (vx, vy)

        aim_id = state.get('target_id')
        mouse = state.get('mouse_rel')

        # 检测框：普通目标绿色，当前瞄准目标橙色加粗
        for target in targets:
            lt = target.left_top
            rb = target.right_bottom
            x0, y0 = to_view((lt[0], lt[1]))
            x1, y1 = to_view((rb[0], rb[1]))
            is_aim = aim_id is not None and target.index == aim_id
            draw.rectangle([x0, y0, x1, y1],
                           outline=PALETTE['warn'] if is_aim else PALETTE['ok'],
                           width=3 if is_aim else 2)
            label = f'ID {target.index}'
            draw.text((x0 + 2, max(VIDEO_Y + 1, y0 - 13)), label,
                      font=self._font_small,
                      fill=PALETTE['warn'] if is_aim else PALETTE['ok'])

        # 准星轨迹（最近若干帧）
        if mouse is not None:
            self._trail.append((float(mouse[0]), float(mouse[1])))
            if len(self._trail) > 1:
                pts = [to_view(p) for p in self._trail]
                for i in range(1, len(pts)):
                    alpha = i / len(pts)
                    color = tuple(int(PALETTE['accent'][c] * (0.25 + 0.75 * alpha))
                                  for c in range(3))
                    draw.line([pts[i - 1], pts[i]], fill=color, width=2)

        if mouse is not None:
            mx, my = to_view((float(mouse[0]), float(mouse[1])))
            # 准星
            draw.line([(mx - 9, my), (mx + 9, my)], fill=PALETTE['text'], width=2)
            draw.line([(mx, my - 9), (mx, my + 9)], fill=PALETTE['text'], width=2)
            draw.ellipse([mx - 3, my - 3, mx + 3, my + 3], outline=PALETTE['text'], width=1)

            # 准星 → 瞄准目标中心：辅助想把它拉过去的方向
            aim_target = None
            for target in targets:
                if aim_id is not None and target.index == aim_id:
                    aim_target = target
                    break
            if aim_target is not None:
                cx = (aim_target.left_top[0] + aim_target.right_bottom[0]) / 2
                cy = (aim_target.left_top[1] + aim_target.right_bottom[1]) / 2
                tx, ty = to_view((cx, cy))
                draw.line([(mx, my), (tx, ty)], fill=PALETTE['accent'], width=2)
                draw.ellipse([tx - 5, ty - 5, tx + 5, ty + 5], outline=PALETTE['accent'], width=2)

            # 本帧注入的位移：从上一帧准星画到本帧准星
            out = state.get('out') or (0.0, 0.0)
            self._last_out = (float(out[0]), float(out[1]))
            if self._last_mouse is not None and (out[0] or out[1]):
                px, py = to_view(self._last_mouse)
                draw.line([(px, py), (mx, my)], fill=PALETTE['err'], width=3)
            self._last_mouse = (float(mouse[0]), float(mouse[1]))

    # ------------------------------------------------------------ 状态面板
    def _draw_panel(self, state: dict[str, Any]) -> None:
        draw = self._draw
        assert draw is not None

        draw.rectangle([PANEL_X, PANEL_Y, PANEL_X + PANEL_W, PANEL_Y + PANEL_H],
                       fill=PALETTE['panel'], outline=PALETTE['border'], width=1)

        aim_on = bool(state.get('aim_on'))
        has_target = bool(state.get('has_target'))
        dbg = state.get('dbg') or {}
        e_raw = dbg.get('e_raw') or (0.0, 0.0)
        pull = dbg.get('p') or (0.0, 0.0)
        out = dbg.get('out') or (0.0, 0.0)
        mouse = state.get('mouse_rel') or (0.0, 0.0)
        frame_no = state.get('frame') or 0
        mode = state.get('mode') or 'lock'
        gain = float(state.get('gain') or 0.0)

        moving = bool(out[0] or out[1])
        if moving:
            self._last_move_frame = self._frame_index
        sticking = (self._frame_index - self._last_move_frame) <= MOVE_MEMORY

        distance = None
        if has_target:
            distance = float((e_raw[0] ** 2 + e_raw[1] ** 2) ** 0.5)
            self._distance_history.append(distance)
        else:
            self._distance_history.append(float('nan'))

        x = PANEL_X + 14
        y = PANEL_Y + 14

        mode_text = self._t('辅助吸附', 'Assist') if mode == 'assist' else self._t('死锁模式', 'Lock')
        draw.text((x, y), self._t(f'帧 #{frame_no}', f'frame #{frame_no}'),
                  font=self._font_title, fill=PALETTE['text'])
        draw.text((x + 150, y), self._t(f'模式: {mode_text}', f'mode: {mode_text}'),
                  font=self._font_body, fill=PALETTE['muted'])
        y += 26

        aim_color = PALETTE['ok'] if aim_on else PALETTE['muted']
        draw.text((x, y), self._t('瞄准开关: ', 'aim: ') + (self._t('开', 'ON') if aim_on
                                                            else self._t('关', 'OFF')),
                  font=self._font_body, fill=aim_color)
        target_text = self._t('有', 'yes') if has_target else self._t('无', 'none')
        target_color = PALETTE['ok'] if has_target else PALETTE['err']
        draw.text((x + 150, y), self._t('目标: ', 'target: ') + target_text,
                  font=self._font_body, fill=target_color)
        y += 22

        draw.text((x, y), self._t(f'误差 e: {e_raw[0]:+.1f}, {e_raw[1]:+.1f} px',
                                  f'error: {e_raw[0]:+.1f}, {e_raw[1]:+.1f} px'),
                  font=self._font_body, fill=PALETTE['text'])
        y += 22

        draw.text((x, y), self._t(f'牵引 p: {pull[0]:+.2f}, {pull[1]:+.2f} px/帧',
                                  f'pull: {pull[0]:+.2f}, {pull[1]:+.2f} px/f'),
                  font=self._font_body, fill=PALETTE['text'])
        y += 22

        draw.text((x, y), self._t(f'输出 out: {out[0]:+.2f}, {out[1]:+.2f} px',
                                  f'out: {out[0]:+.2f}, {out[1]:+.2f} px'),
                  font=self._font_body, fill=PALETTE['text'])
        y += 22

        draw.text((x, y), self._t(f'准星: {mouse[0]:.0f}, {mouse[1]:.0f}   增益: {gain:.2f}',
                                  f'crosshair: {mouse[0]:.0f}, {mouse[1]:.0f}   gain: {gain:.2f}'),
                  font=self._font_body, fill=PALETTE['muted'])
        y += 26

        stick_text = self._t('吸附: 是（近几帧有输出）', 'attracting: yes')
        stick_color = PALETTE['accent'] if sticking else PALETTE['muted']
        if not aim_on:
            stick_text = self._t('吸附: 开关关闭', 'attracting: switch off')
        elif not has_target:
            stick_text = self._t('吸附: 没目标', 'attracting: no target')
        draw.text((x, y), stick_text, font=self._font_body, fill=stick_color)
        y += 24

        self._draw_trend(x, y, PANEL_W - 28, 120, distance)

    def _draw_trend(self, x: int, y: int, w: int, h: int, current: float | None) -> None:
        """距离趋势线：往下走 = 在吸附。"""
        draw = self._draw
        assert draw is not None

        draw.text((x, y), self._t('准星→目标 距离趋势（往下=在吸附）',
                                  'crosshair->target distance (down = attracting)'),
                  font=self._font_small, fill=PALETTE['muted'])
        top = y + 18
        draw.rectangle([x, top, x + w, top + h], fill=PALETTE['panel_alt'])

        values = [v for v in self._distance_history if v == v]  # 去掉 NaN
        if len(values) < 2:
            return
        vmax = max(values) or 1.0
        vmin = min(values)
        span = max(vmax - vmin, 1.0)
        base = top + h - 2
        height = h - 4

        pts: list[tuple[float, float]] = []
        n = len(self._distance_history)
        for i, v in enumerate(self._distance_history):
            if v != v:
                continue
            px = x + 2 + (w - 4) * (i / max(1, n - 1))
            py = base - (v - vmin) / span * height
            pts.append((px, py))
        if len(pts) >= 2:
            draw.line(pts, fill=PALETTE['accent'], width=2)
            draw.ellipse([pts[-1][0] - 3, pts[-1][1] - 3, pts[-1][0] + 3, pts[-1][1] + 3],
                         fill=PALETTE['accent'])
        if current is not None:
            draw.text((x + 4, top + 2), f'{current:.0f}px', font=self._font_small,
                      fill=PALETTE['text'])
        draw.text((x + w - 46, top + 2), f'{vmax:.0f}', font=self._font_small,
                  fill=PALETTE['muted'])

    # ------------------------------------------------------------ 收尾
    def close(self) -> str | None:
        """收尾并返回视频路径（没有录过帧则返回 None）。"""
        if self._writer is None:
            return None
        try:
            self._writer.release()
        finally:
            self._writer = None
        return self._path

    def frame_count(self) -> int:
        return self._frame_index

# coding: utf-8
# cython: language_level=3
"""
屏幕截取模块（dxcam 替代方案）。

后端与优先级（AUTO 模式下依次尝试）：
    1. windows-capture : Windows.Graphics.Capture（Win10 1903+），Rust 实现，
                         维护活跃、速度最快；原生裁剪，回调线程推送最新帧。
    2. bettercam       : DXGI Desktop Duplication，dxcam 的社区维护分支，
                         API 与 dxcam 兼容，驱动侧直接输出 RGB。
    3. mss             : GDI BitBlt 兜底，任何 Windows 可用，CPU 占用高、速度慢。

统一输出约定：
    - 抓取屏幕中心 view_width x view_height 区域（屏幕不足时向内收缩）；
    - RGB、uint8、HWC 的 numpy 数组；
    - 无新帧时返回 None（DXGI/WGC 只在画面变化时产生新帧，调用方可循环重试）。
"""
import logging
import os
import threading
from enum import Enum

import cv2
import numpy as np
import pyautogui
import win32api
import win32con
from mss import MSS as _Mss, mss as _mss_factory


def list_monitors() -> list[dict]:
    """枚举显示器，按 Windows 显示编号排序（1 = 主屏）。

    返回字段：index（1 起，取自 \\\\.\\DISPLAYN 的 N）、origin（虚拟屏幕坐标
    左上角）、size（宽高）、primary、device。
    """
    import re as _re

    monitors = []
    for hmon, _hdc, _rect in win32api.EnumDisplayMonitors():
        info = win32api.GetMonitorInfo(hmon)
        left, top, right, bottom = info['Monitor']
        device = info['Device'] or ''
        m = _re.search(r'DISPLAY(\d+)$', device)
        index = int(m.group(1)) if m else len(monitors) + 1
        monitors.append({
            'index': index,
            'origin': (left, top),
            'size': (right - left, bottom - top),
            'primary': bool(info.get('Flags', 0) & 1),
            'device': device,
        })
    monitors.sort(key=lambda d: d['index'])
    return monitors


def get_monitor_info(monitor_index: int) -> dict:
    """按编号取显示器信息；编号无效时回退主屏并给出警告。"""
    monitors = list_monitors()
    for info in monitors:
        if info['index'] == monitor_index:
            return info
    logging.getLogger('ScreenShotHelper Logger').warning(
        f'显示器编号 {monitor_index} 不存在（共 {len(monitors)} 块），回退主屏。')
    for info in monitors:
        if info['primary']:
            return info
    return monitors[0]
def primary_monitor_index() -> int:
    """主显示器在「显示设置编号」下的序号（1 起）。"""
    for info in list_monitors():
        if info['primary']:
            return info['index']
    return 1


def _wgc_index_for_display(monitor_index: int) -> int:
    """把「显示设置编号」翻译成 WGC 自己的枚举下标。

    WGC 的 monitor_index 按显示设备枚举顺序（EnumDisplayMonitors）编号，
    与 Windows 显示设置里的编号（DISPLAYN）**不保证**一致：多屏机器上
    显示设置里的 1 号可能是一块副屏。直接透传会出现「选的屏和抓的屏不是
    一块」，检测区域整个对错屏。
    """
    target = (get_monitor_info(monitor_index).get('device') or '').upper()
    if not target:
        return monitor_index
    try:
        for i, (hmon, _hdc, _rect) in enumerate(win32api.EnumDisplayMonitors()):
            device = (win32api.GetMonitorInfo(hmon).get('Device') or '').upper()
            if device and device == target:
                return i + 1
    except Exception:
        pass
    return monitor_index


def _resolve_wgc_monitor_index(monitor_index: int | None) -> int:
    """确定 WGC 的 monitor_index。

    环境变量 DEADEYE_MONITOR_INDEX 优先（当 WGC 原始下标用，留作逃逸口）；
    否则把传入的显示编号翻译成 WGC 枚举下标；没指定就取主显示器。
    """
    override = os.environ.get('DEADEYE_MONITOR_INDEX')
    if override:
        try:
            return int(override)
        except ValueError:
            logging.getLogger('ScreenShotHelper Logger').warning(
                f'DEADEYE_MONITOR_INDEX={override!r} 不是整数，忽略。')
    if monitor_index is None:
        monitor_index = primary_monitor_index()
    return _wgc_index_for_display(monitor_index)


class _WgcBackend:
    """windows-capture（Windows.Graphics.Capture）后端。

    推模式：库在独立线程回调 on_frame_arrived，这里只保留最新一帧；
    grab() 通过帧序号判断是否有新帧，转为拉模式语义。
    回调内 frame_buffer 是原生映射的零拷贝视图，回调返回后失效，必须就地拷贝。
    注意：monitor_index 从 1 开始（与 Windows 显示设置编号一致），默认自动解析为
    **主显示器**所在的那一块（多屏时显示设置里的编号 1 未必是主屏）。
    """

    name = 'windows-capture'

    def __init__(self, view_width, view_height, monitor_index=None):
        from windows_capture import WindowsCapture

        self.view_width = view_width
        self.view_height = view_height
        self._display_index = (primary_monitor_index() if monitor_index is None
                               else monitor_index)
        self._monitor_index = _resolve_wgc_monitor_index(monitor_index)
        self._size_warned = False
        self._lock = threading.Lock()
        self._latest_frame = None
        self._seq = 0
        self._last_seq = -1
        self._closed = False
        self._capture_control = None

        capture = WindowsCapture(
            cursor_capture=False,
            draw_border=False,
            monitor_index=monitor_index,
            # 0 = 不设最小帧间隔，帧率跟随显示器刷新率（默认 None 会被压到 60fps）
            minimum_update_interval=0,
        )

        @capture.event
        def on_frame_arrived(frame, capture_control):
            if not self._size_warned:
                self._size_warned = True
                try:
                    want = get_monitor_info(self._display_index)['size']
                except Exception:
                    want = None
                if want is not None and (frame.width, frame.height) != want:
                    logging.getLogger('ScreenShotHelper Logger').warning(
                        f'实际抓到的显示器是 {frame.width}x{frame.height}，选中的是 '
                        f'{want[0]}x{want[1]}——不一致，检测区域可能对错屏。'
                        f'可用环境变量 DEADEYE_MONITOR_INDEX 指定 WGC 显示器编号。')
            # 原生裁剪出中心视口再转换颜色，只对 view 大小的数据做拷贝
            left, top, vw, vh = self._calc_crop(frame.width, frame.height)
            buf = frame.crop(left, top, left + vw, top + vh).frame_buffer
            rgb = cv2.cvtColor(buf, cv2.COLOR_BGRA2RGB)
            with self._lock:
                self._latest_frame = rgb
                self._seq += 1

        @capture.event
        def on_closed():
            self._closed = True
            logging.getLogger('ScreenShotHelper Logger').warning(
                'windows-capture 会话已关闭（显示器断开或系统结束捕获）。')

        self._capture_control = capture.start_free_threaded()

    @property
    def screen_resolution(self):
        with self._lock:
            frame = self._latest_frame
        if frame is None:
            return pyautogui.size()
        h, w = frame.shape[:2]
        return w, h

    def _calc_crop(self, screen_w, screen_h):
        vw = min(self.view_width, screen_w)
        vh = min(self.view_height, screen_h)
        left = (screen_w - vw) // 2
        top = (screen_h - vh) // 2
        return left, top, vw, vh

    def grab(self):
        if self._closed:
            return None
        with self._lock:
            seq = self._seq
            frame = self._latest_frame
        if frame is None or seq == self._last_seq:
            return None
        self._last_seq = seq
        return frame

    def close(self):
        if self._capture_control is None:
            return
        try:
            self._capture_control.stop()
        except Exception:
            pass
        self._capture_control = None


def _bettercam_primary_res():
    """从 bettercam.output_info() 解析主显示器分辨率；失败返回 None。

    bettercam 1.x 已移除 output_res()，output_info 是仅有的公开接口。
    """
    import re

    import bettercam

    for line in bettercam.output_info().splitlines():
        if 'Primary:True' not in line:
            continue
        m = re.search(r'Res:\((\d+),\s*(\d+)\)', line)
        if m:
            return int(m.group(1)), int(m.group(2))
    return None


def _bettercam_output_for_monitor(monitor_index: int) -> tuple[int, int]:
    """把「显示设置编号」映射为 bettercam 的 (device_idx, output_idx)。

    bettercam 的 output_info 按 Device[i] Output[j] 枚举，与 Windows 显示设置
    里的编号（DISPLAYN）**不是同一套顺序**：本机实测 DISPLAY1=1920x1080 副屏
    对应 Output[1]，DISPLAY2=2560x1440 主屏对应 Output[0]——正好相反。按行号
    硬取会选错屏，还会连带被 _dda_resolution_matches 误判成「分辨率不一致」。

    这里按「分辨率 + 是否主屏」匹配目标显示器；匹配不上（两块屏同分辨率等）
    再退回按行号取。
    """
    import re

    import bettercam

    lines = bettercam.output_info().splitlines()
    target = get_monitor_info(monitor_index)
    want_size = tuple(target.get('size') or ())
    want_primary = bool(target.get('primary'))
    for line in lines:
        m = re.search(r'Device\[(\d+)\]\s+Output\[(\d+)\]', line)
        r = re.search(r'Res:\((\d+),\s*(\d+)\)', line)
        if not (m and r):
            continue
        if want_size != (int(r.group(1)), int(r.group(2))):
            continue
        if want_primary != ('Primary:True' in line):
            continue
        return int(m.group(1)), int(m.group(2))
    if not (1 <= monitor_index <= len(lines)):
        raise RuntimeError(
            f'bettercam 仅枚举到 {len(lines)} 个输出，无法选择显示器 {monitor_index}')
    line = lines[monitor_index - 1]
    m = re.search(r'Device\[(\d+)\]\s+Output\[(\d+)\]', line)
    if not m:
        raise RuntimeError(f'无法解析 bettercam 输出行: {line!r}')
    return int(m.group(1)), int(m.group(2))


class _BetterCamBackend:
    """bettercam（DXGI Desktop Duplication）后端，dxcam 的维护分支。

    output_color='RGB' 让转换发生在驱动/C++ 侧，Python 每帧零转换成本。
    """

    name = 'bettercam'

    def __init__(self, view_width, view_height, monitor_index=1):
        import bettercam

        self._bettercam = bettercam
        self.view_width = view_width
        self.view_height = view_height
        self._monitor_index = monitor_index
        self._device_idx, self._output_idx = _bettercam_output_for_monitor(monitor_index)
        info = get_monitor_info(monitor_index)
        self.resolution_x, self.resolution_y = info['size']
        self._camera = bettercam.create(
            device_idx=self._device_idx, output_idx=self._output_idx,
            output_color='RGB')
        self._region = self._calc_region()

    @property
    def screen_resolution(self):
        return self.resolution_x, self.resolution_y

    def _calc_region(self):
        width = min(self.view_width, self.resolution_x)
        height = min(self.view_height, self.resolution_y)
        left = (self.resolution_x - width) // 2
        top = (self.resolution_y - height) // 2
        # bettercam 的 region 为 (left, top, right, bottom)，右/下边界排除（numpy 切片风格）
        return left, top, left + width, top + height

    def grab(self):
        current = get_monitor_info(self._monitor_index)['size']
        if current != (self.resolution_x, self.resolution_y):
            # DXGI 不支持热更新分辨率，屏幕变更后重建相机
            self.resolution_x, self.resolution_y = current
            self._camera.release()
            self._camera = self._bettercam.create(
                device_idx=self._device_idx, output_idx=self._output_idx,
                output_color='RGB')
            self._region = self._calc_region()
        return self._camera.grab(region=self._region)

    def close(self):
        if self._camera is not None:
            try:
                self._camera.release()
            except Exception:
                pass
            self._camera = None


class _MssBackend:
    """mss（GDI BitBlt）后端，兼容性兜底。每次调用都强制重新截取，永远返回新帧。"""

    name = 'mss'

    def __init__(self, view_width, view_height, monitor_index=1):
        self.view_width = view_width
        self.view_height = view_height
        self._monitor_index = monitor_index
        info = get_monitor_info(monitor_index)
        self._monitor = info
        self.resolution_x, self.resolution_y = info['size']
        try:
            self._sct = _Mss()  # mss >= 10.2
        except TypeError:
            self._sct = _mss_factory()  # 旧版 mss 无 MSS 类
        self._region = self._calc_region()

    @property
    def screen_resolution(self):
        return self.resolution_x, self.resolution_y

    def _calc_region(self):
        origin_x, origin_y = self._monitor['origin']
        width = min(self.view_width, self.resolution_x)
        height = min(self.view_height, self.resolution_y)
        # mss 的 region 是虚拟屏幕绝对坐标：显示器原点 + 中心偏移
        left = origin_x + (self.resolution_x - width) // 2
        top = origin_y + (self.resolution_y - height) // 2
        return {'top': top, 'left': left, 'width': width, 'height': height}

    def grab(self):
        current = get_monitor_info(self._monitor_index)
        if current['size'] != (self.resolution_x, self.resolution_y):
            self._monitor = current
            self.resolution_x, self.resolution_y = current['size']
            self._region = self._calc_region()
        shot = self._sct.grab(self._region)
        return cv2.cvtColor(np.asarray(shot), cv2.COLOR_BGRA2RGB)

    def close(self):
        if self._sct is not None:
            try:
                self._sct.close()
            except Exception:
                pass
            self._sct = None


class ScreenShotHelper:
    class CameraType(Enum):
        AUTO = 0
        WINDOWS_CAPTURE = 1
        BETTERCAM = 2
        MSS = 3

    class ImageColorMode(Enum):
        RGB = 0
        BGR = 1

    _BACKEND_FACTORIES = {
        CameraType.WINDOWS_CAPTURE: _WgcBackend,
        CameraType.BETTERCAM: _BetterCamBackend,
        CameraType.MSS: _MssBackend,
    }

    def __init__(self, img_width, img_height, camera_type=CameraType.AUTO,
                 monitor_index=None):
        self.logger = logging.getLogger('ScreenShotHelper Logger')

        self.view_width = img_width
        self.view_height = img_height
        self.image_color_mode = self.ImageColorMode.RGB

        if monitor_index is None:
            # 默认抓主屏：Windows 显示设置里的编号 1 不一定是主屏
            # （本机 DISPLAY1 是 1920x1080 副屏，DISPLAY2 才是 2560x1440 主屏）。
            monitor_index = primary_monitor_index()
        self._monitor = get_monitor_info(int(monitor_index))
        self.monitor_index = self._monitor['index']
        # 所选显示器在虚拟屏幕坐标的左上角；执行模块用它做视图坐标映射
        self.monitor_origin = self._monitor['origin']
        self.screen_resolution_x, self.screen_resolution_y = self._monitor['size']
        print(f'Monitor #{self.monitor_index}: {self.screen_resolution_x}x'
              f'{self.screen_resolution_y} @ {self.monitor_origin}'
              f'{" (主屏)" if self._monitor["primary"] else ""}')

        candidates = self._resolve_candidates(camera_type)
        self.backend = None
        errors = []
        for candidate in candidates:
            factory = self._BACKEND_FACTORIES[candidate]
            try:
                if (candidate == self.CameraType.BETTERCAM
                        and not self._dda_resolution_matches()):
                    raise RuntimeError(
                        'DXGI 分辨率与系统分辨率不一致（显示缩放非 100% 时 DXGI 不可用）')
                self.backend = factory(self.view_width, self.view_height,
                                       monitor_index=self.monitor_index)
                extra = (f' (wgc_index={self.backend._monitor_index})'
                         if isinstance(self.backend, _WgcBackend) else '')
                print(f'Screen capture backend: {self.backend.name}{extra}')
                if (self.view_width > self.screen_resolution_x
                        or self.view_height > self.screen_resolution_y):
                    self.logger.warning(
                        f'视口 {self.view_width}x{self.view_height} 超过屏幕 '
                        f'{self.screen_resolution_x}x{self.screen_resolution_y}，已向内收缩。')
                break
            except Exception as e:
                errors.append(f'{candidate.name}: {type(e).__name__}: {e}')
                self.logger.warning(f'截屏后端 {candidate.name} 初始化失败，尝试下一个。')
        if self.backend is None:
            raise RuntimeError('所有截屏后端均初始化失败:\n  ' + '\n  '.join(errors))

    def _resolve_candidates(self, camera_type):
        if camera_type != self.CameraType.AUTO:
            return [camera_type]
        return [self.CameraType.WINDOWS_CAPTURE, self.CameraType.BETTERCAM, self.CameraType.MSS]

    def _dda_resolution_matches(self):
        """DXGI 报告的所选输出分辨率是否与 GDI 逻辑分辨率一致。"""
        try:
            import re

            import bettercam

            device_idx, output_idx = _bettercam_output_for_monitor(self.monitor_index)
            for line in bettercam.output_info().splitlines():
                m = re.search(r'Device\[(\d+)\]\s+Output\[(\d+)\].*Res:\((\d+),\s*(\d+)\)', line)
                if not m:
                    continue
                if (int(m.group(1)), int(m.group(2))) == (device_idx, output_idx):
                    return (int(m.group(3)), int(m.group(4))) == (
                        self.screen_resolution_x, self.screen_resolution_y)
            return False
        except Exception:
            return False

    def capture_screen_shot(self):
        """返回中心视口的 RGB 图像；无新帧时返回 None。"""
        return self.backend.grab()

    def close(self):
        if self.backend is not None:
            self.backend.close()
            self.backend = None

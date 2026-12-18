# coding: utf-8
# cython: language_level=3
import re

from deadeye.base.modules import BaseCamera
from deadeye.base.configurable import ConfigurableMixin
from deadeye.input_module.screenshot_helper import ScreenShotHelper


def _monitor_choices() -> list[str]:
    """下拉框选项：枚举当前显示器，形如 '1 - 主屏 2560x1440'。

    枚举失败（非 Windows / 无权限）时退回 '1'、'2' 占位。
    """
    try:
        from deadeye.input_module.screenshot_helper import list_monitors

        monitors = list_monitors()
        if monitors:
            return [
                f"{m['index']} - {'主屏' if m['primary'] else '副屏'} "
                f"{m['size'][0]}x{m['size'][1]}"
                for m in monitors
            ]
    except Exception:
        pass
    return ['1', '2']


def _default_monitor_choice() -> str:
    """默认选中主屏那一项。

    Windows 显示设置里的编号 1 **不一定是主屏**（本机 DISPLAY1 是 1920x1080
    副屏，DISPLAY2 才是 2560x1440 主屏），所以默认项按 primary 标志找，
    找不着才退回列表第一项。
    """
    try:
        from deadeye.input_module.screenshot_helper import (
            list_monitors, primary_monitor_index)

        default_index = primary_monitor_index()
        for m in list_monitors():
            if m['index'] == default_index:
                return (f"{m['index']} - {'主屏' if m['primary'] else '副屏'} "
                        f"{m['size'][0]}x{m['size'][1]}")
    except Exception:
        pass
    choices = _monitor_choices()
    return choices[0] if choices else '1'


class SimpleScreenShotCamera(BaseCamera, ConfigurableMixin):
    """屏幕截取相机：捕获屏幕中心 view_range 区域，输出 RGB 图像。

    默认 AUTO 后端（windows-capture -> bettercam -> mss 依次降级），
    可通过 GUI 选择指定后端；抓取宽高默认 320x320，可在 GUI 中修改。
    """

    DEFAULT_VIEW_SIZE = (320, 320)

    BACKEND_MAP = {
        'auto': ScreenShotHelper.CameraType.AUTO,
        'windows_capture': ScreenShotHelper.CameraType.WINDOWS_CAPTURE,
        'bettercam': ScreenShotHelper.CameraType.BETTERCAM,
        'mss': ScreenShotHelper.CameraType.MSS,
    }

    @classmethod
    def declare_config(cls) -> None:
        cls.register_int(
            'view_width',
            cls.DEFAULT_VIEW_SIZE[0],
            label='抓取宽度(px)',
            min_value=64,
            max_value=7680,
        )
        cls.register_int(
            'view_height',
            cls.DEFAULT_VIEW_SIZE[1],
            label='抓取高度(px)',
            min_value=64,
            max_value=4320,
        )
        cls.register_choice(
            'capture_backend',
            'windows_capture',
            label='截屏后端',
            choices=list(cls.BACKEND_MAP.keys()),
        )
        cls.register_choice(
            'monitor',
            _default_monitor_choice(),
            label='截屏显示器',
            choices=_monitor_choices(),
        )

    def __init__(self, view_range=None, *, capture_backend: str = 'windows_capture',
                 monitor: str = '',
                 monitor_index: int = 0,
                 view_width: int = 0, view_height: int = 0):
        from deadeye.input_module.screenshot_helper import (
            list_monitors, primary_monitor_index)

        # 兼容两种取值：下拉框字符串（'2 - 副屏 1440x2560'）或旧配置/直传的编号
        index = 0
        m = re.match(r'\s*(\d+)', str(monitor or ''))
        if m:
            index = int(m.group(1))
        if monitor_index:
            index = int(monitor_index)
        if not index:
            # 没指定就抓主屏（显示设置里的编号 1 不一定是主屏）
            index = primary_monitor_index()

        monitors = list_monitors()
        for info in monitors:
            tag = '主屏' if info['primary'] else '副屏'
            print(f'Monitor #{info["index"]}: {info["size"][0]}x{info["size"][1]} '
                  f'@ {info["origin"]} ({tag})')
        info = next((x for x in monitors if x['index'] == index), monitors[0])
        self.monitor_index = info['index']
        # 所选显示器原点（虚拟屏幕坐标）：执行模块据此把鼠标绝对坐标映射到视图
        self.monitor_origin = info['origin']
        self.ori_resolution_x, self.ori_resolution_y = info['size']
        print('Capture monitor:', self.monitor_index,
              f'{self.ori_resolution_x}x{self.ori_resolution_y} @ {self.monitor_origin}')

        # 优先级：显式 view_width/view_height > view_range > 类默认值；并钳制到屏幕内，
        # 保证 view_range 与实际输出帧一致（执行模块按 view_range 做屏幕坐标映射）
        width = int(view_width) or (view_range[0] if view_range else self.DEFAULT_VIEW_SIZE[0])
        height = int(view_height) or (view_range[1] if view_range else self.DEFAULT_VIEW_SIZE[1])
        width = max(1, min(width, self.ori_resolution_x))
        height = max(1, min(height, self.ori_resolution_y))
        self.view_range = (width, height)

        camera_type = self.BACKEND_MAP.get(capture_backend, ScreenShotHelper.CameraType.AUTO)
        self.screen_shot_camera = ScreenShotHelper(width, height, camera_type,
                                                    monitor_index=self.monitor_index)

    def get_image(self):
        # ScreenShotHelper 统一输出 RGB，无需再做通道转换
        return self.screen_shot_camera.capture_screen_shot()

    def on_exit(self):
        self.screen_shot_camera.close()

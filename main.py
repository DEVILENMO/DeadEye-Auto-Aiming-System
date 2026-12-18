# coding: utf-8
"""DeadEye 图形界面入口（PySide6 / Qt Widgets）。"""
import sys


def _set_per_monitor_dpi_awareness() -> None:
    """在任何 deadeye/dxcam 导入前把进程设为 Per-Monitor DPI Aware V2。

    dxcam 在 import 时会调用 SetProcessDPIAware()（系统级感知），把进程
    锁死在低档位，导致 Qt 后续升级 Per-Monitor V2 失败并报警告
    （双屏不同缩放时界面模糊/坐标错位）。抢先一步设置即可。
    """
    import ctypes
    try:
        # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = -4
        ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
    except Exception:
        pass  # 已设置或 API 不可用时忽略，Qt 会退回默认行为


_set_per_monitor_dpi_awareness()

from PySide6.QtWidgets import QApplication

from deadeye.ui import settings as ui_settings, theme
from deadeye.ui.controller import load_preferences
from deadeye.ui.main_window import MainWindow


def main() -> int:
    print('Starting UI...')
    app = QApplication(sys.argv)
    app.setApplicationName('DeadEye')

    data = ui_settings.load()
    _lang, theme_mode, _params = load_preferences(data)
    theme.apply(app, theme_mode)

    window = MainWindow(data)
    window.show()
    return app.exec()


if __name__ == '__main__':
    sys.exit(main())

# coding: utf-8
# cython: language_level=3
"""
编排：启动 / 暂停 / 退出 / 热键 / FPS 轮询 / 设置持久化。

线程约定：

- 流水线初始化与拆卸都放在工作线程，界面线程只收信号，不阻塞。
- 核心线程通过 :class:`FpsSink` 写 FPS（纯 Python 属性），界面线程用定时器读，
  工作线程从不直接碰 Qt 控件。
- pynput 的键盘 / 鼠标监听线程只发信号，具体处理回到界面线程。
"""
from __future__ import annotations

import os
import threading
from typing import Any

from pynput import keyboard, mouse
from PySide6.QtCore import QObject, QPoint, QTimer, Signal
from PySide6.QtWidgets import QAbstractSpinBox, QApplication, QComboBox, QLineEdit, QWidget

from deadeye.base.configurable import ConfigurableMixin
from deadeye.base.modules import BaseCamera, DetectModule, ExecutionModule
from deadeye.core import DeadEyeCore
from deadeye.detection_module import YoloDetector
from deadeye.execution_module import DeadEyeAutoAimingModule
from deadeye.input_module import SimpleScreenShotCamera
from deadeye.ui import i18n, settings as ui_settings, theme
from deadeye.ui.discovery import discover_subclasses
from deadeye.ui.pipeline_panel import PipelinePanel
from deadeye.ui.run_bar import RunBar

DEFAULT_SELECTED = {
    'input': 'SimpleScreenShotCamera',
    'detect': 'YoloDetector',
    'tracking': 'DeadEyeCore',
    'exec': 'DeadEyeAutoAimingModule',
}


class FpsSink:
    """核心线程写 FPS 的落点：只存字符串，由界面线程定时读取。"""

    def __init__(self) -> None:
        self.value = '0'

    def set(self, value: Any) -> None:
        self.value = str(value)


class Bridge(QObject):
    hotkey = Signal(str)              # 'pause' | 'exit'
    aimHold = Signal(bool, int, int)  # pressed, x, y
    progress = Signal(str, str)       # stage_id, detail
    started = Signal(object)          # DeadEyeCore
    failed = Signal(str, str)         # stage_id, message
    stopped = Signal()


def build_module_maps(data: dict) -> tuple[dict[str, dict[str, type]], dict[str, str]]:
    """扫描各模块包，返回 (各阶段可选模块, 各阶段当前选中模块)。"""
    class_maps: dict[str, dict[str, type]] = {
        'input': discover_subclasses('deadeye.input_module', BaseCamera),
        'detect': discover_subclasses('deadeye.detection_module', DetectModule),
        'exec': discover_subclasses('deadeye.execution_module', ExecutionModule),
        'tracking': {'DeadEyeCore': DeadEyeCore},
    }
    if not class_maps['input']:
        class_maps['input'] = {'SimpleScreenShotCamera': SimpleScreenShotCamera}
    if not class_maps['detect']:
        class_maps['detect'] = {'YoloDetector': YoloDetector}
    if not class_maps['exec']:
        class_maps['exec'] = {'DeadEyeAutoAimingModule': DeadEyeAutoAimingModule}

    saved = {
        'input': data.get('input_module'),
        'detect': data.get('detect_module'),
        'exec': data.get('exec_module'),
    }
    selected: dict[str, str] = {}
    for stage_id, class_map in class_maps.items():
        name = saved.get(stage_id)
        if name not in class_map:
            name = DEFAULT_SELECTED[stage_id]
        if name not in class_map:
            name = next(iter(class_map))
        selected[stage_id] = name
    return class_maps, selected


def load_preferences(data: dict) -> tuple[str, str, dict[str, dict[str, Any]]]:
    """从设置里取 (语言, 主题模式, 各模块参数)。"""
    lang = 'zh' if data.get('language') in ('简体中文', 'zh') else 'en'
    mode = data.get('theme')
    theme_mode = mode if mode in theme.MODES else 'system'
    params = data.get('module_params')
    if not isinstance(params, dict):
        params = {}
    return lang, theme_mode, params


class Controller(QObject):
    def __init__(self, panel: PipelinePanel, run_bar: RunBar, lang: str,
                 theme_mode: str, parent: QObject | None = None, start_listeners: bool = True):
        super().__init__(parent)
        self.panel = panel
        self.run_bar = run_bar
        self.lang = lang
        self.theme_mode = theme_mode

        self.core: DeadEyeCore | None = None
        self.detect_module = None
        self.camera_module = None
        self.fps_sink = FpsSink()
        self.bridge = Bridge()

        self._starting = False
        self._exiting = False
        self._last_paused: bool | None = None
        self._listeners: list = []

        self._save_timer = QTimer(self)
        self._save_timer.setSingleShot(True)
        self._save_timer.setInterval(400)
        self._save_timer.timeout.connect(self.flush_settings)

        self._fps_timer = QTimer(self)
        self._fps_timer.setInterval(250)
        self._fps_timer.timeout.connect(self._poll_fps)
        self._fps_timer.start()

        self._connect()
        self._sync_switches_from_params()
        if start_listeners:
            self._start_listeners()
        self.flush_settings()

    # ------------------------------------------------------------ 接线
    def _connect(self) -> None:
        self.panel.moduleChanged.connect(lambda *_args: self._schedule_save())
        self.panel.paramChanged.connect(self._on_param_changed)
        self.panel.themeChanged.connect(self.set_theme)
        self.panel.languageChanged.connect(self.set_language)

        self.run_bar.runClicked.connect(self._on_run_clicked)
        self.run_bar.exitClicked.connect(self.exit_program)
        self.run_bar.aimToggled.connect(self.set_aim)
        self.run_bar.shootToggled.connect(self.set_shoot)

        self.bridge.hotkey.connect(self._on_hotkey)
        self.bridge.aimHold.connect(self._on_aim_hold)
        self.bridge.progress.connect(self._on_progress)
        self.bridge.started.connect(self._on_started)
        self.bridge.failed.connect(self._on_failed)
        self.bridge.stopped.connect(self._on_stopped)

    def _start_listeners(self) -> None:
        try:
            kb = keyboard.Listener(on_press=self._on_key_press, on_release=self._on_key_release)
            kb.daemon = True
            kb.start()
            ms = mouse.Listener(on_click=self._on_click)
            ms.daemon = True
            ms.start()
            self._listeners = [kb, ms]
        except Exception as e:  # 监听失败不该挡住界面
            print(f'热键监听启动失败: {e}')

    # ------------------------------------------------------------ 设置
    def _schedule_save(self) -> None:
        self._save_timer.start()

    def _on_param_changed(self, stage_id: str, class_name: str, key: str, value: Any) -> None:
        """参数改动：先存设置；aim_mode 是唯一热生效的参数，写回运行中的模块。"""
        self._schedule_save()
        if class_name == 'DeadEyeAutoAimingModule' and key == 'aim_mode':
            module = self._aim_module()
            if module is not None:
                module.set_aim_mode(str(value))

    def settings_payload(self) -> dict:
        return {
            'language': '简体中文' if self.lang == 'zh' else 'English',
            'theme': self.theme_mode,
            'input_module': self.panel.selected_module('input'),
            'detect_module': self.panel.selected_module('detect'),
            'exec_module': self.panel.selected_module('exec'),
            'module_params': self.panel.params,
        }

    def flush_settings(self) -> None:
        self._save_timer.stop()
        ui_settings.save(self.settings_payload())

    def set_theme(self, mode: str) -> None:
        self.theme_mode = mode if mode in theme.MODES else 'system'
        app = QApplication.instance()
        if app is not None:
            theme.apply(app, self.theme_mode)
        self._schedule_save()

    def set_language(self, lang: str) -> None:
        if lang not in ('zh', 'en'):
            return
        self.lang = lang
        self.panel.rebuild_texts(lang)
        self.run_bar.rebuild_texts(lang)
        window = self._window()
        if window is not None:
            window.setWindowTitle(i18n.t(lang, 'title'))
        self._schedule_save()

    # ------------------------------------------------------------ 开关
    def _exec_class(self) -> type | None:
        return self.panel.class_maps.get('exec', {}).get(self.panel.selected_module('exec'))

    def _aim_module(self):
        if self.core is None:
            return None
        for module in self.core.execution_modules:
            if isinstance(module, DeadEyeAutoAimingModule):
                return module
        return None

    def _sync_switches_from_params(self) -> None:
        """未运行时，两个开关反映执行模块的启动初始值。"""
        cls = self._exec_class()
        if cls is None or not issubclass(cls, ConfigurableMixin):
            self.run_bar.set_aim(False)
            self.run_bar.set_shoot(False)
            return
        keys = {f.key for f in cls.get_config_spec()}
        stored = self.panel.params.get(cls.__name__, {})
        self.run_bar.set_aim(bool(stored.get('enable_auto_aim', False)) if 'enable_auto_aim' in keys else False)
        self.run_bar.set_shoot(bool(stored.get('enable_auto_shoot', False)) if 'enable_auto_shoot' in keys else False)

    def set_aim(self, on: bool) -> None:
        module = self._aim_module()
        if module is not None:
            module.enable_auto_aim = bool(on)
            on = bool(module.enable_auto_aim)
        cls = self._exec_class()
        if cls is not None:
            self.panel.params.setdefault(cls.__name__, {})['enable_auto_aim'] = bool(on)
        self.run_bar.set_aim(bool(on))
        self._schedule_save()

    def set_shoot(self, on: bool) -> None:
        module = self._aim_module()
        if module is not None:
            module.enable_auto_shoot = bool(on)
            on = bool(module.enable_auto_shoot)
        cls = self._exec_class()
        if cls is not None:
            self.panel.params.setdefault(cls.__name__, {})['enable_auto_shoot'] = bool(on)
        self.run_bar.set_shoot(bool(on))
        self._schedule_save()

    # ------------------------------------------------------------ 启动
    def _on_run_clicked(self) -> None:
        if self.core is None:
            self.start_pipeline()
        else:
            self.toggle_pause()

    def _raw_config(self, cls: type) -> dict[str, Any]:
        return dict(self.panel.params.get(cls.__name__, {}))

    def start_pipeline(self) -> None:
        if self.core is not None or self._starting or self._exiting:
            return

        detect_cls = self.panel.class_maps['detect'].get(self.panel.selected_module('detect')) or YoloDetector
        camera_cls = self.panel.class_maps['input'].get(self.panel.selected_module('input')) or SimpleScreenShotCamera
        exec_cls = self._exec_class() or DeadEyeAutoAimingModule

        if detect_cls is YoloDetector:
            model_path = str(self._raw_config(detect_cls).get('model_path', '')).strip()
            if not model_path or not os.path.isfile(model_path):
                self.run_bar.set_state('failed')
                self.run_bar.set_detail(i18n.t(self.lang, 'err_model_invalid'))
                self.panel.set_stage_state('detect', 'error')
                return

        self._starting = True
        self.run_bar.set_state('starting')
        self.run_bar.set_detail('')
        self.panel.set_all_states('idle')

        threading.Thread(
            target=self._start_worker,
            args=(detect_cls, camera_cls, exec_cls),
            daemon=True,
        ).start()

    def _start_worker(self, detect_cls: type, camera_cls: type, exec_cls: type) -> None:
        stage = 'detect'
        try:
            self.bridge.progress.emit(stage, i18n.t(self.lang, 'progress_detect', name=detect_cls.__name__))
            detect_config = detect_cls.parse_config(self._raw_config(detect_cls)) if issubclass(detect_cls, ConfigurableMixin) else {}
            detect_module = detect_cls(**detect_config)

            stage = 'input'
            self.bridge.progress.emit(stage, i18n.t(self.lang, 'progress_input', name=camera_cls.__name__))
            input_config = camera_cls.parse_config(self._raw_config(camera_cls)) if issubclass(camera_cls, ConfigurableMixin) else {}
            default_size = getattr(camera_cls, 'DEFAULT_VIEW_SIZE', (320, 320))
            view_w = int(input_config.pop('view_width', 0)) or int(default_size[0])
            view_h = int(input_config.pop('view_height', 0)) or int(default_size[1])
            view_range = (view_w, view_h)
            try:
                camera_module = camera_cls(view_range, **input_config)
            except TypeError:
                camera_module = camera_cls(view_range=view_range, **input_config)

            stage = 'exec'
            self.bridge.progress.emit(stage, i18n.t(self.lang, 'progress_exec', name=exec_cls.__name__))
            exec_module = self._instantiate_execution_module(exec_cls, view_range, self._raw_config(exec_cls))

            stage = 'tracking'
            self.bridge.progress.emit(stage, i18n.t(self.lang, 'progress_core'))
            tracking_config = DeadEyeCore.parse_config(self._raw_config(DeadEyeCore))
            core = DeadEyeCore(camera_module, detect_module,
                               execution_modules=[exec_module], **tracking_config)
            core.fps_displayer = self.fps_sink
            if core.if_paused:
                core.switch_pause_state()

            self.detect_module = detect_module
            self.camera_module = camera_module
            self.bridge.started.emit(core)
        except Exception as e:
            self.bridge.failed.emit(stage, f'{type(e).__name__}: {e}')

    @staticmethod
    def _instantiate_execution_module(exec_cls: type, view_range, raw_config: dict) -> Any:
        config = exec_cls.parse_config(raw_config) if issubclass(exec_cls, ConfigurableMixin) else {}
        try:
            return exec_cls(view_range, **config)
        except TypeError:
            try:
                return exec_cls(**config)
            except TypeError:
                return exec_cls(view_range=view_range, **config)

    def _on_progress(self, stage_id: str, detail: str) -> None:
        self.run_bar.set_detail(detail)
        self.panel.set_stage_state(stage_id, 'busy')

    def _on_started(self, core: DeadEyeCore) -> None:
        self.core = core
        self._starting = False
        self._last_paused = None
        self.panel.set_all_states('running')
        self.run_bar.set_detail('')
        self._refresh_run_state()

        module = self._aim_module()
        if module is not None:
            self.run_bar.set_aim(bool(module.enable_auto_aim))
            self.run_bar.set_shoot(bool(module.enable_auto_shoot))

    def _on_failed(self, stage_id: str, message: str) -> None:
        self._starting = False
        self.core = None
        self.panel.set_stage_state(stage_id, 'error')
        self.run_bar.set_state('failed')
        self.run_bar.set_detail(i18n.t(self.lang, 'err_start_failed', error=message))

    # ------------------------------------------------------------ 运行 / 暂停
    def toggle_pause(self) -> None:
        if self.core is None:
            return
        self.core.switch_pause_state()
        self._refresh_run_state()

    def _refresh_run_state(self) -> None:
        if self.core is None:
            self.run_bar.set_state('idle')
            return
        paused = bool(self.core.if_paused)
        self._last_paused = paused
        self.run_bar.set_state('paused' if paused else 'running')

    def _poll_fps(self) -> None:
        if self.core is None:
            self.run_bar.set_fps('0')
            return
        self.run_bar.set_fps(self.fps_sink.value)
        paused = bool(self.core.if_paused)
        if paused != self._last_paused:  # 视频流结束等情况会自动暂停
            self._refresh_run_state()

    # ------------------------------------------------------------ 热键
    def _typing_in_field(self) -> bool:
        widget = QApplication.focusWidget()
        return isinstance(widget, (QLineEdit, QAbstractSpinBox, QComboBox))

    def _window(self):
        parent = self.parent()
        return parent if isinstance(parent, QWidget) else None

    def _point_in_window(self, x: int, y: int) -> bool:
        window = self._window()
        if window is None or not window.isVisible():
            return False
        return window.frameGeometry().contains(QPoint(x, y))

    def _on_key_press(self, key) -> None:
        """按下不处理：系统按键重复会连发 press，只认 release。"""

    def _on_key_release(self, key) -> None:
        char = getattr(key, 'char', None)
        if not char:
            return
        char = char.lower()
        if char == 'p':
            self.bridge.hotkey.emit('pause')
        elif char == 'o':
            self.bridge.hotkey.emit('exit')

    def _on_click(self, x: int, y: int, button, pressed: bool) -> None:
        if button == mouse.Button.left:
            self.bridge.aimHold.emit(bool(pressed), int(x), int(y))

    def _on_hotkey(self, name: str) -> None:
        if self._typing_in_field():
            return  # 在输入框里打字不该触发全局热键
        if name == 'exit':
            self.exit_program()
        elif name == 'pause':
            self.toggle_pause()

    def _on_aim_hold(self, pressed: bool, x: int, y: int) -> None:
        if self.core is None or self.core.if_paused:
            return
        if self._point_in_window(x, y):
            return  # 点界面自己的按钮不算「按住瞄准」
        self.set_aim(bool(pressed))

    # ------------------------------------------------------------ 退出
    def is_exiting(self) -> bool:
        return self._exiting

    def exit_program(self) -> None:
        if self._exiting:
            return
        self._exiting = True
        self.run_bar.set_state('stopping')
        threading.Thread(target=self._teardown, daemon=True).start()

    def _teardown(self) -> None:
        try:
            if self.core is not None:
                self.core.on_exit()
        except Exception:
            pass
        try:
            if self.detect_module is not None:
                self.detect_module.on_exit()
        except Exception:
            pass
        self.bridge.stopped.emit()

    def _on_stopped(self) -> None:
        self.flush_settings()
        app = QApplication.instance()
        if app is not None:
            app.quit()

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

import ctypes
import inspect
import os
import threading
from ctypes import wintypes
from typing import Any

from pynput import keyboard, mouse
from PySide6.QtCore import QObject, QTimer, Signal
from PySide6.QtWidgets import QAbstractSpinBox, QApplication, QComboBox, QLineEdit, QWidget

from deadeye.base.configurable import ConfigurableMixin
from deadeye.base.modules import BaseCamera, DetectModule, ExecutionModule, MouseControlModule
from deadeye.core import DeadEyeCore
from deadeye.detection_module import YoloDetector
from deadeye.detection_module.label_profile import profile_key
from deadeye.execution_module import SimpleMouseController, SimplePidAimModule
from deadeye.input_module import SimpleScreenShotCamera
from deadeye.ui import i18n, local_ext, settings as ui_settings, theme
from deadeye.ui.discovery import discover_subclasses
from deadeye.ui.pipeline_panel import PipelinePanel
from deadeye.ui.run_bar import RunBar

try:  # 压枪独立模块（私有）：公开仓库没有 → 「压枪」段自动隐藏
    from deadeye.execution_module.apex_recoil_module import ApexRecoilModule
except Exception:
    ApexRecoilModule = None

# 执行段的默认模块：本机装了「高级自动瞄准模块」就用它，
# 公开仓库里没有那个模块 → 退回仓库自带的「基础 PID 辅助瞄准」示例。
DEFAULT_EXEC_MODULE = str(local_ext.attr('LOCAL_DEFAULT_EXEC', 'SimplePidAimModule'))

DEFAULT_SELECTED = {
    'input': 'SimpleScreenShotCamera',
    'detect': 'YoloDetector',
    'tracking': 'DeadEyeCore',
    'exec': DEFAULT_EXEC_MODULE,
    'recoil': 'ApexRecoilModule',
    'control': 'SimpleMouseController',
}


# ---------------------------------------------------------------- Win32 命中测试
# 「这个屏幕坐标上的点击是不是落在我们自己的界面上」必须按**实际叠放顺序**判断，
# 不能只看窗口的几何矩形：窗口可能盖住游戏区（默认位置正好压住屏幕中心），
# 而真正显示在最上层的是游戏窗口——这种点击是玩家在开枪，必须当成瞄准操作。

class _POINT(ctypes.Structure):
    _fields_ = [('x', wintypes.LONG), ('y', wintypes.LONG)]


try:
    _user32 = ctypes.WinDLL('user32', use_last_error=True)
    _user32.WindowFromPoint.argtypes = [_POINT]
    _user32.WindowFromPoint.restype = wintypes.HWND
    _user32.GetAncestor.argtypes = [wintypes.HWND, wintypes.UINT]
    _user32.GetAncestor.restype = wintypes.HWND
except (AttributeError, OSError):  # 非 Windows 平台退化为「不拦截」
    _user32 = None

_GA_ROOTOWNER = 3


def topmost_window_at(x: int, y: int) -> int:
    """该屏幕坐标上最顶层的窗口句柄（0 = 取不到）。"""
    if _user32 is None:
        return 0
    hwnd = _user32.WindowFromPoint(_POINT(int(x), int(y)))
    if not hwnd:
        return 0
    root = _user32.GetAncestor(hwnd, _GA_ROOTOWNER)
    return int(root or hwnd)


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
        # 「控制」段必须在 exec 之后扫描：本地驱动接入点（mouse_control_wiring）
        # 是靠 exec 段的模块扫描被导入并完成替换的。
        'control': discover_subclasses('deadeye.execution_module', MouseControlModule),
        # 「压枪」段：独立节奏模块（私有），不在执行段扫描范围里
        'recoil': ({'ApexRecoilModule': ApexRecoilModule} if ApexRecoilModule is not None else {}),
    }
    if not class_maps['input']:
        class_maps['input'] = {'SimpleScreenShotCamera': SimpleScreenShotCamera}
    if not class_maps['detect']:
        class_maps['detect'] = {'YoloDetector': YoloDetector}
    if not class_maps['exec']:
        class_maps['exec'] = {'SimplePidAimModule': SimplePidAimModule}
    if not class_maps['control']:
        class_maps['control'] = {'SimpleMouseController': SimpleMouseController}

    saved = {
        'input': data.get('input_module'),
        'detect': data.get('detect_module'),
        'exec': data.get('exec_module'),
        'recoil': data.get('recoil_module'),
        'control': data.get('control_module'),
    }
    selected: dict[str, str] = {}
    for stage_id, class_map in class_maps.items():
        if not class_map:
            continue  # 该段没有可用模块（如公开仓库的压枪段）
        name = saved.get(stage_id)
        if name not in class_map:
            name = DEFAULT_SELECTED.get(stage_id)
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


def load_visibility(data: dict) -> dict[str, bool]:
    """从设置里取左栏可见性；未记录的段默认显示（压枪段无模块时默认隐藏）。"""
    hidden = data.get('hidden_stages')
    if not isinstance(hidden, (list, tuple)):
        hidden = []
    hidden_set = {str(sid) for sid in hidden}
    visible = {sid: sid not in hidden_set for sid, *_ in i18n.STAGES}
    if ApexRecoilModule is None:
        visible['recoil'] = False  # 没装压枪模块的（公开仓库）环境
    return visible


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
        self.control_module = None
        self.recoil_module = None
        self.fps_sink = FpsSink()
        self.bridge = Bridge()

        self._starting = False
        self._exiting = False
        self._last_paused: bool | None = None
        self._listeners: list = []
        # 瞄准开关：只认「按住左键」，无常开开关
        self._aim_hold = False
        self._aim_events = {'press': 0, 'release': 0, 'blocked': 0}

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
        self.panel.moduleVisibilityChanged.connect(lambda *_args: self._schedule_save())
        self.panel.themeChanged.connect(self.set_theme)
        self.panel.languageChanged.connect(self.set_language)

        self.run_bar.runClicked.connect(self._on_run_clicked)
        self.run_bar.exitClicked.connect(self.exit_program)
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
        if key == 'aim_mode':
            # 只有带模式切换的执行模块才处理（公开的 PID 示例没有模式概念）
            module = self._aim_module()
            if module is not None and hasattr(module, 'set_aim_mode'):
                module.set_aim_mode(str(value))
        if class_name == 'YoloDetector':
            self._sync_label_profile(key, value)

    # ------------------------------------------------------------ 标签档案（按模型）
    #
    # 「本模型标签名 / 追踪标签」是当前选中模型的档案；model_labels 按模型归档，
    # 切换模型时自动载入对应档案，改动时自动写回。

    def _label_params(self) -> dict:
        return self.panel.params.setdefault('YoloDetector', {})

    def _sync_label_profile(self, key: str, value: Any) -> None:
        params = self._label_params()
        profiles = params.get('model_labels')
        if not isinstance(profiles, dict):
            profiles = {}
            params['model_labels'] = profiles

        if key == 'model_path':
            # 换模型 → 载入该模型的档案（没有档案就保持当前值，让用户直接改）
            profile = profiles.get(profile_key(str(value))) or {}
            names = profile.get('names', params.get('label_names', ''))
            track = profile.get('track', params.get('label_track', ''))
            params['label_names'] = names
            params['label_track'] = track
            form = self.panel._forms.get('detect')
            if form is not None:
                form.set_value('label_names', names)
                form.set_value('label_track', track)
            return

        if key in ('label_names', 'label_track'):
            # 改标签 → 写回当前模型的档案
            current = profile_key(str(params.get('model_path', '')))
            if not current:
                return
            profile = dict(profiles.get(current) or {})
            profile['names'] = str(params.get('label_names', ''))
            profile['track'] = str(params.get('label_track', ''))
            profiles[current] = profile

    def settings_payload(self) -> dict:
        return {
            'language': '简体中文' if self.lang == 'zh' else 'English',
            'theme': self.theme_mode,
            'input_module': self.panel.selected_module('input'),
            'detect_module': self.panel.selected_module('detect'),
            'exec_module': self.panel.selected_module('exec'),
            'recoil_module': self.panel.selected_module('recoil') or '',
            'control_module': self.panel.selected_module('control'),
            # 只影响左栏显示，流水线照常工作
            'hidden_stages': self.panel.hidden_stages(),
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
        """当前运行中的瞄准执行模块。

        按鸭子类型找（带 ``enable_auto_aim`` 的那个），不绑定具体类：
        公开仓库的「基础 PID 辅助瞄准」和本机的「高级自动瞄准模块」都能用。
        """
        if self.core is None:
            return None
        for module in self.core.execution_modules:
            if hasattr(module, 'enable_auto_aim'):
                return module
        return None

    def _sync_switches_from_params(self) -> None:
        """未运行时，自动扳机开关反映执行模块的启动初始值（瞄准无常开开关）。"""
        cls = self._exec_class()
        if cls is None or not issubclass(cls, ConfigurableMixin):
            self.run_bar.set_aim(False)
            self.run_bar.set_shoot(False)
            return
        keys = {f.key for f in cls.get_config_spec()}
        stored = self.panel.params.get(cls.__name__, {})
        self.run_bar.set_aim(False)
        self.run_bar.set_shoot(bool(stored.get('enable_auto_shoot', False)) if 'enable_auto_shoot' in keys else False)

    def _apply_aim_state(self) -> None:
        """有效瞄准状态 = 按住左键（瞄准指示灯只做显示）。"""
        effective = bool(self._aim_hold)
        module = self._aim_module()
        if module is not None:
            module.enable_auto_aim = effective
            effective = bool(module.enable_auto_aim)
        cls = self._exec_class()
        if cls is not None:
            self.panel.params.setdefault(cls.__name__, {})['enable_auto_aim'] = effective
        self.run_bar.set_aim(effective)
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
        exec_cls = self._exec_class() or SimplePidAimModule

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

            stage = 'control'
            control_module = self._build_control_module()
            if control_module is not None:
                self.bridge.progress.emit(
                    stage, i18n.t(self.lang, 'progress_control', name=type(control_module).__name__)
                )

            stage = 'exec'
            self.bridge.progress.emit(stage, i18n.t(self.lang, 'progress_exec', name=exec_cls.__name__))
            exec_raw = dict(self._raw_config(exec_cls))
            # 压枪段独立启用时，执行模块不再自起压枪引擎（避免双引擎双 OCR 双补偿）
            recoil_active = self.panel.class_maps.get('recoil', {}).get(
                self.panel.selected_module('recoil')) is not None
            if recoil_active and exec_cls.__name__ == 'AdvancedAutoAimingModule':
                if exec_raw.get('recoil_enable', True):
                    exec_raw['recoil_enable'] = False
                    print('压枪: 检测到「压枪」段独立启用，执行模块的内置压枪已关闭（单引擎）')
            exec_module = self._instantiate_execution_module(
                exec_cls, view_range, exec_raw, control_module
            )

            # 压枪段：独立模块（不在 DeadEyeCore 的执行列表里，回放线程自驱）
            stage = 'recoil'
            self.recoil_module = self._build_recoil_module(view_range, control_module)

            stage = 'tracking'
            self.bridge.progress.emit(stage, i18n.t(self.lang, 'progress_core'))
            tracking_config = DeadEyeCore.parse_config(self._raw_config(DeadEyeCore))
            core = DeadEyeCore(camera_module, detect_module,
                               execution_modules=[exec_module], **tracking_config)
            core.fps_displayer = self.fps_sink
            # 启动后默认暂停，按 F6（或运行按钮）才开始

            self.detect_module = detect_module
            self.camera_module = camera_module
            self.control_module = control_module
            self.bridge.started.emit(core)
        except Exception as e:
            self.bridge.failed.emit(stage, f'{type(e).__name__}: {e}')

    def _build_control_module(self) -> Any | None:
        """按「控制」段的选择实例化鼠标控制模块（隐藏与否不影响流水线）。"""
        cls = self.panel.class_maps.get('control', {}).get(self.panel.selected_module('control'))
        if cls is None:
            return None
        config = cls.parse_config(self._raw_config(cls)) if issubclass(cls, ConfigurableMixin) else {}
        if config and not self._accepts_kwargs(cls, config):
            return cls()
        return cls(**config)

    def _build_recoil_module(self, view_range, control_module) -> Any | None:
        """按「压枪」段的选择实例化压枪模块；回放线程随后在 _on_started 启动。"""
        cls = self.panel.class_maps.get('recoil', {}).get(self.panel.selected_module('recoil'))
        if cls is None:
            return None
        config = cls.parse_config(self._raw_config(cls)) if issubclass(cls, ConfigurableMixin) else {}
        config['mouse_controller'] = control_module
        try:
            return cls(view_range, **config)
        except TypeError:
            return cls(**config)

    @staticmethod
    def _accepts_kwargs(cls: type, config: dict) -> bool:
        """构造器是否吃得下这些配置项（不靠 try/except 试探，避免吞掉真实异常）。"""
        try:
            params = inspect.signature(cls.__init__).parameters
        except (TypeError, ValueError):
            return False
        if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
            return True
        return all(key in params for key in config)

    @staticmethod
    def _accepts_mouse_controller(exec_cls: type) -> bool:
        """执行模块是否显式接受 mouse_controller（不用 **kwargs 兜底判断）。"""
        try:
            params = inspect.signature(exec_cls.__init__).parameters
        except (TypeError, ValueError):
            return False
        return 'mouse_controller' in params

    @staticmethod
    def _instantiate_execution_module(exec_cls: type, view_range, raw_config: dict,
                                      mouse_controller: Any | None = None) -> Any:
        config = exec_cls.parse_config(raw_config) if issubclass(exec_cls, ConfigurableMixin) else {}
        if mouse_controller is not None and 'mouse_controller' not in config:
            if Controller._accepts_mouse_controller(exec_cls):
                config['mouse_controller'] = mouse_controller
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
        self._warn_capture_covered()
        # 压枪回放线程在流水线就绪后启动（引擎自驱节奏，与检测帧率解耦）
        if self.recoil_module is not None:
            try:
                self.recoil_module.start()
            except Exception as e:
                print(f'压枪模块启动失败: {e}')

        module = self._aim_module()
        if module is not None:
            self.run_bar.set_aim(bool(module.enable_auto_aim))
            self.run_bar.set_shoot(bool(module.enable_auto_shoot))

    def _warn_capture_covered(self) -> None:
        """抓取区域被自己的窗口盖住时提醒一次。

        抓取区固定在屏幕中心，而 DeadEye 窗口默认就压在屏幕中心上——如果游戏
        没在前台，检测器看到的是本界面而不是目标，表现就是「一直无目标」。
        """
        window = self._window()
        if window is None or not window.isVisible():
            return
        camera = self.camera_module
        view = getattr(camera, 'view_range', None)
        if not view:
            return
        screen = QApplication.primaryScreen()
        if screen is None:
            return
        size = screen.size()
        cx = size.width() // 2
        cy = size.height() // 2
        top = topmost_window_at(cx, cy)
        try:
            ours = int(window.winId())
        except (TypeError, ValueError):
            return
        if top and top == ours:
            print(f'[提示] 抓取区域 ({cx - view[0] // 2},{cy - view[1] // 2}) '
                  f'-({cx + view[0] // 2},{cy + view[1] // 2}) 正被 DeadEye 窗口盖住：'
                  f'检测器会看到界面而不是目标。把游戏窗口置顶，或把本窗口移开屏幕中心。')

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
        # 压枪识别状态（调试显示）：4Hz 跟 FPS 一起刷
        try:
            text = self.recoil_module.status_text() if self.recoil_module is not None else ''
            self.run_bar.set_recoil(text)
        except Exception:
            pass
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
        """这个屏幕坐标上的点击是不是落在我们自己的界面上（按实际叠放顺序判）。

        旧实现只比几何矩形：窗口默认就压住屏幕中心，于是玩家在游戏里开枪的
        点击（准星就在屏幕中心）全被判成「点界面自己」而丢掉——瞄准开关永远
        打不开。改成问系统「这个点上最顶层的窗口是谁」，游戏在前时判定为游戏点击。
        """
        window = self._window()
        if window is None or not window.isVisible():
            return False
        top = topmost_window_at(x, y)
        if not top:
            return False  # 取不到就当游戏点击，别再误伤玩家
        try:
            ours = int(window.winId())
        except (TypeError, ValueError):
            return False
        return top == ours

    def _on_key_press(self, key) -> None:
        """按下不处理：系统按键重复会连发 press，只认 release。"""

    def _on_key_release(self, key) -> None:
        """F6 = 暂停 / 继续（唯一的运行热键；启动后默认暂停，按 F6 开始）。"""
        if key == keyboard.Key.f6:
            self.bridge.hotkey.emit('pause')

    def _on_click(self, x: int, y: int, button, pressed: bool) -> None:
        if button == mouse.Button.left:
            self.bridge.aimHold.emit(bool(pressed), int(x), int(y))

    def _on_hotkey(self, name: str) -> None:
        if self._typing_in_field():
            return  # 在输入框里打字不该触发全局热键
        if name == 'pause':
            self.toggle_pause()

    def _on_aim_hold(self, pressed: bool, x: int, y: int) -> None:
        if self.core is None or self.core.if_paused:
            return
        if self._point_in_window(x, y):
            # 点在我们自己的界面上：那是 UI 操作，不算「按住瞄准」
            self._aim_events['blocked'] += 1
            return
        self._aim_events['press' if pressed else 'release'] += 1
        self._aim_hold = bool(pressed)
        self._apply_aim_state()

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
        ev = self._aim_events
        print(f'瞄准开关: 左键按下 {ev["press"]} 次 / 抬起 {ev["release"]} 次 / '
              f'落在界面被拦 {ev["blocked"]} 次')
        try:
            if self.recoil_module is not None:
                self.recoil_module.on_exit()
        except Exception:
            pass
        self.recoil_module = None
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
        try:
            if self.control_module is not None:
                release = getattr(self.control_module, 'on_exit', None)
                if release is not None:
                    release()
        except Exception:
            pass
        self.bridge.stopped.emit()

    def _on_stopped(self) -> None:
        self.flush_settings()
        app = QApplication.instance()
        if app is not None:
            app.quit()

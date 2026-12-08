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

from deadeye import paths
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

try:  # 枪械识别独立服务（私有）：公开仓库没有 → 「枪械识别」段自动隐藏
    from deadeye.execution_module.apex_weapon_recognition_module import (
        ApexWeaponRecognitionModule)
except Exception:
    ApexWeaponRecognitionModule = None

# 执行段的默认模块：本机装了「高级自动瞄准模块」就用它，
# 公开仓库里没有那个模块 → 退回仓库自带的「基础 PID 辅助瞄准」示例。
DEFAULT_EXEC_MODULE = str(local_ext.attr('LOCAL_DEFAULT_EXEC', 'SimplePidAimModule'))

DEFAULT_SELECTED = {
    'input': 'SimpleScreenShotCamera',
    'detect': 'YoloDetector',
    'tracking': 'DeadEyeCore',
    'exec': DEFAULT_EXEC_MODULE,
    'recognition': 'ApexWeaponRecognitionModule',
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
    pipelineStopped = Signal()        # 流水线手动停止（区别于退出程序）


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
        # 「枪械识别」段：独立识别服务（私有），产出结果供压枪等模块读取
        'recognition': ({'ApexWeaponRecognitionModule': ApexWeaponRecognitionModule}
                        if ApexWeaponRecognitionModule is not None else {}),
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
        'recognition': data.get('recognition_module'),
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
        self.recognition_module = None
        self.recoil_module = None
        self.fps_sink = FpsSink()
        self.bridge = Bridge()
        # 运行条状态槽：key -> 模块（模块经 status_slots/status_values 自注册）
        self._status_modules: dict[str, object] = {}
        # 模块 -> 运行条卡片 group_key（每张模块卡片单独显示运行点）
        self._module_groups: dict[int, str] = {}
        # group_key -> 模块对象（运行点判断用）
        self._status_module_objs: dict[int, object] = {}

        self._starting = False
        self._exiting = False
        self._last_paused: bool | None = None
        self._listeners: list = []
        # 瞄准开关：只认「按住左键」，无常开开关
        self._aim_hold = False
        self._aim_events = {'press': 0, 'release': 0, 'blocked': 0}
        # F6/F7 运行期开关：辅助瞄准 / 压枪（键位在「程序设置」页可改）
        self._aim_enabled = True
        self._recoil_enabled = True
        self._hotkeys = {'aim': 'f6', 'recoil': 'f7'}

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
        self.panel.appHotkeyChanged.connect(self._on_app_hotkey_changed)
        self.panel.themeChanged.connect(self.set_theme)
        self.panel.languageChanged.connect(self.set_language)

        self.run_bar.runClicked.connect(self._on_run_clicked)
        self.run_bar.exitClicked.connect(self.exit_program)

        self.bridge.hotkey.connect(self._on_hotkey)
        self.bridge.aimHold.connect(self._on_aim_hold)
        self.bridge.progress.connect(self._on_progress)
        self.bridge.started.connect(self._on_started)
        self.bridge.failed.connect(self._on_failed)
        self.bridge.stopped.connect(self._on_stopped)
        self.bridge.pipelineStopped.connect(self._on_pipeline_stopped)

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
            'recognition_module': self.panel.selected_module('recognition') or '',
            'recoil_module': self.panel.selected_module('recoil') or '',
            'control_module': self.panel.selected_module('control'),
            'module_params': self.panel.params,
            'hotkeys': dict(self._hotkeys),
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
        # 语言切换后板块标题（按语言解析的模块显示名）重新注册
        if self.core is not None or self.recoil_module is not None \
                or self.recognition_module is not None:
            self._register_status_slots()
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
        """运行条已无瞄准/扳机开关（状态只由模块自身注册的状态槽展示）。"""
        return

    def _apply_aim_state(self) -> None:
        """有效瞄准状态 = 按住左键 且 辅助瞄准开关（F6）开着。"""
        effective = bool(self._aim_hold and self._aim_enabled)
        module = self._aim_module()
        if module is not None:
            module.enable_auto_aim = effective
            effective = bool(module.enable_auto_aim)
        cls = self._exec_class()
        if cls is not None:
            self.panel.params.setdefault(cls.__name__, {})['enable_auto_aim'] = effective
        self._schedule_save()

    def set_shoot(self, on: bool) -> None:
        """自动扳机开关已从运行条移除：保留方法写启动参数（兼容旧调用）。"""
        module = self._aim_module()
        if module is not None:
            module.enable_auto_shoot = bool(on)
            on = bool(module.enable_auto_shoot)
        cls = self._exec_class()
        if cls is not None:
            self.panel.params.setdefault(cls.__name__, {})['enable_auto_shoot'] = bool(on)
        self._schedule_save()

    # ------------------------------------------------------------ 启动
    def _on_run_clicked(self) -> None:
        if self.core is None:
            self.start_pipeline()
        else:
            self.stop_pipeline()

    def stop_pipeline(self) -> None:
        """停止流水线（不退出程序）：拆掉各模块，运行条回到待机。"""
        if self.core is None or self._starting or self._exiting:
            return
        self.run_bar.set_state('stopping')
        threading.Thread(target=self._stop_worker, daemon=True).start()

    def _stop_worker(self) -> None:
        try:
            if self.recoil_module is not None:
                self.recoil_module.on_exit()
        except Exception as e:
            print(f'压枪模块停止失败: {e}')
        self.recoil_module = None
        try:
            if self.recognition_module is not None:
                self.recognition_module.on_exit()
        except Exception as e:
            print(f'枪械识别模块停止失败: {e}')
        self.recognition_module = None
        try:
            if self.core is not None:
                self.core.on_exit()
        except Exception as e:
            print(f'流水线停止失败: {e}')
        self.core = None
        self._status_modules = {}
        self._module_groups = {}
        self._status_module_objs = {}
        self.bridge.pipelineStopped.emit()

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
            if model_path and not os.path.isabs(model_path) and not os.path.isfile(model_path):
                model_path = paths.repo_path(model_path)  # 相对路径按仓库根解析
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

            # 枪械识别段先建（独立识别服务）：执行模块（apex 游戏模式）与
            # 压枪模块都要拿它当识别源
            stage = 'recognition'
            recognition_module = self._build_standalone_module('recognition', view_range)
            self.recognition_module = recognition_module

            stage = 'exec'
            self.bridge.progress.emit(stage, i18n.t(self.lang, 'progress_exec', name=exec_cls.__name__))
            exec_raw = dict(self._raw_config(exec_cls))
            # 压枪已独立成「压枪」段（执行模块不再内置压枪引擎，天然单引擎）
            exec_module = self._instantiate_execution_module(
                exec_cls, view_range, exec_raw, control_module,
                recognition_source=recognition_module
            )

            # 压枪段：独立模块（不在 DeadEyeCore 的执行列表里，回放线程自驱）
            stage = 'recoil'
            self.recoil_module = self._build_recoil_module(
                view_range, control_module, recognition_module)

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

    def _build_standalone_module(self, stage_id: str, view_range) -> Any | None:
        """按独立段（recognition / recoil）的选择实例化模块。"""
        cls = self.panel.class_maps.get(stage_id, {}).get(self.panel.selected_module(stage_id))
        if cls is None:
            return None
        config = cls.parse_config(self._raw_config(cls)) if issubclass(cls, ConfigurableMixin) else {}
        try:
            return cls(view_range, **config)
        except TypeError:
            return cls(**config)

    def _build_recoil_module(self, view_range, control_module,
                             recognition_module=None) -> Any | None:
        """按「压枪」段的选择实例化压枪模块；回放线程随后在 _on_started 启动。

        枪械识别段建了识别服务时传给它做识别源（识别委托给识别模块）。
        """
        cls = self.panel.class_maps.get('recoil', {}).get(self.panel.selected_module('recoil'))
        if cls is None:
            return None
        config = cls.parse_config(self._raw_config(cls)) if issubclass(cls, ConfigurableMixin) else {}
        config['mouse_controller'] = control_module
        if recognition_module is not None and self._accepts_param(cls, 'recognition_source'):
            config['recognition_source'] = recognition_module
        try:
            return cls(view_range, **config)
        except TypeError:
            return cls(**config)

    @staticmethod
    def _accepts_param(cls: type, name: str) -> bool:
        try:
            return name in inspect.signature(cls.__init__).parameters
        except (TypeError, ValueError):
            return False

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
                                      mouse_controller: Any | None = None,
                                      recognition_source: Any | None = None) -> Any:
        config = exec_cls.parse_config(raw_config) if issubclass(exec_cls, ConfigurableMixin) else {}
        if mouse_controller is not None and 'mouse_controller' not in config:
            if Controller._accepts_mouse_controller(exec_cls):
                config['mouse_controller'] = mouse_controller
        if recognition_source is not None and 'recognition_source' not in config:
            if Controller._accepts_param(exec_cls, 'recognition_source'):
                config['recognition_source'] = recognition_source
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
        # 独立段线程在流水线就绪后启动（识别/回放各自节奏，与检测帧率解耦）
        if self.recognition_module is not None:
            try:
                self.recognition_module.start()
            except Exception as e:
                print(f'枪械识别模块启动失败: {e}')
        if self.recoil_module is not None:
            try:
                self.recoil_module.start()
            except Exception as e:
                print(f'压枪模块启动失败: {e}')
        self._register_status_slots()

    def _register_status_slots(self) -> None:
        """收集各模块声明的状态槽：每个模块一个板块，板块标题=模块显示名。

        模块经 ``status_slots()`` 声明板块里的槽位（key + 标题），运行中
        按 ``status_values()`` 轮询填充；运行条只管版面分配。
        """
        self.run_bar.clear_status_groups()
        self._status_modules = {}
        self._module_groups = {}
        self._status_module_objs = {}
        modules = list(self.core.execution_modules if self.core else [])
        if self.recognition_module is not None:
            modules.append(self.recognition_module)
        if self.recoil_module is not None:
            modules.append(self.recoil_module)
        aim_module = self._aim_module()      # 帧率跟着辅助瞄准模块显示
        for module in modules:
            slots = getattr(module, 'status_slots', None)
            if not callable(slots):
                continue
            try:
                declared = slots() or []
            except Exception:
                continue
            declared = [(k, str(t)) for k, t in declared if k not in self._status_modules]
            if not declared:
                continue
            title_key = self._module_status_title(module)
            group_key = f'module_{id(module)}'
            self._module_groups[id(module)] = group_key
            self._status_module_objs[id(module)] = module
            self.run_bar.add_status_group(group_key, title_key, declared,
                                          include_fps=module is aim_module)
            for key, _ in declared:
                self._status_modules[key] = module

    def _module_status_title(self, module: Any) -> str:
        """板块标题：本地扩展的模块显示名（按当前语言），公开示例回退 i18n 通用键。

        标题在注册时解析为文本；语言切换时 set_language 会重新注册板块。
        """
        cls_name = type(module).__name__
        names = (local_ext.attr('MODULE_NAMES', {}) or {}).get(cls_name) or {}
        text = names.get(self.lang) or names.get('zh') or names.get('en')
        if text:
            return text
        fallback = {'SimplePidAimModule': 'auto_aim', 'AdvancedAutoAimingModule': 'auto_aim'}
        return fallback.get(cls_name, 'module')

    def _on_failed(self, stage_id: str, message: str) -> None:
        self._starting = False
        self.core = None
        self.panel.set_stage_state(stage_id, 'error')
        self.run_bar.set_state('failed')
        self.run_bar.set_detail(i18n.t(self.lang, 'err_start_failed', error=message))

    # ------------------------------------------------------------ 运行 / 停止
    def toggle_pause(self) -> None:
        """全局流水线暂停已移除：运行期开关只在各模块里（F6 辅助瞄准 / F7 压枪）。"""
        return

    def _refresh_run_state(self) -> None:
        if self.core is None:
            self.run_bar.set_state('idle')
        else:
            self.run_bar.set_state('running')

    def _poll_fps(self) -> None:
        # 各模块状态槽（4Hz 跟 FPS 一起刷）：模块自己产出显示内容
        hidden_cache: dict[int, set] = {}
        for key, module in self._status_modules.items():
            try:
                values = module.status_values()
                text = str(values.get(key, '') or '')
            except Exception:
                text = ''
            self.run_bar.set_status(key, text)
            # 模块说这把枪没有充能这类特殊状态 → 槽位直接不显示（不摆空项）
            mid = id(module)
            if mid not in hidden_cache:
                hidden_fn = getattr(module, 'status_hidden', None)
                try:
                    hidden_cache[mid] = set(hidden_fn()) if callable(hidden_fn) else set()
                except Exception:
                    hidden_cache[mid] = set()
            self.run_bar.set_slot_visible(key, key not in hidden_cache[mid])
        # 每张模块卡片单独亮运行点：辅瞄 = 流水线在跑且 F6 开；
        # 独立段（识别/压枪）= 模块自己的 is_running()；其余 = 流水线在跑
        aim_module = self._aim_module()
        for mid, group_key in self._module_groups.items():
            module = self._status_module_objs.get(mid)
            if aim_module is not None and mid == id(aim_module):
                running = self.core is not None and self._aim_enabled
            elif module is not None and callable(getattr(module, 'is_running', None)):
                running = bool(module.is_running())
            elif self.recoil_module is not None and mid == id(self.recoil_module):
                running = self._recoil_thread_running()
            else:
                running = self.core is not None
            self.run_bar.set_group_running(group_key, running)
        if self.core is None:
            self.run_bar.set_fps('0')
            return
        self.run_bar.set_fps(self.fps_sink.value)

    def _recoil_thread_running(self) -> bool:
        """压枪回放线程是否在跑（引擎自驱；取不到属性时退回 F7 开关状态）。"""
        engine = getattr(self.recoil_module, '_recoil', None)
        if engine is not None and hasattr(engine, 'running'):
            return bool(engine.running)
        return self._recoil_enabled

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
        """F6 = 辅助瞄准 开/关，F7 = 压枪 开/关（键位在「程序设置」页可改）。"""
        if self._key_matches(key, self._hotkeys.get('aim', 'f6')):
            self.set_aim_enabled(not self._aim_enabled)
        elif self._key_matches(key, self._hotkeys.get('recoil', 'f7')):
            self.set_recoil_enabled(not self._recoil_enabled)

    @staticmethod
    def _key_matches(key, name: str) -> bool:
        if not name:
            return False
        if isinstance(key, keyboard.Key):
            return key.name == name
        if isinstance(key, keyboard.KeyCode):
            return (key.char or '').lower() == name
        return False

    def apply_loaded_hotkeys(self, hotkeys) -> None:
        """启动时从设置回填键位（页面按钮显示与实际热键一致）。"""
        if not isinstance(hotkeys, dict):
            return
        for action in ('aim', 'recoil'):
            name = str(hotkeys.get(action, '')).strip().lower()
            if name:
                self._hotkeys[action] = name
                self.panel.set_app_hotkey(action, name)

    def _on_app_hotkey_changed(self, action: str, name: str) -> None:
        self._hotkeys[action] = name
        self._schedule_save()

    def set_aim_enabled(self, on: bool) -> None:
        """F6 运行期开关：关掉后按住左键也不辅助瞄准。"""
        self._aim_enabled = bool(on)
        module = self._aim_module()
        if module is not None:
            module.aim_switch_on = self._aim_enabled   # 卡片「辅助状态」槽显示
        self._apply_aim_state()
        print(f'辅助瞄准: {"开启" if on else "暂停"}')

    def set_recoil_enabled(self, on: bool) -> None:
        """F7 运行期开关：热启停压枪回放线程。"""
        self._recoil_enabled = bool(on)
        module = self.recoil_module
        if module is not None and hasattr(module, 'set_enabled'):
            try:
                module.set_enabled(self._recoil_enabled)
            except Exception as e:
                print(f'压枪开关失败: {e}')
        print(f'压枪: {"开启" if on else "暂停"}')

    def _on_click(self, x: int, y: int, button, pressed: bool) -> None:
        if button == mouse.Button.left:
            self.bridge.aimHold.emit(bool(pressed), int(x), int(y))

    def _on_hotkey(self, name: str) -> None:
        if self._typing_in_field():
            return  # 在输入框里打字不该触发全局热键
        if name == 'pause':
            self.toggle_pause()

    def _on_aim_hold(self, pressed: bool, x: int, y: int) -> None:
        if self.core is None:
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
        self._status_modules = {}
        self._status_module_objs = {}
        try:
            self.run_bar.clear_status_groups()
        except Exception:
            pass
        try:
            if self.recoil_module is not None:
                self.recoil_module.on_exit()
        except Exception:
            pass
        self.recoil_module = None
        try:
            if self.recognition_module is not None:
                self.recognition_module.on_exit()
        except Exception:
            pass
        self.recognition_module = None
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

    def _on_pipeline_stopped(self) -> None:
        """流水线手动停止：界面回到待机（程序不退出）。"""
        self.flush_settings()
        self.panel.set_all_states('idle')
        try:
            self.run_bar.clear_status_groups()
        except Exception:
            pass
        self._refresh_run_state()

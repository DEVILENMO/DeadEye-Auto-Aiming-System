# coding: utf-8
"""左栏模块可见性（由代码决定）与「控制」段（鼠标控制模块）的测试。

覆盖两件事：

1. 左栏各流水线段的显示由代码决定，用户没有任何隐藏入口
   （眼睛按钮 / 模块菜单已移除）。
2. 鼠标控制模块作为第 5 个流水线段存在，并在启动时注入给执行模块。

设置文件指向假盘由 tests/conftest.py 负责（早于本模块 import）。
"""
import pytest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from deadeye.base.modules import ExecutionModule, MouseControlModule  # noqa: E402
from deadeye.execution_module.simple_pid_aim import SimplePidAimModule  # noqa: E402
from deadeye.ui import i18n  # noqa: E402
from deadeye.ui.controller import build_module_maps  # noqa: E402
from deadeye.ui.main_window import MainWindow  # noqa: E402


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def window(app):
    win = MainWindow({}, start_listeners=False)
    yield win
    win.deleteLater()


# ------------------------------------------------------------ 左栏可见性（代码决定）

def test_all_stages_visible_by_default(window):
    panel = window.panel
    for stage_id, *_ in i18n.STAGES:
        item = panel._nav_items[stage_id]
        assert not item.isHidden()
    assert not panel._nav_items['app'].isHidden()


def test_no_user_visibility_controls_exist(window):
    """用户没有任何隐藏入口：NavItem 无眼睛、面板无模块菜单。"""
    panel = window.panel
    for item in panel._nav_items.values():
        assert not hasattr(item, 'eye')
    assert not hasattr(panel, '_modules_button')
    assert not hasattr(panel, 'set_stage_visible')
    assert not hasattr(panel, 'hidden_stages')


def test_settings_payload_has_no_hidden_stages(window):
    payload = window.controller.settings_payload()
    assert 'hidden_stages' not in payload
    assert 'hotkeys' in payload


def test_stale_hidden_stages_in_settings_are_ignored(app):
    """旧设置文件里残留的 hidden_stages 不再影响界面。"""
    win = MainWindow({'hidden_stages': ['detect', 'control']}, start_listeners=False)
    try:
        for stage_id, *_ in i18n.STAGES:
            assert not win.panel._nav_items[stage_id].isHidden()
    finally:
        win.deleteLater()


def test_stage_indexes_are_sequential(window):
    panel = window.panel
    expected = 0
    for stage_id, *_ in i18n.STAGES:
        expected += 1
        assert panel._nav_items[stage_id].index_label.text() == str(expected)


# ------------------------------------------------------------ 「控制」段

def test_control_stage_is_discovered():
    class_maps, selected = build_module_maps({})
    assert 'control' in class_maps
    assert class_maps['control'], '控制段没有发现任何鼠标控制模块'
    assert selected['control'] in class_maps['control']
    for cls in class_maps['control'].values():
        assert issubclass(cls, MouseControlModule)


def test_control_module_is_configurable():
    """控制段至少要有占位模块；本机装了驱动模块时它必须带可配置项。"""
    class_maps, _ = build_module_maps({})
    assert class_maps['control'], '控制段没有任何模块'
    for name, cls in class_maps['control'].items():
        if name == 'SimpleMouseController':
            continue          # 占位实现本来就没有参数
        assert hasattr(cls, 'get_config_spec') and cls.get_config_spec(), \
            f'{name} 没有可配置项'


def test_exec_module_receives_injected_mouse_controller(window):
    controller = window.controller
    marker = object()
    module = controller._instantiate_execution_module(
        SimplePidAimModule, (640, 640), {}, marker
    )
    try:
        assert module.mouse_controller is marker
    finally:
        module.mouse_controller = None


def test_exec_module_without_mouse_controller_param_is_not_injected(window):
    class PlainExec(ExecutionModule):
        def __init__(self, view_range):
            self.view_range = view_range

        def update_targets(self, image, target_list):
            pass

    assert window.controller._accepts_mouse_controller(PlainExec) is False
    module = window.controller._instantiate_execution_module(
        PlainExec, (640, 640), {}, object()
    )
    assert module.view_range == (640, 640)


def test_control_stage_still_builds_the_mouse_controller(window):
    """控制段照常构建：流水线依然拿到鼠标控制模块。"""
    controller = window.controller
    module = controller._build_control_module()
    try:
        assert module is not None
        assert isinstance(module, MouseControlModule)
    finally:
        release = getattr(module, 'on_exit', None)
        if release is not None:
            release()


# ------------------------------------------------------------ 瞄准开关的判定链

class _FakeAimModule:
    def __init__(self):
        self.enable_auto_aim = False


class _FakeCore:
    def __init__(self):
        self.execution_modules = [_FakeAimModule()]
        self.if_paused = False


def test_aim_follows_mouse_hold_only(window):
    """瞄准状态只跟「按住左键」走，无常开开关，松开即停。"""
    controller = window.controller
    controller.core = _FakeCore()
    module = controller._aim_module()
    assert module is not None
    try:
        controller._aim_hold = True
        controller._apply_aim_state()
        assert module.enable_auto_aim is True

        controller._aim_hold = False
        controller._apply_aim_state()
        assert module.enable_auto_aim is False, '松开左键即停止瞄准'
    finally:
        controller.core = None


def test_click_on_our_own_ui_is_counted_as_blocked(window, monkeypatch):
    """落在我们界面上的点击要被记成 blocked，而不是默默吞掉。"""
    from pynput import mouse as pyn_mouse

    import deadeye.ui.controller as ctrl

    controller = window.controller
    controller.core = _FakeCore()
    before = dict(controller._aim_events)
    window.show()   # _point_in_window 只在窗口可见时才做命中测试
    # 命中测试：假装这个点最顶层的窗口就是我们自己
    monkeypatch.setattr(ctrl, 'topmost_window_at',
                        lambda x, y: int(controller._window().winId()))
    try:
        controller._on_click(100, 100, pyn_mouse.Button.left, True)
        assert controller._aim_events['blocked'] == before['blocked'] + 1
        assert controller._aim_events['press'] == before['press']
        module = controller._aim_module()
        assert module is None or module.enable_auto_aim is False
    finally:
        controller.core = None


def test_aim_press_outside_our_window_turns_aim_on(window, monkeypatch):
    """落在游戏上的点击（最顶层不是我们的窗口）必须能打开瞄准开关。"""
    from pynput import mouse as pyn_mouse

    import deadeye.ui.controller as ctrl

    controller = window.controller
    controller.core = _FakeCore()
    # 命中测试：假装这个点最顶层的是游戏窗口（别的句柄）
    monkeypatch.setattr(ctrl, 'topmost_window_at', lambda x, y: 999999)
    try:
        controller._on_click(100, 100, pyn_mouse.Button.left, True)
        assert controller._aim_events['press'] >= 1
        module = controller._aim_module()
        assert module is None or module.enable_auto_aim is True
        controller._on_click(100, 100, pyn_mouse.Button.left, False)
        assert module is None or module.enable_auto_aim is False
    finally:
        controller.core = None


def test_game_click_reaches_the_running_execution_module(window, monkeypatch):
    """完整链路：游戏里的左键 → 瞄准开关 → 运行中的执行模块 enable_auto_aim。

    这正是「按了左键却毫无反应」的那条链：旧实现按几何矩形判「点在界面上」，
    玩家在屏幕中心开枪被判成点界面自己，开关永远打不开。
    """
    from pynput import mouse as pyn_mouse

    import deadeye.ui.controller as ctrl
    from deadeye.execution_module.simple_pid_aim import SimplePidAimModule

    module = SimplePidAimModule((640, 640))
    controller = window.controller
    controller.core = _FakeCore()
    controller.core.execution_modules = [module]
    monkeypatch.setattr(ctrl, 'topmost_window_at', lambda x, y: 999999)  # 游戏在前
    try:
        assert module.enable_auto_aim is False

        controller._on_click(100, 100, pyn_mouse.Button.left, True)
        assert module.enable_auto_aim is True

        controller._on_click(100, 100, pyn_mouse.Button.left, False)
        assert module.enable_auto_aim is False
    finally:
        controller.core = None
        module.mouse_controller = None

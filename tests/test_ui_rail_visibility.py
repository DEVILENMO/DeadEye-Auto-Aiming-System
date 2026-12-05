# coding: utf-8
"""左栏模块可见性与「控制」段（鼠标控制模块）的测试。

覆盖两件事：

1. 任何模块都能选择是否显示在左栏；隐藏只影响界面，流水线照常工作。
2. 鼠标控制模块作为第 5 个流水线段存在，并在启动时注入给执行模块。

设置文件指向假盘由 tests/conftest.py 负责（早于本模块 import）。
"""
import pytest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from deadeye.base.modules import ExecutionModule, MouseControlModule  # noqa: E402
from deadeye.execution_module.simple_pid_aim import SimplePidAimModule  # noqa: E402
from deadeye.ui import i18n  # noqa: E402
from deadeye.ui.controller import build_module_maps, load_visibility  # noqa: E402
from deadeye.ui.main_window import MainWindow  # noqa: E402


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def window(app):
    win = MainWindow({}, start_listeners=False)
    yield win
    win.deleteLater()


# ------------------------------------------------------------ 左栏可见性

def test_all_stages_visible_by_default(window):
    panel = window.panel
    assert panel.visible_stages() == [sid for sid, *_ in i18n.STAGES]
    assert panel.hidden_stages() == []
    for item in panel._nav_items.values():
        assert not item.isHidden()


def test_hide_removes_from_rail_but_keeps_pipeline_working(window):
    """隐藏只影响左栏：表单还在、参数还在、流水线照常。"""
    panel = window.panel
    assert panel.set_stage_visible('tracking', False) is True

    assert panel.stage_visible('tracking') is False
    assert panel._nav_items['tracking'].isHidden() is True
    assert 'tracking' in panel.hidden_stages()
    assert 'tracking' not in panel.visible_stages()

    # 界面层没被拆掉：表单还在，参数照样能改
    assert 'tracking' in panel._forms
    form = panel._forms['tracking']
    form.set_value('max_missed_frames', 7, emit=True)
    assert panel.params['DeadEyeCore']['max_missed_frames'] == 7


def test_hiding_current_stage_falls_back_to_a_visible_one(window):
    panel = window.panel
    panel.set_stage('detect')
    assert panel.set_stage_visible('detect', False) is True
    assert panel.current_stage() != 'detect'
    assert panel.stage_visible(panel.current_stage()) is True


def test_cannot_hide_the_last_visible_stage(window):
    panel = window.panel
    for stage in ('detect', 'tracking', 'exec', 'control'):
        panel.set_stage_visible(stage, False)
    assert panel.visible_stages() == ['input']

    # 最后一个可见项不允许隐藏
    assert panel.set_stage_visible('input', False) is False
    assert panel.stage_visible('input') is True
    assert panel._nav_items['input'].isHidden() is False


def test_eye_button_toggles_visibility(window):
    panel = window.panel
    item = panel._nav_items['exec']
    assert item.visible_in_rail() is True

    item.eye.setChecked(False)          # 等价于用户点了眼睛
    assert panel.stage_visible('exec') is False
    assert item.isHidden() is True

    item.eye.setChecked(True)
    assert panel.stage_visible('exec') is True
    assert item.isHidden() is False


def test_modules_menu_restores_a_hidden_stage(window):
    panel = window.panel
    panel.set_stage_visible('control', False)
    assert panel.stage_visible('control') is False

    action = panel._module_actions['control']
    assert action.isCheckable() is True
    assert action.isChecked() is False

    action.setChecked(True)             # 菜单里重新勾选
    assert panel.stage_visible('control') is True
    assert panel._nav_items['control'].isHidden() is False


def test_visibility_is_persisted_and_restored(window):
    controller = window.controller
    controller.panel.set_stage_visible('exec', False)

    payload = controller.settings_payload()
    assert payload['hidden_stages'] == ['exec']

    restored = load_visibility(payload)
    assert restored['exec'] is False
    assert restored['input'] is True
    assert set(restored) == {sid for sid, *_ in i18n.STAGES}


def test_restored_visibility_applies_at_startup(app):
    win = MainWindow({'hidden_stages': ['detect', 'control']}, start_listeners=False)
    try:
        assert win.panel.hidden_stages() == ['detect', 'control']
        assert win.panel.visible_stages() == ['input', 'tracking', 'exec']
        assert win.panel._nav_items['detect'].isHidden() is True
        assert win.panel._nav_items['control'].isHidden() is True
    finally:
        win.deleteLater()


def test_hidden_stage_index_is_renumbered(window):
    panel = window.panel
    panel.set_stage_visible('detect', False)
    assert panel._nav_items['input'].index_label.text() == '1'
    assert panel._nav_items['tracking'].index_label.text() == '2'
    assert panel._nav_items['exec'].index_label.text() == '3'
    assert panel._nav_items['control'].index_label.text() == '4'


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


def test_hidden_control_stage_still_builds_the_mouse_controller(window):
    """隐藏只影响界面：控制段隐藏时，流水线依然拿到鼠标控制模块。"""
    controller = window.controller
    controller.panel.set_stage_visible('control', False)
    module = controller._build_control_module()
    try:
        assert module is not None
        assert isinstance(module, MouseControlModule)
    finally:
        release = getattr(module, 'on_exit', None)
        if release is not None:
            release()


# ------------------------------------------------------------ 瞄准开关的判定链

class _FakeCore:
    def __init__(self):
        self.execution_modules = []
        self.if_paused = False


def test_aim_switch_is_or_of_runbar_switch_and_mouse_hold(window):
    """常开开关与「按住左键」取或：玩家松一次左键不该把手动打开的开关顶掉。"""
    controller = window.controller
    controller.core = _FakeCore()
    try:
        controller.set_aim(True)                 # 运行条开关打开（常开）
        assert window.run_bar._aim is True

        # 游戏里的一次点击：按下 → 抬起
        controller._aim_hold = True
        controller._apply_aim_state()
        assert window.run_bar._aim is True
        controller._aim_hold = False
        controller._apply_aim_state()
        assert window.run_bar._aim is True, '松开左键不该关掉手动打开的常开开关'

        controller.set_aim(False)                # 手动关掉
        assert window.run_bar._aim is False
    finally:
        controller.core = None


def test_aim_hold_toggles_when_no_switch(window):
    controller = window.controller
    controller.core = _FakeCore()
    try:
        controller.set_aim(False)
        controller._aim_hold = True
        controller._apply_aim_state()
        assert window.run_bar._aim is True
        controller._aim_hold = False
        controller._apply_aim_state()
        assert window.run_bar._aim is False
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
        assert window.run_bar._aim is False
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
        controller.set_aim(False)
        controller._on_click(100, 100, pyn_mouse.Button.left, True)
        assert controller._aim_events['press'] >= 1
        assert window.run_bar._aim is True
        controller._on_click(100, 100, pyn_mouse.Button.left, False)
        assert window.run_bar._aim is False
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
        controller.set_aim(False)
        assert module.enable_auto_aim is False

        controller._on_click(100, 100, pyn_mouse.Button.left, True)
        assert module.enable_auto_aim is True

        controller._on_click(100, 100, pyn_mouse.Button.left, False)
        assert module.enable_auto_aim is False
    finally:
        controller.core = None
        module.mouse_controller = None

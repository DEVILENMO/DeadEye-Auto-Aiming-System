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
from deadeye.execution_module.auto_aim import DeadEyeAutoAimingModule  # noqa: E402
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
    class_maps, _ = build_module_maps({})
    configurable = [
        cls for cls in class_maps['control'].values()
        if hasattr(cls, 'get_config_spec') and cls.get_config_spec()
    ]
    assert configurable, '控制段的模块没有可配置项'


def test_exec_module_receives_injected_mouse_controller(window):
    controller = window.controller
    marker = object()
    module = controller._instantiate_execution_module(
        DeadEyeAutoAimingModule, (640, 640), {}, marker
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

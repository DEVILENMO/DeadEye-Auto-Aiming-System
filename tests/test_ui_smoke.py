# coding: utf-8
"""界面冒烟测试：无头构造主窗口，验证导航 / 表单 / 运行条 / 语言切换。

设置文件指向假盘由 tests/conftest.py 负责（早于本模块 import）。
"""
import pytest  # noqa: E402
from PySide6.QtWidgets import QApplication, QLabel  # noqa: E402

from deadeye.execution_module.auto_aim import DeadEyeAutoAimingModule  # noqa: E402
from deadeye.ui import i18n  # noqa: E402
from deadeye.ui.main_window import MainWindow  # noqa: E402


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def window(app):
    win = MainWindow({}, start_listeners=False)
    yield win
    win.deleteLater()


def test_window_builds_five_stages(window):
    panel = window.panel
    assert [panel._nav_items[s].stage_id() for s in ('input', 'detect', 'tracking', 'exec', 'control')] == \
        ['input', 'detect', 'tracking', 'exec', 'control']
    assert panel.current_stage() == 'input'
    # 流水线顺序 = 数据流顺序
    assert [sid for sid, *_ in i18n.STAGES] == ['input', 'detect', 'tracking', 'exec', 'control']


def test_stage_switch_shows_only_that_form(window):
    panel = window.panel
    for stage in ('detect', 'tracking', 'exec', 'control', 'input'):
        panel.set_stage(stage)
        shown = [s for s, form in panel._forms.items() if not form.isHidden()]
        assert shown == [stage]


def test_param_change_and_reset(window):
    panel = window.panel
    panel.set_stage('exec')
    form = panel._forms['exec']
    default_kp = next(f.default for f in DeadEyeAutoAimingModule.get_config_spec() if f.key == 'k_p')
    assert form.modified_count() == 0

    form.set_value('k_p', 0.5, emit=True)
    assert form.modified_count() == 1
    assert panel.params['DeadEyeAutoAimingModule']['k_p'] == 0.5

    form.reset_all()
    assert form.modified_count() == 0
    assert panel.params['DeadEyeAutoAimingModule']['k_p'] == default_kp


def test_hidden_switch_fields_are_not_in_form(window):
    form = window.panel._forms['exec']
    keys = set(form.values().keys())
    assert 'enable_auto_aim' not in keys
    assert 'enable_auto_shoot' not in keys
    # 但它们仍作为启动初始值存在
    assert {'enable_auto_aim', 'enable_auto_shoot'} <= set(i18n.FIELD_META['DeadEyeAutoAimingModule'])


def test_switches_write_startup_values(window):
    controller = window.controller
    controller.set_aim(True)
    assert controller.panel.params['DeadEyeAutoAimingModule']['enable_auto_aim'] is True
    assert window.run_bar._aim is True
    controller.set_aim(False)


def test_module_switch_rebuilds_form(window):
    panel = window.panel
    panel.set_stage('detect')
    before = panel._forms['detect']
    panel.set_module('detect', 'AimLabColorDetector')
    after = panel._forms['detect']
    assert after is not before
    assert 'hue_tolerance' in after.values()
    panel.set_module('detect', 'YoloDetector')


def test_language_switch_rebuilds_texts(window):
    window.controller.set_language('en')
    assert window.windowTitle() == i18n.t('en', 'title')
    assert window.panel._stage_title.text() == 'Input'
    window.controller.set_language('zh')
    assert window.panel._stage_title.text() == '输入'


def test_invalid_model_path_blocks_start(window):
    """YOLO 检测器没有有效模型路径时，直接判失败，不进工作线程。"""
    panel = window.panel
    panel.set_module('detect', 'YoloDetector')
    panel.params.setdefault('YoloDetector', {})['model_path'] = ''
    window.controller.start_pipeline()
    assert window.run_bar.state() == 'failed'
    assert window.controller.core is None
    assert window.controller._starting is False
    assert panel._nav_items['detect'].dot.state() == 'error'


def test_run_bar_states(window):
    bar = window.run_bar
    lang = window.controller.lang
    bar.set_state('running')
    assert bar._run_button.text() == i18n.t(lang, 'btn_pause')
    bar.set_state('paused')
    assert bar._run_button.text() == i18n.t(lang, 'btn_continue')
    bar.set_state('idle')
    assert bar._run_button.text() == i18n.t(lang, 'btn_start')
    # 未运行时开关可编辑（启动初始值），启动过程中才禁用
    assert bar._aim_row['switch'].isEnabled()
    bar.set_state('starting')
    assert not bar._aim_row['switch'].isEnabled()
    bar.set_state('idle')


def test_mode_switch_hides_irrelevant_params_without_losing_values(window):
    panel = window.panel
    panel.set_stage('exec')
    form = panel._forms['exec']
    form.set_value('k_p', 0.5, emit=True)
    assert not form._rows['k_p'].isHidden()
    assert form._rows['assist_pull'].isHidden()          # 默认 lock
    assert form._group_titles['assist'].isHidden()

    form.set_value('aim_mode', 'assist', emit=True)
    assert form._rows['k_p'].isHidden()
    assert not form._rows['assist_pull'].isHidden()
    assert form._group_titles['pid'].isHidden()
    assert not form._group_titles['assist'].isHidden()
    # 隐藏行的值仍在：切模式不能丢已调的 PID 值
    assert form.values()['k_p'] == 0.5
    assert panel.params['DeadEyeAutoAimingModule']['k_p'] == 0.5
    # 「已修改」只数可见行：此时只有 aim_mode 一项
    assert form.modified_count() == 1

    form.set_value('aim_mode', 'lock', emit=True)
    assert not form._rows['k_p'].isHidden()
    assert form.values()['k_p'] == 0.5
    assert form.modified_count() == 1                    # 只剩 k_p
    form.reset_all()


def test_choice_row_shows_localized_labels(window):
    window.controller.set_language('zh')
    window.panel.set_stage('exec')
    form = window.panel._forms['exec']
    combo = form._rows['aim_mode']._combo
    assert [combo.itemText(i) for i in range(combo.count())] == ['死锁模式', '辅助吸附']
    assert form.values()['aim_mode'] == 'lock'

    window.controller.set_language('en')
    combo_en = window.panel._forms['exec']._rows['aim_mode']._combo
    assert [combo_en.itemText(i) for i in range(combo_en.count())] == ['Lock mode', 'Aim assist']
    window.controller.set_language('zh')


def test_exec_form_shows_live_note_and_keeps_switch_note(window):
    window.panel.set_stage('exec')
    form = window.panel._forms['exec']
    labels = [w.text() for w in form.findChildren(QLabel)]
    assert i18n.t(window.controller.lang, 'params_live_note') in labels
    assert i18n.t(window.controller.lang, 'exec_switch_note') in labels


def test_mode_hot_switch_reaches_running_module(window):
    import types
    controller = window.controller
    module = DeadEyeAutoAimingModule((640, 640), enable_auto_aim=False, enable_auto_shoot=False)
    controller.core = types.SimpleNamespace(execution_modules=[module], if_paused=False)
    window.panel.set_stage('exec')
    form = window.panel._forms['exec']
    try:
        form.set_value('aim_mode', 'assist', emit=True)
        assert module.aim_mode == 'assist'
        form.set_value('aim_mode', 'lock', emit=True)
        assert module.aim_mode == 'lock'
    finally:
        controller.core = None
        form.reset_all()

# coding: utf-8
"""界面冒烟测试：无头构造主窗口，验证导航 / 表单 / 运行条 / 语言切换。

设置文件指向假盘由 tests/conftest.py 负责（早于本模块 import）。
"""
import pytest  # noqa: E402
from PySide6.QtWidgets import QApplication, QLabel  # noqa: E402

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


def _exec_module(window):
    """当前「执行」段选中的模块类与类名。

    公开仓库默认是「基础 PID 辅助瞄准」示例；本机装了本地扩展时是
    「高级自动瞄准模块」。测试按实际选中的那个走，两边都能跑。
    """
    panel = window.panel
    name = panel.selected_module('exec')
    return panel.class_maps['exec'][name], name


def _advanced_module_class():
    """本机的「高级自动瞄准模块」类；公开仓库里没有 → 返回 None。"""
    from deadeye.ui.controller import build_module_maps
    class_maps, _ = build_module_maps({})
    return class_maps.get('exec', {}).get('AdvancedAutoAimingModule')


requires_advanced = pytest.mark.skipif(
    _advanced_module_class() is None,
    reason='只有装了本地扩展模块（本机）才有「高级自动瞄准模块」',
)


def test_window_builds_stages(window):
    panel = window.panel
    assert [panel._nav_items[s].stage_id() for s in ('input', 'detect', 'tracking', 'exec', 'control')] == \
        ['input', 'detect', 'tracking', 'exec', 'control']
    assert panel.current_stage() == 'input'
    # 流水线顺序 = 数据流顺序（压枪段在执行与控制之间，私有环境才有）
    assert [sid for sid, *_ in i18n.STAGES] in (
        ['input', 'detect', 'tracking', 'exec', 'control'],
        ['input', 'detect', 'tracking', 'exec', 'recoil', 'control'],
    )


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
    exec_cls, exec_name = _exec_module(window)
    default_kp = next(f.default for f in exec_cls.get_config_spec() if f.key == 'k_p')
    assert form.modified_count() == 0

    form.set_value('k_p', 0.5, emit=True)
    assert form.modified_count() == 1
    assert panel.params[exec_name]['k_p'] == 0.5

    form.reset_all()
    assert form.modified_count() == 0
    assert panel.params[exec_name]['k_p'] == default_kp


def test_hidden_switch_fields_are_not_in_form(window):
    form = window.panel._forms['exec']
    _exec_cls, exec_name = _exec_module(window)
    keys = set(form.values().keys())
    assert 'enable_auto_aim' not in keys
    assert 'enable_auto_shoot' not in keys
    # 但它们仍作为启动初始值存在
    assert {'enable_auto_aim', 'enable_auto_shoot'} <= set(i18n.FIELD_META[exec_name])


def test_switches_write_startup_values(window):
    controller = window.controller
    _exec_cls, exec_name = _exec_module(window)
    # 瞄准无常开开关：只随左键按住状态走
    controller._aim_hold = True
    controller._apply_aim_state()
    assert controller.panel.params[exec_name]['enable_auto_aim'] is True
    assert window.run_bar._aim is True
    controller._aim_hold = False
    controller._apply_aim_state()
    assert controller.panel.params[exec_name]['enable_auto_aim'] is False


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
    # 瞄准开关是指示灯（始终不可交互）；扳机开关在可运行态可编辑
    assert not bar._aim_row['switch'].isEnabled()
    assert bar._shoot_row['switch'].isEnabled()
    bar.set_state('starting')
    assert not bar._shoot_row['switch'].isEnabled()
    bar.set_state('idle')


@requires_advanced
def test_mode_switch_hides_irrelevant_params_without_losing_values(window):
    panel = window.panel
    panel.set_stage('exec')
    form = panel._forms['exec']
    _exec_cls, exec_name = _exec_module(window)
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
    assert panel.params[exec_name]['k_p'] == 0.5
    # 「已修改」只数可见行：此时只有 aim_mode 一项
    assert form.modified_count() == 1

    form.set_value('aim_mode', 'lock', emit=True)
    assert not form._rows['k_p'].isHidden()
    assert form.values()['k_p'] == 0.5
    assert form.modified_count() == 1                    # 只剩 k_p
    form.reset_all()


@requires_advanced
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
    assert i18n.t(window.controller.lang, 'exec_switch_note') in labels
    # 「模式下拉实时生效」这条提示只在该执行模块带模式切换时才出现
    exec_cls, _exec_name = _exec_module(window)
    has_modes = any((exec_cls.__name__, f.key) in i18n.FIELD_VISIBILITY
                    for f in exec_cls.get_config_spec())
    if has_modes:
        assert i18n.t(window.controller.lang, 'params_live_note') in labels


@requires_advanced
def test_mode_hot_switch_reaches_running_module(window):
    import types
    controller = window.controller
    module = _advanced_module_class()((640, 640), enable_auto_aim=False, enable_auto_shoot=False)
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


def test_label_profile_switches_with_model(window):
    """换模型 → 自动载入该模型的标签档案；改标签 → 写回当前模型档案。"""
    panel = window.panel
    panel.set_stage('detect')
    panel.set_module('detect', 'YoloDetector')
    form = panel._forms['detect']
    panel.params.setdefault('YoloDetector', {})['model_labels'] = {
        'a320': {'names': '敌人,队友', 'track': '0'},
        'b320': {'names': '甲,乙,丙', 'track': '0,2'},
    }

    form.set_value('model_path', 'weights/b320.onnx', emit=True)
    params = panel.params['YoloDetector']
    assert params['label_names'] == '甲,乙,丙'
    assert params['label_track'] == '0,2'

    # 改标签 → 写回当前模型（b320）的档案，不动别的模型
    form.set_value('label_names', '甲,乙,丙,丁', emit=True)
    assert params['model_labels']['b320']['names'] == '甲,乙,丙,丁'
    assert params['model_labels']['b320']['track'] == '0,2'
    assert params['model_labels']['a320'] == {'names': '敌人,队友', 'track': '0'}

    # 切回 a320 → 载入 a320 的档案
    form.set_value('model_path', 'weights/a320.onnx', emit=True)
    assert params['label_names'] == '敌人,队友'
    assert params['label_track'] == '0'


def test_model_labels_field_is_hidden_but_kept(window):
    """档案字典不进参数表（没有可编辑控件），但值仍然留在配置里。"""
    panel = window.panel
    panel.set_stage('detect')
    panel.set_module('detect', 'YoloDetector')
    form = panel._forms['detect']
    assert 'model_labels' not in form.values()
    assert 'label_names' in form.values()
    assert 'label_track' in form.values()
    assert ('YoloDetector', 'model_labels') in i18n.HIDDEN_FIELDS

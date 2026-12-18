# coding: utf-8
"""界面冒烟测试：无头构造主窗口，验证导航 / 表单 / 运行条 / 语言切换。

设置文件指向假盘由 tests/conftest.py 负责（早于本模块 import）。
"""
import pytest  # noqa: E402
from PySide6.QtCore import QCoreApplication, QEvent  # noqa: E402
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
    win.controller._fps_timer.stop()
    win.controller._save_timer.stop()
    app.removeEventFilter(win.controller)
    win.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    app.processEvents()


def _exec_module(window):
    """当前「执行」段选中的模块类与类名。

    公开仓库默认是「基础 PID 辅助瞄准」示例；本机装了本地扩展时是
    「高级自动瞄准模块」。测试按实际选中的那个走，两边都能跑。
    """
    panel = window.panel
    name = panel.selected_module('exec')
    return panel.class_maps['exec'][name], name


def _expand_advanced(form):
    """展开「高级设置」折叠栏（k_p 等深度参数收在里面）。没有该栏则忽略。"""
    toggle = form._group_titles.get('advanced')
    if toggle is not None:
        toggle.setChecked(True)


def test_window_builds_stages(window):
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
    exec_cls, exec_name = _exec_module(window)
    _expand_advanced(form)                               # k_p 在高级折叠栏里
    key = 'assist_strength' if form.values().get('aim_mode') == 'assist' else 'k_p'
    default_val = next(f.default for f in exec_cls.get_config_spec() if f.key == key)
    assert form.modified_count() == 0

    form.set_value(key, 0.5, emit=True)
    assert form.modified_count() == 1
    assert panel.params[exec_name][key] == 0.5

    form.reset_all()
    assert form.modified_count() == 0
    assert panel.params[exec_name][key] == default_val


def test_hidden_switch_fields_are_not_in_form(window):
    form = window.panel._forms['exec']
    _exec_cls, exec_name = _exec_module(window)
    keys = set(form.values().keys())
    # 瞄准与扳机开关都是运行时状态（按住左键 + F6 实时算），不进表单
    assert 'enable_auto_aim' not in keys
    assert 'enable_auto_shoot' not in keys
    # 但它们仍作为启动初始值存在
    assert {'enable_auto_aim', 'enable_auto_shoot'} <= set(i18n.FIELD_META[exec_name])


def test_switches_write_startup_values(window):
    controller = window.controller
    _exec_cls, exec_name = _exec_module(window)
    # 瞄准只随左键按住状态走（运行条已无瞄准/扳机开关指示）
    controller._aim_hold = True
    controller._apply_aim_state()
    assert controller.panel.params[exec_name]['enable_auto_aim'] is True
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
    # 全局暂停已移除：running/paused 按钮都是「停止」
    bar.set_state('running')
    assert bar._run_button.text() == i18n.t(lang, 'btn_stop')
    bar.set_state('paused')
    assert bar._run_button.text() == i18n.t(lang, 'btn_stop')
    bar.set_state('idle')
    assert bar._run_button.text() == i18n.t(lang, 'btn_start')
    bar.set_state('starting')


def test_run_bar_status_slots(window):
    """运行条状态槽：模块注册板块 → 轮询刷新 → 清空。"""
    bar = window.run_bar
    bar.add_status_group('demo', 'auto_aim', [('demo', 'auto_aim')])
    bar.set_status('demo', '跟踪中 · 目标[2/?]')
    assert bar._slots['demo']['value'].text() == '跟踪中 · 目标[2/?]'
    bar.set_status('demo', '')
    assert bar._slots['demo']['value'].text() == '—'
    # 重复注册忽略；语言切换重译板块标题
    bar.add_status_group('demo', 'auto_aim', [('demo', 'auto_aim')])
    assert list(bar._slots) == ['demo']
    bar.rebuild_texts('zh')
    assert bar._slots['demo']['label'].text() == '辅助瞄准'
    bar.clear_status_groups()
    assert bar._slots == {} and bar._slot_order == []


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


def test_hotkey_change_updates_rail_hint(window):
    """程序设置页改热键后，左栏快捷键提示卡同步更新。"""
    panel = window.panel
    panel.set_stage('app')
    panel._app_page._on_hotkey('aim', 'f8')
    assert 'F8' in panel._hotkey_lines[0].text()


def test_basic_vs_advanced_fold_across_stages(window):
    """公开模块：直观常用参数留在基础板块，技术/底层参数全部折进默认收起的高级栏。"""
    panel = window.panel

    # input: SimpleScreenShotCamera
    panel.set_stage('input')
    panel.set_module('input', 'SimpleScreenShotCamera')
    f_in = panel._forms['input']
    for k in ('monitor', 'view_width', 'view_height'):
        assert not f_in._is_in_collapsed_fold(k)
    assert f_in._is_in_collapsed_fold('capture_backend')

    # detect: YoloDetector
    panel.set_stage('detect')
    panel.set_module('detect', 'YoloDetector')
    f_yolo = panel._forms['detect']
    for k in ('model_path', 'label_names', 'label_track', 'conf_threshold'):
        assert not f_yolo._is_in_collapsed_fold(k)
    for k in ('iou_threshold', 'max_dets', 'device', 'use_tensorrt_ep', 'use_cuda_graph'):
        assert f_yolo._is_in_collapsed_fold(k)

    # detect: AimLabColorDetector
    panel.set_module('detect', 'AimLabColorDetector')
    f_color = panel._forms['detect']
    assert not f_color._is_in_collapsed_fold('hue_tolerance')
    for k in ('min_area_px', 'sat_min', 'val_min', 'max_aspect_ratio', 'min_fill_ratio'):
        assert f_color._is_in_collapsed_fold(k)
    panel.set_module('detect', 'YoloDetector')

    # tracking: DeadEyeCore（全部算法门控在高级栏内，顶部给出默认推荐提示）
    panel.set_stage('tracking')
    f_trk = panel._forms['tracking']
    for k in ('match_iou_threshold', 'max_missed_frames', 'min_hits_to_confirm'):
        assert f_trk._is_in_collapsed_fold(k)
    trk_labels = [w.text() for w in f_trk.findChildren(QLabel)]
    assert i18n.t(window.controller.lang, 'all_in_advanced_note') in trk_labels

    # control: DriverMouseController（如果本机存在）
    if 'DriverMouseController' in panel.class_maps.get('control', {}):
        panel.set_stage('control')
        panel.set_module('control', 'DriverMouseController')
        f_ctl = panel._forms['control']
        for k in ('device_path', 'strict', 'fallback'):
            assert f_ctl._is_in_collapsed_fold(k)
        ctl_labels = [w.text() for w in f_ctl.findChildren(QLabel)]
        assert i18n.t(window.controller.lang, 'all_in_advanced_note') in ctl_labels


def test_min_target_size_preview_overlay(window):
    """调整最小目标尺寸时在主窗口中心显示 3 秒 1:1 站姿小人预览浮层。"""
    overlay = window.size_preview
    controller = window.controller

    assert overlay.isHidden()

    # 无关参数不触发预览
    controller._on_param_changed('exec', 'YoloDetector', 'conf_threshold', 0.45)
    assert overlay.isHidden()

    # 调整辅瞄最小尺寸 → 中心显示 1:1 预览并开启 3 秒计时
    controller._on_param_changed('exec', 'YoloDetector', 'min_target_size_auto', 64.0)
    assert not overlay.isHidden()
    assert overlay._size_px == pytest.approx(64.0)
    assert overlay._timer.isActive()
    assert overlay._timer.interval() == 3000
    dpr = max(1.0, float(overlay.devicePixelRatioF()))
    assert overlay.preview_box_logical_size() == pytest.approx((32.0 / dpr, 64.0 / dpr))
    cx = overlay.x() + overlay.width() * 0.5
    cy = overlay.y() + overlay.height() * 0.5
    assert abs(cx - window.width() * 0.5) <= 2.0
    assert abs(cy - window.height() * 0.5) <= 2.0
    assert not overlay.grab().isNull()

    # 调整扳机最小尺寸 → 更新数值与标题并继续渲染
    controller._on_param_changed('exec', 'YoloDetector', 'min_target_size_trigger', 48.0)
    assert not overlay.isHidden()
    assert overlay._size_px == pytest.approx(48.0)
    assert not overlay.grab().isNull()

    # 设为 0（关闭过滤）→ 展示关闭提示并正常渲染
    controller._on_param_changed('exec', 'YoloDetector', 'min_target_size_auto', 0.0)
    assert not overlay.isHidden()
    assert overlay._size_px == pytest.approx(0.0)
    assert not overlay.grab().isNull()

    # 3 秒计时器到期后自动隐藏
    overlay._timer.timeout.emit()
    assert overlay.isHidden()

    overlay._timer.stop()
    overlay.hide()


def test_theme_and_language_live_in_app_settings_page(window, app):
    """主题与语言设置在「程序设置」页里，左栏不再摆放这两个下拉框。"""
    panel = window.panel
    assert not hasattr(panel, '_theme_combo')
    assert not hasattr(panel, '_lang_combo')

    panel.set_stage('app')
    app_page = panel._app_page

    try:
        idx_dark = app_page._theme_combo.findData('dark')
        assert idx_dark >= 0
        app_page._theme_combo.setCurrentIndex(idx_dark)
        assert window.controller.theme_mode == 'dark'
        assert window.controller.settings_payload()['theme'] == 'dark'

        idx_en = app_page._lang_combo.findData('en')
        assert idx_en >= 0
        app_page._lang_combo.setCurrentIndex(idx_en)
        assert window.controller.lang == 'en'
        assert app_page._theme_combo.itemText(0) == i18n.t('en', 'theme_system')

        window.controller.set_language('zh')
        window.controller.set_theme('system')
        assert app_page._lang_combo.currentData() == 'zh'
        assert app_page._theme_combo.currentData() == 'system'
    finally:
        app.setStyleSheet('')

# coding: utf-8
# cython: language_level=3
"""
左栏流水线导航 + 右侧当前阶段参数。

四个阶段按真实数据流顺序排列（输入 → 检测 → 追踪 → 执行），右栏只显示选中
那一段的参数，底部运行条由 :mod:`deadeye.ui.run_bar` 提供。
"""
from __future__ import annotations

import os
from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from deadeye import paths
from deadeye.ui import i18n
from deadeye.ui.app_settings_page import AppSettingsPage
from deadeye.ui.param_form import ParamForm
from deadeye.ui.widgets import NavItem

RAIL_WIDTH = 268
APP_STAGE = 'app'   # 程序设置页 id（不属于检测流水线 STAGES）


class PipelinePanel(QWidget):
    stageSelected = Signal(str)
    moduleChanged = Signal(str, str)          # stage_id, class_name
    paramChanged = Signal(str, str, str, object)  # stage_id, class_name, key, value
    appHotkeyChanged = Signal(str, str)       # action('aim'), key name
    themeChanged = Signal(str)
    languageChanged = Signal(str)

    def __init__(
        self,
        lang: str,
        class_maps: dict[str, dict[str, type]],
        selected: dict[str, str],
        params: dict[str, dict[str, Any]],
        theme_mode: str = 'system',
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self._lang = lang
        self.class_maps = class_maps
        self.selected = selected
        self.params = params
        self._theme_mode = theme_mode
        self._stage = 'input'
        self._hotkey_names: dict[str, str] = {'aim': 'f6'}
        self._nav_items: dict[str, NavItem] = {}
        self._forms: dict[str, ParamForm] = {}
        self._states: dict[str, str] = {sid: 'idle' for sid, *_ in i18n.STAGES}

        self._build()

    # ------------------------------------------------------------ 构建
    def _build(self) -> None:
        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        root.addWidget(self._build_rail())
        root.addWidget(self._build_content(), 1)

        self._refresh_nav()
        self.set_stage(self._stage)

    def _build_rail(self) -> QWidget:
        rail = QFrame()
        rail.setObjectName('Rail')
        rail.setFixedWidth(RAIL_WIDTH)

        layout = QVBoxLayout(rail)
        layout.setContentsMargins(12, 14, 12, 12)
        layout.setSpacing(8)

        # 品牌区
        brand_row = QHBoxLayout()
        brand_row.setSpacing(10)
        icon_path = paths.res_path('deadeye_icon.png')
        if os.path.isfile(icon_path):
            icon = QLabel()
            icon.setPixmap(
                QPixmap(icon_path).scaled(
                    34, 34, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
                )
            )
            icon.setFixedSize(34, 34)
            brand_row.addWidget(icon)
        brand_text = QVBoxLayout()
        brand_text.setSpacing(0)
        self._brand = QLabel()
        self._brand.setObjectName('Brand')
        self._brand_sub = QLabel()
        self._brand_sub.setObjectName('BrandSub')
        brand_text.addWidget(self._brand)
        brand_text.addWidget(self._brand_sub)
        brand_row.addLayout(brand_text, 1)
        layout.addLayout(brand_row)

        # 程序设置入口：放左栏最上方，齿轮图标 + 标题 + 副标题说明
        app_item = NavItem(APP_STAGE, 0, self)
        app_item.clicked.connect(self._on_nav_clicked)
        app_item.set_index('⚙')
        self._nav_items[APP_STAGE] = app_item
        layout.addWidget(app_item)
        layout.addSpacing(6)

        self._pipeline_label = QLabel()
        self._pipeline_label.setObjectName('SectionLabel')
        layout.addWidget(self._pipeline_label)

        for index, (stage_id, *_rest) in enumerate(i18n.STAGES, start=1):
            item = NavItem(stage_id, index, self)
            item.clicked.connect(self._on_nav_clicked)
            self._nav_items[stage_id] = item
            layout.addWidget(item)

        layout.addStretch(1)

        # 快捷键提示
        hotkeys = QFrame()
        hotkeys.setObjectName('Card')
        hotkey_layout = QVBoxLayout(hotkeys)
        hotkey_layout.setContentsMargins(10, 8, 10, 8)
        hotkey_layout.setSpacing(3)
        self._hotkey_title = QLabel()
        self._hotkey_title.setObjectName('GroupTitle')
        hotkey_layout.addWidget(self._hotkey_title)
        self._hotkey_lines: list[QLabel] = []
        for _ in range(2):
            line = QLabel()
            line.setObjectName('Hint')
            hotkey_layout.addWidget(line)
            self._hotkey_lines.append(line)
        layout.addWidget(hotkeys)

        self._refresh_rail_texts()
        return rail

    def _build_content(self) -> QWidget:
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(18, 16, 18, 12)
        layout.setSpacing(10)

        self._stage_title = QLabel()
        self._stage_title.setObjectName('H1')
        self._stage_desc = QLabel()
        self._stage_desc.setObjectName('Muted')
        layout.addWidget(self._stage_title)
        layout.addWidget(self._stage_desc)

        self._module_row = QWidget()
        module_layout = QHBoxLayout(self._module_row)
        module_layout.setContentsMargins(0, 4, 0, 0)
        module_layout.setSpacing(8)
        self._module_label = QLabel()
        self._module_label.setObjectName('Muted')
        self._module_label.setFixedWidth(48)
        self._module_combo = QComboBox()
        self._module_combo.setMinimumWidth(260)
        self._module_combo.currentIndexChanged.connect(self._on_module_combo)
        module_layout.addWidget(self._module_label)
        module_layout.addWidget(self._module_combo)
        module_layout.addStretch(1)
        layout.addWidget(self._module_row)

        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._form_host = QWidget()
        self._form_layout = QVBoxLayout(self._form_host)
        self._form_layout.setContentsMargins(0, 0, 8, 0)
        self._scroll.setWidget(self._form_host)
        layout.addWidget(self._scroll, 1)

        for stage_id, *_rest in i18n.STAGES:
            form = self._make_form(stage_id)
            self._forms[stage_id] = form
            self._form_layout.addWidget(form)
            form.hide()

        # 程序设置页：键位绑定 + 程序级性能参数 + 界面外观（不属于任何流水线段）
        self._app_page = AppSettingsPage(
            self._lang, self.params.get('DeadEyeCore', {}),
            dict(self._hotkey_names),
            theme_mode=self._theme_mode, parent=self)
        self._app_page.perfChanged.connect(self._on_app_perf_changed)
        self._app_page.hotkeyChanged.connect(self._on_app_hotkey_changed)
        self._app_page.themeChanged.connect(self._on_app_theme_changed)
        self._app_page.languageChanged.connect(self._on_app_language_changed)
        self._form_layout.addWidget(self._app_page)
        self._app_page.hide()

        self._refresh_content_texts()
        return content

    def _make_form(self, stage_id: str) -> ParamForm:
        cls = self._class_for(stage_id)
        values = self.params.get(cls.__name__, {}) if cls is not None else {}
        form = ParamForm(cls, self._lang, values, self)
        form.changed.connect(lambda key, value, s=stage_id: self._on_param_changed(s, key, value))
        return form

    # ------------------------------------------------------------ 状态
    def _class_for(self, stage_id: str) -> type | None:
        name = self.selected.get(stage_id, '')
        return self.class_maps.get(stage_id, {}).get(name)

    def current_stage(self) -> str:
        return self._stage

    def selected_module(self, stage_id: str) -> str:
        return self.selected.get(stage_id, '')

    def set_stage(self, stage_id: str) -> None:
        if stage_id == APP_STAGE:
            self._stage = stage_id
            for form in self._forms.values():
                form.setVisible(False)
            self._app_page.setVisible(True)
            for sid, item in self._nav_items.items():
                item.set_selected(sid == stage_id)
            self._module_row.setVisible(False)
            self._refresh_content_texts()
            self.stageSelected.emit(stage_id)
            return
        self._app_page.setVisible(False)
        if stage_id not in self._forms:
            return
        self._stage = stage_id
        for sid, form in self._forms.items():
            form.setVisible(sid == stage_id)
        for sid, item in self._nav_items.items():
            item.set_selected(sid == stage_id)
        self._refresh_content_texts()
        self._sync_module_combo()
        self.stageSelected.emit(stage_id)

    def set_stage_state(self, stage_id: str, state: str) -> None:
        self._states[stage_id] = state
        item = self._nav_items.get(stage_id)
        if item is not None:
            item.set_state(state, i18n.t(self._lang, f'dot_{state}'))

    def set_all_states(self, state: str) -> None:
        for stage_id, *_ in i18n.STAGES:
            self.set_stage_state(stage_id, state)

    def set_module(self, stage_id: str, class_name: str) -> None:
        """程序化切换模块（读设置 / 外部调用）：重建该段表单。"""
        if self.selected.get(stage_id) == class_name:
            return
        self.selected[stage_id] = class_name
        self._rebuild_form(stage_id)
        self._refresh_nav()
        if stage_id == self._stage:
            self._sync_module_combo()

    def _rebuild_form(self, stage_id: str) -> None:
        old = self._forms.get(stage_id)
        if old is not None:
            self._form_layout.removeWidget(old)
            old.setParent(None)
            old.deleteLater()
        form = self._make_form(stage_id)
        self._forms[stage_id] = form
        self._form_layout.addWidget(form)
        form.setVisible(stage_id == self._stage)

    def rebuild_texts(self, lang: str) -> None:
        """语言切换：重建全部表单并刷新文案。"""
        self._lang = lang
        for stage_id, *_ in i18n.STAGES:
            self._rebuild_form(stage_id)
        self._app_page.rebuild_texts(lang)
        self._refresh_rail_texts()
        self._refresh_nav()
        self._refresh_content_texts()
        self._sync_module_combo()

    def values(self, stage_id: str) -> dict[str, Any]:
        if stage_id == APP_STAGE:
            return {}
        form = self._forms.get(stage_id)
        return form.values() if form is not None else {}

    # ------------------------------------------------------------ 程序设置页
    def _on_app_perf_changed(self, key: str, value: Any) -> None:
        """性能参数写回追踪模块参数（持久化与流水线读取路径不变）。"""
        self.params.setdefault('DeadEyeCore', {})[key] = value
        self.paramChanged.emit('tracking', 'DeadEyeCore', key, value)

    def _on_app_hotkey_changed(self, action: str, name: str) -> None:
        self._hotkey_names = self._app_page.hotkeys()
        self._refresh_rail_texts()
        self.appHotkeyChanged.emit(action, name)

    def _on_app_theme_changed(self, mode: str) -> None:
        self._theme_mode = mode
        self.themeChanged.emit(mode)

    def _on_app_language_changed(self, lang: str) -> None:
        self.languageChanged.emit(lang)

    def set_theme_mode(self, mode: str) -> None:
        self._theme_mode = mode
        self._app_page.set_theme_mode(mode)

    def app_hotkeys(self) -> dict[str, str]:
        return self._app_page.hotkeys()

    def set_app_hotkey(self, action: str, name: str) -> None:
        self._app_page.set_hotkey_display(action, name)
        self._hotkey_names = self._app_page.hotkeys()
        self._refresh_rail_texts()

    # ------------------------------------------------------------ 内部
    def _refresh_rail_texts(self) -> None:
        self._brand.setText('DEADEYE')
        self._brand_sub.setText(i18n.t(self._lang, 'subtitle'))
        self._pipeline_label.setText(i18n.t(self._lang, 'nav_pipeline').upper())
        self._hotkey_title.setText(i18n.t(self._lang, 'hotkeys_title'))
        aim_k = str(self._hotkey_names.get('aim', 'f6')).upper()
        self._hotkey_lines[0].setText(i18n.t(self._lang, 'hotkey_aim_fmt', hotkey=aim_k))
        self._hotkey_lines[1].setText(i18n.t(self._lang, 'hotkey_aim'))

    def _refresh_content_texts(self) -> None:
        self._stage_title.setText(i18n.stage_title(self._lang, self._stage))
        self._stage_desc.setText(i18n.stage_desc(self._lang, self._stage))
        self._module_label.setText(i18n.t(self._lang, 'module'))

    def _refresh_nav(self) -> None:
        visible_index = 0
        for stage_id, item in self._nav_items.items():
            if stage_id == APP_STAGE:
                # 程序设置页固定显示在顶部，不参与编号
                item.setVisible(True)
                item.set_selected(self._stage == APP_STAGE)
                item.set_texts(i18n.stage_title(self._lang, APP_STAGE),
                               i18n.stage_desc(self._lang, APP_STAGE))
                item.set_state('idle', i18n.t(self._lang, 'dot_idle'))
                continue
            visible_index += 1
            item.setVisible(True)
            item.set_index(visible_index)
            item.set_texts(
                i18n.stage_title(self._lang, stage_id),
                i18n.module_label(self._lang, self.selected.get(stage_id, '')),
            )
            item.set_state(self._states.get(stage_id, 'idle'),
                           i18n.t(self._lang, f"dot_{self._states.get(stage_id, 'idle')}"))

    def _sync_module_combo(self) -> None:
        class_map = self.class_maps.get(self._stage, {})
        # 只有一个可选项时不显示下拉（追踪段固定是 DeadEyeCore）
        self._module_row.setVisible(len(class_map) > 1)
        if not class_map:
            return
        self._module_combo.blockSignals(True)
        self._module_combo.clear()
        for name in class_map:
            self._module_combo.addItem(i18n.module_label(self._lang, name), name)
        current = self.selected.get(self._stage, '')
        index = self._module_combo.findData(current)
        self._module_combo.setCurrentIndex(index if index >= 0 else 0)
        self._module_combo.blockSignals(False)

    def _on_nav_clicked(self, stage_id: str) -> None:
        self.set_stage(stage_id)

    def _on_module_combo(self, _index: int) -> None:
        name = self._module_combo.currentData()
        if not name or name == self.selected.get(self._stage):
            return
        self.selected[self._stage] = name
        self._rebuild_form(self._stage)
        self._refresh_nav()
        self.moduleChanged.emit(self._stage, name)

    def _on_param_changed(self, stage_id: str, key: str, value: Any) -> None:
        cls = self._class_for(stage_id)
        if cls is not None:
            self.params.setdefault(cls.__name__, {})[key] = value
            self.paramChanged.emit(stage_id, cls.__name__, key, value)

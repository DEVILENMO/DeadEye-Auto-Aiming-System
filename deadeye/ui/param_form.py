# coding: utf-8
# cython: language_level=3
"""
ConfigField → 控件。

每个字段独占一行（不再让布尔字段和数值字段挤同一行），控件按类型升级：

- bool      开关
- int/float 滑块 + 微调框联动（用上 min/max/step，越界无法输入）
- choice    下拉
- path      输入框 + 浏览，实时校验文件 / 目录是否存在
- str       输入框

值与默认值不同时，行尾出现「恢复默认」按钮、行左侧出现强调色边。
"""
from __future__ import annotations

import os
import re
from typing import Any

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QStackedWidget,
    QToolButton,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

from deadeye import paths
from deadeye.base.configurable import ConfigField, ConfigurableMixin
from deadeye.ui import i18n, theme
from deadeye.ui.widgets import GuardedDoubleSpinBox, GuardedSlider, GuardedSpinBox, ToggleSwitch

_LABEL_WIDTH = 168


class ParamRow(QWidget):
    """一个字段一行：标签 → 控件 → 恢复默认。"""

    valueChanged = Signal(object)

    def __init__(self, field: ConfigField, class_name: str, lang: str,
                 parent: QWidget | None = None, *, compact: bool = False):
        super().__init__(parent)
        self.setObjectName('ParamRow')
        # 普通 QWidget 子类默认不画 QSS 的背景与边框，必须显式开启
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self._field = field
        self._class_name = class_name
        self._lang = lang
        self._compact = compact

        self._full_label = i18n.field_label(lang, class_name, field.key, field.label)
        self._tip = i18n.field_tip(lang, class_name, field.key)
        self._label = QLabel()
        if compact:
            # 紧凑模式（枪械配置栏的武器行）：标签自适应宽度、不带「?」按钮
            self._label.setFixedWidth(0)
            self._label.setMinimumWidth(0)
            self._label.setMaximumWidth(16777215)
        else:
            self._label.setFixedWidth(_LABEL_WIDTH)
            self._elide_label(_LABEL_WIDTH)

        # 「?」解释按钮：点击立即弹出人话说明（悬浮提示系统太迟钝，弃用）
        self._help: QToolButton | None = None
        if self._tip and not compact:
            self._help = QToolButton(text='?')
            self._help.setObjectName('HelpBtn')
            self._help.setFixedSize(18, 18)
            self._help.setToolTip('')
            self._help.clicked.connect(self._show_tip_popup)

        # 「↺」恢复默认：武器行的功能开关不需要——用户自己拨开关即可，
        # 紧凑模式（武器列表/卡片头）一律不建这个按钮。
        self._reset: QPushButton | None = None
        if not compact:
            self._reset = QPushButton('↺')
            self._reset.setObjectName('ResetBtn')
            self._reset.setFixedWidth(26)
            self._reset.setToolTip(i18n.t(lang, 'reset_default'))
            self._reset.clicked.connect(self.reset_to_default)
            self._reset.hide()

        self.setProperty('invalid', 'false')

    # ------------------------------------------------------------ 公共部分
    def _show_tip_popup(self) -> None:
        """点击「?」立即在按钮旁弹出完整解释。"""
        if self._help is not None:
            QToolTip.showText(self._help.mapToGlobal(
                self._help.rect().bottomRight()), self._tooltip(), self._help)

    def _elide_label(self, width: int) -> None:
        """长标签省略显示，完整文案放进提示。"""
        metrics = self._label.fontMetrics()
        self._label.setText(
            metrics.elidedText(self._full_label, Qt.TextElideMode.ElideRight, width)
        )

    def _tooltip(self) -> str:
        """? 按钮弹出的内容：只显示人话说明，其他技术细节一概不放。"""
        return self._tip

    def _assemble(self, control: QWidget) -> None:
        layout = QHBoxLayout(self)
        layout.setContentsMargins(8, 2, 4, 2)
        layout.setSpacing(8)
        layout.addWidget(self._label)
        if self._help is not None:
            layout.addWidget(self._help)
        layout.addWidget(control, 1)
        if self._reset is not None:
            layout.addWidget(self._reset)

    def key(self) -> str:
        return self._field.key

    def _is_modified(self) -> bool:
        default = self._field.default
        try:
            current = self.value()
        except Exception:
            return True
        if isinstance(default, bool):
            return bool(current) != bool(default)
        if isinstance(default, (int, float)):
            try:
                return abs(float(current) - float(default)) > 1e-9
            except (TypeError, ValueError):
                return True
        return str(current) != str(default)

    def refresh_modified(self) -> None:
        if self._reset is not None:
            self._reset.setVisible(self._is_modified())

    def _emit(self) -> None:
        self.refresh_modified()
        self.valueChanged.emit(self.value())

    def reset_to_default(self) -> None:
        self.set_value(self._field.default, emit=True)

    # ------------------------------------------------------------ 子类接口
    def value(self) -> Any:
        raise NotImplementedError

    def set_value(self, value: Any, emit: bool = False) -> None:
        raise NotImplementedError


class BoolRow(ParamRow):
    def __init__(self, field, class_name, lang, parent=None, *, compact=False):
        super().__init__(field, class_name, lang, parent, compact=compact)
        self._switch = ToggleSwitch()
        self._switch.toggled.connect(lambda _checked: self._emit())
        if compact:
            self._assemble(self._switch)
        else:
            holder = QWidget()
            h_lay = QHBoxLayout(holder)
            h_lay.setContentsMargins(0, 0, 0, 0)
            h_lay.setSpacing(0)
            h_lay.addWidget(self._switch)
            h_lay.addStretch(1)
            self._assemble(holder)
        self._switch.setChecked(bool(field.default))

    def value(self) -> bool:
        return self._switch.isChecked()

    def set_value(self, value, emit=False):
        self._switch.blockSignals(True)
        self._switch.setChecked(bool(value))
        self._switch.blockSignals(False)
        if emit:
            self._emit()
        else:
            self.refresh_modified()


class ChoiceRow(ParamRow):
    def __init__(self, field, class_name, lang, parent=None):
        super().__init__(field, class_name, lang, parent)
        self._combo = QComboBox()
        for value in (field.choices or []):
            # 显示本地化文案，值仍是原始配置值
            self._combo.addItem(i18n.choice_label(lang, class_name, field.key, value), value)
        self._combo.currentIndexChanged.connect(lambda _i: self._emit())
        self._assemble(self._combo)
        self.set_value(field.default)

    def value(self) -> str:
        return self._combo.currentData() or self._combo.currentText()

    def set_value(self, value, emit=False):
        index = self._combo.findData(str(value))
        if index < 0:
            index = self._combo.findData(str(self._field.default))
        if index < 0:
            index = 0
        self._combo.blockSignals(True)
        self._combo.setCurrentIndex(index)
        self._combo.blockSignals(False)
        if emit:
            self._emit()
        else:
            self.refresh_modified()


class TextRow(ParamRow):
    def __init__(self, field, class_name, lang, parent=None):
        super().__init__(field, class_name, lang, parent)
        self._edit = QLineEdit(str(field.default))
        self._edit.textChanged.connect(lambda _text: self._emit())
        self._assemble(self._edit)

    def value(self) -> str:
        return self._edit.text()

    def set_value(self, value, emit=False):
        self._edit.blockSignals(True)
        self._edit.setText(str(value))
        self._edit.blockSignals(False)
        if emit:
            self._emit()
        else:
            self.refresh_modified()


class PathRow(ParamRow):
    """路径字段：输入框 + 浏览，实时校验。key 里带 output 的按输出路径校验目录。"""

    def __init__(self, field, class_name, lang, parent=None):
        super().__init__(field, class_name, lang, parent)
        self._is_output = 'output' in field.key

        holder = QWidget()
        layout = QHBoxLayout(holder)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        self._edit = QLineEdit(str(field.default))
        self._edit.textChanged.connect(lambda _text: self._on_text_changed())
        self._browse = QPushButton(i18n.t(lang, 'browse'))
        self._browse.setFixedWidth(72)
        self._browse.clicked.connect(self._on_browse)

        layout.addWidget(self._edit, 1)
        layout.addWidget(self._browse)
        self._assemble(holder)

    def value(self) -> str:
        return self._edit.text().strip()

    def set_value(self, value, emit=False):
        self._edit.blockSignals(True)
        self._edit.setText(str(value))
        self._edit.setCursorPosition(0)  # 路径看开头比看结尾有用
        self._edit.blockSignals(False)
        self._validate()
        if emit:
            self._emit()
        else:
            self.refresh_modified()

    def _on_text_changed(self) -> None:
        self._validate()
        self._emit()

    def _validate(self) -> None:
        path = self._edit.text().strip()
        if not path:
            invalid, message = True, i18n.t(self._lang, 'path_empty')
        elif self._is_output:
            parent = os.path.dirname(os.path.abspath(path))
            invalid = not os.path.isdir(parent)
            message = i18n.t(self._lang, 'path_dir_missing')
        else:
            invalid = not os.path.isfile(path)
            message = i18n.t(self._lang, 'path_missing')
        self.setProperty('invalid', 'true' if invalid else 'false')
        self._edit.setToolTip(message if invalid else path)
        theme.restyle(self)

    @staticmethod
    def _build_file_filter(filetypes) -> str:
        """把 filetypes 拼成 QFileDialog 的 filter 字符串。

        元素形式：字符串直接用；或 (说明, '*.pt *.onnx ...') 二元组。
        """
        if not filetypes:
            return 'All Files (*)'
        parts = []
        for item in filetypes:
            if isinstance(item, str):
                parts.append(item if '(' in item else f'{item} ({item})')
            elif isinstance(item, (tuple, list)):
                desc = item[0]
                pattern = ' '.join(item[1:]) if len(item) > 1 else '*'
                parts.append(f'{desc} ({pattern})')
        parts.append('All Files (*)')
        return ';;'.join(parts)

    def _on_browse(self) -> None:
        current = self._edit.text().strip()
        start_dir = os.path.dirname(current) if current else paths.REPO_ROOT
        if not os.path.isdir(start_dir):
            start_dir = paths.REPO_ROOT
        if self._is_output:
            chosen, _ = QFileDialog.getSaveFileName(
                self, i18n.t(self._lang, 'choose_path'), os.path.join(start_dir, os.path.basename(current)),
            )
        else:
            chosen, _ = QFileDialog.getOpenFileName(
                self, i18n.t(self._lang, 'choose_file'), start_dir,
                self._build_file_filter(self._field.path_filetypes),
            )
        if chosen:
            self._edit.setText(chosen)
            self._edit.setCursorPosition(0)


class NumericRow(ParamRow):
    """滑块 + 微调框联动。滑块按 step 网格取值，微调框允许范围内任意精度。"""

    def __init__(self, field, class_name, lang, parent=None, *, compact=False):
        super().__init__(field, class_name, lang, parent, compact=compact)
        if compact:
            self._label.hide()
        is_int = field.field_type == 'int'
        low = float(field.min_value if field.min_value is not None else 0)
        high = float(field.max_value if field.max_value is not None else max(low + 1.0, abs(float(field.default)) * 2 or 1.0))
        step = float(field.step) if field.step else (1.0 if is_int else max((high - low) / 200.0, 1e-6))

        self._low, self._high, self._step = low, high, step
        self._steps = max(1, min(int(round((high - low) / step)), 20000))
        self._syncing = False

        if is_int:
            self._spin: QSpinBox | QDoubleSpinBox = GuardedSpinBox()
            self._spin.setRange(int(low), int(high))
            self._spin.setSingleStep(max(1, int(round(step))))
        else:
            self._spin = GuardedDoubleSpinBox()
            self._spin.setDecimals(2 if step >= 0.01 else 3)
            self._spin.setRange(low, high)
            self._spin.setSingleStep(step)
        self._spin.setFixedWidth(96)
        self._spin.valueChanged.connect(self._on_spin)

        self._slider = GuardedSlider(Qt.Orientation.Horizontal)
        self._slider.setRange(0, self._steps)
        self._slider.valueChanged.connect(self._on_slider)

        holder = QWidget()
        layout = QHBoxLayout(holder)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        layout.addWidget(self._slider, 1)
        layout.addWidget(self._spin)
        self._assemble(holder)

        self.set_value(field.default)

    def value(self) -> Any:
        return self._spin.value()

    def set_value(self, value, emit=False):
        try:
            number = float(value)
        except (TypeError, ValueError):
            number = float(self._field.default)
        number = min(max(number, self._low), self._high)
        if isinstance(self._spin, QSpinBox):
            number = int(round(number))

        self._syncing = True
        self._spin.setValue(number)
        self._slider.setValue(self._index_for(number))
        self._syncing = False

        if emit:
            self._emit()
        else:
            self.refresh_modified()

    def _index_for(self, number: float) -> int:
        if self._step <= 0:
            return 0
        return max(0, min(self._steps, int(round((number - self._low) / self._step))))

    def _on_slider(self, index: int) -> None:
        if self._syncing:
            return
        number = min(max(self._low + index * self._step, self._low), self._high)
        if isinstance(self._spin, QSpinBox):
            number = int(round(number))
        self._syncing = True
        self._spin.setValue(number)
        self._syncing = False
        self._emit()

    def _on_spin(self, number) -> None:
        if self._syncing:
            return
        self._syncing = True
        self._slider.setValue(self._index_for(float(number)))
        self._syncing = False
        self._emit()


_ROW_TYPES = {
    'bool': BoolRow,
    'choice': ChoiceRow,
    'path': PathRow,
    'int': NumericRow,
    'float': NumericRow,
    'str': TextRow,
}

# 置顶分组与常规功能分组显示顺序；未登记分组按声明顺序追加在后。
_GROUP_FRONT = ('game_select',)
_GROUP_ORDER = (
    'aim_core', 'aim_range', 'trigger',
    'general', 'capture', 'source', 'model', 'labels', 'inference',
    'colors', 'thresholds', 'tracking', 'pid', 'deadband',
    'output', 'device',
)

# 组内字段固定排序（其余字段按声明顺序跟在后面）
_GROUP_FIELD_ORDER: dict[str, tuple[str, ...]] = {
    'capture': ('monitor', 'view_width', 'view_height'),
    'aim_core': ('aim_mode', 'assist_strength', 'assist_strength_v'),
    'aim_range': ('aim_sensitive', 'aim_point_y',
                  'auto_aim_range_x', 'auto_aim_range_y',
                  'min_target_size_auto'),
    'trigger': ('enable_auto_shoot', 'auto_shoot_shrink',
                'min_target_size_trigger'),
}

# 独占整行的字段（模式选择、板块主开关）
_FULL_ROW_KEYS = {'aim_mode', 'enable_auto_shoot', 'game'}


class _AutoHeightStack(QStackedWidget):
    """高度只跟随当前可见页的 QStackedWidget，避免短标签页底部留出大片空白。"""

    def sizeHint(self) -> QSize:  # noqa: N802
        cur = self.currentWidget()
        return cur.sizeHint() if cur is not None else super().sizeHint()

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        cur = self.currentWidget()
        return cur.minimumSizeHint() if cur is not None else super().minimumSizeHint()


class ParamForm(QWidget):
    """一个模块的全部可调参数，按板块卡片与可选分段标签页排布。"""

    changed = Signal(str, object)  # key, value

    def __init__(self, module_cls: type | None, lang: str, values: dict | None = None,
                 parent: QWidget | None = None):
        super().__init__(parent)
        self._cls = module_cls
        self._lang = lang
        self._values: dict[str, Any] = dict(values or {})
        self._rows: dict[str, ParamRow] = {}
        self._group_titles: dict[str, QWidget] = {}
        self._group_cards: dict[str, QWidget] = {}
        self._group_descs: dict[str, QLabel] = {}
        self._group_dividers: dict[str, QWidget] = {}
        self._group_fields: dict[str, list[str]] = {}
        self._tab_specs: list[dict] = []
        self._tab_buttons: list[QPushButton] = []
        self._tab_stack: _AutoHeightStack | None = None
        self._active_tab_index = 0
        self._logical_visible: set[str] = set()
        self._fold_groups: dict[str, tuple[QToolButton, list[str]]] = {}
        self._count_label: QLabel | None = None
        self._reset_all: QPushButton | None = None
        self.rebuild()

    # ------------------------------------------------------------ 构建
    def _all_fields(self) -> list[ConfigField]:
        """全部可调字段（去掉由运行条接管的开关）。"""
        if self._cls is None or not issubclass(self._cls, ConfigurableMixin):
            return []
        class_name = self._cls.__name__
        return [f for f in self._cls.get_config_spec() if (class_name, f.key) not in i18n.HIDDEN_FIELDS]

    def _visible_fields(self) -> list[ConfigField]:
        """按 FIELD_VISIBILITY 规则筛出当前可见的字段。"""
        class_name = self._cls.__name__ if self._cls is not None else ''
        fields = self._all_fields()
        # 依赖字段（如 aim_mode）可能还没被改过，用默认值兜底再判断
        values = {f.key: f.default for f in fields}
        values.update(self._values)
        return [f for f in fields if i18n.field_visible(class_name, f.key, values)]

    def _make_row(self, field: ConfigField, class_name: str,
                  compact: bool = False) -> ParamRow:
        row_cls = _ROW_TYPES.get(field.field_type, TextRow)
        if compact:
            row = (row_cls(field, class_name, self._lang, self, compact=True)
                   if 'compact' in row_cls.__init__.__code__.co_varnames
                   else row_cls(field, class_name, self._lang, self))
        else:
            row = row_cls(field, class_name, self._lang, self)
        row.set_value(self._values.get(field.key, field.default))
        row.valueChanged.connect(lambda value, k=field.key: self._on_row_changed(k, value))
        return row

    def _clear(self) -> None:
        layout = self.layout()
        if layout is not None:
            while layout.count():
                item = layout.takeAt(0)
                widget = item.widget()
                if widget is not None:
                    widget.setParent(None)
                    widget.deleteLater()
        self._rows.clear()

    def _ordered_group_names(self, groups: dict[str, list[ConfigField]]) -> list[str]:
        ordered = [g for g in _GROUP_FRONT if g in groups]
        ordered += [g for g in _GROUP_ORDER if g in groups and g not in ordered]
        ordered += [g for g in groups if g not in ordered]
        return ordered

    def _make_section_card(
        self,
        group: str,
        class_name: str,
        field_keys: list[str],
        body_widget: QWidget,
        header_extras: list[QWidget] | None = None,
    ) -> QFrame:
        """统一板块卡片：圆角边框 + 标题栏（标题/说明/右侧操作）+ 内容区。"""
        card = QFrame()
        card.setObjectName('SectionCard')
        card_lay = QVBoxLayout(card)
        card_lay.setContentsMargins(12, 10, 12, 10)
        card_lay.setSpacing(8)

        header = QWidget()
        header.setObjectName('SectionHeader')
        h_lay = QHBoxLayout(header)
        h_lay.setContentsMargins(0, 0, 0, 6)
        h_lay.setSpacing(8)

        text_col = QVBoxLayout()
        text_col.setContentsMargins(0, 0, 0, 0)
        text_col.setSpacing(2)
        title = QLabel(i18n.group_label(self._lang, group))
        title.setObjectName('GroupTitle')
        text_col.addWidget(title)

        desc_text = i18n.group_desc(self._lang, class_name, group, self._merged_values())
        if desc_text or (class_name, group) in i18n.GROUP_DYNAMIC_DESCS:
            desc = QLabel(desc_text)
            desc.setObjectName('SectionDesc')
            desc.setWordWrap(True)
            text_col.addWidget(desc)
            self._group_descs[group] = desc

        h_lay.addLayout(text_col, 1)
        for extra in (header_extras or ()):
            h_lay.addWidget(extra)

        card_lay.addWidget(header)
        card_lay.addWidget(body_widget)

        self._group_titles[group] = title
        self._group_cards[group] = card
        self._group_fields[group] = list(field_keys)
        return card

    def _merged_values(self) -> dict[str, Any]:
        fields = self._all_fields()
        merged = {f.key: f.default for f in fields}
        merged.update(self._values)
        return merged

    def _build_regular_group_card(
        self, group: str, group_fields: list[ConfigField], class_name: str
    ) -> QFrame:
        order = _GROUP_FIELD_ORDER.get(group, ())
        sorted_fields = sorted(
            group_fields,
            key=lambda f: order.index(f.key) if f.key in order else len(order),
        )
        body = QWidget()
        grid = QGridLayout(body)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(14)
        grid.setVerticalSpacing(4)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)

        grid_items: list[tuple[ParamRow, bool]] = []
        for field in sorted_fields:
            row = self._make_row(field, class_name)
            self._rows[field.key] = row
            grid_items.append((row, field.key in _FULL_ROW_KEYS))
        self._dynamic_grids.append((grid, grid_items))
        self._reflow_grid(grid, grid_items, {f.key for f in sorted_fields})
        return self._make_section_card(group, class_name, [f.key for f in sorted_fields], body)

    def _set_group_bools(self, keys: list[str], state: bool) -> None:
        for key in keys:
            if key in self._rows:
                self._rows[key].set_value(state, emit=True)

    def _build_group_widget(
        self, group: str, group_fields: list[ConfigField], class_name: str
    ) -> QWidget:
        return self._build_regular_group_card(group, group_fields, class_name)

    def _build_fold_card(
        self, group: str, group_fields: list[ConfigField], class_name: str
    ) -> QFrame:
        card = QFrame()
        card.setObjectName('FoldCard')
        card_lay = QVBoxLayout(card)
        card_lay.setContentsMargins(0, 0, 0, 0)
        card_lay.setSpacing(0)

        toggle = QToolButton(
            text=i18n.t(self._lang, 'advanced_section') if group == 'advanced'
            else i18n.group_label(self._lang, group),
            checkable=True, checked=False,
        )
        toggle.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        toggle.setArrowType(Qt.RightArrow)
        toggle.setObjectName('AdvancedToggle')
        toggle.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

        section = QWidget()
        section.setObjectName('AdvancedSection')
        section_v = QVBoxLayout(section)
        section_v.setContentsMargins(12, 4, 12, 12)
        section_v.setSpacing(8)
        section.setVisible(False)
        toggle.toggled.connect(self._on_advanced_toggled)

        if group == 'advanced':
            hint = QLabel(i18n.t(self._lang, 'advanced_hint'))
            hint.setObjectName('SectionDesc')
            hint.setWordWrap(True)
            section_v.addWidget(hint)
            buckets = self._advanced_buckets(group_fields, class_name)
        else:
            buckets = [('', group_fields)]
        for idx, (sub_key, sub_fields) in enumerate(buckets):
            if sub_key:
                sub_id = f'adv:{sub_key}'
                if idx > 0:
                    sep = QFrame()
                    sep.setObjectName('SubDivider')
                    sep.setFixedHeight(1)
                    section_v.addWidget(sep)
                    self._group_dividers[sub_id] = sep
                sub_title = QLabel(i18n.group_label(self._lang, sub_key))
                sub_title.setObjectName('SubGroupTitle')
                section_v.addWidget(sub_title)
                self._group_titles[sub_id] = sub_title
                self._group_fields[sub_id] = [f.key for f in sub_fields]
            section_v.addLayout(self._make_two_col_grid(sub_fields, class_name))

        card_lay.addWidget(toggle)
        card_lay.addWidget(section)

        keys = [f.key for f in group_fields]
        self._group_titles[group] = toggle
        self._group_cards[group] = card
        self._group_fields[group] = keys
        self._fold_bars.append((toggle, section))
        self._fold_groups[group] = (toggle, keys)
        return card

    def rebuild(self) -> None:
        """（重新）生成表单。语言切换时调用，值从 self._values 回放。"""
        self._clear()
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(10)

        fields = self._all_fields()
        class_name = self._cls.__name__ if self._cls is not None else ''

        if not fields:
            empty = QLabel(i18n.t(self._lang, 'no_params'))
            empty.setObjectName('Muted')
            root.addWidget(empty)
            root.addStretch(1)
            return

        # 开关被运行条接管的提示
        if len(fields) < len(self._cls.get_config_spec()):
            note = QLabel(i18n.t(self._lang, 'exec_switch_note'))
            note.setObjectName('Hint')
            note.setWordWrap(True)
            root.addWidget(note)

        # 模式热切提示：只要该类有可见性规则就显示
        if any((class_name, f.key) in i18n.FIELD_VISIBILITY for f in fields):
            live = QLabel(i18n.t(self._lang, 'params_live_note'))
            live.setObjectName('Hint')
            live.setWordWrap(True)
            root.addWidget(live)

        groups: dict[str, list[ConfigField]] = {}
        for field in fields:
            groups.setdefault(i18n.field_group(class_name, field.key), []).append(field)

        self._group_titles = {}
        self._group_cards = {}
        self._group_descs = {}
        self._group_dividers = {}
        self._group_fields = {}
        self._tab_specs = []
        self._tab_buttons = []
        self._tab_stack = None
        self._fold_bars = []
        self._fold_groups = {}
        self._dynamic_grids: list[tuple[QGridLayout, list[tuple[ParamRow, bool]]]] = []

        fold_source: dict[str, list[ConfigField]] = {
            g: groups.pop(g) for g in ('advanced', 'debug') if g in groups
        }

        if not groups and 'advanced' in fold_source:
            adv_note = QLabel(i18n.t(self._lang, 'all_in_advanced_note'))
            adv_note.setObjectName('Hint')
            adv_note.setWordWrap(True)
            root.addWidget(adv_note)

        tab_specs = i18n.section_tabs(class_name)
        tab_group_set = {g for spec in tab_specs for g in spec.get('groups', ())}

        # 置顶卡片（不在任何 tab 中的普通分组，如 game_select）或无 tab 时的全部分组
        top_groups = [
            g for g in self._ordered_group_names(groups)
            if g not in tab_group_set
        ]
        for group in top_groups:
            group_fields = groups.pop(group)
            root.addWidget(self._build_group_widget(group, group_fields, class_name))

        # 分段标签页
        if tab_specs:
            self._tab_specs = tab_specs
            tab_bar = QFrame()
            tab_bar.setObjectName('FormTabBar')
            tab_bar_lay = QHBoxLayout(tab_bar)
            tab_bar_lay.setContentsMargins(4, 4, 4, 4)
            tab_bar_lay.setSpacing(4)

            stack = _AutoHeightStack()
            for idx, spec in enumerate(tab_specs):
                btn = QPushButton()
                btn.setObjectName('FormTab')
                btn.setCursor(Qt.CursorShape.PointingHandCursor)
                btn.clicked.connect(lambda _c=False, i=idx: self.set_active_tab(i))
                tab_bar_lay.addWidget(btn, 1)
                self._tab_buttons.append(btn)

                page = QWidget()
                page_lay = QVBoxLayout(page)
                page_lay.setContentsMargins(0, 4, 0, 0)
                page_lay.setSpacing(10)
                for group in spec.get('groups', ()):
                    if group in groups:
                        page_lay.addWidget(
                            self._build_group_widget(group, groups.pop(group), class_name)
                        )
                page_lay.addStretch(1)
                stack.addWidget(page)

            self._tab_stack = stack
            root.addWidget(tab_bar)
            root.addWidget(stack)
            idx = min(self._active_tab_index, max(0, len(tab_specs) - 1))
            self.set_active_tab(idx)

        # 万一还有未归入 tab 的剩余分组，按常规卡片兜底追加
        for group in self._ordered_group_names(groups):
            root.addWidget(self._build_group_widget(group, groups.pop(group), class_name))

        # 折叠卡片（高级 / 调试）放在最后、页脚之前
        for group in ('advanced', 'debug'):
            group_fields = fold_source.get(group)
            if group_fields:
                root.addWidget(self._build_fold_card(group, group_fields, class_name))

        footer = QHBoxLayout()
        footer.setContentsMargins(0, 4, 0, 0)
        self._reset_all = QPushButton(i18n.t(self._lang, 'reset_section'))
        self._reset_all.clicked.connect(self.reset_all)
        self._count_label = QLabel()
        self._count_label.setObjectName('Muted')
        footer.addWidget(self._reset_all)
        footer.addStretch(1)
        footer.addWidget(self._count_label)
        root.addLayout(footer)
        root.addStretch(1)

        self.refresh_visibility()

    def set_active_tab(self, index_or_id: int | str) -> None:
        if self._tab_stack is None or not self._tab_specs:
            return
        if isinstance(index_or_id, str):
            idx = next(
                (i for i, spec in enumerate(self._tab_specs) if spec.get('id') == index_or_id),
                0,
            )
        else:
            idx = max(0, min(int(index_or_id), len(self._tab_specs) - 1))
        self._active_tab_index = idx
        self._tab_stack.setCurrentIndex(idx)
        for i in range(self._tab_stack.count()):
            page = self._tab_stack.widget(i)
            policy = QSizePolicy.Policy.Preferred if i == idx else QSizePolicy.Policy.Ignored
            page.setSizePolicy(QSizePolicy.Policy.Preferred, policy)
            page.updateGeometry()
        self._tab_stack.updateGeometry()
        self.updateGeometry()
        for i, btn in enumerate(self._tab_buttons):
            btn.setProperty('active', 'true' if i == idx else 'false')
            theme.restyle(btn)

    def current_tab_id(self) -> str:
        if not self._tab_specs:
            return ''
        return str(self._tab_specs[self._active_tab_index].get('id', ''))

    # ------------------------------------------------------------ 高级设置折叠
    def _advanced_buckets(self, fields: list[ConfigField],
                          class_name: str) -> list[tuple[str, list[ConfigField]]]:
        """高级字段按功能子分组；没登记子分组的类/字段走「其他」或整体平铺。"""
        spec = i18n.advanced_subgroups(class_name)
        if not spec:
            return [('', fields)]
        index = {key: i for i, (_sub, keys) in enumerate(spec) for key in keys}
        buckets: dict[int, list[ConfigField]] = {}
        order: list[int] = []
        rest: list[ConfigField] = []
        for field in fields:
            i = index.get(field.key)
            if i is None:
                rest.append(field)
                continue
            if i not in buckets:
                buckets[i] = []
                order.append(i)
            buckets[i].append(field)
        out = [(spec[i][0], buckets[i]) for i in order]
        if rest:
            out.append(('adv_other', rest))
        return out

    def _make_two_col_grid(self, group_fields: list[ConfigField],
                           class_name: str) -> QGridLayout:
        """字段列表 → 两列网格（行内自登记 self._rows）。"""
        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(14)
        grid.setVerticalSpacing(2)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)
        grid_items: list[tuple[ParamRow, bool]] = []
        for field in group_fields:
            row = self._make_row(field, class_name)
            self._rows[field.key] = row
            grid_items.append((row, field.key in _FULL_ROW_KEYS))
        self._dynamic_grids.append((grid, grid_items))
        self._reflow_grid(grid, grid_items, {f.key for f in group_fields})
        return grid

    @staticmethod
    def _reflow_grid(
        grid: QGridLayout,
        items: list[tuple[ParamRow, bool]],
        visible: set[str],
    ) -> None:
        while grid.count():
            grid.takeAt(0)
        line = column = 0
        for row, full_row in items:
            if row.key() not in visible:
                continue
            if full_row:
                if column == 1:
                    line += 1
                    column = 0
                grid.addWidget(row, line, 0, 1, 2)
                line += 1
                continue
            grid.addWidget(row, line, column)
            column += 1
            if column > 1:
                column = 0
                line += 1

    def _on_advanced_toggled(self, checked: bool) -> None:
        toggle = self.sender()
        if not isinstance(toggle, QToolButton):
            return
        toggle.setArrowType(Qt.DownArrow if checked else Qt.RightArrow)
        for btn, section in self._fold_bars:
            if btn is toggle:
                section.setVisible(checked)
                break
        if any(toggle is b for b, _ks in self._fold_groups.values()):
            self._refresh_count()

    # ------------------------------------------------------------ 取值
    def values(self) -> dict[str, Any]:
        return {key: row.value() for key, row in self._rows.items()}

    def set_value(self, key: str, value: Any, emit: bool = False) -> None:
        row = self._rows.get(key)
        if row is None:
            return
        if emit:
            row.set_value(value, emit=True)  # 行会发 valueChanged -> _on_row_changed
            return
        row.set_value(value)
        self._values[key] = row.value()
        if self._is_visibility_dependency(key):
            self.refresh_visibility()
        else:
            self._refresh_count()

    def _is_in_collapsed_fold(self, key: str) -> bool:
        for toggle, keys in self._fold_groups.values():
            if key in keys and not toggle.isChecked():
                return True
        return False

    def reset_all(self) -> None:
        """恢复本段默认：只动当前逻辑可见（且未收起在折叠卡内）的行。"""
        for key, row in self._rows.items():
            if key in self._logical_visible and not self._is_in_collapsed_fold(key):
                row.set_value(row._field.default, emit=True)

    def modified_count(self) -> int:
        return sum(
            1 for key, row in self._rows.items()
            if key in self._logical_visible
            and not self._is_in_collapsed_fold(key)
            and row._is_modified()
        )

    def _is_visibility_dependency(self, key: str) -> bool:
        class_name = self._cls.__name__ if self._cls is not None else ''
        return key in i18n.visibility_dependencies(class_name)

    def refresh_visibility(self) -> None:
        """按可见性规则显隐行、卡片、描述与标签页标题（不重建表单，焦点与滚动位置保持）。"""
        visible = {f.key for f in self._visible_fields()}
        self._logical_visible = visible
        class_name = self._cls.__name__ if self._cls is not None else ''
        merged = self._merged_values()

        for key, row in self._rows.items():
            row.setVisible(key in visible)

        for grid, items in self._dynamic_grids:
            self._reflow_grid(grid, items, visible)

        for group, keys in self._group_fields.items():
            any_vis = any(k in visible for k in keys)
            card = self._group_cards.get(group)
            if card is not None:
                card.setVisible(any_vis)
            title = self._group_titles.get(group)
            if title is not None:
                title.setVisible(any_vis)
            desc = self._group_descs.get(group)
            if desc is not None:
                text = i18n.group_desc(self._lang, class_name, group, merged)
                desc.setText(text)
                desc.setVisible(bool(text))

        seen_first_adv = False
        for group, keys in self._group_fields.items():
            if not group.startswith('adv:'):
                continue
            any_vis = any(k in visible for k in keys)
            sep = self._group_dividers.get(group)
            if any_vis:
                if sep is not None:
                    sep.setVisible(seen_first_adv)
                seen_first_adv = True
            elif sep is not None:
                sep.setVisible(False)

        self._refresh_tab_texts(merged)
        self._refresh_count()

    def _refresh_tab_texts(self, merged: dict[str, Any] | None = None) -> None:
        if not self._tab_specs or not self._tab_buttons:
            return
        if merged is None:
            merged = self._merged_values()
        for spec, btn in zip(self._tab_specs, self._tab_buttons):
            tbf = spec.get('title_by_field')
            if tbf:
                dep, mapping = tbf
                entry = mapping.get(str(merged.get(dep, ''))) or next(iter(mapping.values()))
                base = entry.get(self._lang) or entry.get('en') or spec.get('id', '')
            else:
                base = spec.get(self._lang) or spec.get('en') or spec.get('id', '')
            tab_keys = [
                k for g in spec.get('groups', ())
                for k in self._group_fields.get(g, ())
            ]
            mod = sum(
                1 for k in tab_keys
                if k in self._logical_visible and k in self._rows and self._rows[k]._is_modified()
            )
            btn.setText(f'{base} ({mod})' if mod else base)

    def _on_row_changed(self, key: str, value: Any) -> None:
        self._values[key] = value
        if self._is_visibility_dependency(key):
            self.refresh_visibility()
        else:
            self._refresh_count()
        self.changed.emit(key, value)

    def _refresh_count(self) -> None:
        self._refresh_tab_texts()
        if self._count_label is None or self._reset_all is None:
            return
        count = self.modified_count()
        self._count_label.setText(
            i18n.t(self._lang, 'modified_fmt', n=count) if count else i18n.t(self._lang, 'no_modified')
        )
        self._reset_all.setEnabled(count > 0)

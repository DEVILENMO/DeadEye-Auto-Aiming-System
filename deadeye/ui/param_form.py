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
from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from deadeye import paths
from deadeye.base.configurable import ConfigField, ConfigurableMixin
from deadeye.ui import i18n, theme
from deadeye.ui.widgets import ToggleSwitch

_LABEL_WIDTH = 168


class ParamRow(QWidget):
    """一个字段一行：标签 → 控件 → 恢复默认。"""

    valueChanged = Signal(object)

    def __init__(self, field: ConfigField, class_name: str, lang: str, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName('ParamRow')
        # 普通 QWidget 子类默认不画 QSS 的背景与边框，必须显式开启
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self._field = field
        self._class_name = class_name
        self._lang = lang

        self._full_label = i18n.field_label(lang, class_name, field.key, field.label)
        self._label = QLabel()
        self._label.setFixedWidth(_LABEL_WIDTH)
        self._elide_label(_LABEL_WIDTH)

        self._reset = QPushButton('↺')
        self._reset.setObjectName('ResetBtn')
        self._reset.setFixedWidth(26)
        self._reset.setToolTip(i18n.t(lang, 'reset_default'))
        self._reset.clicked.connect(self.reset_to_default)
        self._reset.hide()

        self.setProperty('modified', 'false')
        self.setProperty('invalid', 'false')

    # ------------------------------------------------------------ 公共部分
    def _elide_label(self, width: int) -> None:
        """长标签省略显示，完整文案放进悬停提示。"""
        metrics = self._label.fontMetrics()
        self._label.setText(
            metrics.elidedText(self._full_label, Qt.TextElideMode.ElideRight, width)
        )
        self._label.setToolTip(self._tooltip())

    def _tooltip(self) -> str:
        f = self._field
        parts = [
            self._full_label,
            f"{i18n.t(self._lang, 'tooltip_key')}: {f.key}",
            f"{i18n.t(self._lang, 'tooltip_default')}: {f.default}",
        ]
        if f.min_value is not None or f.max_value is not None:
            parts.append(
                f"{i18n.t(self._lang, 'tooltip_range')}: {f.min_value} ~ {f.max_value}"
            )
        return '\n'.join(parts)

    def _assemble(self, control: QWidget) -> None:
        layout = QHBoxLayout(self)
        layout.setContentsMargins(8, 2, 4, 2)
        layout.setSpacing(8)
        layout.addWidget(self._label)
        layout.addWidget(control, 1)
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
        modified = self._is_modified()
        self._reset.setVisible(modified)
        self.setProperty('modified', 'true' if modified else 'false')
        theme.restyle(self)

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
    def __init__(self, field, class_name, lang, parent=None):
        super().__init__(field, class_name, lang, parent)
        self._switch = ToggleSwitch()
        self._switch.toggled.connect(lambda _checked: self._emit())
        # 开关很窄，把余量让给标签，长文案不必省略
        self._label.setFixedWidth(0)
        self._label.setMinimumWidth(_LABEL_WIDTH)
        self._label.setMaximumWidth(320)
        self._elide_label(320)
        self._assemble(self._switch)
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
                self._field.path_filetypes or [],
            )
        if chosen:
            self._edit.setText(chosen)
            self._edit.setCursorPosition(0)


class NumericRow(ParamRow):
    """滑块 + 微调框联动。滑块按 step 网格取值，微调框允许范围内任意精度。"""

    def __init__(self, field, class_name, lang, parent=None):
        super().__init__(field, class_name, lang, parent)
        is_int = field.field_type == 'int'
        low = float(field.min_value if field.min_value is not None else 0)
        high = float(field.max_value if field.max_value is not None else max(low + 1.0, abs(float(field.default)) * 2 or 1.0))
        step = float(field.step) if field.step else (1.0 if is_int else max((high - low) / 200.0, 1e-6))

        self._low, self._high, self._step = low, high, step
        self._steps = max(1, min(int(round((high - low) / step)), 20000))
        self._syncing = False

        if is_int:
            self._spin: QSpinBox | QDoubleSpinBox = QSpinBox()
            self._spin.setRange(int(low), int(high))
            self._spin.setSingleStep(max(1, int(round(step))))
        else:
            self._spin = QDoubleSpinBox()
            self._spin.setDecimals(2 if step >= 0.01 else 3)
            self._spin.setRange(low, high)
            self._spin.setSingleStep(step)
        self._spin.setFixedWidth(96)
        self._spin.valueChanged.connect(self._on_spin)

        self._slider = QSlider(Qt.Orientation.Horizontal)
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


class ParamForm(QWidget):
    """一个模块的全部可调参数，按分组两列排布。"""

    changed = Signal(str, object)  # key, value

    def __init__(self, module_cls: type | None, lang: str, values: dict | None = None,
                 parent: QWidget | None = None):
        super().__init__(parent)
        self._cls = module_cls
        self._lang = lang
        self._values: dict[str, Any] = dict(values or {})
        self._rows: dict[str, ParamRow] = {}
        self._group_titles: dict[str, QLabel] = {}
        self._group_fields: dict[str, list[str]] = {}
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

    def _make_row(self, field: ConfigField, class_name: str) -> ParamRow:
        row_cls = _ROW_TYPES.get(field.field_type, TextRow)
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

        # 开关被运行条接管的提示：按 spec 与 _all_fields 的差判断，不能用可见字段数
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

        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(14)
        grid.setVerticalSpacing(2)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)

        groups: dict[str, list[ConfigField]] = {}
        for field in fields:
            groups.setdefault(i18n.field_group(class_name, field.key), []).append(field)

        self._group_titles = {}
        self._group_fields = {}
        line = 0
        for group, group_fields in groups.items():
            title = QLabel(i18n.group_label(self._lang, group))
            title.setObjectName('GroupTitle')
            grid.addWidget(title, line, 0, 1, 2)
            self._group_titles[group] = title
            self._group_fields[group] = [f.key for f in group_fields]
            line += 1
            column = 0
            for field in group_fields:
                row = self._make_row(field, class_name)
                grid.addWidget(row, line, column)
                self._rows[field.key] = row
                column += 1
                if column > 1:
                    column = 0
                    line += 1
            if column == 1:
                line += 1

        root.addLayout(grid)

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

    def reset_all(self) -> None:
        """恢复本段默认：只动可见行，隐藏行保持原值（换模式不丢参数）。"""
        for row in self._rows.values():
            if not row.isHidden():
                row.set_value(row._field.default, emit=True)

    def modified_count(self) -> int:
        return sum(1 for row in self._rows.values()
                   if not row.isHidden() and row._is_modified())

    def _is_visibility_dependency(self, key: str) -> bool:
        class_name = self._cls.__name__ if self._cls is not None else ''
        return any(dep == key and cls == class_name
                   for (cls, _k), (dep, _allowed) in i18n.FIELD_VISIBILITY.items())

    def refresh_visibility(self) -> None:
        """按 FIELD_VISIBILITY 显隐行与分组标题（不重建表单，焦点与滚动位置保持）。"""
        visible = {f.key for f in self._visible_fields()}
        for key, row in self._rows.items():
            row.setVisible(key in visible)
        for group, keys in self._group_fields.items():
            title = self._group_titles.get(group)
            if title is not None:
                title.setVisible(any(k in visible for k in keys))
        self._refresh_count()

    def _on_row_changed(self, key: str, value: Any) -> None:
        self._values[key] = value
        if self._is_visibility_dependency(key):
            self.refresh_visibility()
        else:
            self._refresh_count()
        self.changed.emit(key, value)

    def _refresh_count(self) -> None:
        if self._count_label is None or self._reset_all is None:
            return
        count = self.modified_count()
        self._count_label.setText(
            i18n.t(self._lang, 'modified_fmt', n=count) if count else i18n.t(self._lang, 'no_modified')
        )
        self._reset_all.setEnabled(count > 0)

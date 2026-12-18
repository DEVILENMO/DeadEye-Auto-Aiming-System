# coding: utf-8
# cython: language_level=3
"""程序设置页：键位绑定、程序级参数与界面外观（主题/语言）。

不属于检测流水线本身的设置都放这里：
- 键位绑定：辅助瞄准 开/关（全局热键，游戏里也能按）
- 程序性能：AI帧率上限（落在追踪模块的参数里，随设置持久化）
- 界面外观：主题模式与界面语言
"""
from __future__ import annotations

from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from deadeye.ui import i18n, theme
from deadeye.ui.widgets import GuardedDoubleSpinBox

# 可绑定的键名（pynput 命名，全小写）：F1~F12 + 字母 + 数字
_BINDABLE = [f'f{i}' for i in range(1, 13)] + \
            [chr(ord('a') + i) for i in range(26)] + [str(d) for d in range(10)]

_QT_TO_NAME: dict[int, str] = {}
for _i, _name in enumerate(_BINDABLE):
    if len(_name) == 2 and _name.startswith('f'):
        _QT_TO_NAME[Qt.Key_F1 + _i] = _name          # F1..F12 连续
    elif len(_name) == 1 and _name.isdigit():
        _QT_TO_NAME[Qt.Key_0 + int(_name)] = _name
    elif len(_name) == 1:
        _QT_TO_NAME[Qt.Key_A + (ord(_name) - ord('a'))] = _name


def key_display(lang: str, name: str) -> str:
    return name.upper()


class HotkeyButton(QPushButton):
    """点击进入捕获模式，按下一个可绑定键即完成设置（Esc 取消）。"""

    hotkeyCaptured = Signal(str)   # 键名（小写）

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._capturing = False
        self._current = ''
        self.clicked.connect(self._start_capture)

    def _start_capture(self) -> None:
        self._capturing = True
        self.setFocus()
        self.setText(i18n.t(self._lang_of(), 'hotkey_capture'))

    def _lang_of(self) -> str:
        w = self.parent()
        while w is not None and not hasattr(w, '_lang'):
            w = w.parent()
        return getattr(w, '_lang', 'zh') if w is not None else 'zh'

    def keyPressEvent(self, event) -> None:  # noqa: N802
        if not self._capturing:
            super().keyPressEvent(event)
            return
        key = event.key()
        if key == Qt.Key_Escape:
            self._capturing = False
            self.setText(key_display('zh', self._current) if self._current else self._current)
            return
        name = _QT_TO_NAME.get(key)
        if name is not None:
            self._capturing = False
            self.setText(key_display('zh', name))
            self.hotkeyCaptured.emit(name)

    def set_key(self, name: str) -> None:
        self._current = name
        self.setText(key_display('zh', name))


class AppSettingsPage(QWidget):
    """程序设置：热键绑定 + 性能参数 + 界面外观（主题/语言）。"""

    hotkeyChanged = Signal(str, str)            # action('aim'), key name
    perfChanged = Signal(str, object)           # key, value（写入 DeadEyeCore 参数）
    themeChanged = Signal(str)                  # 'system' | 'light' | 'dark'
    languageChanged = Signal(str)               # 'en' | 'zh'

    def __init__(self, lang: str, values: dict[str, Any],
                 hotkeys: dict[str, str] | None = None,
                 theme_mode: str = 'system',
                 parent: QWidget | None = None):
        super().__init__(parent)
        self._lang = lang
        self._values = dict(values or {})
        self._hotkeys = dict(hotkeys or {'aim': 'f6'})
        self._theme_mode = theme_mode if theme_mode in theme.MODES else 'system'
        self._build()

    # ------------------------------------------------------------ 构建
    def _build(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)

        # 键位绑定卡
        keys_card = QFrame()
        keys_card.setObjectName('Card')
        keys_layout = QVBoxLayout(keys_card)
        keys_layout.setContentsMargins(10, 8, 10, 10)
        keys_layout.setSpacing(6)
        self._hotkeys_title = QLabel()
        self._hotkeys_title.setObjectName('GroupTitle')
        keys_layout.addWidget(self._hotkeys_title)
        self._hotkey_rows: dict[str, tuple[QLabel, HotkeyButton]] = {}
        for action in ('aim',):
            label = QLabel()
            button = HotkeyButton()
            button.set_key(self._hotkeys.get(action, 'f6'))
            button.hotkeyCaptured.connect(lambda name, a=action: self._on_hotkey(a, name))
            row = QHBoxLayout()
            row.setContentsMargins(0, 0, 0, 0)
            row.addWidget(label, 1)
            row.addWidget(button)
            holder = QWidget()
            holder.setLayout(row)
            keys_layout.addWidget(holder)
            self._hotkey_rows[action] = (label, button)
        layout.addWidget(keys_card)

        # 性能卡（值落在 DeadEyeCore 参数里，与追踪段共用持久化）
        perf_card = QFrame()
        perf_card.setObjectName('Card')
        perf_layout = QVBoxLayout(perf_card)
        perf_layout.setContentsMargins(10, 8, 10, 10)
        perf_layout.setSpacing(6)
        self._perf_title = QLabel()
        self._perf_title.setObjectName('GroupTitle')
        perf_layout.addWidget(self._perf_title)
        from deadeye.core import DeadEyeCore
        core_defaults = {f.key: f.default for f in DeadEyeCore.get_config_spec()}
        self._perf_spins: dict[str, QDoubleSpinBox] = {}
        for key in ('inference_fps_limit',):
            label = QLabel(i18n.field_label(self._lang, 'DeadEyeCore', key, key))
            spin = GuardedDoubleSpinBox()
            spin.setRange(0.0, 1000.0)
            spin.setDecimals(0)
            spin.setSingleStep(5.0)
            spin.setValue(float(self._values.get(key, core_defaults.get(key, 100.0))))
            spin.valueChanged.connect(lambda v, k=key: self.perfChanged.emit(k, float(v)))
            row = QHBoxLayout()
            row.setContentsMargins(0, 0, 0, 0)
            row.addWidget(label, 1)
            row.addWidget(spin)
            holder = QWidget()
            holder.setLayout(row)
            perf_layout.addWidget(holder)
            self._perf_spins[key] = spin
        layout.addWidget(perf_card)

        # 界面外观卡（主题与语言）
        appearance_card = QFrame()
        appearance_card.setObjectName('Card')
        appearance_layout = QVBoxLayout(appearance_card)
        appearance_layout.setContentsMargins(10, 8, 10, 10)
        appearance_layout.setSpacing(6)
        self._appearance_title = QLabel()
        self._appearance_title.setObjectName('GroupTitle')
        appearance_layout.addWidget(self._appearance_title)

        self._theme_label = QLabel()
        self._theme_combo = QComboBox()
        for mode in theme.MODES:
            self._theme_combo.addItem(i18n.t(self._lang, f'theme_{mode}'), mode)
        self._theme_combo.setCurrentIndex(max(0, theme.MODES.index(self._theme_mode)))
        self._theme_combo.currentIndexChanged.connect(self._on_theme_combo)
        theme_row = QHBoxLayout()
        theme_row.setContentsMargins(0, 0, 0, 0)
        theme_row.addWidget(self._theme_label, 1)
        theme_row.addWidget(self._theme_combo)
        theme_holder = QWidget()
        theme_holder.setLayout(theme_row)
        appearance_layout.addWidget(theme_holder)

        self._lang_label = QLabel()
        self._lang_combo = QComboBox()
        for code, name in i18n.LANGUAGES:
            self._lang_combo.addItem(name, code)
        lang_codes = [c for c, _ in i18n.LANGUAGES]
        self._lang_combo.setCurrentIndex(lang_codes.index(self._lang) if self._lang in lang_codes else 0)
        self._lang_combo.currentIndexChanged.connect(self._on_lang_combo)
        lang_row = QHBoxLayout()
        lang_row.setContentsMargins(0, 0, 0, 0)
        lang_row.addWidget(self._lang_label, 1)
        lang_row.addWidget(self._lang_combo)
        lang_holder = QWidget()
        lang_holder.setLayout(lang_row)
        appearance_layout.addWidget(lang_holder)

        layout.addWidget(appearance_card)
        layout.addStretch(1)
        self.rebuild_texts(self._lang)

    # ------------------------------------------------------------ 更新
    def _on_hotkey(self, action: str, name: str) -> None:
        self._hotkeys[action] = name
        self._hotkey_rows[action][1].set_key(name)
        self.hotkeyChanged.emit(action, name)

    def _on_theme_combo(self, _index: int) -> None:
        mode = str(self._theme_combo.currentData() or 'system')
        if mode not in theme.MODES or mode == self._theme_mode:
            return
        self._theme_mode = mode
        self.themeChanged.emit(mode)

    def _on_lang_combo(self, _index: int) -> None:
        code = str(self._lang_combo.currentData() or 'zh')
        if code not in ('en', 'zh') or code == self._lang:
            return
        self._lang = code
        self.languageChanged.emit(code)

    def set_theme_mode(self, mode: str) -> None:
        if mode not in theme.MODES:
            mode = 'system'
        self._theme_mode = mode
        self._theme_combo.blockSignals(True)
        idx = self._theme_combo.findData(mode)
        self._theme_combo.setCurrentIndex(idx if idx >= 0 else 0)
        self._theme_combo.blockSignals(False)

    def hotkeys(self) -> dict[str, str]:
        return dict(self._hotkeys)

    def set_hotkey_display(self, action: str, name: str) -> None:
        self._hotkeys[action] = name
        row = self._hotkey_rows.get(action)
        if row is not None:
            row[1].set_key(name)

    def rebuild_texts(self, lang: str) -> None:
        self._lang = lang
        self._hotkeys_title.setText(i18n.t(lang, 'app_hotkeys_title'))
        self._perf_title.setText(i18n.t(lang, 'app_perf_title'))
        self._hotkey_rows['aim'][0].setText(i18n.t(lang, 'app_hotkey_aim'))
        for key, spin in self._perf_spins.items():
            label = self._perf_label_of(key)
            if label is not None:
                label.setText(i18n.field_label(lang, 'DeadEyeCore', key, key))
        self._appearance_title.setText(i18n.t(lang, 'app_appearance_title'))
        self._theme_label.setText(i18n.t(lang, 'theme'))
        self._lang_label.setText(i18n.t(lang, 'language'))
        self._theme_combo.blockSignals(True)
        for i in range(self._theme_combo.count()):
            mode = str(self._theme_combo.itemData(i) or 'system')
            self._theme_combo.setItemText(i, i18n.t(lang, f'theme_{mode}'))
        self._theme_combo.blockSignals(False)
        self._lang_combo.blockSignals(True)
        lang_idx = self._lang_combo.findData(lang)
        self._lang_combo.setCurrentIndex(lang_idx if lang_idx >= 0 else 0)
        self._lang_combo.blockSignals(False)

    def _perf_label_of(self, key: str) -> QLabel | None:
        holder = self._perf_spins[key].parentWidget()
        labels = holder.findChildren(QLabel)
        return labels[0] if labels else None

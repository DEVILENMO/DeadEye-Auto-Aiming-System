# coding: utf-8
# cython: language_level=3
"""
主题：浅色 / 深色两套调色板令牌 + QSS 生成 + 跟随系统。

约定：界面里**不写死任何颜色**，全部走这里的令牌；自绘控件在 ``paintEvent``
里调 :func:`current_tokens` 取色，并连上 :data:`bus` 的 ``changed`` 信号重绘。
这样切换主题时不会漏色。
"""
from __future__ import annotations

from string import Template

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtGui import QColor, QGuiApplication, QPalette
from PySide6.QtWidgets import QApplication

MODES = ('system', 'light', 'dark')

TOKENS: dict[str, dict[str, str]] = {
    'light': {
        'bg': '#F3F4F6',
        'panel': '#FFFFFF',
        'panel_alt': '#F1F3F5',
        'border': '#D9DDE3',
        'border_strong': '#BFC6CF',
        'text': '#1B1F27',
        'text_muted': '#5E6673',
        'accent': '#2563EB',
        'accent_hover': '#1D4ED8',
        'accent_text': '#FFFFFF',
        'selection': '#E5EDFD',
        'hover': '#ECEEF1',
        'row_modified': '#F5F8FE',
        'ok': '#1A7F37',
        'warn': '#9A6700',
        'err': '#CF222E',
        'err_bg': '#FDECEA',
        'modified': '#2563EB',
        'knob': '#FFFFFF',
    },
    'dark': {
        'bg': '#12141A',
        'panel': '#1B1E25',
        'panel_alt': '#23272F',
        'border': '#2E333D',
        'border_strong': '#3D4450',
        'text': '#E6E9EF',
        'text_muted': '#8B93A1',
        'accent': '#3B82F6',
        'accent_hover': '#60A5FA',
        'accent_text': '#FFFFFF',
        'selection': '#1D2942',
        'hover': '#262B34',
        'row_modified': '#1A2130',
        'ok': '#3FB950',
        'warn': '#D29922',
        'err': '#F85149',
        'err_bg': '#2A1A1C',
        'modified': '#3B82F6',
        'knob': '#FFFFFF',
    },
}

_QSS = Template("""
QWidget { color: $text; font-size: 13px; }
QMainWindow, QDialog { background: $bg; }
#Root { background: $bg; }
#Card { background: $panel; border: 1px solid $border; border-radius: 10px; }
#Rail { background: $panel; border-right: 1px solid $border; }
QLabel { background: transparent; }

#Brand { font-size: 18px; font-weight: 700; letter-spacing: 1px; }
#BrandSub { color: $text_muted; font-size: 12px; }
#H1 { font-size: 19px; font-weight: 600; }
#H2 { font-size: 14px; font-weight: 600; }
#Muted { color: $text_muted; }
#Hint { color: $text_muted; font-size: 12px; }
#GroupTitle { color: $text; font-size: 13px; font-weight: 600; }
#SectionDesc { color: $text_muted; font-size: 12px; }
#SubGroupTitle { color: $text_muted; font-size: 12px; font-weight: 600; padding-top: 6px; }
#SectionCard, #FoldCard { background: $panel; border: 1px solid $border; border-radius: 10px; }
#SectionHeader { border-bottom: 1px solid $border; }
#SubDivider { background: $border; border: none; max-height: 1px; }
#FormTabBar { background: $panel_alt; border: 1px solid $border; border-radius: 9px; }
QPushButton#FormTab {
    background: transparent; border: 1px solid transparent; border-radius: 7px;
    padding: 6px 14px; color: $text_muted; font-weight: 600;
}
QPushButton#FormTab:hover { color: $text; background: $hover; }
QPushButton#FormTab[active="true"] { background: $panel; color: $accent; border-color: $border; }
QToolButton#AdvancedToggle {
    background: transparent; border: none; color: $text;
    font-size: 13px; font-weight: 600; padding: 8px 12px; text-align: left;
}
QToolButton#AdvancedToggle:hover { color: $accent; }
QPushButton#MiniBtn {
    background: $panel_alt; border: 1px solid $border; border-radius: 6px;
    padding: 3px 10px; font-size: 12px; color: $text_muted;
}
QPushButton#MiniBtn:hover { color: $accent; border-color: $accent; }
QPushButton#MiniBtn[active="true"] {
    background: $selection; color: $accent; border-color: $accent;
}
#SectionLabel { color: $text_muted; font-size: 11px; font-weight: 600; letter-spacing: 1px; }
#FpsValue { font-size: 22px; font-weight: 700; }
#FpsLabel { color: $text_muted; font-size: 11px; font-weight: 600; letter-spacing: 1px; }
#StatusGroup { background: $panel; border: 1px solid $border; border-radius: 10px; }
#StatusGroupInner { background: transparent; }
#StatusCell { background: transparent; }
#PanelTitle { color: $text_muted; font-size: 11px; font-weight: 700; letter-spacing: 1.5px; }
#GroupDot { color: $border_strong; font-size: 11px; }
#GroupDot[runState="running"] { color: $ok; }
#GroupDot[runState="starting"] { color: $accent; }
#PanelRule { background: $border; border: none; }
#SlotValue { color: $text; font-size: 19px; font-weight: 700; min-height: 24px; }
#SlotValue[dense="true"] { font-size: 15px; }
#SlotValue[tone="neutral"] { color: $text; }
#SlotValue[tone="ok"] { color: $ok; }
#SlotValue[tone="warn"] { color: $warn; }
#SlotValue[tone="err"] { color: $err; }
#SlotLabel { color: $text_muted; font-size: 11px; font-weight: 600; letter-spacing: 1px; }

#NavItem { background: transparent; border: 1px solid transparent; border-radius: 8px; }
#NavItem:hover { background: $hover; }
#NavItem[selected="true"] { background: $selection; border-color: $accent; }
#NavIndex { color: $text_muted; font-size: 11px; font-weight: 700; }
#NavTitle { font-size: 13px; font-weight: 600; }
#NavModule { color: $text_muted; font-size: 11px; }

QPushButton { background: $panel_alt; border: 1px solid $border; border-radius: 8px; padding: 6px 14px; }
QPushButton:hover { background: $hover; border-color: $border_strong; }
QPushButton:disabled { color: $text_muted; border-color: $border; }
QPushButton#Primary { background: $accent; border: none; color: $accent_text; font-weight: 600; padding: 9px 18px; }
QPushButton#Primary:hover { background: $accent_hover; }
QPushButton#Primary:disabled { background: $border; color: $text_muted; }
QPushButton#Danger { background: transparent; color: $err; border: 1px solid $err; }
QPushButton#Danger:hover { background: $err_bg; }
QPushButton#Danger:disabled { color: $text_muted; border-color: $border; }
QPushButton#ResetBtn { background: transparent; border: none; color: $text_muted; padding: 2px 6px; font-size: 12px; }
QPushButton#ResetBtn:hover { color: $accent; }
QToolButton#HelpBtn {
    background: $panel_alt; border: 1px solid $border; border-radius: 9px;
    color: $text_muted; font-size: 11px; padding: 0px;
}
QToolButton#HelpBtn:hover { border-color: $accent; color: $accent; }
QPushButton#RailMenu {
    background: $panel_alt; border: 1px solid $border; border-radius: 6px;
    padding: 4px 8px; min-height: 22px; text-align: left;
}
QPushButton#RailMenu:hover { background: $hover; border-color: $border_strong; }

QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {
    background: $panel_alt; border: 1px solid $border; border-radius: 6px; padding: 4px 8px; min-height: 22px;
}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus { border-color: $accent; }
QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled { color: $text_muted; }
QComboBox::drop-down { border: none; width: 18px; }
QComboBox QAbstractItemView {
    background: $panel; border: 1px solid $border_strong; outline: none;
    selection-background-color: $selection; selection-color: $text;
}
QSpinBox::up-button, QSpinBox::down-button,
QDoubleSpinBox::up-button, QDoubleSpinBox::down-button { width: 14px; border: none; background: transparent; }

QSlider::groove:horizontal { height: 4px; background: $border; border-radius: 2px; }
QSlider::sub-page:horizontal { background: $accent; border-radius: 2px; }
QSlider::handle:horizontal { background: $text; width: 12px; margin: -5px 0; border-radius: 6px; }
QSlider::handle:horizontal:hover { background: $accent; }
QSlider::handle:horizontal:disabled { background: $border_strong; }

#ParamRow { border-radius: 6px; }
#ParamRow[invalid="true"] QLineEdit { border-color: $err; }

QScrollArea { border: none; background: transparent; }
QScrollBar:vertical { background: transparent; width: 10px; margin: 2px; }
QScrollBar::handle:vertical { background: $border_strong; border-radius: 5px; min-height: 28px; }
QScrollBar::handle:vertical:hover { background: $text_muted; }
QScrollBar::add-line, QScrollBar::sub-line { height: 0; width: 0; }
QScrollBar::add-page, QScrollBar::sub-page { background: transparent; }

QMenu {
    background: $panel; border: 1px solid $border_strong; border-radius: 8px; padding: 4px;
}
QMenu::item { padding: 5px 26px 5px 10px; border-radius: 5px; }
QMenu::item:selected { background: $selection; color: $text; }
QMenu::item:disabled { color: $text_muted; }
QMenu::separator { height: 1px; background: $border; margin: 4px 8px; }

QToolTip { background: $panel; color: $text; border: 1px solid $border_strong; padding: 4px 6px; }
QCheckBox { spacing: 8px; }
""")


class _Bus(QObject):
    changed = Signal()


bus = _Bus()

_state: dict[str, str] = {'mode': 'system', 'resolved': 'dark'}
_connected = False


def current_tokens() -> dict[str, str]:
    return TOKENS[_state['resolved']]


def current_mode() -> str:
    return _state['mode']


def resolved_mode() -> str:
    return _state['resolved']


def _windows_apps_use_light_theme() -> bool:
    """Qt 报 Unknown 时的兜底：读 Windows 个性化设置。"""
    try:
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_CURRENT_USER,
            r'Software\Microsoft\Windows\CurrentVersion\Themes\Personalize',
        ) as key:
            value, _ = winreg.QueryValueEx(key, 'AppsUseLightTheme')
            return bool(value)
    except Exception:
        return True


def system_scheme() -> str:
    app = QGuiApplication.instance()
    if app is not None:
        hints = app.styleHints()
        if hasattr(hints, 'colorScheme'):
            scheme = hints.colorScheme()
            dark = getattr(Qt.ColorScheme, 'Dark', None) if hasattr(Qt, 'ColorScheme') else None
            light = getattr(Qt.ColorScheme, 'Light', None) if hasattr(Qt, 'ColorScheme') else None
            if dark is not None and scheme == dark:
                return 'dark'
            if light is not None and scheme == light:
                return 'light'
    return 'light' if _windows_apps_use_light_theme() else 'dark'


def resolve(mode: str) -> str:
    return mode if mode in ('light', 'dark') else system_scheme()


def _palette(tokens: dict[str, str]) -> QPalette:
    pal = QPalette()
    pal.setColor(QPalette.Window, QColor(tokens['bg']))
    pal.setColor(QPalette.Base, QColor(tokens['panel_alt']))
    pal.setColor(QPalette.AlternateBase, QColor(tokens['panel']))
    pal.setColor(QPalette.Text, QColor(tokens['text']))
    pal.setColor(QPalette.WindowText, QColor(tokens['text']))
    pal.setColor(QPalette.Button, QColor(tokens['panel_alt']))
    pal.setColor(QPalette.ButtonText, QColor(tokens['text']))
    pal.setColor(QPalette.Highlight, QColor(tokens['accent']))
    pal.setColor(QPalette.HighlightedText, QColor(tokens['accent_text']))
    pal.setColor(QPalette.ToolTipBase, QColor(tokens['panel']))
    pal.setColor(QPalette.ToolTipText, QColor(tokens['text']))
    pal.setColor(QPalette.PlaceholderText, QColor(tokens['text_muted']))
    return pal


def apply(app: QApplication, mode: str) -> str:
    """应用主题，返回实际生效的配色（light / dark）。"""
    global _connected

    mode = mode if mode in MODES else 'system'
    resolved = resolve(mode)
    tokens = TOKENS[resolved]
    _state['mode'] = mode
    _state['resolved'] = resolved

    app.setPalette(_palette(tokens))
    app.setStyleSheet(_QSS.substitute(tokens))

    if not _connected:
        hints = app.styleHints()
        if hasattr(hints, 'colorSchemeChanged'):
            hints.colorSchemeChanged.connect(_on_system_scheme_changed)
            _connected = True

    # 自绘控件在 paintEvent 里读令牌，不会因样式表变化自动重画，这里统一触发
    for widget in app.allWidgets():
        widget.update()

    bus.changed.emit()
    return resolved


def _on_system_scheme_changed(*_args) -> None:
    app = QApplication.instance()
    if app is not None and _state['mode'] == 'system':
        apply(app, 'system')


def restyle(widget) -> None:
    """属性变化后刷新样式（Qt 只在属性变化时重新匹配 QSS）。"""
    widget.style().unpolish(widget)
    widget.style().polish(widget)
    widget.update()

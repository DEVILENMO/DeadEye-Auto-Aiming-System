# coding: utf-8
# cython: language_level=3
"""小控件：开关、状态点、流水线导航项。

自绘控件一律在 ``paintEvent`` 里读 ``theme.current_tokens()``，不缓存颜色；
主题切换后由 ``theme.apply`` 统一触发重绘。
"""
from __future__ import annotations

from PySide6.QtCore import QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import (
    QAbstractButton,
    QFrame,
    QHBoxLayout,
    QLabel,
    QVBoxLayout,
    QWidget,
)

from deadeye.ui import theme

_DOT_COLORS = {
    'idle': 'border_strong',
    'busy': 'accent',
    'running': 'ok',
    'error': 'err',
    'unset': 'warn',
}


class ToggleSwitch(QAbstractButton):
    """两态开关（44×24），替代默认勾选框。"""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setCheckable(True)
        self.setFixedSize(44, 24)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def sizeHint(self) -> QSize:
        return QSize(44, 24)

    def minimumSizeHint(self) -> QSize:
        return QSize(44, 24)

    def paintEvent(self, event):
        tokens = theme.current_tokens()
        checked = self.isChecked()
        enabled = self.isEnabled()

        track = QColor(tokens['accent'] if checked else tokens['border_strong'])
        knob = QColor(tokens['knob'])
        if not enabled:
            track.setAlpha(110)
            knob.setAlpha(150)

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(track)
        painter.drawRoundedRect(QRectF(0, 3, 44, 18), 9, 9)
        painter.setBrush(knob)
        painter.drawEllipse(QRectF(26 if checked else 4, 5, 14, 14))


class StatusDot(QWidget):
    """8px 状态点：idle / busy / running / error / unset。"""

    def __init__(self, state: str = 'idle', parent: QWidget | None = None):
        super().__init__(parent)
        self.setFixedSize(10, 10)
        self._state = state

    def set_state(self, state: str) -> None:
        self._state = state
        self.update()

    def state(self) -> str:
        return self._state

    def paintEvent(self, event):
        tokens = theme.current_tokens()
        color = tokens[_DOT_COLORS.get(self._state, 'border_strong')]
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(color))
        painter.drawEllipse(QRectF(1, 1, 8, 8))


class NavItem(QFrame):
    """左栏的一个流水线阶段：序号 + 阶段名 + 当前模块 + 状态点。"""

    clicked = Signal(str)

    def __init__(self, stage_id: str, index: int, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName('NavItem')
        self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._stage_id = stage_id

        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(8)

        self.index_label = QLabel(str(index))
        self.index_label.setObjectName('NavIndex')
        self.index_label.setFixedWidth(14)
        self.index_label.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignHCenter)

        self.title_label = QLabel()
        self.title_label.setObjectName('NavTitle')
        self.module_label = QLabel()
        self.module_label.setObjectName('NavModule')

        text_col = QVBoxLayout()
        text_col.setContentsMargins(0, 0, 0, 0)
        text_col.setSpacing(1)
        text_col.addWidget(self.title_label)
        text_col.addWidget(self.module_label)

        self.dot = StatusDot()

        layout.addWidget(self.index_label)
        layout.addLayout(text_col, 1)
        layout.addWidget(self.dot, 0, Qt.AlignmentFlag.AlignVCenter)

        self.setProperty('selected', 'false')

    def stage_id(self) -> str:
        return self._stage_id

    def set_texts(self, title: str, module: str) -> None:
        self.title_label.setText(title)
        self.module_label.setText(module)

    def set_selected(self, selected: bool) -> None:
        self.setProperty('selected', 'true' if selected else 'false')
        theme.restyle(self)

    def set_state(self, state: str, tooltip: str = '') -> None:
        self.dot.set_state(state)
        self.setToolTip(tooltip)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit(self._stage_id)
        super().mousePressEvent(event)

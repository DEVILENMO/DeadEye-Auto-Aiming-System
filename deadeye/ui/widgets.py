# coding: utf-8
# cython: language_level=3
"""小控件：开关、状态点、流水线导航项。

自绘控件一律在 ``paintEvent`` 里读 ``theme.current_tokens()``，不缓存颜色；
主题切换后由 ``theme.apply`` 统一触发重绘。
"""
from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QAbstractButton,
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from deadeye.ui import i18n, theme


class GuardedSpinBox(QSpinBox):
    """禁用滚轮调节的 QSpinBox：滚轮事件一律交还外层滚动区。"""

    def wheelEvent(self, event):
        event.ignore()


class GuardedDoubleSpinBox(QDoubleSpinBox):
    """禁用滚轮调节的 QDoubleSpinBox：滚轮事件一律交还外层滚动区。"""

    def wheelEvent(self, event):
        event.ignore()


class GuardedSlider(QSlider):
    """禁用滚轮调节的 QSlider：滚轮事件一律交还外层滚动区。"""

    def wheelEvent(self, event):
        event.ignore()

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


class EyeButton(QAbstractButton):
    """左栏可见性开关：点一下把该模块从左栏收起来。

    图标恒为「睁眼」——因为被隐藏的段整行都不在左栏，没有机会显示另一种图标；
    状态由左栏「模块」菜单里的勾选呈现。实心瞳 = 该模块当前显示在左栏。
    """

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setCheckable(True)
        self.setChecked(True)
        self.setFixedSize(18, 18)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def sizeHint(self) -> QSize:
        return QSize(18, 18)

    def paintEvent(self, event):
        tokens = theme.current_tokens()
        shown = self.isChecked()
        color = QColor(tokens['text_muted'] if shown else tokens['border_strong'])
        if self.underMouse() or self.isDown():
            color = QColor(tokens['accent'])

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(color, 1.2))
        painter.setBrush(Qt.BrushStyle.NoBrush)

        path = QPainterPath()
        path.moveTo(2.0, 9.0)
        path.quadTo(9.0, 2.5, 16.0, 9.0)
        path.quadTo(9.0, 15.5, 2.0, 9.0)
        path.closeSubpath()
        painter.drawPath(path)

        if shown:
            painter.setBrush(color)
            painter.drawEllipse(QPointF(9.0, 9.0), 2.8, 2.8)
        else:
            painter.drawEllipse(QPointF(9.0, 9.0), 2.8, 2.8)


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
    """左栏的一个流水线阶段：序号 + 阶段名 + 当前模块 + 状态点。

    显隐由代码决定（模块存在与否），不再提供用户开关。
    """

    clicked = Signal(str)

    def __init__(self, stage_id: str, index: int, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName('NavItem')
        self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._stage_id = stage_id

        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 8, 8, 8)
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

    def set_index(self, index: int) -> None:
        self.index_label.setText(str(index))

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


class TargetSizePreviewOverlay(QWidget):
    """主窗口中心的最小目标尺寸 1:1 实时预览浮层（3 秒自动消失，鼠标穿透）。"""

    PREVIEW_DURATION_MS = 3000
    BODY_WIDTH_RATIO = 0.5

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        self._size_px = 0.0
        self._title = ''
        self._lang = 'zh'

        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(self.PREVIEW_DURATION_MS)
        self._timer.timeout.connect(self.hide)

        theme.bus.changed.connect(self.update)
        self.hide()

    def preview_box_logical_size(self) -> tuple[float, float]:
        """按设备像素比换算成 1:1 屏幕物理像素对应的逻辑宽高（以高度为基准，站姿宽约高的一半）。"""
        if self._size_px <= 0.0:
            return (0.0, 0.0)
        dpr = max(1.0, float(self.devicePixelRatioF()))
        box_h = max(8.0, self._size_px / dpr)
        box_w = max(4.0, box_h * self.BODY_WIDTH_RATIO)
        return (box_w, box_h)

    def show_preview(
        self,
        size_px: float,
        title: str = '',
        lang: str = 'zh',
        duration_ms: int = PREVIEW_DURATION_MS,
    ) -> None:
        self._size_px = max(0.0, float(size_px))
        self._title = str(title or '')
        self._lang = lang if lang in ('zh', 'en') else 'zh'

        if self._size_px <= 0.0:
            card_w, card_h = 280, 112
        else:
            box_w, box_h = self.preview_box_logical_size()
            card_w = max(300, int(round(box_w)) + 140)
            card_h = max(180, int(round(box_h)) + 96)

        parent = self.parentWidget()
        if parent is not None:
            card_w = min(card_w, max(200, parent.width() - 24))
            card_h = min(card_h, max(120, parent.height() - 24))

        self.resize(card_w, card_h)
        self.recenter()
        self.show()
        self.raise_()
        self.update()
        self._timer.start(max(1, int(duration_ms)))

    def recenter(self) -> None:
        parent = self.parentWidget()
        if parent is None:
            return
        x = max(0, (parent.width() - self.width()) // 2)
        y = max(0, (parent.height() - self.height()) // 2)
        self.move(x, y)

    def paintEvent(self, event):
        tokens = theme.current_tokens()
        w = float(self.width())
        h = float(self.height())

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        bg = QColor(tokens['panel'])
        bg.setAlpha(238)
        border = QColor(tokens['border_strong'])
        painter.setBrush(bg)
        painter.setPen(QPen(border, 1.0))
        painter.drawRoundedRect(QRectF(0.5, 0.5, w - 1.0, h - 1.0), 12.0, 12.0)

        # 顶部标题
        title_font = QFont(self.font())
        title_font.setPointSize(10)
        title_font.setBold(True)
        painter.setFont(title_font)
        painter.setPen(QColor(tokens['text']))
        if self._size_px <= 0.0:
            off_label = i18n.t(self._lang, 'size_preview_off')
            header = f'{self._title} · {off_label}' if self._title else off_label
        else:
            val_txt = f'{self._size_px:g} px'
            header = f'{self._title} · {val_txt}' if self._title else val_txt
        painter.drawText(QRectF(14.0, 10.0, w - 28.0, 22.0), Qt.AlignmentFlag.AlignCenter, header)

        if self._size_px <= 0.0:
            hint_font = QFont(self.font())
            hint_font.setPointSize(9)
            painter.setFont(hint_font)
            painter.setPen(QColor(tokens['text_muted']))
            painter.drawText(
                QRectF(14.0, 40.0, w - 28.0, h - 52.0),
                Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                i18n.t(self._lang, 'size_preview_off_hint'),
            )
            return

        # 舞台区域：居中绘制 1:1 框 + 站姿小人（右侧留白放高度标尺）
        stage_top = 40.0
        stage_bottom = h - 38.0
        stage_w = max(24.0, w - 110.0)
        stage_h = max(24.0, stage_bottom - stage_top)
        box_w, box_h = self.preview_box_logical_size()
        scale = min(1.0, stage_w / box_w, stage_h / box_h)
        draw_w = box_w * scale
        draw_h = box_h * scale
        bx = (w - draw_w) * 0.5
        by = stage_top + (stage_h - draw_h) * 0.5
        box_rect = QRectF(bx, by, draw_w, draw_h)

        accent = QColor(tokens['accent'])
        fill = QColor(accent)
        fill.setAlpha(20)
        dashed = QColor(accent)
        dashed.setAlpha(160)
        painter.setBrush(fill)
        painter.setPen(QPen(dashed, 1.0, Qt.PenStyle.DashLine))
        painter.drawRect(box_rect)

        # 四角实线角标
        corner = min(8.0, draw_w * 0.28, draw_h * 0.28)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(accent, 2.0))
        painter.drawLine(QPointF(bx, by), QPointF(bx + corner, by))
        painter.drawLine(QPointF(bx, by), QPointF(bx, by + corner))
        painter.drawLine(QPointF(bx + draw_w - corner, by), QPointF(bx + draw_w, by))
        painter.drawLine(QPointF(bx + draw_w, by), QPointF(bx + draw_w, by + corner))
        painter.drawLine(QPointF(bx, by + draw_h - corner), QPointF(bx, by + draw_h))
        painter.drawLine(QPointF(bx, by + draw_h), QPointF(bx + corner, by + draw_h))
        painter.drawLine(QPointF(bx + draw_w - corner, by + draw_h), QPointF(bx + draw_w, by + draw_h))
        painter.drawLine(QPointF(bx + draw_w, by + draw_h - corner), QPointF(bx + draw_w, by + draw_h))

        # 框内站姿小人剪影
        sil_color = QColor(accent)
        sil_color.setAlpha(190)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(sil_color)

        head_rx = max(1.2, draw_w * 0.14)
        head_ry = max(1.2, draw_h * 0.08)
        head_cy = by + draw_h * 0.10
        painter.drawEllipse(QPointF(bx + draw_w * 0.50, head_cy), head_rx, head_ry)

        body = QPainterPath()
        body.moveTo(bx + draw_w * 0.42, by + draw_h * 0.19)
        body.lineTo(bx + draw_w * 0.58, by + draw_h * 0.19)
        body.lineTo(bx + draw_w * 0.86, by + draw_h * 0.25)
        body.lineTo(bx + draw_w * 0.94, by + draw_h * 0.50)
        body.lineTo(bx + draw_w * 0.81, by + draw_h * 0.51)
        body.lineTo(bx + draw_w * 0.72, by + draw_h * 0.31)
        body.lineTo(bx + draw_w * 0.67, by + draw_h * 0.56)
        body.lineTo(bx + draw_w * 0.73, by + draw_h * 0.98)
        body.lineTo(bx + draw_w * 0.55, by + draw_h * 0.98)
        body.lineTo(bx + draw_w * 0.50, by + draw_h * 0.62)
        body.lineTo(bx + draw_w * 0.45, by + draw_h * 0.98)
        body.lineTo(bx + draw_w * 0.27, by + draw_h * 0.98)
        body.lineTo(bx + draw_w * 0.33, by + draw_h * 0.56)
        body.lineTo(bx + draw_w * 0.28, by + draw_h * 0.31)
        body.lineTo(bx + draw_w * 0.19, by + draw_h * 0.51)
        body.lineTo(bx + draw_w * 0.06, by + draw_h * 0.50)
        body.lineTo(bx + draw_w * 0.14, by + draw_h * 0.25)
        body.closeSubpath()
        painter.drawPath(body)

        # 框右侧垂直高度标尺
        ruler_x = bx + draw_w + 10.0
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(accent, 1.2))
        painter.drawLine(QPointF(ruler_x, by), QPointF(ruler_x, by + draw_h))
        painter.drawLine(QPointF(ruler_x - 3.0, by), QPointF(ruler_x + 3.0, by))
        painter.drawLine(QPointF(ruler_x - 3.0, by + draw_h), QPointF(ruler_x + 3.0, by + draw_h))

        ruler_font = QFont(self.font())
        ruler_font.setPointSize(8)
        ruler_font.setBold(True)
        painter.setFont(ruler_font)
        painter.drawText(
            QRectF(ruler_x + 6.0, by + draw_h * 0.5 - 10.0, max(36.0, w - ruler_x - 10.0), 20.0),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            f'{self._size_px:g}px',
        )

        # 底部像素尺寸说明
        info_font = QFont(self.font())
        info_font.setPointSize(8)
        painter.setFont(info_font)
        painter.setPen(QColor(tokens['text_muted']))
        dim_text = i18n.t(
            self._lang,
            'size_preview_dim_fmt',
            h=f'{self._size_px:g}',
        )
        painter.drawText(QRectF(12.0, h - 28.0, w - 24.0, 20.0), Qt.AlignmentFlag.AlignCenter, dim_text)

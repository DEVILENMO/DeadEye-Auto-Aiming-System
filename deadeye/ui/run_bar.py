# coding: utf-8
# cython: language_level=3
"""
底部运行条：卡片列（竖着摞）/ 状态块 + 按钮。

版面规则：信息区全部是统一的「卡片」——每个运行中的执行模块向运行条申请一张
卡片（``status_slots()`` 声明槽位），FPS 作为公共资源也占一张同样式的卡片。
运行条只负责版面分配与刷新，槽位内容由模块自己产出（``status_values()`` 轮询）。

版面约定：
- **每张卡片横着排、卡片竖着摞**：一张卡占满整行宽度，标题在左，槽位在右，
  所以再长的状态串也有地方放（原来横着并排时宽度不够，长文本只能挤掉）。
- 槽位一律「标签在左、数值在右」；同一张卡里标签列等宽，数值列按内容定宽。
- 右侧一列是状态胶囊 + 进度详情 + 按钮：运行状态跟它能改动的按钮归一组。
- 数值宽度只增不减（避免 4Hz 刷新时卡片里的格子来回抖），窗口不够宽时再整体
  按比例挤；文本超宽先降一档字号（``dense``），仍超宽才省略号 + tooltip。
"""
from __future__ import annotations

from PySide6.QtCore import QEvent, QSize, Qt, Signal
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from deadeye.ui import i18n, theme

STATES = ('idle', 'starting', 'running', 'paused', 'failed', 'stopping')

# 开关类槽值 → 语义色（卡片数值随内容着色）
_STATE_COLORS = {
    'ON': 'ok', '开启': 'ok', 'RUNNING': 'ok',
    'OFF': 'err', '已停用': 'err', 'PAUSED': 'warn',
}

# ---- 版面常量（改这里即可整体调松紧）
ROOT_MARGIN_X = 16
ROOT_MARGIN_Y = 12
ROOT_GAP = 14            # 卡片列 / 右侧列 之间的间距
CARD_GAP = 8             # 卡片之间（竖向）
CARD_H = 40              # 卡片高度（统一，整列才整齐）
CARD_PAD_X = 12
TITLE_W = 118            # 卡片标题列宽
DOT_W = 14               # 卡片运行点占位宽
CELL_GAP = 16            # 同一张卡里槽位之间
CELL_INNER_GAP = 8       # 标签 → 数值
VALUE_MIN_W = 48         # 数值列按内容定宽时的下限
VALUE_MAX_W = 460        # 数值列上限（再长就省略号 + tooltip）
VALUE_FLOOR_W = 40       # 窗口太窄、被迫挤扁时的下限
VALUE_PAD = 10           # 数值两侧留白
SIDE_W = 168             # 右侧「状态 + 按钮」列宽


class RunBar(QFrame):
    runClicked = Signal()
    exitClicked = Signal()

    def __init__(self, lang: str, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName('Card')
        self._lang = lang
        self._state = 'idle'
        self._detail_text = ''
        self._slots: dict[str, dict] = {}   # key -> {'value','label','title_key','panel','full','want'}
        self._groups: dict[str, dict] = {}  # group_key -> {'panel','title','title_text'}
        self._slot_order: list[str] = []
        self._filter_parent: QWidget | None = None
        self._build()
        self._refresh()
        self._refresh_cells()

    # ------------------------------------------------------------ 构建
    def _build(self) -> None:
        self._root = QHBoxLayout(self)
        self._root.setContentsMargins(ROOT_MARGIN_X, ROOT_MARGIN_Y, ROOT_MARGIN_X, ROOT_MARGIN_Y)
        self._root.setSpacing(ROOT_GAP)

        # 左侧：卡片列（竖着摞，每张占满整行宽度）
        self._cards_col = QVBoxLayout()
        self._cards_col.setContentsMargins(0, 0, 0, 0)
        self._cards_col.setSpacing(CARD_GAP)
        self._root.addLayout(self._cards_col, 1)

        # FPS 公共卡片（不属于任何模块，但和模块卡片同样式）
        self._fps_frame = self._make_panel()
        self._fps_slot = self._make_cell(self._fps_frame, 'fps')
        self._refresh_panel_title(self._fps_frame, i18n.t(self._lang, 'fps').upper())
        # 独立帧率卡片不再显示（只有被模块借住时帧率才出现）
        self._fps_frame.frame.setVisible(False)
        self._cards_col.addStretch(1)

        # 右侧：进度详情 + 按钮（运行状态绿点改到各模块卡片里单独显示）
        self._side = QWidget()
        self._side.setFixedWidth(SIDE_W)
        side_col = QVBoxLayout(self._side)
        side_col.setContentsMargins(0, 0, 0, 0)
        side_col.setSpacing(6)
        side_col.addStretch(1)
        self._detail_label = QLabel()
        self._detail_label.setObjectName('Muted')
        self._detail_label.setWordWrap(True)
        self._detail_label.setFixedWidth(SIDE_W)
        self._detail_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop)
        side_col.addWidget(self._detail_label)
        self._run_button = QPushButton()
        self._run_button.setObjectName('Primary')
        self._run_button.clicked.connect(self.runClicked.emit)
        self._exit_button = QPushButton()
        self._exit_button.setObjectName('Danger')
        self._exit_button.clicked.connect(self.exitClicked.emit)
        side_col.addWidget(self._run_button)
        side_col.addWidget(self._exit_button)
        side_col.addStretch(1)
        self._root.addWidget(self._side)

    # ------------------------------------------------------------ 卡片构建

    class _Panel:
        """一张卡片：外壳 QFrame + 运行点 + 标题 + 竖分隔线 + 槽位（都在同一行里）。"""

        def __init__(self, frame: QFrame, row: QHBoxLayout, title: QLabel, dot: QLabel):
            self.frame = frame
            self.row = row
            self.title_label = title
            self.dot = dot
            self.cells: list[dict] = []   # 本卡片的槽位

    def _make_panel(self) -> _Panel:
        frame = QFrame()
        frame.setObjectName('StatusGroup')
        frame.setFixedHeight(CARD_H)
        row = QHBoxLayout(frame)
        row.setContentsMargins(CARD_PAD_X, 0, CARD_PAD_X, 0)
        row.setSpacing(CELL_GAP)
        dot = QLabel('●')
        dot.setObjectName('GroupDot')
        dot.setAlignment(Qt.AlignmentFlag.AlignCenter)
        dot.setFixedWidth(14)
        row.addWidget(dot)
        title = QLabel()
        title.setObjectName('PanelTitle')
        title.setFixedWidth(TITLE_W)
        title.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        row.addWidget(title)
        rule = QFrame()
        rule.setObjectName('PanelRule')
        rule.setFixedWidth(1)
        row.addWidget(rule)
        row.addStretch(1)          # 多余宽度留在这里，格子按内容靠左排
        return self._Panel(frame, row, title, dot)

    def _make_cell(self, panel: _Panel, title_key: str) -> dict:
        """往卡片里加一个槽位：标签在左、数值在右（各自一个格子容器，卡片行距只作用在格子之间）。"""
        cell = QWidget()
        cell.setObjectName('StatusCell')
        lay = QHBoxLayout(cell)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(CELL_INNER_GAP)
        label = QLabel()
        label.setObjectName('SlotLabel')
        label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        value = QLabel('—')
        value.setObjectName('SlotValue')
        value.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        lay.addWidget(label)
        lay.addWidget(value)
        panel.row.insertWidget(panel.row.count() - 1, cell)   # 插在尾部弹性之前
        slot = {'value': value, 'label': label, 'cell': cell, 'title_key': title_key,
                'panel': panel, 'full': '—', 'want': 0, 'visible': True}
        panel.cells.append(slot)
        return slot

    def _refresh_panel_title(self, panel: _Panel, text: str) -> None:
        panel.title_label.setText(text)

    # ------------------------------------------------------------ 数值渲染

    def _tone_for(self, text: str | None) -> str:
        if not text:
            return 'neutral'
        token = _STATE_COLORS.get(text.strip().upper()) or _STATE_COLORS.get(text.strip())
        return token or 'neutral'

    def _set_props(self, value: QLabel, tone: str, dense: bool) -> None:
        if value.property('tone') == tone and bool(value.property('dense')) == dense:
            return
        value.setProperty('tone', tone)
        value.setProperty('dense', dense)
        theme.restyle(value)

    def _fit_text(self, slot: dict, width: int) -> None:
        """在给定宽度里排文本：先常规字号，超宽降一档（dense），仍超宽才省略号。"""
        value = slot['value']
        text = slot.get('full') or '—'
        avail = max(24, width - 4)
        fm = value.fontMetrics()
        for dense in (False, True):
            self._set_props(value, self._tone_for(text), dense)
            fm = value.fontMetrics()
            if fm.horizontalAdvance(text) <= avail:
                value.setText(text)
                value.setToolTip('')
                return
        value.setText(fm.elidedText(text, Qt.TextElideMode.ElideRight, avail))
        value.setToolTip(text)

    # ------------------------------------------------------------ 卡片宽度

    def _panels(self) -> list:
        return [self._fps_frame] + [group['panel'] for group in self._groups.values()]

    def minimumSizeHint(self):  # noqa: N802（Qt 方法名）
        """宽度不设下限：内容再宽也不许把窗口顶宽，窄窗口下由 _refresh_cells 挤扁。"""
        hint = super().minimumSizeHint()
        return QSize(0, hint.height())

    def _refresh_cells(self) -> None:
        """每张卡片内部排版：标签列等宽，数值列按内容定宽（只增不减），不够宽就挤。"""
        margins = self._root.contentsMargins()
        card_w = self.width() - margins.left() - margins.right() - SIDE_W - ROOT_GAP
        for panel in self._panels():
            cells = [cell for cell in panel.cells if cell.get('visible', True)]
            if not cells:
                continue
            label_w = max(cell['label'].fontMetrics().horizontalAdvance(cell['label'].text())
                          for cell in cells)
            for cell in cells:
                cell['label'].setFixedWidth(label_w)

            needs = []
            for cell in cells:
                text = cell.get('full') or '—'
                self._set_props(cell['value'], self._tone_for(text), False)
                need = cell['value'].fontMetrics().horizontalAdvance(text) + VALUE_PAD
                need = min(max(need, VALUE_MIN_W), VALUE_MAX_W)
                cell['want'] = max(cell.get('want', 0), need)   # 只增不减，避免来回抖
                needs.append(cell['want'])

            fixed = (2 * CARD_PAD_X + DOT_W + TITLE_W + 1
                     + (len(cells) + 1) * CELL_GAP
                     + len(cells) * (label_w + CELL_INNER_GAP))
            avail = card_w - fixed
            total = sum(needs)
            # 没上屏（还没布局）时按内容原样给宽；上屏后卡片放不下才整体按比例挤
            squeeze = self.isVisible() and total > avail and total > 0
            scale = max(0.0, avail / total) if squeeze else 1.0
            for cell, need in zip(cells, needs):
                width = max(VALUE_FLOOR_W, int(need * scale))
                cell['value'].setFixedWidth(width)
                self._fit_text(cell, width)

    def resizeEvent(self, event) -> None:  # noqa: N802（Qt 事件名）
        super().resizeEvent(event)
        self._refresh_cells()

    def showEvent(self, event) -> None:  # noqa: N802（Qt 事件名）
        super().showEvent(event)
        parent = self.parentWidget()
        if parent is not None and parent is not self._filter_parent:
            parent.installEventFilter(self)     # 父容器变宽变窄都要重排
            self._filter_parent = parent
        self._refresh_cells()

    def eventFilter(self, obj, event) -> bool:  # noqa: N802（Qt 事件名）
        if obj is self._filter_parent and event.type() == QEvent.Type.Resize:
            self._refresh_cells()
        return super().eventFilter(obj, event)

    # ------------------------------------------------------------ 状态

    def state(self) -> str:
        return self._state

    def set_state(self, state: str) -> None:
        if state in STATES:
            self._state = state
            self._refresh()

    def set_detail(self, text: str) -> None:
        self._detail_text = text
        self._detail_label.setText(text)

    def set_fps(self, text: str) -> None:
        self._fps_slot['full'] = text
        self._refresh_cells()

    # ------------------------------------------------------------ 帧率槽归属

    def _attach_fps(self, panel: _Panel) -> None:
        """把帧率槽挪进指定卡片（帧率跟着辅助瞄准模块显示），独立帧率卡片隐藏。"""
        slot = self._fps_slot
        host = slot['panel']
        if host is panel:
            return
        if host is not None:
            host.row.removeWidget(slot['cell'])
            if slot in host.cells:
                host.cells.remove(slot)
        panel.row.insertWidget(panel.row.count() - 1, slot['cell'])
        panel.cells.append(slot)
        slot['panel'] = panel
        slot['label'].setText(i18n.t(self._lang, 'fps').upper())
        self._fps_frame.frame.setVisible(False)

    def _detach_fps(self) -> None:
        """帧率槽回到自己的独立卡片（没有辅助瞄准模块时用）。"""
        slot = self._fps_slot
        host = slot['panel']
        if host is not None and host is not self._fps_frame:
            host.row.removeWidget(slot['cell'])
            if slot in host.cells:
                host.cells.remove(slot)
            self._fps_frame.row.insertWidget(self._fps_frame.row.count() - 1, slot['cell'])
            self._fps_frame.cells.append(slot)
            slot['panel'] = self._fps_frame
        slot['label'].setText('')
        self._fps_frame.frame.setVisible(False)

    # ------------------------------------------------------------ 模块卡片

    def add_status_group(self, group_key: str, title: str,
                         slots: list[tuple[str, str]],
                         include_fps: bool = False) -> None:
        """为模块创建一张卡片：卡片标题 + 模块声明的槽位（同一行里）。

        ``title`` 是卡片标题文本（控制器按当前语言解析）；``slots`` 是
        ``[(key, title_key), ...]``，槽位标题仍是 i18n key。重复 group_key
        忽略，同名 key 以先注册的模块为准。``include_fps`` 为真时帧率槽放进
        这张卡片（帧率跟着这个模块显示），独立帧率卡片隐藏。
        """
        if group_key in self._groups:
            return
        new_keys = [key for key, _ in slots if key not in self._slots]
        if not new_keys:
            return
        panel = self._make_panel()
        for key, slot_title_key in slots:
            if key in self._slots:
                continue
            self._slots[key] = self._make_cell(panel, slot_title_key)
            self._slot_order.append(key)
            self._refresh_slot_title(key)
        self._cards_col.insertWidget(len(self._groups) + 1, panel.frame)
        self._groups[group_key] = {'panel': panel, 'title': panel.title_label,
                                   'title_text': title, 'run_state': 'idle'}
        self._refresh_panel_title(panel, title)
        if include_fps:
            self._attach_fps(panel)
        self._refresh_cells()

    def set_group_running(self, group_key: str, running: bool) -> None:
        """模块卡片的运行点：绿=运行中，灰=未运行。"""
        group = self._groups.get(group_key)
        if group is None:
            return
        state = 'running' if running else 'idle'
        if group.get('run_state') == state:
            return
        group['run_state'] = state
        dot = group['panel'].dot
        dot.setProperty('runState', state)
        theme.restyle(dot)

    def set_status(self, key: str, text: str) -> None:
        slot = self._slots.get(key)
        if slot is not None:
            slot['full'] = text if text else '—'
            self._refresh_cells()

    def set_slot_visible(self, key: str, visible: bool) -> None:
        """隐藏/显示某个槽位（模块说这把枪没有充能这类特殊状态时用）。"""
        slot = self._slots.get(key)
        if slot is None or slot.get('visible', True) == visible:
            return
        slot['visible'] = visible
        slot['cell'].setVisible(visible)
        self._refresh_cells()

    def clear_status_groups(self) -> None:
        """清空全部模块卡片（流水线停止时）；FPS 回到自己的独立卡片。"""
        self._detach_fps()
        for group_key in list(self._groups):
            group = self._groups.pop(group_key)
            self._cards_col.removeWidget(group['panel'].frame)
            group['panel'].frame.deleteLater()
        self._groups.clear()
        for key in list(self._slot_order):
            self._slots.pop(key, None)
        self._slot_order.clear()
        self._refresh_cells()

    def rebuild_texts(self, lang: str) -> None:
        self._lang = lang
        self._refresh()
        self._refresh_cells()

    # ------------------------------------------------------------ 内部
    def _refresh(self) -> None:
        lang, state = self._lang, self._state

        self._refresh_panel_title(self._fps_frame, i18n.t(lang, 'fps').upper())
        if self._fps_slot['panel'] is not self._fps_frame:      # 帧率借住在别的卡片里
            self._fps_slot['label'].setText(i18n.t(lang, 'fps').upper())
        self._detail_label.setText(self._detail_text)
        for key in self._slot_order:
            self._refresh_slot_title(key)
        for group in self._groups.values():
            self._refresh_panel_title(group['panel'], group['title_text'])

        run_text = {
            'idle': 'btn_start',
            'failed': 'btn_start',
            'starting': 'status_starting',
            'running': 'btn_stop',
            'paused': 'btn_stop',
            'stopping': 'status_stopping',
        }[state]
        self._run_button.setText(i18n.t(lang, run_text))
        self._run_button.setEnabled(state in ('idle', 'failed', 'running', 'paused'))
        self._exit_button.setText(i18n.t(lang, 'btn_exit'))
        self._exit_button.setEnabled(state != 'stopping')

    def _refresh_slot_title(self, key: str) -> None:
        slot = self._slots.get(key)
        if slot is not None:
            slot['label'].setText(i18n.t(self._lang, slot['title_key']).upper())

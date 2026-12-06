# coding: utf-8
# cython: language_level=3
"""
底部运行条：状态 / 进度 / FPS / 运行按钮 / 辅助瞄准与自动扳机开关。

「辅助瞄准 / 自动扳机」两个开关是它们唯一出现的地方：未运行时可编辑，值作为
启动初始值；运行中切换直接作用于运行中的执行模块。
"""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from deadeye.ui import i18n, theme
from deadeye.ui.widgets import ToggleSwitch

STATES = ('idle', 'starting', 'running', 'paused', 'failed', 'stopping')


class RunBar(QFrame):
    runClicked = Signal()
    exitClicked = Signal()
    shootToggled = Signal(bool)

    def __init__(self, lang: str, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName('Card')
        self._lang = lang
        self._state = 'idle'
        self._detail_text = ''
        self._aim = False
        self._shoot = False
        self._build()
        self._refresh()

    # ------------------------------------------------------------ 构建
    def _build(self) -> None:
        root = QHBoxLayout(self)
        root.setContentsMargins(14, 10, 14, 10)
        root.setSpacing(18)

        # 状态 + 进度
        status_col = QVBoxLayout()
        status_col.setSpacing(4)
        pill_row = QHBoxLayout()
        pill_row.setSpacing(8)
        self._pill = QLabel()
        self._pill.setObjectName('Pill')
        pill_row.addWidget(self._pill)
        pill_row.addStretch(1)
        status_col.addLayout(pill_row)
        self._detail_label = QLabel()
        self._detail_label.setObjectName('Muted')
        self._detail_label.setWordWrap(True)
        status_col.addWidget(self._detail_label)
        status_col.addStretch(1)
        root.addLayout(status_col, 1)

        # FPS
        fps_col = QVBoxLayout()
        fps_col.setSpacing(0)
        self._fps_value = QLabel('0')
        self._fps_value.setObjectName('FpsValue')
        self._fps_value.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self._fps_label = QLabel()
        self._fps_label.setObjectName('FpsLabel')
        self._fps_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop)
        fps_col.addWidget(self._fps_value)
        fps_col.addWidget(self._fps_label)
        root.addLayout(fps_col)

        # 压枪识别状态（调试：当前认出的枪 / 状态 / 槽位 / 时效）
        recoil_col = QVBoxLayout()
        recoil_col.setSpacing(0)
        self._recoil_value = QLabel('—')
        self._recoil_value.setObjectName('FpsValue')
        self._recoil_value.setMinimumWidth(150)
        self._recoil_value.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self._recoil_label = QLabel()
        self._recoil_label.setObjectName('FpsLabel')
        self._recoil_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        recoil_col.addWidget(self._recoil_value)
        recoil_col.addWidget(self._recoil_label)
        root.addLayout(recoil_col)

        # 按钮
        button_col = QVBoxLayout()
        button_col.setSpacing(6)
        self._run_button = QPushButton()
        self._run_button.setObjectName('Primary')
        self._run_button.setMinimumWidth(150)
        self._run_button.clicked.connect(self.runClicked.emit)
        self._exit_button = QPushButton()
        self._exit_button.setObjectName('Danger')
        self._exit_button.clicked.connect(self.exitClicked.emit)
        button_col.addWidget(self._run_button)
        button_col.addWidget(self._exit_button)
        root.addLayout(button_col)

        # 开关
        switch_col = QVBoxLayout()
        switch_col.setSpacing(4)
        self._aim_row = self._switch_row('aim')
        self._shoot_row = self._switch_row('shoot')
        switch_col.addLayout(self._aim_row['layout'])
        switch_col.addLayout(self._shoot_row['layout'])
        self._hint = QLabel()
        self._hint.setObjectName('Hint')
        switch_col.addWidget(self._hint)
        root.addLayout(switch_col)

    def _switch_row(self, which: str) -> dict:
        layout = QHBoxLayout()
        layout.setSpacing(8)
        label = QLabel()
        label.setFixedWidth(72)
        switch = ToggleSwitch()
        pill = QLabel()
        pill.setObjectName('Pill')
        layout.addWidget(label)
        layout.addWidget(switch)
        layout.addWidget(pill)
        layout.addStretch(1)

        if which == 'aim':
            # 瞄准 = 按住左键生效，无常开开关：这个开关只做状态指示，不可交互
            switch.setEnabled(False)
        else:
            switch.toggled.connect(lambda on: self.shootToggled.emit(on))
        return {'layout': layout, 'label': label, 'switch': switch, 'pill': pill}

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
        self._fps_value.setText(text)

    def set_recoil(self, text: str) -> None:
        """压枪识别状态（当前认出的武器等，调试显示）。"""
        self._recoil_value.setText(text if text else '—')

    def set_aim(self, on: bool) -> None:
        self._aim = bool(on)
        self._refresh_switch(self._aim_row, self._aim)

    def set_shoot(self, on: bool) -> None:
        self._shoot = bool(on)
        self._refresh_switch(self._shoot_row, self._shoot)

    def rebuild_texts(self, lang: str) -> None:
        self._lang = lang
        self._refresh()

    # ------------------------------------------------------------ 内部
    def _refresh(self) -> None:
        lang, state = self._lang, self._state

        self._pill.setText(i18n.t(lang, f'status_{state}'))
        self._pill.setProperty('state', state)
        theme.restyle(self._pill)

        self._fps_label.setText(i18n.t(lang, 'fps').upper())
        self._recoil_label.setText(i18n.t(lang, 'recoil_status').upper())
        self._detail_label.setText(self._detail_text)

        run_text = {
            'idle': 'btn_start',
            'failed': 'btn_start',
            'starting': 'status_starting',
            'running': 'btn_pause',
            'paused': 'btn_continue',
            'stopping': 'status_stopping',
        }[state]
        self._run_button.setText(i18n.t(lang, run_text))
        self._run_button.setEnabled(state in ('idle', 'failed', 'running', 'paused'))
        self._exit_button.setText(i18n.t(lang, 'btn_exit'))
        self._exit_button.setEnabled(state != 'stopping')

        self._aim_row['label'].setText(i18n.t(lang, 'auto_aim'))
        self._shoot_row['label'].setText(i18n.t(lang, 'auto_shoot'))
        switches_enabled = state in ('idle', 'failed', 'running', 'paused')
        self._aim_row['switch'].setEnabled(False)   # 指示灯，不可交互
        self._shoot_row['switch'].setEnabled(switches_enabled)
        self._refresh_switch(self._aim_row, self._aim)
        self._refresh_switch(self._shoot_row, self._shoot)

        live = state in ('running', 'paused')
        self._hint.setText(i18n.t(lang, 'aim_hint_running' if live else 'aim_hint_idle'))

    def _refresh_switch(self, row: dict, on: bool) -> None:
        switch, pill = row['switch'], row['pill']
        switch.blockSignals(True)
        switch.setChecked(on)
        switch.blockSignals(False)
        pill.setText(i18n.t(self._lang, 'state_on' if on else 'state_off'))
        pill.setProperty('state', 'on' if on else 'off')
        theme.restyle(pill)

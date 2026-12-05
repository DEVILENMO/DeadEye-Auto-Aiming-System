# coding: utf-8
# cython: language_level=3
"""主窗口：组装流水线面板、运行条与控制器。"""
from __future__ import annotations

import os

from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QMainWindow, QVBoxLayout, QWidget

from deadeye import paths
from deadeye.ui import i18n, settings as ui_settings
from deadeye.ui.controller import Controller, build_module_maps, load_preferences, load_visibility
from deadeye.ui.pipeline_panel import PipelinePanel
from deadeye.ui.run_bar import RunBar


class MainWindow(QMainWindow):
    def __init__(self, data: dict | None = None, parent: QWidget | None = None,
                 start_listeners: bool = True):
        super().__init__(parent)
        data = ui_settings.load() if data is None else data
        lang, theme_mode, params = load_preferences(data)
        visible = load_visibility(data)
        class_maps, selected = build_module_maps(data)

        self.setWindowTitle(i18n.t(lang, 'title'))
        self.resize(1180, 860)
        self.setMinimumSize(980, 640)
        icon_path = paths.res_path('deadeye_icon.png')
        if os.path.isfile(icon_path):
            self.setWindowIcon(QIcon(icon_path))

        central = QWidget()
        central.setObjectName('Root')
        layout = QVBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self.panel = PipelinePanel(lang, class_maps, selected, params, theme_mode, self,
                                   visible=visible)
        self.run_bar = RunBar(lang, self)

        run_holder = QWidget()
        holder_layout = QVBoxLayout(run_holder)
        holder_layout.setContentsMargins(12, 8, 12, 12)
        holder_layout.addWidget(self.run_bar)

        layout.addWidget(self.panel, 1)
        layout.addWidget(run_holder)
        self.setCentralWidget(central)

        self.controller = Controller(self.panel, self.run_bar, lang, theme_mode, self,
                                     start_listeners=start_listeners)

    def closeEvent(self, event):
        # 先在工作线程里拆卸流水线，界面保持「正在退出」；再点一次关闭则直接放行
        if self.controller.is_exiting():
            event.accept()
            return
        self.controller.exit_program()
        event.ignore()

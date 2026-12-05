# coding: utf-8
"""DeadEye 图形界面入口（PySide6 / Qt Widgets）。"""
import sys

from PySide6.QtWidgets import QApplication

from deadeye.ui import settings as ui_settings, theme
from deadeye.ui.controller import load_preferences
from deadeye.ui.main_window import MainWindow


def main() -> int:
    print('Starting UI...')
    app = QApplication(sys.argv)
    app.setApplicationName('DeadEye')

    data = ui_settings.load()
    _lang, theme_mode, _params = load_preferences(data)
    theme.apply(app, theme_mode)

    window = MainWindow(data)
    window.show()
    return app.exec()


if __name__ == '__main__':
    sys.exit(main())

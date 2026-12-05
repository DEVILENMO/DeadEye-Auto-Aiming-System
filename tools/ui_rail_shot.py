"""抓左栏与「模块」菜单的局部图（验收用）。"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault(
    'DEADEYE_UI_SETTINGS', os.path.join(tempfile.gettempdir(), 'deadeye_ui_rail_shot.json')
)

from PySide6.QtWidgets import QApplication  # noqa: E402

from deadeye.ui import theme  # noqa: E402
from deadeye.ui.main_window import MainWindow  # noqa: E402

out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'output', 'ui_shots')
os.makedirs(out, exist_ok=True)

app = QApplication([])
for mode in ('dark', 'light'):
    theme.apply(app, mode)
    win = MainWindow({'language': '简体中文'}, start_listeners=False)
    win.resize(1180, 860)
    win.show()
    app.processEvents()

    panel = win.panel
    rail = panel.findChild(type(panel._nav_items['input'].parent()), ) if False else None
    # 左栏容器 = NavItem 的父级
    rail_widget = panel._nav_items['input'].parentWidget()
    rail_widget.setFixedWidth(268)
    path = os.path.join(out, f'{mode}_rail.png')
    rail_widget.grab().save(path)
    print('saved', path)

    # 眼睛按钮特写
    eye = panel._nav_items['exec'].eye
    path = os.path.join(out, f'{mode}_eye.png')
    eye.grab().save(path)
    print('saved', path)

    # 隐藏一个模块后的左栏
    panel.set_stage_visible('tracking', False)
    app.processEvents()
    path = os.path.join(out, f'{mode}_rail_hidden_one.png')
    rail_widget.grab().save(path)
    print('saved', path)
    panel.set_stage_visible('tracking', True)

    # 「模块」菜单展开的样子
    menu = panel._modules_button.menu()
    menu.show()
    app.processEvents()
    path = os.path.join(out, f'{mode}_modules_menu.png')
    menu.grab().save(path)
    print('saved', path)
    menu.hide()

    win.deleteLater()
    app.processEvents()

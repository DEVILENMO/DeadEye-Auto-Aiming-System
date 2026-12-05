# coding: utf-8
"""测试会话级环境。

pytest 先加载 conftest 再收集测试模块，所以这里的设置一定早于任何
``deadeye.ui`` 的 import：界面设置文件指向临时目录，避免测试写进真实配置。
"""
import os
import tempfile

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
os.environ['DEADEYE_UI_SETTINGS'] = os.path.join(
    tempfile.gettempdir(), 'deadeye_ui_test_settings.json'
)

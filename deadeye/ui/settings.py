# coding: utf-8
# cython: language_level=3
"""``config/ui_settings.json`` 读写。

字段沿用旧版 tkinter 界面的 schema（language / 三个模块选择 / module_params），
新增 ``theme``；旧配置缺 ``theme`` 时按「跟随系统」处理。

路径在**每次调用时**解析（而不是 import 时算一次）：测试与抓图工具靠
``DEADEYE_UI_SETTINGS`` 环境变量指向假盘，如果 import 顺序让本模块先被别的
测试导入，import 时求值就会把假盘路径丢掉、测试随后写进玩家真实配置。
"""
from __future__ import annotations

import json
import os

from deadeye import paths


def settings_file() -> str:
    return os.environ.get('DEADEYE_UI_SETTINGS') or paths.config_path('ui_settings.json')


def load() -> dict:
    try:
        with open(settings_file(), 'r', encoding='utf-8') as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save(data: dict) -> bool:
    target = settings_file()
    try:
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with open(target, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        return True
    except OSError as e:
        print(f'保存 UI 设置失败: {e}')
        return False

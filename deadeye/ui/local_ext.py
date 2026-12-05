# coding: utf-8
# cython: language_level=3
"""
本地私有扩展加载器。

本机自用的模块（例如比公开仓库那一套更完整的自动瞄准模块）可以放在
``deadeye/ui/i18n_local.py``：界面文案、字段元数据、下拉项显示文案、字段可见性，
以及默认选中的执行模块名，都由它提供。

公开仓库里没有这个文件 → :func:`load` 返回 None，界面只显示仓库自带的模块。
"""
from __future__ import annotations

import importlib
from types import ModuleType

LOCAL_MODULE_NAME = 'deadeye.ui.i18n_local'


def load() -> ModuleType | None:
    """加载本地扩展模块；没有（或导入失败）返回 None。"""
    try:
        return importlib.import_module(LOCAL_MODULE_NAME)
    except Exception:
        return None


def attr(name: str, default=None):
    """取本地扩展里的一个属性；没有就返回默认值。"""
    module = load()
    if module is None:
        return default
    value = getattr(module, name, default)
    return default if value is None else value

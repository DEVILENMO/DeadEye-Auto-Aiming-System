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
import shutil

from deadeye import paths


def settings_file() -> str:
    return os.environ.get('DEADEYE_UI_SETTINGS') or paths.config_path('ui_settings.json')


def _read(path: str) -> dict | None:
    """读取单个 JSON 文件；损坏/缺失返回 None 而不是抛异常。"""
    try:
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def load() -> dict:
    target = settings_file()
    # 主文件损坏（蓝屏/掉电导致写入截断）时自动回退到最近的备份
    for candidate in (target, target + '.bak'):
        data = _read(candidate)
        if data is not None:
            return data
    return {}


def save(data: dict) -> bool:
    target = settings_file()
    try:
        target_dir = os.path.dirname(target) or '.'
        os.makedirs(target_dir, exist_ok=True)
        # 1) 备份当前有效配置（供 load() 损坏回退用）
        current = _read(target)
        if current is not None:
            try:
                shutil.copyfile(target, target + '.bak')
            except OSError:
                pass  # 备份失败不阻塞主保存
        # 2) 原子写入：先写同目录临时文件 + fsync，再 os.replace
        #    （同目录保证同卷，replace 在 NTFS 上原子，崩溃不会截断目标文件）
        tmp = target + '.tmp'
        with open(tmp, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, target)
        # 3) 首次保存（原本没有 .bak）时同步生成备份，保证之后任何损坏都能回退
        if _read(target + '.bak') is None:
            try:
                shutil.copyfile(target, target + '.bak')
            except OSError:
                pass
        return True
    except OSError as e:
        print(f'保存 UI 设置失败: {e}')
        return False

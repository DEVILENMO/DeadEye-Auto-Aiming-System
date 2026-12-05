# coding: utf-8
# cython: language_level=3
"""
按模型归档的「标签档案」：每个模型一套「标签名 + 每个标签是否参与追踪」。

档案键 = 模型文件名去掉扩展名与 .fp16 后缀：
    apex_v11s_320.onnx / apex_v11s_320.fp16.onnx / apex_v11s_320.fp16.engine
    → 同一份档案 apex_v11s_320（同一个模型的 fp16 变体不用重配）

追踪列表既可写标签名（"敌人,倒地"）也可写下标（"0,2"）；空 = 全部追踪。
"""
from __future__ import annotations

import os

FP16_SUFFIXES = ('.fp16',)


def profile_key(model_path: str) -> str:
    """档案键：文件名去掉扩展名与 .fp16 后缀；空路径返回空串。"""
    name = os.path.basename(str(model_path or '').strip())
    if not name:
        return ''
    stem, _ext = os.path.splitext(name)
    for suffix in FP16_SUFFIXES:
        if stem.lower().endswith(suffix):
            stem = stem[:-len(suffix)]
            break
    return stem or name


def as_text(value) -> str:
    """档案里的 names/track 统一存成逗号分隔文本（列表也收）。"""
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple)):
        return ','.join(str(v).strip() for v in value if str(v).strip())
    return ''


def parse_list(text) -> list[str]:
    """逗号分隔文本 → 去空白的列表（中英文逗号都认）。"""
    if isinstance(text, (list, tuple)):
        items = [str(t).strip() for t in text]
    else:
        items = [t.strip() for t in str(text or '').replace('，', ',').split(',')]
    return [t for t in items if t]


def parse_track(text, names: list[str] | None = None) -> set[int] | None:
    """
    追踪列表 → 标签下标集合；None = 全部追踪。

    每项可以是下标（"0"）或标签名（"敌人"，按 names 的顺序匹配）。
    名字对不上就当没写（下标匹配仍生效）。
    """
    items = parse_list(text)
    if not items:
        return None
    names = list(names or [])
    out: set[int] = set()
    for item in items:
        if item.lstrip('-').isdigit():
            out.add(int(item))
            continue
        for i, name in enumerate(names):
            if name == item:
                out.add(i)
    return out


def unmatched_track_items(text, names: list[str] | None = None) -> list[str]:
    """
    追踪列表里**没匹配到任何标签**的项。

    名字对不上（打错字、标签名还没填）或下标超出范围时，追踪集合会变成空集，
    而空集 = 所有检测都被滤掉 = 一个目标都没有，且没有任何提示。
    这个函数专门用来把这种情况挑出来报错。
    """
    items = parse_list(text)
    if not items:
        return []
    names = list(names or [])
    out: list[str] = []
    for item in items:
        if item.lstrip('-').isdigit():
            index = int(item)
            if names and not (0 <= index < len(names)):
                out.append(item)
            continue
        if not any(name == item for name in names):
            out.append(item)
    return out


def normalize_profiles(raw) -> dict[str, dict[str, str]]:
    """把配置里的档案整理成 {key: {'names': str, 'track': str}}，脏数据一律丢弃。"""
    if not isinstance(raw, dict):
        return {}
    out: dict[str, dict[str, str]] = {}
    for key, value in raw.items():
        if not isinstance(value, dict):
            continue
        out[str(key)] = {
            'names': as_text(value.get('names', '')),
            'track': as_text(value.get('track', '')),
        }
    return out

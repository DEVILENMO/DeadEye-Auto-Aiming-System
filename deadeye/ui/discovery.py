# coding: utf-8
# cython: language_level=3
"""扫描模块包，收集继承指定基类的可配置模块类。"""
from __future__ import annotations

import importlib
import inspect
import pkgutil


def discover_subclasses(
    package_name: str,
    base_class: type | tuple[type, ...],
) -> dict[str, type]:
    """
    扫描 package_name 及其子模块，收集继承 base_class 的类。
    会跳过导入失败的模块（例如缺少可选依赖）。
    """
    result: dict[str, type] = {}
    try:
        package = importlib.import_module(package_name)
    except Exception:
        return result

    bases = base_class if isinstance(base_class, tuple) else (base_class,)

    def collect_from_module(mod):
        for _, obj in inspect.getmembers(mod, inspect.isclass):
            try:
                if obj in bases:
                    continue
                # 下划线开头的是模块内部的私有实现（如本地驱动的兜底子类），
                # 不该作为可选项出现在界面上
                if obj.__name__.startswith('_'):
                    continue
                if issubclass(obj, base_class):
                    result[obj.__name__] = obj
            except Exception:
                continue

    collect_from_module(package)
    if not hasattr(package, '__path__'):
        return result

    for module_info in pkgutil.iter_modules(package.__path__, package.__name__ + '.'):
        try:
            mod = importlib.import_module(module_info.name)
        except Exception:
            continue
        collect_from_module(mod)

    return dict(sorted(result.items(), key=lambda kv: kv[0].lower()))

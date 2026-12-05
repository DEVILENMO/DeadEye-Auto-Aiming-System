# coding: utf-8
# cython: language_level=3
"""DeadEye 图形界面（PySide6 / Qt Widgets）。

模块划分：

- ``theme``          浅色 / 深色调色板令牌、QSS 生成、跟随系统
- ``i18n``           界面文案与字段元数据（中英标签、分组）
- ``settings``       ``config/ui_settings.json`` 读写
- ``discovery``      扫描各模块包，收集可配置的模块类
- ``widgets``        开关、状态点、状态胶囊等小控件
- ``param_form``     ConfigField → 控件（滑块 + 微调框、校验、恢复默认）
- ``pipeline_panel`` 左栏流水线导航 + 右侧当前段参数
- ``run_bar``        底部运行条（状态 / FPS / 开关 / 按钮）
- ``controller``     启动 / 暂停 / 退出 / 热键 / FPS 轮询的编排
- ``main_window``    组装以上部件
"""

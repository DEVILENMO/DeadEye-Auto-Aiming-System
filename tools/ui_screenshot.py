"""抓取界面截图（验收用）。

用法：
    python tools/ui_screenshot.py --out output/ui_shots
    python tools/ui_screenshot.py --out output/ui_shots --lang en --offscreen

- 不碰玩家真实配置：设置文件指向临时路径（DEADEYE_UI_SETTINGS）。
- 每个阶段各抓一张，外加一张「运行中」状态（运行条与状态点为模拟值，
  不启动真实流水线）。
- 参数里预置了几项非默认值，用来展示「已修改」标记与「恢复默认」按钮。
"""
from __future__ import annotations

import argparse
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

DEMO_PARAMS = {
    'SimplePidAimModule': {'k_p': 0.45, 'deadzone': 2.0},
    'YoloDetector': {'conf_threshold': 0.6, 'model_path': 'weights/apex_v11s_256.onnx'},
    'SimpleScreenShotCamera': {'view_width': 640, 'view_height': 640},
}

# 本机的高级自动瞄准模块存在时，额外演示它的那一套参数
ADVANCED_PARAMS = {'AdvancedAutoAimingModule': {'k_p': 0.45}}

# 本地私用的内核虚拟鼠标驱动：存在时给它预置一项非默认值，展示「已修改」标记
DRIVER_PARAMS = {'DriverMouseController': {'fallback': 'sendinput'}}


def main() -> int:
    parser = argparse.ArgumentParser(description='抓取 DeadEye 界面截图')
    parser.add_argument('--out', default='output/ui_shots', help='输出目录')
    parser.add_argument('--lang', default='zh', choices=['zh', 'en'])
    parser.add_argument('--offscreen', action='store_true', help='无头渲染（不弹窗）')
    parser.add_argument('--modes', default='dark,light', help='逗号分隔：dark,light')
    parser.add_argument('--aim-modes', default='lock,assist',
                        help='逗号分隔：执行段的瞄准模式（lock,assist）')
    args = parser.parse_args()

    os.environ.setdefault(
        'DEADEYE_UI_SETTINGS',
        os.path.join(tempfile.gettempdir(), 'deadeye_ui_shots.json'),
    )
    if args.offscreen:
        os.environ['QT_QPA_PLATFORM'] = 'offscreen'

    from PySide6.QtWidgets import QApplication

    from deadeye.ui import theme
    from deadeye.ui.controller import build_module_maps
    from deadeye.ui.main_window import MainWindow

    os.makedirs(args.out, exist_ok=True)
    app = QApplication([])

    class_maps, selected = build_module_maps({})
    demo_params = dict(DEMO_PARAMS)
    if 'AdvancedAutoAimingModule' in class_maps.get('exec', {}):
        demo_params.update(ADVANCED_PARAMS)
    for name, values in DRIVER_PARAMS.items():
        if name in class_maps.get('control', {}):
            demo_params[name] = values

    data = {
        'language': '简体中文' if args.lang == 'zh' else 'English',
        'input_module': 'SimpleScreenShotCamera',
        'detect_module': 'YoloDetector',
        'exec_module': selected['exec'],
        'module_params': demo_params,
    }

    for mode in [m.strip() for m in args.modes.split(',') if m.strip()]:
        theme.apply(app, mode)
        window = MainWindow(dict(data), start_listeners=False)
        window.resize(1180, 860)
        window.show()
        app.processEvents()

        for stage in ('input', 'detect', 'tracking', 'exec', 'control'):
            window.panel.set_stage(stage)
            app.processEvents()
            path = os.path.join(args.out, f'{mode}_{stage}.png')
            window.grab().save(path)
            print('saved', path)

        # 执行段的两种瞄准模式（模式切换会收起无关参数；只有带模式切换的模块才有）
        exec_form = window.panel._forms['exec']
        if 'aim_mode' in exec_form._rows:
            for aim_mode in [m.strip() for m in args.aim_modes.split(',') if m.strip()]:
                window.panel.set_stage('exec')
                form = window.panel._forms['exec']
                form.set_value('aim_mode', aim_mode, emit=True)
                if aim_mode == 'assist':
                    form.set_value('assist_pull', 8.0, emit=True)
                    form.set_value('assist_stick', 0.3, emit=True)
                app.processEvents()
                path = os.path.join(args.out, f'{mode}_exec_{aim_mode}.png')
                window.grab().save(path)
                print('saved', path)

        # 隐藏若干模块后的左栏（隐藏只影响界面，流水线照常）
        window.panel.set_stage('exec')
        window.panel.set_stage_visible('detect', False)
        window.panel.set_stage_visible('tracking', False)
        app.processEvents()
        path = os.path.join(args.out, f'{mode}_rail_hidden.png')
        window.grab().save(path)
        print('saved', path)
        window.panel.set_stage_visible('detect', True)
        window.panel.set_stage_visible('tracking', True)

        # 运行中状态：只改界面状态，不启动真实流水线
        window.panel.set_stage('exec')
        window.panel.set_all_states('running')
        window.run_bar.set_state('running')
        window.run_bar.set_fps('1234')
        window.run_bar.set_aim(True)
        app.processEvents()
        path = os.path.join(args.out, f'{mode}_running.png')
        window.grab().save(path)
        print('saved', path)

        window.deleteLater()
        app.processEvents()

    return 0


if __name__ == '__main__':
    sys.exit(main())

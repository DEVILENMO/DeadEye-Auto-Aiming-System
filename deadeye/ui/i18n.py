# coding: utf-8
# cython: language_level=3
"""
界面文案与字段元数据（zh / en）。

字段标签的中英双语、分组都放在这里，而不是散落在各模块的 ``declare_config``
里：模块的 ``label`` 保持单一语言的实现细节，界面层负责本地化。字段元数据
缺失时回退到模块自带 ``label``，因此第三方模块照常可用。
"""
from __future__ import annotations

# ---------------------------------------------------------------- 界面文案

UI_TEXT: dict[str, dict[str, str]] = {
    'en': {
        'title': 'DeadEye Auto Aiming System',
        'subtitle': 'Visual target localization & tracking',
        'nav_pipeline': 'Pipeline',
        'theme': 'Theme',
        'theme_system': 'Follow system',
        'theme_light': 'Light',
        'theme_dark': 'Dark',
        'language': 'Language',
        'hotkeys_title': 'Hotkeys',
        'hotkey_pause': 'P — pause / resume',
        'hotkey_exit': 'O — exit',
        'hotkey_aim': 'Hold left mouse — aim',
        'module': 'Module',
        'params_title_fmt': '{name} parameters',
        'reset_default': 'Reset to default',
        'reset_section': 'Reset this section',
        'modified_fmt': '{n} modified',
        'no_modified': 'All defaults',
        'browse': 'Browse…',
        'choose_file': 'Choose file',
        'choose_path': 'Choose path',
        'tooltip_key': 'Key',
        'tooltip_default': 'Default',
        'tooltip_range': 'Range',
        'path_missing': 'File not found',
        'path_dir_missing': 'Folder not found',
        'path_empty': 'Not set',
        'exec_switch_note': 'Auto aim / Auto shoot live in the run bar below.',
        'params_live_note': 'The mode dropdown applies live; other parameters apply on next start.',
        'no_params': 'This module has no adjustable parameters.',
        'status_idle': 'Not started',
        'status_starting': 'Starting…',
        'status_running': 'Running',
        'status_paused': 'Paused',
        'status_failed': 'Startup failed',
        'status_stopping': 'Exiting…',
        'fps': 'FPS',
        'btn_start': 'Start',
        'btn_pause': 'Pause',
        'btn_continue': 'Continue',
        'btn_exit': 'Exit',
        'auto_aim': 'Auto aim',
        'auto_shoot': 'Auto shoot',
        'state_on': 'ON',
        'state_off': 'OFF',
        'aim_hint_idle': 'Startup defaults — applied when you press Start',
        'aim_hint_running': 'Live — hold left mouse to aim',
        'progress_detect': 'Initializing detector: {name}…',
        'progress_input': 'Initializing input: {name}…',
        'progress_exec': 'Initializing execution: {name}…',
        'progress_control': 'Initializing mouse control: {name}…',
        'progress_core': 'Starting pipeline threads…',
        'err_model_invalid': 'Invalid model path — pick a model file in Detection',
        'err_start_failed': 'Startup failed: {error}',
        'dot_idle': 'Idle',
        'dot_busy': 'Initializing',
        'dot_running': 'Running',
        'dot_error': 'Error',
        'dot_unset': 'Not configured',
        'rail_modules': 'Modules',
        'rail_show_module': 'Show in the left rail',
        'rail_hide_module': 'Hide from the left rail',
        'rail_show_in_left': 'Shown in the left rail',
        'rail_visibility_tip': 'Only affects the left rail — the module keeps working in the pipeline',
    },
    'zh': {
        'title': 'DeadEye 辅助瞄准系统',
        'subtitle': '视觉目标定位与追踪',
        'nav_pipeline': '流水线',
        'theme': '主题',
        'theme_system': '跟随系统',
        'theme_light': '浅色',
        'theme_dark': '深色',
        'language': '语言',
        'hotkeys_title': '快捷键',
        'hotkey_pause': 'P — 暂停 / 继续',
        'hotkey_exit': 'O — 退出',
        'hotkey_aim': '按住鼠标左键 — 瞄准',
        'module': '模块',
        'params_title_fmt': '{name} 参数',
        'reset_default': '恢复默认',
        'reset_section': '恢复本段默认',
        'modified_fmt': '已修改 {n} 项',
        'no_modified': '全部为默认值',
        'browse': '选择',
        'choose_file': '选择文件',
        'choose_path': '选择路径',
        'tooltip_key': '字段',
        'tooltip_default': '默认值',
        'tooltip_range': '范围',
        'path_missing': '文件不存在',
        'path_dir_missing': '目录不存在',
        'path_empty': '未设置',
        'exec_switch_note': '「辅助瞄准 / 自动扳机」开关在底部运行条。',
        'params_live_note': '模式下拉实时生效；其余参数改动在下次启动生效。',
        'no_params': '该模块没有可调参数。',
        'status_idle': '未启动',
        'status_starting': '启动中',
        'status_running': '运行中',
        'status_paused': '已暂停',
        'status_failed': '启动失败',
        'status_stopping': '正在退出',
        'fps': '帧率',
        'btn_start': '开始运行',
        'btn_pause': '暂停',
        'btn_continue': '继续',
        'btn_exit': '退出',
        'auto_aim': '辅助瞄准',
        'auto_shoot': '自动扳机',
        'state_on': '开启',
        'state_off': '关闭',
        'aim_hint_idle': '未运行 — 这里是启动时生效的初始值',
        'aim_hint_running': '运行中 — 按住鼠标左键瞄准',
        'progress_detect': '初始化检测模块：{name}…',
        'progress_input': '初始化输入模块：{name}…',
        'progress_exec': '初始化执行模块：{name}…',
        'progress_control': '初始化鼠标控制模块：{name}…',
        'progress_core': '启动核心线程…',
        'err_model_invalid': '模型路径无效：请在「检测」段选择模型文件',
        'err_start_failed': '启动失败：{error}',
        'dot_idle': '未启动',
        'dot_busy': '初始化中',
        'dot_running': '运行中',
        'dot_error': '出错',
        'dot_unset': '未配置',
        'rail_modules': '模块',
        'rail_show_module': '在左栏显示',
        'rail_hide_module': '从左栏隐藏',
        'rail_show_in_left': '在左栏显示的模块',
        'rail_visibility_tip': '只影响左栏显示，模块在流水线里照常工作',
    },
}

LANGUAGES: list[tuple[str, str]] = [('en', 'English'), ('zh', '简体中文')]

# ---------------------------------------------------------------- 流水线阶段

# (阶段 id, 中文名, 英文名, 中文说明, 英文说明) —— 顺序即真实数据流顺序
STAGES: list[tuple[str, str, str, str, str]] = [
    ('input', '输入', 'Input', '从屏幕或视频文件取帧', 'Frames from the screen or a video file'),
    ('detect', '检测', 'Detection', '在每一帧里找出目标', 'Find targets in every frame'),
    ('tracking', '追踪', 'Tracking', '跨帧关联目标并平滑位置', 'Associate and smooth targets across frames'),
    ('exec', '执行', 'Execution', '把追踪结果对接到下游动作', 'Drive downstream actions from tracks'),
    ('control', '控制', 'Control', '把动作送进系统输入栈', 'Send actions to the system input stack'),
]

# ---------------------------------------------------------------- 模块显示名

MODULE_NAMES: dict[str, dict[str, str]] = {
    'SimpleScreenShotCamera': {'zh': '屏幕截屏', 'en': 'Screen capture'},
    'VideoFileCamera': {'zh': '视频文件', 'en': 'Video file'},
    'YoloDetector': {'zh': 'YOLO 检测器', 'en': 'YOLO detector'},
    'AimLabColorDetector': {'zh': 'AimLab 颜色检测', 'en': 'AimLab color detector'},
    'DeadEyeAutoAimingModule': {'zh': '辅助瞄准', 'en': 'Aim assist'},
    'VideoWriterOutput': {'zh': '标注视频写出', 'en': 'Annotated video writer'},
    'DeadEyeCore': {'zh': '目标追踪', 'en': 'Target tracking'},
    'SimpleMouseController': {'zh': '占位鼠标控制', 'en': 'Placeholder mouse control'},
    'DriverMouseController': {'zh': '内核虚拟鼠标驱动', 'en': 'Kernel virtual mouse driver'},
}

# ---------------------------------------------------------------- 参数分组

GROUPS: dict[str, dict[str, str]] = {
    'general': {'zh': '基础', 'en': 'General'},
    'capture': {'zh': '截屏', 'en': 'Capture'},
    'source': {'zh': '输入源', 'en': 'Source'},
    'model': {'zh': '模型', 'en': 'Model'},
    'inference': {'zh': '推理', 'en': 'Inference'},
    'colors': {'zh': '颜色槽位', 'en': 'Color slots'},
    'thresholds': {'zh': '形状与阈值', 'en': 'Shape & thresholds'},
    'tracking': {'zh': '追踪', 'en': 'Tracking'},
    'aim_range': {'zh': '瞄准范围与限速', 'en': 'Aim range & limits'},
    'assist': {'zh': '辅助吸附', 'en': 'Aim assist'},
    'pid': {'zh': 'PID 与平滑', 'en': 'PID & smoothing'},
    'deadband': {'zh': '死区与整形', 'en': 'Deadband & shaping'},
    'feedforward': {'zh': '前馈与调度', 'en': 'Feed-forward & scheduling'},
    'output': {'zh': '输出', 'en': 'Output'},
    'debug': {'zh': '调试', 'en': 'Debug'},
    'device': {'zh': '设备', 'en': 'Device'},
}


def _f(zh: str, en: str, group: str = 'general') -> dict[str, str]:
    return {'zh': zh, 'en': en, 'group': group}


# ---------------------------------------------------------------- 字段元数据

FIELD_META: dict[str, dict[str, dict[str, str]]] = {
    'DeadEyeCore': {
        'match_iou_threshold': _f('匹配 IoU 门控', 'Match IoU gate', 'tracking'),
        'max_missed_frames': _f('漏检保留帧数', 'Missed-frame retention', 'tracking'),
        'min_hits_to_confirm': _f('确认命中帧数', 'Min hits to confirm', 'tracking'),
        'verbose': _f('逐帧检测调试打印', 'Per-frame detect debug print', 'debug'),
    },
    'SimpleScreenShotCamera': {
        'view_width': _f('抓取宽度(px)', 'Capture width (px)', 'capture'),
        'view_height': _f('抓取高度(px)', 'Capture height (px)', 'capture'),
        'capture_backend': _f('截屏后端', 'Capture backend', 'capture'),
    },
    'VideoFileCamera': {
        'video_path': _f('视频文件', 'Video file', 'source'),
    },
    'YoloDetector': {
        'model_path': _f('模型路径', 'Model path', 'model'),
        'class_names': _f('类别名覆盖(逗号分隔,可空)', 'Class name override (comma-separated, optional)', 'model'),
        'conf_threshold': _f('置信度阈值', 'Confidence threshold', 'inference'),
        'iou_threshold': _f('NMS IoU 阈值', 'NMS IoU threshold', 'inference'),
        'max_dets': _f('最大检测数', 'Max detections', 'inference'),
        'device': _f('推理设备(ONNX)', 'Inference device (ONNX)', 'inference'),
        'use_tensorrt_ep': _f('ONNX 走 TRT EP(实验)', 'ONNX via TRT EP (experimental)', 'inference'),
        'use_cuda_graph': _f('TRT 引擎 CUDA Graph', 'TRT engine CUDA Graph', 'inference'),
    },
    'AimLabColorDetector': {
        'default_target_color': _f('默认目标颜色', 'Default target color', 'colors'),
        'hit_target_color': _f('命中目标颜色', 'Hit target color', 'colors'),
        'miss_target_color': _f('未命中目标颜色', 'Miss target color', 'colors'),
        'hue_tolerance': _f('色相容差', 'Hue tolerance', 'colors'),
        'detect_default': _f('识别默认目标', 'Detect default target', 'colors'),
        'detect_hit': _f('识别命中目标', 'Detect hit target', 'colors'),
        'detect_miss': _f('识别未命中目标', 'Detect miss target', 'colors'),
        'min_area_px': _f('最小面积(px)', 'Min area (px)', 'thresholds'),
        'sat_min': _f('饱和度下限', 'Saturation floor', 'thresholds'),
        'val_min': _f('明度下限', 'Value floor', 'thresholds'),
        'max_aspect_ratio': _f('最大长宽比', 'Max aspect ratio', 'thresholds'),
        'min_fill_ratio': _f('最小填充率', 'Min fill ratio', 'thresholds'),
    },
    'DeadEyeAutoAimingModule': {
        'aim_mode': _f('瞄准模式', 'Aim mode', 'general'),
        'enable_auto_aim': _f('启动自动瞄准', 'Start with auto aim on', 'general'),
        'enable_auto_shoot': _f('启动自动扳机', 'Start with auto shoot on', 'general'),
        'auto_aim_range_x': _f('瞄准范围 X', 'Aim range X', 'aim_range'),
        'auto_aim_range_y': _f('瞄准范围 Y', 'Aim range Y', 'aim_range'),
        'aim_sensitive': _f('灵敏度', 'Sensitivity', 'aim_range'),
        'max_movement': _f('最大移动', 'Max movement', 'aim_range'),
        'max_step_per_frame': _f('输出限速(px/帧)', 'Output slew cap (px/frame)', 'aim_range'),
        'k_p': _f('PID Kp', 'PID Kp', 'pid'),
        'k_i': _f('PID Ki(每秒)', 'PID Ki (per second)', 'pid'),
        'k_d': _f('PID Kd(X轴)', 'PID Kd (X axis)', 'pid'),
        'k_d_y': _f('PID Kd(Y轴,默认关)', 'PID Kd (Y axis, off by default)', 'pid'),
        'max_integral_output': _f('积分输出限幅(px)', 'Integral output clamp (px)', 'pid'),
        'output_smoothing': _f('输出平滑(0=关)', 'Output smoothing (0 = off)', 'pid'),
        'deadzone_x': _f('死区 X(px,下限)', 'Deadband X (px, floor)', 'deadband'),
        'deadzone_y': _f('死区 Y(px,下限)', 'Deadband Y (px, floor)', 'deadband'),
        'deadzone_box_ratio': _f('死区随框比例(默认关)', 'Deadband box ratio (off by default)', 'deadband'),
        'shaping': _f('误差整形', 'Error shaping', 'deadband'),
        'atan_slope': _f('atan 整形斜率', 'atan shaping slope', 'deadband'),
        'atan_ceiling': _f('atan 整形上限(px)', 'atan shaping ceiling (px)', 'deadband'),
        'velocity_gain_schedule': _f('增益调度(每px/frame速度)', 'Gain scheduling (per px/frame speed)', 'feedforward'),
        'velocity_feedforward_x': _f('速度前馈 X', 'Velocity feed-forward X', 'feedforward'),
        'velocity_feedforward_y': _f('速度前馈 Y', 'Velocity feed-forward Y', 'feedforward'),
        'rebound_strength': _f('回弹强度', 'Rebound strength', 'feedforward'),
        'assist_pull': _f('牵引强度(1/s)', 'Pull strength (1/s)', 'assist'),
        'assist_max_speed': _f('牵引限速(px/帧)', 'Pull speed cap (px/frame)', 'assist'),
        'assist_rest_radius': _f('牵引静止半径(px)', 'Pull rest radius (px)', 'assist'),
        'assist_stick': _f('粘滞强度(0=关)', 'Stickiness (0 = off)', 'assist'),
        'assist_yield': _f('让位系数(玩家靠近时)', 'Yield factor (player closing in)', 'assist'),
        'assist_ramp': _f('辅助爬升时间(秒)', 'Assist ramp-up (s)', 'assist'),
        'debug_log': _f('逐帧调试日志(输出/aim_debug.csv)', 'Per-frame debug log (output/aim_debug.csv)', 'debug'),
        'debug_video': _f('逐帧调试录像(输出/aim_debug.mp4)', 'Per-frame debug video (output/aim_debug.mp4)', 'debug'),
    },
    'VideoWriterOutput': {
        'output_path': _f('输出视频路径', 'Output video path', 'output'),
        'fourcc': _f('编码器', 'Codec', 'output'),
    },
    # 本地私用鼠标控制模块（内核虚拟鼠标驱动，不随仓库分发；缺失时这段元数据闲置）
    'DriverMouseController': {
        'device_path': _f('设备路径', 'Device path', 'device'),
        'strict': _f('设备不可用时直接报错', 'Fail fast when the device is unavailable', 'device'),
        'fallback': _f('设备不可用时的兜底', 'Fallback when the device is unavailable', 'device'),
    },
}

# 由底部运行条接管的字段：不在参数表里重复出现
HIDDEN_FIELDS: set[tuple[str, str]] = {
    ('DeadEyeAutoAimingModule', 'enable_auto_aim'),
    ('DeadEyeAutoAimingModule', 'enable_auto_shoot'),
}

# 下拉项的显示文案：值本身是配置值，界面显示本地化文本
CHOICE_LABELS: dict[tuple[str, str], dict[str, dict[str, str]]] = {
    ('DeadEyeAutoAimingModule', 'aim_mode'): {
        'lock': {'zh': '死锁模式', 'en': 'Lock mode'},
        'assist': {'zh': '辅助吸附', 'en': 'Aim assist'},
    },
    ('DriverMouseController', 'fallback'): {
        'none': {'zh': '不兜底（只告警）', 'en': 'None (warn only)'},
        'sendinput': {'zh': '退回 SendInput 注入', 'en': 'Fall back to SendInput'},
    },
}

# 字段可见性：(类名, 字段) -> (依赖字段, 允许取值)。无规则的字段始终可见
FIELD_VISIBILITY: dict[tuple[str, str], tuple[str, tuple[str, ...]]] = {
    ('DeadEyeAutoAimingModule', 'max_movement'): ('aim_mode', ('lock',)),
    ('DeadEyeAutoAimingModule', 'max_step_per_frame'): ('aim_mode', ('lock',)),
    ('DeadEyeAutoAimingModule', 'k_p'): ('aim_mode', ('lock',)),
    ('DeadEyeAutoAimingModule', 'k_i'): ('aim_mode', ('lock',)),
    ('DeadEyeAutoAimingModule', 'k_d'): ('aim_mode', ('lock',)),
    ('DeadEyeAutoAimingModule', 'k_d_y'): ('aim_mode', ('lock',)),
    ('DeadEyeAutoAimingModule', 'max_integral_output'): ('aim_mode', ('lock',)),
    ('DeadEyeAutoAimingModule', 'output_smoothing'): ('aim_mode', ('lock',)),
    ('DeadEyeAutoAimingModule', 'deadzone_x'): ('aim_mode', ('lock',)),
    ('DeadEyeAutoAimingModule', 'deadzone_y'): ('aim_mode', ('lock',)),
    ('DeadEyeAutoAimingModule', 'deadzone_box_ratio'): ('aim_mode', ('lock',)),
    ('DeadEyeAutoAimingModule', 'shaping'): ('aim_mode', ('lock',)),
    ('DeadEyeAutoAimingModule', 'atan_slope'): ('aim_mode', ('lock',)),
    ('DeadEyeAutoAimingModule', 'atan_ceiling'): ('aim_mode', ('lock',)),
    ('DeadEyeAutoAimingModule', 'velocity_gain_schedule'): ('aim_mode', ('lock',)),
    ('DeadEyeAutoAimingModule', 'velocity_feedforward_x'): ('aim_mode', ('lock',)),
    ('DeadEyeAutoAimingModule', 'velocity_feedforward_y'): ('aim_mode', ('lock',)),
    ('DeadEyeAutoAimingModule', 'rebound_strength'): ('aim_mode', ('lock',)),
    ('DeadEyeAutoAimingModule', 'assist_pull'): ('aim_mode', ('assist',)),
    ('DeadEyeAutoAimingModule', 'assist_max_speed'): ('aim_mode', ('assist',)),
    ('DeadEyeAutoAimingModule', 'assist_rest_radius'): ('aim_mode', ('assist',)),
    ('DeadEyeAutoAimingModule', 'assist_stick'): ('aim_mode', ('assist',)),
    ('DeadEyeAutoAimingModule', 'assist_yield'): ('aim_mode', ('assist',)),
    ('DeadEyeAutoAimingModule', 'assist_ramp'): ('aim_mode', ('assist',)),
}


# ---------------------------------------------------------------- 访问器

def t(lang: str, key: str, **kwargs) -> str:
    """取界面文案；缺 key 时回退到英文，再缺就返回 key 本身。"""
    template = UI_TEXT.get(lang, UI_TEXT['en']).get(key)
    if template is None:
        template = UI_TEXT['en'].get(key, key)
    return template.format(**kwargs) if kwargs else template


def field_label(lang: str, class_name: str, key: str, fallback: str) -> str:
    meta = FIELD_META.get(class_name, {}).get(key)
    if meta is None:
        return fallback
    return meta.get(lang) or meta.get('en') or fallback


def field_group(class_name: str, key: str) -> str:
    meta = FIELD_META.get(class_name, {}).get(key)
    group = meta.get('group') if meta else None
    return group if group in GROUPS else 'general'


def choice_label(lang: str, class_name: str, key: str, value: str) -> str:
    """下拉项显示文案；无映射时回退到原始值。"""
    entry = CHOICE_LABELS.get((class_name, key), {}).get(str(value))
    if entry is None:
        return str(value)
    return entry.get(lang) or entry.get('en') or str(value)


def field_visible(class_name: str, key: str, values: dict) -> bool:
    """按 FIELD_VISIBILITY 规则判断字段当前是否可见；无规则始终可见。"""
    rule = FIELD_VISIBILITY.get((class_name, key))
    if rule is None:
        return True
    depends_on, allowed = rule
    return str(values.get(depends_on, '')) in allowed


def group_label(lang: str, group: str) -> str:
    entry = GROUPS.get(group, GROUPS['general'])
    return entry.get(lang) or entry['en']


def module_label(lang: str, class_name: str) -> str:
    entry = MODULE_NAMES.get(class_name)
    if entry is None:
        return class_name
    return entry.get(lang) or entry['en']


def stage_title(lang: str, stage_id: str) -> str:
    for sid, zh, en, _zh_d, _en_d in STAGES:
        if sid == stage_id:
            return zh if lang == 'zh' else en
    return stage_id


def stage_desc(lang: str, stage_id: str) -> str:
    for sid, _zh, _en, zh_d, en_d in STAGES:
        if sid == stage_id:
            return zh_d if lang == 'zh' else en_d
    return ''

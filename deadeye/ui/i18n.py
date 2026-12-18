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
        'app_title': 'App settings',
        'app_desc': 'Hotkeys, performance, theme & language',
        'app_appearance_title': 'Appearance',
        'nav_pipeline': 'Pipeline',
        'theme': 'Theme',
        'theme_system': 'Follow system',
        'theme_light': 'Light',
        'theme_dark': 'Dark',
        'language': 'Language',
        'hotkeys_title': 'Hotkeys',
        'hotkey_pause': 'F6 — toggle aim assist',
        'hotkey_exit': 'Exit via the stop button',
        'hotkey_aim': 'Hold left mouse — aim',
        'app_hotkeys_title': 'Key bindings',
        'app_hotkey_aim': 'Toggle aim assist',
        'hotkey_capture': 'Press a key… (Esc to cancel)',
        'app_perf_title': 'Performance',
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
        'exec_switch_note': 'Hold left mouse + aim hotkey to engage aim assist; configure auto trigger below.',
        'params_live_note': 'The mode dropdown applies live; other parameters apply on next start.',
        'no_params': 'This module has no adjustable parameters.',
        'advanced_section': 'Advanced settings (usually no need to change)',
        'advanced_hint': 'Low-level / advanced tuning parameters. Defaults are pre-tuned — most users do not need to change these.',
        'all_in_advanced_note': 'This module uses recommended defaults and normally needs no changes; expand Advanced settings below to fine-tune.',
        'hotkey_aim_fmt': '{hotkey} — toggle aim assist',
        'btn_enable_all': 'Enable all',
        'btn_disable_all': 'Disable all',
        'btn_expand_all': 'Expand all',
        'btn_collapse_all': 'Collapse all',
        'status_idle': 'Not started',
        'status_starting': 'Starting…',
        'status_running': 'Running',
        'status_paused': 'Paused',
        'status_failed': 'Startup failed',
        'status_stopping': 'Exiting…',
        'fps': 'FPS',
        'aim_state': 'Assist',
        'aim_mode': 'Mode',
        'aim_target': 'Target',
        'btn_start': 'Start',
        'btn_stop': 'Stop',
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
        'size_preview_off': 'Off',
        'size_preview_off_hint': 'No minimum target size filter',
        'size_preview_dim_fmt': 'Active when box height ≥ {h} px (1:1 screen px)',
    },
    'zh': {
        'title': 'DeadEye 辅助瞄准系统',
        'subtitle': '视觉目标定位与追踪',
        'app_title': '程序设置',
        'app_desc': '键位、性能、主题与语言',
        'app_appearance_title': '界面外观',
        'nav_pipeline': '流水线',
        'theme': '主题',
        'theme_system': '跟随系统',
        'theme_light': '浅色',
        'theme_dark': '深色',
        'language': '语言',
        'hotkeys_title': '快捷键',
        'hotkey_pause': 'F6 — 辅助瞄准 开/关',
        'hotkey_exit': '停止按钮 — 退出',
        'hotkey_aim': '按住鼠标左键 — 瞄准',
        'app_hotkeys_title': '键位绑定',
        'app_hotkey_aim': '辅助瞄准 开/关',
        'hotkey_capture': '按下新按键…（Esc 取消）',
        'app_perf_title': '程序性能',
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
        'exec_switch_note': '按住鼠标左键 + 辅瞄热键实时控制辅助瞄准；自动扳机在下方板块配置。',
        'params_live_note': '模式下拉实时生效；其余参数改动在下次启动生效。',
        'no_params': '该模块没有可调参数。',
        'advanced_section': '高级设置（一般无需修改）',
        'advanced_hint': '以下为进阶/底层调校参数，默认值已调校完成，普通用户一般无需修改。',
        'all_in_advanced_note': '本模块已使用推荐默认配置，普通用户无需修改；如需微调请展开下方「高级设置」。',
        'hotkey_aim_fmt': '{hotkey} — 辅助瞄准 开/关',
        'btn_enable_all': '全开',
        'btn_disable_all': '全关',
        'btn_expand_all': '全部展开',
        'btn_collapse_all': '全部收起',
        'status_idle': '未启动',
        'status_starting': '启动中',
        'status_running': '运行中',
        'status_paused': '已暂停',
        'status_failed': '启动失败',
        'status_stopping': '正在退出',
        'fps': '帧率',
        'aim_state': '辅助状态',
        'aim_mode': '瞄准模式',
        'aim_target': '锁定目标',
        'btn_start': '开始运行',
        'btn_stop': '停止运行',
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
        'size_preview_off': '已关闭',
        'size_preview_off_hint': '不过滤任何大小的目标',
        'size_preview_dim_fmt': '目标框高度 ≥ {h} px 时生效（1:1 屏幕像素）',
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
    'SimplePidAimModule': {'zh': '基础 PID 辅助瞄准', 'en': 'Basic PID aim assist'},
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
    'labels': {'zh': '标签', 'en': 'Labels'},
    'inference': {'zh': '推理', 'en': 'Inference'},
    'colors': {'zh': '颜色槽位', 'en': 'Color slots'},
    'thresholds': {'zh': '形状与阈值', 'en': 'Shape & thresholds'},
    'tracking': {'zh': '追踪', 'en': 'Tracking'},
    'aim_core': {'zh': '瞄准模式与吸附', 'en': 'Aim mode & assist'},
    'aim_range': {'zh': '瞄准范围与灵敏度', 'en': 'Aim range & sensitivity'},
    'trigger': {'zh': '自动扳机', 'en': 'Auto trigger'},
    'pid': {'zh': 'PID 与平滑', 'en': 'PID & smoothing'},
    'deadband': {'zh': '死区与整形', 'en': 'Deadband & shaping'},
    'output': {'zh': '输出', 'en': 'Output'},
    'debug': {'zh': '调试', 'en': 'Debug'},
    'advanced': {'zh': '高级', 'en': 'Advanced'},
    'device': {'zh': '设备', 'en': 'Device'},
}


def _f(zh: str, en: str, group: str = 'general') -> dict[str, str]:
    return {'zh': zh, 'en': en, 'group': group}


# ---------------------------------------------------------------- 字段元数据

FIELD_META: dict[str, dict[str, dict[str, str]]] = {
    'DeadEyeCore': {
        'match_iou_threshold': _f('匹配 IoU 门控', 'Match IoU gate', 'advanced'),
        'max_missed_frames': _f('漏检保留帧数', 'Missed-frame retention', 'advanced'),
        'min_hits_to_confirm': _f('确认命中帧数', 'Min hits to confirm', 'advanced'),
        'inference_fps_limit': _f('AI帧率上限', 'AI FPS limit', 'tracking'),
        'verbose': _f('逐帧检测调试打印', 'Per-frame detect debug print', 'debug'),
    },
    'SimpleScreenShotCamera': {
        'view_width': _f('抓取宽度', 'Capture width', 'capture'),
        'view_height': _f('抓取高度', 'Capture height', 'capture'),
        'capture_backend': _f('截屏后端', 'Capture backend', 'advanced'),
        'monitor': _f('截屏显示器', 'Capture monitor', 'capture'),
    },
    'VideoFileCamera': {
        'video_path': _f('视频文件', 'Video file', 'source'),
    },
    'YoloDetector': {
        'model_path': _f('模型路径', 'Model path', 'model'),
        'label_names': _f('本模型标签名', 'Label names for this model', 'labels'),
        'label_track': _f('追踪标签', 'Tracked labels', 'labels'),
        'model_labels': _f('各模型标签档案', 'Per-model label profiles', 'labels'),
        'conf_threshold': _f('置信度阈值', 'Confidence threshold', 'inference'),
        'iou_threshold': _f('NMS IoU 阈值', 'NMS IoU threshold', 'advanced'),
        'max_dets': _f('最大检测数', 'Max detections', 'advanced'),
        'device': _f('推理设备', 'Inference device', 'advanced'),
        'use_tensorrt_ep': _f('ONNX 走 TRT EP', 'ONNX via TRT EP', 'advanced'),
        'use_cuda_graph': _f('TRT 引擎 CUDA Graph', 'TRT engine CUDA Graph', 'advanced'),
    },
    'AimLabColorDetector': {
        'default_target_color': _f('默认目标颜色', 'Default target color', 'colors'),
        'hit_target_color': _f('命中目标颜色', 'Hit target color', 'colors'),
        'miss_target_color': _f('未命中目标颜色', 'Miss target color', 'colors'),
        'hue_tolerance': _f('色相容差', 'Hue tolerance', 'colors'),
        'detect_default': _f('识别默认目标', 'Detect default target', 'colors'),
        'detect_hit': _f('识别命中目标', 'Detect hit target', 'colors'),
        'detect_miss': _f('识别未命中目标', 'Detect miss target', 'colors'),
        'min_area_px': _f('最小面积', 'Min area', 'advanced'),
        'sat_min': _f('饱和度下限', 'Saturation floor', 'advanced'),
        'val_min': _f('明度下限', 'Value floor', 'advanced'),
        'max_aspect_ratio': _f('最大长宽比', 'Max aspect ratio', 'advanced'),
        'min_fill_ratio': _f('最小填充率', 'Min fill ratio', 'advanced'),
    },
    'SimplePidAimModule': {
        'enable_auto_aim': _f('启动自动瞄准', 'Start with auto aim on', 'general'),
        'enable_auto_shoot': _f('启动自动扳机', 'Start with auto shoot on', 'general'),
        'k_p': _f('PID Kp', 'PID Kp', 'advanced'),
        'k_i': _f('PID Ki', 'PID Ki', 'advanced'),
        'k_d': _f('PID Kd', 'PID Kd', 'advanced'),
        'deadzone': _f('死区', 'Deadband', 'advanced'),
        'sensitivity': _f('灵敏度', 'Sensitivity', 'aim_range'),
        'max_output': _f('单帧最大位移', 'Max output per frame', 'advanced'),
        'aim_range': _f('瞄准范围', 'Aim range', 'aim_range'),
    },
    'VideoWriterOutput': {
        'output_path': _f('输出视频路径', 'Output video path', 'output'),
        'fourcc': _f('编码器', 'Codec', 'advanced'),
    },
    # 本地私用鼠标控制模块（内核虚拟鼠标驱动，不随仓库分发；缺失时这段元数据闲置）
    'DriverMouseController': {
        'device_path': _f('设备路径', 'Device path', 'advanced'),
        'strict': _f('设备不可用时直接报错', 'Fail fast when the device is unavailable', 'advanced'),
        'fallback': _f('设备不可用时的兜底', 'Fallback when the device is unavailable', 'advanced'),
    },
}

# 由底部运行条接管的字段：不在参数表里重复出现
HIDDEN_FIELDS: set[tuple[str, str]] = {
    ('SimplePidAimModule', 'enable_auto_aim'),
    ('SimplePidAimModule', 'enable_auto_shoot'),
    # 各模型标签档案：由「本模型标签名 / 追踪标签」自动维护，不直接编辑
    ('YoloDetector', 'model_labels'),
    # 程序级参数：在「程序设置」页调整，不占追踪段表单
    ('DeadEyeCore', 'inference_fps_limit'),
}

# 下拉项的显示文案：值本身是配置值，界面显示本地化文本
CHOICE_LABELS: dict[tuple[str, str], dict[str, dict[str, str]]] = {
    ('DriverMouseController', 'fallback'): {
        'none': {'zh': '不兜底（只告警）', 'en': 'None (warn only)'},
        'sendinput': {'zh': '退回 SendInput 注入', 'en': 'Fall back to SendInput'},
    },
}

# 字段可见性：(类名, 字段) -> (依赖字段, 允许取值)。无规则的字段始终可见
FIELD_VISIBILITY: dict[tuple[str, str], tuple[str, tuple[str, ...]]] = {}

# 复合 / 布尔可见性补充规则：(类名, 字段) -> [(依赖字段, 允许取值元组), ...]
FIELD_EXTRA_VISIBILITY: dict[tuple[str, str], list[tuple[str, tuple]]] = {}

# 条件隐藏规则（当列表内条件全部满足时隐藏该字段）：(类名, 字段) -> [(依赖字段, 取值元组), ...]
FIELD_HIDE_WHEN: dict[tuple[str, str], list[tuple[str, tuple]]] = {}

# 模块页内分段标签页：类名 -> [{'id': str, 'groups': (...), 'zh'/'en' or 'title_by_field': ...}, ...]
SECTION_TABS: dict[str, list[dict]] = {}

# 板块副标题说明：(类名, 分组) -> {'zh': ..., 'en': ...}
GROUP_DESCS: dict[tuple[str, str], dict[str, str]] = {}

# 动态板块副标题说明：(类名, 分组) -> (依赖字段, {取值: {'zh': ..., 'en': ...}})
GROUP_DYNAMIC_DESCS: dict[tuple[str, str], tuple[str, dict[str, dict[str, str]]]] = {}

# 字段悬浮解释（人话说明）：公开模块写这里，私有扩展再往里合并
_PUBLIC_FIELD_TIPS: dict[str, dict[str, dict[str, str]]] = {
    'DeadEyeCore': {
        'match_iou_threshold':
            {'zh': '两帧目标重合度超过这个值才算同一个，过高容易断轨，过低容易认错人',
             'en': 'Overlap needed to link two detections; too high breaks tracks, too low mismatches'},
        'max_missed_frames':
            {'zh': '目标漏检多少帧内还保留它的轨迹，超过就当真的消失了',
             'en': 'Keep a track this many missed frames before dropping it'},
        'min_hits_to_confirm':
            {'zh': '连续检测到这么多帧才确认为目标，过滤偶发的误识别',
             'en': 'Consecutive hits before a track is confirmed, filters one-off false positives'},
        'inference_fps_limit':
            {'zh': '检测最多跑多快（每秒帧数）。0 = 不限制',
             'en': 'Max detection rate (FPS). 0 = unlimited'},
        'verbose':
            {'zh': '每帧打印检测细节，排查问题用',
             'en': 'Print per-frame detection details for debugging'},
    },
    'SimpleScreenShotCamera': {
        'view_width':
            {'zh': '截屏区域的宽度（像素），越小检测越快',
             'en': 'Capture region width (px); smaller = faster detection'},
        'view_height':
            {'zh': '截屏区域的高度（像素）',
             'en': 'Capture region height (px)'},
        'capture_backend':
            {'zh': '截屏方式，默认即可，出问题再换',
             'en': 'Capture method; keep the default unless it misbehaves'},
        'monitor':
            {'zh': '截哪块屏幕（编号同 Windows 显示设置）',
             'en': 'Which monitor to capture (numbered as in Windows display settings)'},
    },
    'YoloDetector': {
        'model_path':
            {'zh': 'YOLO 模型文件路径（.pt / .onnx）',
             'en': 'Path to the YOLO model file (.pt / .onnx)'},
        'label_names':
            {'zh': '给这个模型起好记的名字，逗号分隔，和模型输出顺序对应',
             'en': 'Friendly names for this model, comma-separated, in output order'},
        'label_track':
            {'zh': '只追踪哪些标签（名称或下标，逗号分隔）；留空全追',
             'en': 'Which labels to track (names or indices, comma-separated); blank = all'},
        'conf_threshold':
            {'zh': '置信度超过这个值的检测才算数。调高误识别少但容易漏',
             'en': 'Minimum confidence to accept a detection'},
        'iou_threshold':
            {'zh': '去重用的重叠度阈值，两个框重合超过它就只留一个',
             'en': 'Overlap above which two boxes are deduplicated'},
        'max_dets':
            {'zh': '一帧最多输出几个目标',
             'en': 'Maximum detections per frame'},
        'device':
            {'zh': '推理跑在哪个设备上',
             'en': 'Which device runs inference'},
        'use_tensorrt_ep':
            {'zh': 'ONNX 模型用 TensorRT 加速（实验性，快但首次编译慢）',
             'en': 'Run ONNX via TensorRT (experimental; fast but slow first build)'},
        'use_cuda_graph':
            {'zh': 'TensorRT 用 CUDA Graph 降低每帧开销',
             'en': 'Use CUDA Graph with TensorRT to cut per-frame overhead'},
    },
    'VideoFileCamera': {
        'video_path':
            {'zh': '要用作输入源的视频文件路径',
             'en': 'Path to the video file used as input source'},
    },
    'AimLabColorDetector': {
        'detect_default':
            {'zh': '截取一帧屏幕上普通目标的颜色，填进颜色槽',
             'en': 'Sample a normal target color from screen into the color slot'},
        'detect_hit':
            {'zh': '截取命中反馈时目标的颜色',
             'en': 'Sample the target color on hit feedback'},
        'detect_miss':
            {'zh': '截取脱靶反馈时目标的颜色',
             'en': 'Sample the target color on miss feedback'},
        'default_target_color':
            {'zh': '屏幕取色得到的普通目标颜色',
             'en': 'Color sampled from a normal target on screen'},
        'hit_target_color':
            {'zh': '命中反馈时目标变化的颜色',
             'en': 'Target color on hit feedback'},
        'miss_target_color':
            {'zh': '脱靶反馈时目标变化的颜色',
             'en': 'Target color on miss feedback'},
        'hue_tolerance':
            {'zh': '色相允许多大的偏差还算命中这个颜色',
             'en': 'How much hue may drift and still match'},
        'min_area_px':
            {'zh': '色块小于这个像素数就忽略（过滤噪点）',
             'en': 'Ignore color blobs smaller than this (noise filter)'},
        'sat_min':
            {'zh': '饱和度低于这个值不算目标（排除灰白背景）',
             'en': 'Minimum saturation (excludes gray/white background)'},
        'val_min':
            {'zh': '明度低于这个值不算目标（排除暗部）',
             'en': 'Minimum brightness (excludes dark areas)'},
        'max_aspect_ratio':
            {'zh': '长宽比超过这个值的色块不算（过滤长条干扰）',
             'en': 'Reject blobs wider/taller than this ratio'},
        'min_fill_ratio':
            {'zh': '色块填充率低于这个值不算（过滤空心框）',
             'en': 'Reject hollow shapes below this fill ratio'},
    },
    'SimplePidAimModule': {
        'k_p':
            {'zh': '比例项：误差越大拉得越狠的主力参数',
             'en': 'Proportional gain: main strength term'},
        'k_i':
            {'zh': '积分项：慢慢消除持续的小偏差（单位：每秒）',
             'en': 'Integral: removes steady small offset (per second)'},
        'k_d':
            {'zh': '微分项：压制接近目标时的过冲',
             'en': 'Derivative: damps overshoot near the target'},
        'deadzone':
            {'zh': '误差小于这个像素就不动（消除锁定后微颤）',
             'en': 'Errors smaller than this many px are ignored'},
        'sensitivity':
            {'zh': '总灵敏度：所有瞄准位移的整体放大倍数',
             'en': 'Global multiplier on aim movement'},
        'max_output':
            {'zh': '单帧最多移动多少像素',
             'en': 'Max pixels moved per frame'},
        'aim_range':
            {'zh': '瞄准生效范围，是目标框尺寸的倍数',
             'en': 'Assist range as a multiplier of the target box size'},
    },
    'VideoWriterOutput': {
        'output_path':
            {'zh': '标注视频保存位置',
             'en': 'Where the annotated video is saved'},
        'fourcc':
            {'zh': '视频编码器，默认即可',
             'en': 'Video codec; default is fine'},
    },
    'DriverMouseController': {
        'device_path':
            {'zh': '内核虚拟鼠标驱动的设备路径',
             'en': 'Device path of the kernel virtual mouse driver'},
        'strict':
            {'zh': '驱动打不开时直接报错停止（默认行为）',
             'en': 'Fail fast when the driver cannot be opened'},
        'fallback':
            {'zh': '驱动不可用时改用什么方式注入',
             'en': 'Fallback injection method when the driver is unavailable'},
    },
}

# 展开成 (类名, 字段) 键的标准结构
FIELD_TIPS: dict[tuple[str, str], dict[str, str]] = {
    (class_name, key): tip
    for class_name, fields in _PUBLIC_FIELD_TIPS.items()
    for key, tip in fields.items()
}

# 「高级」折叠栏内的功能子分组：类名 → {子分组key: (字段key...)，按显示顺序}
# 公开仓库里没有带子分组的高级栏 → 默认为空，折叠栏按原来的平铺两列显示。
ADVANCED_SUBGROUPS: dict[str, dict[str, tuple[str, ...]]] = {}


# ---------------------------------------------------------------- 本地私有扩展

def _apply_local_extension() -> None:
    """合并本地私有扩展（``deadeye/ui/i18n_local.py``）。

    公开仓库里没有那个文件 → 这里什么都不做，界面只显示仓库自带的模块。
    本机自用的模块（更完整的自动瞄准模块等）的文案与元数据都放在那个文件里。
    """
    from deadeye.ui import local_ext
    ext = local_ext.load()
    if ext is None:
        return
    MODULE_NAMES.update(getattr(ext, 'MODULE_NAMES', None) or {})
    GROUPS.update(getattr(ext, 'GROUPS', None) or {})
    for class_name, fields in (getattr(ext, 'FIELD_META', None) or {}).items():
        FIELD_META.setdefault(class_name, {}).update(fields)
    HIDDEN_FIELDS.update(getattr(ext, 'HIDDEN_FIELDS', None) or set())
    CHOICE_LABELS.update(getattr(ext, 'CHOICE_LABELS', None) or {})
    FIELD_VISIBILITY.update(getattr(ext, 'FIELD_VISIBILITY', None) or {})
    for target, conds in (getattr(ext, 'FIELD_EXTRA_VISIBILITY', None) or {}).items():
        FIELD_EXTRA_VISIBILITY.setdefault(target, []).extend(conds)
    for target, conds in (getattr(ext, 'FIELD_HIDE_WHEN', None) or {}).items():
        FIELD_HIDE_WHEN.setdefault(target, []).extend(conds)
    SECTION_TABS.update(getattr(ext, 'SECTION_TABS', None) or {})
    GROUP_DESCS.update(getattr(ext, 'GROUP_DESCS', None) or {})
    GROUP_DYNAMIC_DESCS.update(getattr(ext, 'GROUP_DYNAMIC_DESCS', None) or {})
    FIELD_TIPS.update(getattr(ext, 'FIELD_TIPS', None) or {})
    ADVANCED_SUBGROUPS.update(getattr(ext, 'ADVANCED_SUBGROUPS', None) or {})


_apply_local_extension()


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


def field_tip(lang: str, class_name: str, key: str) -> str:
    """字段的人话解释；本地扩展没写就返回空串（悬浮提示只显示默认内容）。"""
    tip = FIELD_TIPS.get((class_name, key))
    if not tip:
        return ''
    return tip.get(lang) or tip.get('en') or ''


def choice_label(lang: str, class_name: str, key: str, value: str) -> str:
    """下拉项显示文案；无映射时回退到原始值。"""
    entry = CHOICE_LABELS.get((class_name, key), {}).get(str(value))
    if entry is None:
        return str(value)
    return entry.get(lang) or entry.get('en') or str(value)


def _match_condition(values: dict, depends_on: str, allowed: tuple) -> bool:
    if any(isinstance(v, bool) for v in allowed):
        return bool(values.get(depends_on)) in allowed
    return str(values.get(depends_on, '')) in allowed


def field_visible(class_name: str, key: str, values: dict) -> bool:
    """按 FIELD_VISIBILITY 与 FIELD_EXTRA_VISIBILITY 规则判断字段当前是否可见。"""
    rule = FIELD_VISIBILITY.get((class_name, key))
    if rule is not None:
        depends_on, allowed = rule
        if not _match_condition(values, depends_on, allowed):
            return False
    for depends_on, allowed in FIELD_EXTRA_VISIBILITY.get((class_name, key), ()):
        if not _match_condition(values, depends_on, allowed):
            return False
    hide_conds = FIELD_HIDE_WHEN.get((class_name, key))
    if hide_conds and all(_match_condition(values, dep, allowed) for dep, allowed in hide_conds):
        return False
    return True


def visibility_dependencies(class_name: str) -> set[str]:
    """收集影响该类字段显隐、标签页标题或板块描述的依赖字段名。"""
    deps: set[str] = set()
    for (cls, _k), (dep, _allowed) in FIELD_VISIBILITY.items():
        if cls == class_name:
            deps.add(dep)
    for (cls, _k), conds in FIELD_EXTRA_VISIBILITY.items():
        if cls == class_name:
            for dep, _allowed in conds:
                deps.add(dep)
    for (cls, _k), conds in FIELD_HIDE_WHEN.items():
        if cls == class_name:
            for dep, _allowed in conds:
                deps.add(dep)
    for tab in SECTION_TABS.get(class_name, ()):
        tbf = tab.get('title_by_field')
        if tbf:
            deps.add(tbf[0])
    for (cls, _g), (dep, _mapping) in GROUP_DYNAMIC_DESCS.items():
        if cls == class_name:
            deps.add(dep)
    return deps


def section_tabs(class_name: str) -> list[dict]:
    """返回该模块的页内分段标签页定义；无定义返回空列表。"""
    return list(SECTION_TABS.get(class_name, ()))


def group_desc(lang: str, class_name: str, group: str,
               values: dict | None = None) -> str:
    """返回板块副标题说明（优先动态描述，再查静态描述）。"""
    dyn = GROUP_DYNAMIC_DESCS.get((class_name, group))
    if dyn is not None and values is not None:
        dep, mapping = dyn
        entry = mapping.get(str(values.get(dep, '')))
        if entry:
            return entry.get(lang) or entry.get('en') or ''
    entry = GROUP_DESCS.get((class_name, group)) or GROUP_DESCS.get(('', group))
    if not entry:
        return ''
    return entry.get(lang) or entry.get('en') or ''



def group_label(lang: str, group: str) -> str:
    entry = GROUPS.get(group, GROUPS['general'])
    return entry.get(lang) or entry['en']


def advanced_subgroups(class_name: str) -> list[tuple[str, list[str]]]:
    """「高级」折叠栏的功能子分组（有序）：[(子分组 key, [字段 key...]), ...]。

    元数据来自本地扩展的 ``ADVANCED_SUBGROUPS``；没登记的类返回空表。
    子分组内字段的排列顺序以元数据给出的顺序为准。
    """
    spec = ADVANCED_SUBGROUPS.get(class_name)
    if not spec:
        return []
    return [(sub, list(keys)) for sub, keys in spec.items()]


def module_label(lang: str, class_name: str) -> str:
    entry = MODULE_NAMES.get(class_name)
    if entry is None:
        return class_name
    return entry.get(lang) or entry['en']


def stage_title(lang: str, stage_id: str) -> str:
    for sid, zh, en, _zh_d, _en_d in STAGES:
        if sid == stage_id:
            return zh if lang == 'zh' else en
    if stage_id == 'app':      # 程序设置页（不在检测流水线 STAGES 里）
        return t(lang, 'app_title')
    return stage_id


def stage_desc(lang: str, stage_id: str) -> str:
    for sid, _zh, _en, zh_d, en_d in STAGES:
        if sid == stage_id:
            return zh_d if lang == 'zh' else en_d
    if stage_id == 'app':
        return t(lang, 'app_desc')
    return ''

# coding: utf-8
# cython: language_level=3
import math
import time

import pyautogui
from pynput import mouse

from deadeye import paths
from deadeye.base.modules import ExecutionModule, MouseControlModule, Target
from deadeye.base.configurable import ConfigurableMixin


class SimpleMouseController(MouseControlModule):
    def __init__(self):
        super(SimpleMouseController).__init__()
        self.mc = mouse.Controller()

    def click_left_button(self):
        print('You are required to implement a mouse click function yourself')

    def move_mouse(self, x: int, y: int):
        print('You are required to implement a mouse move function yourself')


DEFAULT_P = 0.3
DEFEULT_I = 5.0
DEFAULT_D = 0.0
DEFAULT_R = 0.5
DEFAULT_MAX_STEP = 15.0
DEFAULT_I_CLAMP = 30.0
DEFAULT_SMOOTH = 0.6
DEFAULT_DEADZONE = 0.5

AIM_MODES = ('lock', 'assist')
ASSIST_MAX_PLAYER_DELTA = 200.0   # 玩家单帧位移超过它就视为估计不可信，本帧不粘滞
ASSIST_DT_EXPIRE = 0.5            # 与 PID 的过期保护一致
ASSIST_YIELD_REF_SPEED = 400.0    # 玩家靠近速度的参考尺度（px/s）：越快让位越多


def _subtractive_deadband(error: float, deadzone: float) -> float:
    """削减式死区：sign(e)·max(0, |e| − dz)，边界处连续过零。死锁与辅助共用。"""
    magnitude = abs(error)
    if magnitude <= deadzone:
        return 0.0
    return math.copysign(magnitude - deadzone, error)


class DeadEyeAutoAimingModule(ExecutionModule, ConfigurableMixin):
    """
    PID 辅助瞄准执行模块。

    控制结构（取长补短后的完整形态）：
    - 误差整形：死区（默认 1.5px，可设 0.5px 做亚像素死区）消除锁定后的高频微颤；
      可选 atan 软饱和整形 shaped(e) = B·atan(A·(2|e|−dz))——小误差近似线性（斜率 atan_slope），
      大误差平滑封顶（上限 atan_ceiling，无 clamp 折角），"甩枪像人"的曲线来源；
    - 双轴 PID：X/Y 独立参数，Y 轴微分默认关闭（垂直框边缘抖动大，D 项易成噪声放大器）；
    - 增益调度：Kp 随目标速度连续放大（Kp_eff = Kp·(1 + schedule·|v|)），避免离散切换的抖振；
    - 速度前馈：out += vff · v_target，v_target 来自追踪层卡尔曼滤波的速度估计，
      直接补偿目标运动带来的相位滞后，比加大 Kp 更不易过冲；
    - 积分回弹：误差符号翻转时积分衰减（anti-windup），输出限幅 max_movement。
    """

    @classmethod
    def declare_config(cls) -> None:
        cls.register_choice('aim_mode', 'lock', label='瞄准模式', choices=['lock', 'assist'])
        cls.register_bool('enable_auto_aim', False, label='启动自动瞄准')
        cls.register_bool('enable_auto_shoot', False, label='启动自动扳机')
        cls.register_float('auto_aim_range_x', 1.5, label='瞄准范围 X', min_value=0.1, max_value=10.0, step=0.1)
        cls.register_float('auto_aim_range_y', 1.5, label='瞄准范围 Y', min_value=0.1, max_value=10.0, step=0.1)
        cls.register_float('aim_sensitive', 1.0, label='灵敏度', min_value=0.1, max_value=10.0, step=0.1)
        cls.register_int('max_movement', 320, label='最大移动', min_value=1, max_value=5000, step=1)
        cls.register_float('max_step_per_frame', DEFAULT_MAX_STEP, label='输出限速(px/帧)', min_value=0.0, max_value=200.0, step=1.0)
        cls.register_float('k_p', DEFAULT_P, label='PID Kp', min_value=0.0, max_value=10.0, step=0.01)
        cls.register_float('k_i', DEFEULT_I, label='PID Ki(每秒)', min_value=0.0, max_value=100.0, step=0.1)
        cls.register_float('k_d', DEFAULT_D, label='PID Kd(X轴)', min_value=0.0, max_value=10.0, step=0.01)
        cls.register_float('k_d_y', 0.0, label='PID Kd(Y轴,默认关)', min_value=0.0, max_value=10.0, step=0.01)
        cls.register_float('max_integral_output', DEFAULT_I_CLAMP, label='积分输出限幅(px)', min_value=0.0, max_value=500.0, step=1.0)
        cls.register_float('output_smoothing', DEFAULT_SMOOTH, label='输出平滑(0=关)', min_value=0.0, max_value=0.95, step=0.05)
        cls.register_bool('debug_log', False, label='逐帧调试日志(输出/aim_debug.csv)')
        cls.register_bool('debug_video', False, label='逐帧调试录像(输出/aim_debug.mp4)')
        cls.register_float('deadzone_x', DEFAULT_DEADZONE, label='死区 X(px,下限)', min_value=0.0, max_value=50.0, step=0.1)
        cls.register_float('deadzone_y', DEFAULT_DEADZONE, label='死区 Y(px,下限)', min_value=0.0, max_value=50.0, step=0.1)
        cls.register_float('deadzone_box_ratio', 0.0, label='死区随框比例(默认关)', min_value=0.0, max_value=0.5, step=0.01)
        cls.register_choice('shaping', 'linear', label='误差整形', choices=['linear', 'atan'])
        cls.register_float('atan_slope', 1.0, label='atan 整形斜率', min_value=0.1, max_value=5.0, step=0.1)
        cls.register_float('atan_ceiling', 300.0, label='atan 整形上限(px)', min_value=10.0, max_value=1000.0, step=10.0)
        cls.register_float('velocity_gain_schedule', 0.0, label='增益调度(每px/frame速度)', min_value=0.0, max_value=2.0, step=0.01)
        cls.register_float('velocity_feedforward_x', 0.0, label='速度前馈 X', min_value=0.0, max_value=2.0, step=0.01)
        cls.register_float('velocity_feedforward_y', 0.0, label='速度前馈 Y', min_value=0.0, max_value=2.0, step=0.01)
        cls.register_float('rebound_strength', DEFAULT_R, label='回弹强度', min_value=0.0, max_value=1.0, step=0.01)
        cls.register_float('assist_pull', 6.0, label='牵引强度(1/s)', min_value=0.0, max_value=30.0, step=0.5)
        cls.register_float('assist_max_speed', 3.0, label='牵引限速(px/帧)', min_value=0.5, max_value=50.0, step=0.5)
        cls.register_float('assist_rest_radius', 4.0, label='牵引静止半径(px)', min_value=0.0, max_value=30.0, step=0.5)
        cls.register_float('assist_stick', 0.0, label='粘滞强度(0=关)', min_value=0.0, max_value=1.0, step=0.05)
        cls.register_float('assist_yield', 0.2, label='让位系数(玩家靠近时)', min_value=0.0, max_value=1.0, step=0.05)
        cls.register_float('assist_ramp', 0.15, label='辅助爬升时间(秒)', min_value=0.0, max_value=1.0, step=0.05)

    def __init__(
        self,
        view_range,
        *,
        enable_auto_aim: bool = False,
        enable_auto_shoot: bool = False,
        auto_aim_range_x: float = 1.5,
        auto_aim_range_y: float = 1.5,
        aim_sensitive: float = 1.0,
        max_movement: int = 320,
        max_step_per_frame: float = DEFAULT_MAX_STEP,
        k_p: float = DEFAULT_P,
        k_i: float = DEFEULT_I,
        k_d: float = DEFAULT_D,
        k_d_y: float = 0.0,
        max_integral_output: float = DEFAULT_I_CLAMP,
        output_smoothing: float = DEFAULT_SMOOTH,
        debug_log: bool = False,
        debug_video: bool = False,
        deadzone_x: float = DEFAULT_DEADZONE,
        deadzone_y: float = DEFAULT_DEADZONE,
        deadzone_box_ratio: float = 0.0,
        shaping: str = 'linear',
        atan_slope: float = 1.0,
        atan_ceiling: float = 300.0,
        velocity_gain_schedule: float = 0.0,
        velocity_feedforward_x: float = 0.0,
        velocity_feedforward_y: float = 0.0,
        rebound_strength: float = DEFAULT_R,
        aim_mode: str = 'lock',
        assist_pull: float = 6.0,
        assist_max_speed: float = 3.0,
        assist_rest_radius: float = 4.0,
        assist_stick: float = 0.0,
        assist_yield: float = 0.2,
        assist_ramp: float = 0.15,
        mouse_controller=None,
    ):
        super().__init__()
        self.view_range_start = self.calculate_view_range_start_pos(view_range)

        self.tracking_target_id = None

        # 鼠标控制模块：优先用界面注入的（用户在「控制」段选的那个），
        # 没注入时用框架自带的槽位（本地驱动会把它猴补丁成内核虚拟鼠标驱动）
        self.mouse_controller = mouse_controller if mouse_controller is not None else SimpleMouseController()

        self.auto_aim_range_x = float(auto_aim_range_x)
        self.auto_aim_range_y = float(auto_aim_range_y)
        self.aim_sensitive = float(aim_sensitive)

        self.last_auto_shoot_time = time.time()

        self.max_movement = int(max_movement)
        # 输出限速：输出即 px/帧（速度本身），按轴限幅构成甩枪速度天花板（0=关闭）
        self.max_step_per_frame = float(max_step_per_frame)
        self.max_integral_output = float(max_integral_output)
        # 输出端 EMA：y = (1-s)·new + s·prev。高频瞄准环下 ±1px 的随机输出
        # 经平滑后符号交替项互相抵消，是消除"锁死在球心附近微颤"的最后一级
        self.output_smoothing = min(0.95, max(0.0, float(output_smoothing)))
        self._smoothed_x = None
        self._smoothed_y = None
        self.debug_log = bool(debug_log)
        self.debug_video = bool(debug_video)
        self._debug_recorder = None
        self._debug_rows: list[list] = []
        self.last_pid_debug: dict = {}
        self.k_p = float(k_p)
        self.k_i = float(k_i)
        self.k_d = float(k_d)
        self.k_d_y = float(k_d_y)
        self.deadzone_x = float(deadzone_x)
        self.deadzone_y = float(deadzone_y)
        # 死区随框比例：质心噪声与目标成像尺寸成正比，大球需要更宽的静默区；
        # 实际死区 = max(下限, 比例×框边长)，0 关闭比例项
        self.deadzone_box_ratio = float(deadzone_box_ratio)
        self.shaping = str(shaping) if str(shaping) in ('linear', 'atan') else 'linear'
        self.atan_slope = float(atan_slope)
        self.atan_ceiling = float(atan_ceiling)
        self.velocity_gain_schedule = float(velocity_gain_schedule)
        self.velocity_feedforward_x = float(velocity_feedforward_x)
        self.velocity_feedforward_y = float(velocity_feedforward_y)
        self.rebound_strength = float(rebound_strength)
        self.aim_mode = str(aim_mode) if str(aim_mode) in AIM_MODES else 'lock'
        self.assist_pull = float(assist_pull)
        self.assist_max_speed = float(assist_max_speed)
        self.assist_rest_radius = float(assist_rest_radius)
        self.assist_stick = min(1.0, max(0.0, float(assist_stick)))
        self.assist_yield = min(1.0, max(0.0, float(assist_yield)))
        self.assist_ramp = max(0.0, float(assist_ramp))
        # 玩家位移估计用：上一帧准星绝对位置 / 上一帧实际下发的位移 / 上一帧时刻
        self._assist_prev_pos = None
        self._assist_last_injected = (0, 0)
        self._assist_prev_time = None
        # 亚像素余数：牵引量常远小于 1px，直接取整会全部丢失（误差 <25px 时输出恒为 0，
        # 辅助等于没有）。累积后按整数下发，平均速度与浮点输出一致。
        self._assist_frac_x = 0.0
        self._assist_frac_y = 0.0
        # 辅助强度（0~1）：让位与爬升都在这里收敛
        self._assist_gain = 0.0
        self._assist_target_id = None
        # 运行期统计：退出时打印，用来判断「没吸附」是没目标 / 出圈 / 没开开关
        self._stats = {'frames': 0, 'aim_on': 0, 'no_target': 0, 'out_of_range': 0, 'moved': 0}
        self.previous_time = None
        self.x_integral_value = 0
        self.y_integral_value = 0
        self.previous_distance_x = 0
        self.previous_distance_y = 0

        self.enable_auto_aim = bool(enable_auto_aim)
        self.enable_auto_shoot = bool(enable_auto_shoot)

    def auto_shoot(self, target_list: list[Target]) -> None:
        t = time.time()
        if t - self.last_auto_shoot_time < 0.25:
            return

        mouse_x, mouse_y = pyautogui.position()

        for target in target_list:
            left_top, right_bottom = target.left_top, target.right_bottom
            width = right_bottom[0] - left_top[0]
            height = right_bottom[1] - left_top[1]
            if left_top[0] + self.view_range_start[0] + 0.25 * width <= mouse_x <= right_bottom[0] + \
                    self.view_range_start[0] - 0.25 * width:
                if left_top[1] + self.view_range_start[1] <= mouse_y <= right_bottom[1] + self.view_range_start[
                    1] - 0.75 * height:
                    self.shoot()
                    break
            if left_top[0] + self.view_range_start[0] + 0.15 * width <= mouse_x <= right_bottom[0] + \
                    self.view_range_start[0] - 0.15 * width:
                if left_top[1] + self.view_range_start[1] <= mouse_y <= right_bottom[1] + self.view_range_start[
                    1] - 0.5 * height:
                    self.shoot()
                    self.last_auto_shoot_time = t
                    break
        return

    def update_targets(self, image, target_list: list[Target]) -> None:
        # image 参数在该模块中不使用，保留以满足统一接口
        self._stats['frames'] += 1
        if not self.enable_auto_aim:
            # 松开左键 / 开关关闭：清目标记忆与控制历史，下次按下重新锁最近目标
            if self.tracking_target_id is not None:
                self.set_tracking_target_id(None)
            self.clear_assist_history()
        elif not target_list:
            self._stats['no_target'] += 1
            self.set_tracking_target_id(None)
            if self.aim_mode == 'assist':
                # 空帧也要推进记账，否则下一帧的玩家位移估计会跨帧累积
                self._assist_commit(pyautogui.position(), (0, 0))
        else:
            self._stats['aim_on'] += 1
            self.auto_aim(target_list)
        if self.enable_auto_shoot and target_list:
            self.auto_shoot(target_list)
        if self.debug_video:
            self._record_debug_frame(image, target_list)

    def _record_debug_frame(self, image, target_list: list[Target]) -> None:
        """把这一帧连同当时的瞄准状态写进调试视频（退出时落盘）。"""
        if self._debug_recorder is None:
            try:
                from deadeye.execution_module.aim_debug_video import AimDebugRecorder
                self._debug_recorder = AimDebugRecorder(paths.output_path('aim_debug.mp4'))
            except Exception as e:
                print(f'调试录像创建失败: {e}')
                self.debug_video = False
                return
        mouse_x, mouse_y = pyautogui.position()
        try:
            self._debug_recorder.record(image, target_list, {
                'aim_on': bool(self.enable_auto_aim),
                'has_target': bool(target_list),
                'target_id': self.tracking_target_id,
                'mode': self.aim_mode,
                'mouse_rel': (mouse_x - self.view_range_start[0],
                              mouse_y - self.view_range_start[1]),
                'dbg': self.last_pid_debug,
                'gain': self._assist_gain,
                'frame': self._stats['frames'],
            })
        except Exception as e:
            # 录像失败不该拖垮瞄准：停掉录像，打印原因
            print(f'调试录像写入失败，已停用: {e}')
            self.debug_video = False

    def set_tracking_target_id(self, to_track_target_id: [int | None]):
        self.tracking_target_id = to_track_target_id
        self.clear_pid_history()

    def auto_aim(self, target_list: list[Target]) -> tuple[int, int]:
        mouse_x, mouse_y = pyautogui.position()

        if not len(target_list):
            self.set_tracking_target_id(None)
            return 0, 0

        if self.aim_mode == 'assist':
            return self._auto_aim_assist(target_list, mouse_x, mouse_y)

        rel_mouse_x = mouse_x - self.view_range_start[0]
        rel_mouse_y = mouse_y - self.view_range_start[1]

        aim_target = self._select_aim_target(target_list, rel_mouse_x, rel_mouse_y)

        width = aim_target.right_bottom[0] - aim_target.left_top[0]
        height = aim_target.right_bottom[1] - aim_target.left_top[1]
        if not self._within_aim_range(aim_target, rel_mouse_x, rel_mouse_y):
            self._stats['out_of_range'] += 1
            return 0, 0
        position_fixed = (round((aim_target.left_top[0] + aim_target.right_bottom[0]) * 0.5),
                          round((aim_target.left_top[1] + aim_target.right_bottom[1]) * 0.5))
        # 目标速度来自追踪层卡尔曼滤波（px/帧）：前馈与增益调度使用
        target_velocity = (float(aim_target.kf.x[4]), float(aim_target.kf.x[5]))
        x_r, y_r = self.calculate_mouse_movement_by_pid(
            position_fixed, (rel_mouse_x, rel_mouse_y), target_velocity,
            deadzone_x=max(self.deadzone_x, self.deadzone_box_ratio * width),
            deadzone_y=max(self.deadzone_y, self.deadzone_box_ratio * height),
        )
        x_r = int(x_r * self.aim_sensitive)
        y_r = int(y_r * self.aim_sensitive)

        self.mouse_controller.move_mouse(x_r, y_r)
        if x_r or y_r:
            self._stats['moved'] += 1
        if self.debug_log:
            self._append_debug_row(aim_target.index, position_fixed,
                                   (rel_mouse_x, rel_mouse_y), (x_r, y_r))
        return x_r, y_r

    def on_exit(self):
        s = self._stats
        print(f'瞄准统计: 收到 {s["frames"]} 帧 / 瞄准开启 {s["aim_on"]} 帧 / '
              f'无目标 {s["no_target"]} 帧 / 目标出圈 {s["out_of_range"]} 帧 / '
              f'实际位移 {s["moved"]} 帧')
        if self._debug_recorder is not None:
            try:
                video_path = self._debug_recorder.close()
                if video_path:
                    print(f'瞄准调试录像: {video_path}'
                          f'（{self._debug_recorder.frame_count()} 帧 / 60fps 播放）')
            except Exception as e:
                print(f'调试录像收尾失败: {e}')
            self._debug_recorder = None
        if self._debug_rows:
            csv_path = paths.output_path('aim_debug.csv')
            header = ('t,dt_ms,target_id,target_center,mouse,'
                      'e_raw,e_shaped,p,i,d,ff,out')
            with open(csv_path, 'w', encoding='utf-8') as f:
                f.write(header + '\n')
                f.write('\n'.join(','.join(r) for r in self._debug_rows) + '\n')
            print(f'瞄准调试日志: {csv_path}（{len(self._debug_rows)} 帧）')
        self._debug_rows.clear()

    @staticmethod
    def find_closest_target(target_list: list[Target], mouse_pos_x: int, mouse_pos_y: int) -> Target:
        nearest_target = min(target_list, key=lambda k: abs((k.left_top[0] + k.right_bottom[0]) / 2 - mouse_pos_x) +
                                                        abs((k.left_top[1] + k.right_bottom[1]) / 2 - mouse_pos_y) -
                                                        (k.right_bottom[0] - k.left_top[0] + k.right_bottom[1] -
                                                         k.left_top[1]))
        return nearest_target

    def shoot(self):
        self.mouse_controller.click_left_button()

    def set_pid_parameters(self, p=None, i=None, d=None, d_y=None, rebond_strength=None):
        if p is not None:
            self.k_p = p
        if i is not None:
            self.k_i = i
        if d is not None:
            self.k_d = d
        if d_y is not None:
            self.k_d_y = d_y
        if rebond_strength is not None:
            self.rebound_strength = rebond_strength

    def clear_pid_history(self):
        self.previous_time = None
        self.x_integral_value = 0
        self.y_integral_value = 0
        self.previous_distance_x = 0
        self.previous_distance_y = 0
        self._smoothed_x = None
        self._smoothed_y = None

    def set_aim_mode(self, mode: str) -> None:
        """热切瞄准模式：非法值忽略，同值不重置，否则清两套控制历史。"""
        mode = str(mode)
        if mode not in AIM_MODES or mode == self.aim_mode:
            return
        self.aim_mode = mode
        self.clear_pid_history()
        self.clear_assist_history()

    def clear_assist_history(self) -> None:
        self._assist_prev_pos = None
        self._assist_last_injected = (0, 0)
        self._assist_prev_time = None
        self._assist_frac_x = 0.0
        self._assist_frac_y = 0.0
        self._assist_gain = 0.0
        self._assist_target_id = None

    def calculate_assist_movement(self, target: Target, center_rel, mouse_rel, mouse_abs):
        """
        辅助吸附控制律：牵引（比例 + 静止带 + 限速）+ 让位 + 爬升 + 粘滞。

        让位（yield）：玩家自己正在朝目标靠近时，辅助降到 assist_yield 倍，把调整权交回玩家；
        玩家不动或正在离开时，辅助保持满强度。趋势只看**玩家自己的位移**（已扣掉我们的注入），
        不看准星-目标总距离——总距离混着我们自己的牵引，会形成自反馈与周期抖动。

        爬升（ramp）：有效强度以 assist_ramp 为时间常数缓慢逼近目标值，模拟人手的渐进修正，
        而不是一上来就满力拉。

        center_rel / mouse_rel 为视口内坐标；mouse_abs 为屏幕绝对坐标（玩家位移估计用）。
        读 _assist_prev_pos / _assist_last_injected，写 _assist_prev_time / _assist_gain /
        last_pid_debug；prev_pos 与 last_injected 由调用方在 move_mouse 之后用 _assist_commit 记账。
        """
        now = time.time()
        dt = 0.0
        if self._assist_prev_time is not None:
            dt = now - self._assist_prev_time
            if dt > ASSIST_DT_EXPIRE:
                self.clear_assist_history()
                dt = 0.0

        gain_step = 1.0 - math.exp(-self.assist_pull * dt) if dt > 0.0 else 0.0
        e_raw = (center_rel[0] - mouse_rel[0], center_rel[1] - mouse_rel[1])
        e_shaped = (_subtractive_deadband(e_raw[0], self.assist_rest_radius),
                    _subtractive_deadband(e_raw[1], self.assist_rest_radius))

        # 玩家自己的位移（扣掉我们上一帧注入的量）
        player = None
        if self._assist_prev_pos is not None:
            px = (mouse_abs[0] - self._assist_prev_pos[0]) - self._assist_last_injected[0]
            py = (mouse_abs[1] - self._assist_prev_pos[1]) - self._assist_last_injected[1]
            if math.hypot(px, py) <= ASSIST_MAX_PLAYER_DELTA:
                player = (px, py)

        # n_away：背离目标中心的方向（取本帧准星位置）
        n_away = None
        norm = math.hypot(-e_raw[0], -e_raw[1])
        if norm > 1e-6:
            n_away = (-e_raw[0] / norm, -e_raw[1] / norm)

        radial = None
        if player is not None and n_away is not None:
            radial = player[0] * n_away[0] + player[1] * n_away[1]   # >0 离开，<0 靠近

        # 让位：玩家正在靠近目标 → 辅助降档（越快靠近降得越多）
        scale = 1.0
        if radial is not None and radial < 0.0 and dt > 0.0:
            closing_speed = (-radial) / dt                            # px/s
            t = closing_speed / (closing_speed + ASSIST_YIELD_REF_SPEED)
            scale = 1.0 - (1.0 - self.assist_yield) * t

        # 爬升：有效强度缓慢逼近目标值（0 = 不爬升，立即到位）
        if self.assist_ramp > 0.0:
            if dt > 0.0:
                self._assist_gain += (scale - self._assist_gain) * (1.0 - math.exp(-dt / self.assist_ramp))
            # dt == 0（首帧）：保持当前强度，不跳变 —— 换目标后从 0 由后续帧慢慢爬
        else:
            self._assist_gain = scale

        pull = (self._clamp(e_shaped[0] * gain_step * self._assist_gain, self.assist_max_speed),
                self._clamp(e_shaped[1] * gain_step * self._assist_gain, self.assist_max_speed))

        stick = (0.0, 0.0)
        if self.assist_stick > 0.0 and player is not None and n_away is not None \
                and self._inside_box(target, mouse_rel[0], mouse_rel[1]):
            outward = radial if radial is not None else 0.0     # >0 = 玩家正在离开中心
            if outward > 0.0:
                stick = (-self.assist_stick * outward * n_away[0],
                         -self.assist_stick * outward * n_away[1])
        x_r = pull[0] + stick[0]
        y_r = pull[1] + stick[1]

        self._assist_prev_time = now
        self.last_pid_debug = {
            'e_raw': e_raw, 'e_shaped': e_shaped,
            'p': pull, 'i': (0.0, 0.0), 'd': stick, 'ff': (0.0, 0.0),
            'out': (x_r, y_r), 'dt': dt,
        }
        return x_r, y_r

    def _assist_commit(self, mouse_abs, injected) -> None:
        """记账：必须每帧调用（含空目标帧与范围外帧），否则玩家位移估计会跨帧累积。"""
        self._assist_prev_pos = (int(mouse_abs[0]), int(mouse_abs[1]))
        self._assist_last_injected = (int(injected[0]), int(injected[1]))

    def _select_aim_target(self, target_list: list[Target], rel_x: float, rel_y: float) -> Target:
        """
        选目标（两种模式共用）：sticky —— 一次瞄准期间只跟一个目标，直到它从列表里消失才换；
        目标记忆在松开左键时由 update_targets 清除，再按下时重新锁最近目标。
        """
        if self.tracking_target_id is not None:
            for target in target_list:
                if target.index == self.tracking_target_id:
                    return target
        aim_target = self.find_closest_target(target_list, rel_x, rel_y)
        self.set_tracking_target_id(aim_target.index)   # 换目标时清 PID 历史；不清辅助状态
        return aim_target

    def _auto_aim_assist(self, target_list: list[Target], mouse_x: int, mouse_y: int) -> tuple[int, int]:
        """辅助吸附模式：sticky 选目标 → 范围门 → 牵引 + 粘滞 → 下发位移。"""
        rel_mouse_x = mouse_x - self.view_range_start[0]
        rel_mouse_y = mouse_y - self.view_range_start[1]

        aim_target = self._select_aim_target(target_list, rel_mouse_x, rel_mouse_y)

        if aim_target.index != self._assist_target_id:
            # 换目标 = 新的辅助会话：强度从 0 重新爬升，避免一上来就满力拉
            self._assist_target_id = aim_target.index
            self._assist_gain = 0.0

        if not self._within_aim_range(aim_target, rel_mouse_x, rel_mouse_y):
            self._stats['out_of_range'] += 1
            self._assist_gain = 0.0
            self._assist_commit((mouse_x, mouse_y), (0, 0))
            return 0, 0

        position_fixed = (round((aim_target.left_top[0] + aim_target.right_bottom[0]) * 0.5),
                          round((aim_target.left_top[1] + aim_target.right_bottom[1]) * 0.5))
        x_r, y_r = self.calculate_assist_movement(
            aim_target, position_fixed, (rel_mouse_x, rel_mouse_y), (mouse_x, mouse_y))
        x_r *= self.aim_sensitive
        y_r *= self.aim_sensitive

        # 亚像素累积：浮点牵引常小于 1px，取整会全丢；余数攒起来按整数下发
        self._assist_frac_x += x_r
        self._assist_frac_y += y_r
        x_out = int(math.trunc(self._assist_frac_x))
        y_out = int(math.trunc(self._assist_frac_y))
        self._assist_frac_x -= x_out
        self._assist_frac_y -= y_out

        self.mouse_controller.move_mouse(x_out, y_out)
        self._assist_commit((mouse_x, mouse_y), (x_out, y_out))
        if x_out or y_out:
            self._stats['moved'] += 1
        if self.debug_log:
            self._append_debug_row(aim_target.index, position_fixed,
                                   (rel_mouse_x, rel_mouse_y), (x_out, y_out))
        return x_out, y_out

    def _append_debug_row(self, target_index, position_fixed, rel_mouse, out) -> None:
        """逐帧调试行（两种模式共用，CSV 表头不变）。"""
        dbg = self.last_pid_debug
        self._debug_rows.append([
            f'{time.time():.4f}', f'{dbg["dt"]*1000:.2f}',
            str(target_index),
            f'{position_fixed[0]},{position_fixed[1]}', f'{rel_mouse[0]},{rel_mouse[1]}',
            f'{dbg["e_raw"][0]:.1f},{dbg["e_raw"][1]:.1f}',
            f'{dbg["e_shaped"][0]:.1f},{dbg["e_shaped"][1]:.1f}',
            f'{dbg["p"][0]:.1f},{dbg["p"][1]:.1f}',
            f'{dbg["i"][0]:.1f},{dbg["i"][1]:.1f}',
            f'{dbg["d"][0]:.1f},{dbg["d"][1]:.1f}',
            f'{dbg["ff"][0]:.1f},{dbg["ff"][1]:.1f}',
            f'{out[0]:.1f},{out[1]:.1f}',
        ])

    def _within_aim_range(self, target: Target, rel_x: float, rel_y: float) -> bool:
        """范围门：目标中心到准星的距离超过 框尺寸×瞄准范围 就不干预（两种模式共用）。"""
        width = target.right_bottom[0] - target.left_top[0]
        height = target.right_bottom[1] - target.left_top[1]
        distance_x = abs((target.left_top[0] + target.right_bottom[0]) / 2 - rel_x)
        distance_y = abs((target.left_top[1] + target.right_bottom[1]) / 2 - rel_y)
        return not (distance_x > width * self.auto_aim_range_x
                    or distance_y > height * self.auto_aim_range_y)

    @staticmethod
    def _inside_box(target: Target, rel_x: float, rel_y: float) -> bool:
        """准星是否压在目标框内（粘滞只在框内生效）。"""
        return (target.left_top[0] <= rel_x <= target.right_bottom[0]
                and target.left_top[1] <= rel_y <= target.right_bottom[1])

    def _shape_error(self, error: float, deadzone: float) -> float:
        """
        误差整形：削减式死区（|e|−dz，边界处连续过零，避免硬边界极限环）
        叠加可选 atan 软饱和。

        linear: shaped(e) = sign(e)·max(0, |e| − dz)
        atan:   shaped(e) = B·atan(A·2·(|e| − dz))·sign(e)
        - 小误差近似线性（斜率 atan_slope），大误差平滑封顶于 atan_ceiling
        - 参数映射：B = 2C/π, A = slope·π/(4C)
        """
        magnitude = abs(error)
        if magnitude <= deadzone:
            return 0.0
        if self.shaping != 'atan':
            return _subtractive_deadband(error, deadzone)
        reduced = magnitude - deadzone
        b = 2.0 * self.atan_ceiling / math.pi
        a = self.atan_slope * math.pi / (4.0 * self.atan_ceiling)
        return math.copysign(b * math.atan(a * 2.0 * reduced), error)

    def calculate_mouse_movement_by_pid(self, target_position, mouse_position, target_velocity=None, *,
                                        deadzone_x=None, deadzone_y=None):
        """
        双轴 PID + 误差整形 + 连续增益调度 + 速度前馈。

        target_velocity: (vx, vy) px/帧（来自 Target 卡尔曼滤波），None 视为 (0, 0)。
        deadzone_x/y: 本帧有效死区；None 用配置下限（调用方可按框尺寸放大）。
        """
        vx, vy = target_velocity if target_velocity is not None else (0.0, 0.0)
        dz_x = self.deadzone_x if deadzone_x is None else float(deadzone_x)
        dz_y = self.deadzone_y if deadzone_y is None else float(deadzone_y)

        if self.previous_time is not None and time.time() - self.previous_time > 0.5:
            self.clear_pid_history()

        current_time = time.time()
        distance_x = self._shape_error(target_position[0] - mouse_position[0], dz_x)
        distance_y = self._shape_error(target_position[1] - mouse_position[1], dz_y)

        if distance_x * self.previous_distance_x < 0:
            self.x_integral_value = self.x_integral_value * self.rebound_strength
        if distance_y * self.previous_distance_y < 0:
            self.y_integral_value = self.y_integral_value * self.rebound_strength

        # 连续增益调度：目标越快 Kp 越大（无切换边界，不会抖振）
        kp_x = self.k_p * (1.0 + self.velocity_gain_schedule * abs(vx))
        kp_y = self.k_p * (1.0 + self.velocity_gain_schedule * abs(vy))
        x_p = kp_x * distance_x
        y_p = kp_y * distance_y

        d_time_used = 0.0
        if self.previous_time is not None:
            d_time = max(current_time - self.previous_time, 1e-4)
            # 积分按时间归一化（Σe·dt）：控制特性不随瞄准环频率（60~300Hz）漂移；
            # 旧版按帧累加，在 300Hz 截屏下等效积分增益放大 5 倍，是瞄准抖动的主因
            self.x_integral_value = self.x_integral_value + distance_x * d_time
            self.y_integral_value = self.y_integral_value + distance_y * d_time
            x_i = self._clamp(self.k_i * self.x_integral_value, self.max_integral_output)
            y_i = self._clamp(self.k_i * self.y_integral_value, self.max_integral_output)

            x_d = self.k_d * (distance_x - self.previous_distance_x) / d_time
            # Y 轴微分独立（默认 0）：垂直框边缘抖动大，D 项易成噪声放大器
            y_d = self.k_d_y * (distance_y - self.previous_distance_y) / d_time
            d_time_used = d_time
        else:
            x_i = 0
            y_i = 0
            x_d = 0
            y_d = 0

        # 速度前馈：按目标速度直接补偿（相位超前），叠加在 PID 之后
        x_ff = self.velocity_feedforward_x * vx
        y_ff = self.velocity_feedforward_y * vy

        x_r = x_p + x_i + x_d + x_ff
        y_r = y_p + y_i + y_d + y_ff

        if abs(x_r) > self.max_movement:
            x_r = x_r / abs(x_r) * self.max_movement
        if abs(y_r) > self.max_movement:
            y_r = y_r / abs(y_r) * self.max_movement

        # 输出限速（甩枪速度上限，平滑由 atan 整形保证，这里只做硬顶）
        if self.max_step_per_frame > 0:
            cap = self.max_step_per_frame
            if abs(x_r) > cap:
                x_r = x_r / abs(x_r) * cap
            if abs(y_r) > cap:
                y_r = y_r / abs(y_r) * cap

        # 输出端 EMA 平滑：s=0 关闭；换目标/丢目标时状态随 PID 历史一起重置
        if self.output_smoothing > 0.0:
            s = self.output_smoothing
            if self._smoothed_x is None:
                self._smoothed_x, self._smoothed_y = x_r, y_r
            else:
                self._smoothed_x = (1.0 - s) * x_r + s * self._smoothed_x
                self._smoothed_y = (1.0 - s) * y_r + s * self._smoothed_y
            x_r, y_r = self._smoothed_x, self._smoothed_y

        self.previous_time = current_time
        self.previous_distance_x = distance_x
        self.previous_distance_y = distance_y
        self.last_pid_debug = {
            'e_raw': (target_position[0] - mouse_position[0], target_position[1] - mouse_position[1]),
            'e_shaped': (distance_x, distance_y),
            'p': (x_p, y_p), 'i': (x_i, y_i), 'd': (x_d, y_d), 'ff': (x_ff, y_ff),
            'out': (x_r, y_r), 'dt': d_time_used,
        }
        return x_r, y_r

    @staticmethod
    def _clamp(value: float, limit: float) -> float:
        if limit <= 0:
            return value
        return max(-limit, min(limit, value))

# coding: utf-8
# cython: language_level=3
"""
最基础的 PID 辅助瞄准示例 —— 公开仓库提供的那一个执行模块。

它只做一件事：把「准星 → 目标中心」的误差交给一个标准 PID，算出这一帧
该把鼠标挪多少，再交给「控制」段的鼠标控制模块发出去。

```
error = 目标中心 − 准星
P = Kp · error
I = Ki · ∫error dt              （积分限幅，防 windup）
D = Kd · d(error)/dt
out = clamp((P + I + D) · 灵敏度, ±单帧上限)
```

想要更完整的控制律（误差整形、增益调度、速度前馈、辅助吸附……），
自己继承 :class:`ExecutionModule` 写一个替换掉这个模块就行——
框架只关心「你把位移发出去」这一件事。
"""
from __future__ import annotations

import time

import pyautogui

from deadeye.base.configurable import ConfigurableMixin
from deadeye.base.modules import ExecutionModule, Target
from deadeye.execution_module.simple_mouse_controller import SimpleMouseController

DEFAULT_P = 0.30
DEFAULT_I = 0.0
DEFAULT_D = 0.0
DEFAULT_DEADZONE = 1.5        # px
DEFAULT_MAX_OUTPUT = 15.0     # px / 帧
DEFAULT_AIM_RANGE = 1.5       # 目标框尺寸的倍数

# 积分限幅（px·s）：误差长期存在时不让积分无限累积
INTEGRAL_CLAMP = 100.0
# 自动扳机的最小间隔（秒）
SHOOT_INTERVAL = 0.25


class SimplePidAimModule(ExecutionModule, ConfigurableMixin):
    """最基础的 PID 辅助瞄准：死区 + 双轴 PID + 单帧限幅。"""

    @classmethod
    def declare_config(cls) -> None:
        cls.register_bool('enable_auto_aim', False, label='启动自动瞄准')
        cls.register_bool('enable_auto_shoot', False, label='启动自动扳机')
        cls.register_float('k_p', DEFAULT_P, label='PID Kp', min_value=0.0, max_value=10.0, step=0.01)
        cls.register_float('k_i', DEFAULT_I, label='PID Ki(每秒)', min_value=0.0, max_value=100.0, step=0.1)
        cls.register_float('k_d', DEFAULT_D, label='PID Kd', min_value=0.0, max_value=10.0, step=0.01)
        cls.register_float('deadzone', DEFAULT_DEADZONE, label='死区(px)', min_value=0.0, max_value=50.0, step=0.1)
        cls.register_float('sensitivity', 1.0, label='灵敏度', min_value=0.1, max_value=10.0, step=0.1)
        cls.register_float('max_output', DEFAULT_MAX_OUTPUT, label='单帧最大位移(px)',
                           min_value=1.0, max_value=200.0, step=1.0)
        cls.register_float('aim_range', DEFAULT_AIM_RANGE, label='瞄准范围(框尺寸倍数)',
                           min_value=0.1, max_value=10.0, step=0.1)

    def __init__(
        self,
        view_range,
        *,
        enable_auto_aim: bool = False,
        enable_auto_shoot: bool = False,
        k_p: float = DEFAULT_P,
        k_i: float = DEFAULT_I,
        k_d: float = DEFAULT_D,
        deadzone: float = DEFAULT_DEADZONE,
        sensitivity: float = 1.0,
        max_output: float = DEFAULT_MAX_OUTPUT,
        aim_range: float = DEFAULT_AIM_RANGE,
        mouse_controller=None,
        monitor_origin=None,
    ):
        super().__init__()
        # 所选显示器（截屏相机）的左上角；None = 主屏（保持旧行为）
        self.monitor_origin = monitor_origin
        self.view_range_start = self.calculate_view_range_start_pos(
            view_range, monitor_origin=monitor_origin or (0, 0))

        # 鼠标控制模块：优先用界面注入的（用户在「控制」段选的那个）
        self.mouse_controller = mouse_controller if mouse_controller is not None else SimpleMouseController()

        self.k_p = float(k_p)
        self.k_i = float(k_i)
        self.k_d = float(k_d)
        self.deadzone = max(0.0, float(deadzone))
        self.sensitivity = float(sensitivity)
        self.max_output = max(0.0, float(max_output))
        self.aim_range = float(aim_range)

        self.enable_auto_aim = bool(enable_auto_aim)
        self.enable_auto_shoot = bool(enable_auto_shoot)

        # PID 历史：积分、上一帧误差、上一帧时刻
        self._integral = [0.0, 0.0]
        self._prev_error = [0.0, 0.0]
        self._prev_time: float | None = None
        # 亚像素余数：单帧输出常小于 1px，直接取整会全部丢失（误差小时等于没反应）
        self._fraction = [0.0, 0.0]
        self._last_shoot_time = 0.0

    # ------------------------------------------------------------ 接口

    def update_targets(self, image, target_list: list[Target]) -> None:
        """每帧入口：算一次 PID，把位移交给鼠标控制模块。"""
        if not self.enable_auto_aim or not target_list:
            self._reset_history()
            return

        mouse_x, mouse_y = pyautogui.position()
        target = self._pick_target(target_list, mouse_x, mouse_y)
        if target is None:
            self._reset_history()
            return

        dt = self._tick()
        error_x, error_y = self._target_error(target, mouse_x, mouse_y)
        error_x = self._apply_deadzone(error_x)
        error_y = self._apply_deadzone(error_y)

        out_x = self._pid(0, error_x, dt) * self.sensitivity
        out_y = self._pid(1, error_y, dt) * self.sensitivity
        out_x = self._clamp(out_x)
        out_y = self._clamp(out_y)

        # 亚像素累积：不足 1px 的余数留到下一帧，避免小误差时输出恒为 0
        self._fraction[0] += out_x
        self._fraction[1] += out_y
        dx = int(self._fraction[0])
        dy = int(self._fraction[1])
        self._fraction[0] -= dx
        self._fraction[1] -= dy
        if dx or dy:
            self.mouse_controller.move_mouse(dx, dy)

        if self.enable_auto_shoot:
            self.auto_shoot(target_list)

    def auto_shoot(self, target_list: list[Target]) -> None:
        """自动扳机：准星附近有目标就点左键（0.25s 一次）。"""
        now = time.time()
        if now - self._last_shoot_time < SHOOT_INTERVAL:
            return
        mouse_x, mouse_y = pyautogui.position()
        if self._pick_target(target_list, mouse_x, mouse_y) is None:
            return
        self._last_shoot_time = now
        self.mouse_controller.click_left_button()

    def on_exit(self) -> None:
        self._reset_history()

    # ------------------------------------------------------------ 控制律

    def _target_error(self, target: Target, mouse_x: int, mouse_y: int) -> tuple[float, float]:
        """目标中心 − 准星（屏幕坐标）。"""
        center_x = (target.left_top[0] + target.right_bottom[0]) * 0.5
        center_y = (target.left_top[1] + target.right_bottom[1]) * 0.5
        return center_x - mouse_x, center_y - mouse_y

    def _apply_deadzone(self, error: float) -> float:
        """死区：|e| 小于阈值时当作 0，消掉锁定后的高频微颤。"""
        if abs(error) <= self.deadzone:
            return 0.0
        return error

    def _pid(self, axis: int, error: float, dt: float) -> float:
        """单轴 PID。dt 参与积分与微分，保证不同帧率下的增益一致。"""
        dt = max(dt, 1e-3)
        p = self.k_p * error
        self._integral[axis] = max(-INTEGRAL_CLAMP,
                                   min(INTEGRAL_CLAMP, self._integral[axis] + error * dt))
        i = self.k_i * self._integral[axis]
        d = self.k_d * (error - self._prev_error[axis]) / dt
        self._prev_error[axis] = error
        return p + i + d

    def _clamp(self, value: float) -> float:
        """单帧位移上限：既是速度天花板，也防止一次性甩太远。"""
        if self.max_output <= 0:
            return value
        return max(-self.max_output, min(self.max_output, value))

    def _pick_target(self, target_list: list[Target], mouse_x: int, mouse_y: int) -> Target | None:
        """选离准星最近、且落在瞄准范围内的目标；没有就返回 None。"""
        best: Target | None = None
        best_distance: float | None = None
        for target in target_list:
            center_x = (target.left_top[0] + target.right_bottom[0]) * 0.5
            center_y = (target.left_top[1] + target.right_bottom[1]) * 0.5
            width = target.right_bottom[0] - target.left_top[0]
            height = target.right_bottom[1] - target.left_top[1]
            distance_x = abs(center_x - mouse_x)
            distance_y = abs(center_y - mouse_y)
            # 范围门：目标离准星太远就不去拽，避免画面边缘的目标把视角拉飞
            if distance_x > width * self.aim_range or distance_y > height * self.aim_range:
                continue
            distance = distance_x + distance_y
            if best_distance is None or distance < best_distance:
                best = target
                best_distance = distance
        return best

    # ------------------------------------------------------------ 内部状态

    def _tick(self) -> float:
        """本帧时间间隔（秒）；第一帧按 1/60s 估。"""
        now = time.time()
        if self._prev_time is None:
            dt = 1.0 / 60.0
        else:
            dt = now - self._prev_time
        self._prev_time = now
        return dt

    def _reset_history(self) -> None:
        """没目标 / 没开开关时清 PID 历史：避免积分残留与陈旧微分。"""
        self._integral = [0.0, 0.0]
        self._prev_error = [0.0, 0.0]
        self._prev_time = None
        self._fraction = [0.0, 0.0]

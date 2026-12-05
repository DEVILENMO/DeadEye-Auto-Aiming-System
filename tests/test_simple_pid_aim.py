# coding: utf-8
"""基础 PID 辅助瞄准示例（公开仓库那份）的控制律测试。"""
import pytest

from deadeye.base.modules import Target
from deadeye.execution_module.simple_pid_aim import SimplePidAimModule

VIEW = (640, 640)
CROSSHAIR = (320, 320)


class FakeMouse:
    def __init__(self):
        self.moves = []
        self.clicks = 0

    def move_mouse(self, dx, dy):
        self.moves.append((dx, dy))

    def click_left_button(self):
        self.clicks += 1


def make_target(cx, cy, size=40, label='enemy'):
    half = size // 2
    return Target(label, 1, (cx - half, cy - half), (cx + half, cy + half))


@pytest.fixture
def mouse(monkeypatch):
    fake = FakeMouse()
    monkeypatch.setattr('deadeye.execution_module.simple_pid_aim.pyautogui.position',
                        lambda: CROSSHAIR)
    return fake


@pytest.fixture
def module(mouse):
    return SimplePidAimModule(VIEW, enable_auto_aim=True, mouse_controller=mouse)


# ---------------------------------------------------------------- 比例项

def test_proportional_output_moves_towards_the_target(module, mouse):
    """误差 100px、Kp=0.3 → 输出 30px，被单帧上限截到 15px。

    目标框给 200px：范围门是「框尺寸 × 瞄准范围」，小框在远处是够不着的。
    """
    module.update_targets(None, [make_target(CROSSHAIR[0] + 100, CROSSHAIR[1], size=200)])
    assert mouse.moves == [(15, 0)]


def test_output_is_clamped_to_max_output(module, mouse):
    module.k_p = 5.0
    module.update_targets(None, [make_target(CROSSHAIR[0] + 100, CROSSHAIR[1], size=200)])
    assert mouse.moves == [(15, 0)]
    module.max_output = 4.0
    mouse.moves.clear()
    module.update_targets(None, [make_target(CROSSHAIR[0] + 100, CROSSHAIR[1], size=200)])
    assert mouse.moves == [(4, 0)]


def test_deadzone_hides_small_errors(module, mouse):
    """误差 1px 小于死区 1.5px → 不动。"""
    module.update_targets(None, [make_target(CROSSHAIR[0] + 1, CROSSHAIR[1])])
    assert mouse.moves == []


def test_aim_switch_off_never_moves(module, mouse):
    module.enable_auto_aim = False
    module.update_targets(None, [make_target(CROSSHAIR[0] + 100, CROSSHAIR[1])])
    assert mouse.moves == []


# ---------------------------------------------------------------- 积分 / 微分

def test_integral_accumulates_over_time(module):
    module.k_p = 0.0
    module.k_i = 1.0
    module.k_d = 0.0
    assert module._pid(0, 10.0, 0.1) == pytest.approx(1.0)
    assert module._pid(0, 10.0, 0.1) == pytest.approx(2.0)


def test_derivative_follows_error_change(module):
    module.k_p = 0.0
    module.k_i = 0.0
    module.k_d = 1.0
    module._pid(0, 10.0, 0.1)                     # 上一帧误差 0 → D=0
    assert module._pid(0, 0.0, 0.1) == pytest.approx(-100.0)


def test_integral_is_clamped(module):
    module.k_p = 0.0
    module.k_i = 1.0
    module.k_d = 0.0
    for _ in range(2000):
        module._pid(0, 10.0, 0.1)
    assert module._integral[0] <= 100.0


# ---------------------------------------------------------------- 目标选择

def test_nearest_target_is_chosen(module, mouse):
    far = make_target(CROSSHAIR[0] + 50, CROSSHAIR[1])
    near = make_target(CROSSHAIR[0] + 20, CROSSHAIR[1])
    module.update_targets(None, [far, near])
    # 近的那个：误差 20px × Kp 0.3 = 6px
    assert mouse.moves == [(6, 0)]


def test_target_outside_aim_range_is_ignored(module, mouse):
    """范围门：目标离准星 500px（框宽 40px）→ 不去拽。"""
    module.update_targets(None, [make_target(CROSSHAIR[0] + 500, CROSSHAIR[1])])
    assert mouse.moves == []


def test_no_target_means_no_movement(module, mouse):
    module.update_targets(None, [])
    assert mouse.moves == []


# ---------------------------------------------------------------- 亚像素累积

def test_subpixel_output_is_accumulated(module, mouse):
    """Kp=0.1、误差 5px → 每帧 0.5px：两帧才凑出 1px。"""
    module.k_p = 0.1
    target = [make_target(CROSSHAIR[0] + 5, CROSSHAIR[1])]
    module.update_targets(None, target)
    assert mouse.moves == []
    module.update_targets(None, target)
    assert mouse.moves == [(1, 0)]


# ---------------------------------------------------------------- 自动扳机

def test_auto_shoot_clicks_when_a_target_is_in_range(module, mouse):
    module.enable_auto_shoot = True
    module.update_targets(None, [make_target(CROSSHAIR[0] + 20, CROSSHAIR[1])])
    assert mouse.clicks == 1


def test_auto_shoot_is_silent_without_a_target(module, mouse):
    module.enable_auto_shoot = True
    module.update_targets(None, [])
    assert mouse.clicks == 0

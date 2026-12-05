# coding: utf-8
"""辅助吸附模式测试：牵引 / 粘滞 / 记账 / 模式切换。探针一律调运行期函数，不重写被测公式。"""
import math
import time

import pytest

import deadeye.execution_module.auto_aim as aa
from deadeye.base.modules import Target
from deadeye.execution_module.auto_aim import DeadEyeAutoAimingModule

VIEW = (640, 640)


def make_assist_module(**overrides):
    """辅助模式模块：默认关掉限速、静止带与爬升，方便断言公式本身。"""
    params = dict(
        aim_mode='assist',
        assist_pull=6.0, assist_max_speed=50.0, assist_rest_radius=0.0, assist_stick=0.0,
        assist_yield=0.2, assist_ramp=0.0,
        aim_sensitive=1.0, auto_aim_range_x=10.0, auto_aim_range_y=10.0,
    )
    params.update(overrides)
    return DeadEyeAutoAimingModule(VIEW, enable_auto_aim=True, enable_auto_shoot=False, **params)


# ---------------------------------------------------------------- 参数与模式状态

def test_default_mode_is_lock_and_spec_has_new_fields():
    defaults = {f.key: f.default for f in DeadEyeAutoAimingModule.get_config_spec()}
    assert defaults['aim_mode'] == 'lock'
    assert {'aim_mode', 'assist_pull', 'assist_max_speed',
            'assist_rest_radius', 'assist_stick'} <= set(defaults)
    mod = DeadEyeAutoAimingModule(VIEW, enable_auto_aim=False, enable_auto_shoot=False)
    assert mod.aim_mode == 'lock'


def test_invalid_mode_falls_back_to_lock():
    mod = DeadEyeAutoAimingModule(VIEW, enable_auto_aim=False, enable_auto_shoot=False,
                                  aim_mode='nope')
    assert mod.aim_mode == 'lock'


def test_set_aim_mode_resets_both_histories():
    mod = make_assist_module()
    mod.x_integral_value = 12.0
    mod._smoothed_x = 3.0
    mod._assist_prev_pos = (10, 10)
    mod._assist_last_injected = (2, 2)
    mod._assist_prev_time = time.time()

    mod.set_aim_mode('lock')

    assert mod.aim_mode == 'lock'
    assert mod.x_integral_value == 0 and mod._smoothed_x is None
    assert mod._assist_prev_pos is None
    assert mod._assist_last_injected == (0, 0)
    assert mod._assist_prev_time is None


def test_set_aim_mode_ignores_invalid_and_same_value():
    mod = make_assist_module()
    mod._assist_prev_pos = (5, 5)
    mod.set_aim_mode('bogus')
    assert mod.aim_mode == 'assist' and mod._assist_prev_pos == (5, 5)
    mod.set_aim_mode('assist')
    assert mod._assist_prev_pos == (5, 5)


# ---------------------------------------------------------------- 共用纯函数

def test_subtractive_deadband_is_continuous_at_boundary():
    assert aa._subtractive_deadband(4.0, 4.0) == 0.0
    assert aa._subtractive_deadband(-4.0, 4.0) == 0.0
    assert aa._subtractive_deadband(5.0, 4.0) == pytest.approx(1.0)
    assert aa._subtractive_deadband(-5.0, 4.0) == pytest.approx(-1.0)


def test_shape_error_linear_branch_uses_shared_deadband():
    mod = make_assist_module(shaping='linear')
    assert mod._shape_error(10.0, 4.0) == pytest.approx(aa._subtractive_deadband(10.0, 4.0))
    assert mod._shape_error(10.0, 4.0) == pytest.approx(6.0)
    assert mod._shape_error(3.0, 4.0) == 0.0


def test_lock_mode_out_of_range_returns_zero(monkeypatch):
    """钉住范围门抽成共用函数后，死锁模式行为不变。"""
    monkeypatch.setattr(aa.pyautogui, 'position', lambda: (0, 0))
    mod = DeadEyeAutoAimingModule(VIEW, enable_auto_aim=True, enable_auto_shoot=False,
                                  auto_aim_range_x=0.5, auto_aim_range_y=0.5)
    mod.view_range_start = (0, 0)
    target = Target('ball', 0, (100, 100), (300, 300))  # 中心 (200,200)，框宽 200 → 门限 100px
    mod.tracking_target_id = 0
    assert mod.auto_aim([target]) == (0, 0)


# ---------------------------------------------------------------- 牵引

def test_assist_pull_matches_formula():
    mod = make_assist_module(assist_pull=6.0, assist_rest_radius=0.0, assist_max_speed=50.0)
    target = Target('ball', 0, (180, 180), (220, 220))      # 中心 (200,200)
    mod._assist_prev_time = time.time() - 0.01
    x_r, y_r = mod.calculate_assist_movement(target, (200, 200), (100, 200), (100, 200))
    dt = mod.last_pid_debug['dt']
    assert dt > 0
    assert x_r == pytest.approx(100 * (1 - math.exp(-6.0 * dt)))
    assert y_r == pytest.approx(0.0, abs=1e-9)
    # 整形量走运行期函数，不另写公式
    assert mod.last_pid_debug['e_shaped'] == (aa._subtractive_deadband(100.0, 0.0), 0.0)


def test_assist_first_frame_has_no_pull():
    mod = make_assist_module()
    target = Target('ball', 0, (180, 180), (220, 220))
    assert mod._assist_prev_time is None
    x_r, _ = mod.calculate_assist_movement(target, (200, 200), (100, 100), (100, 100))
    assert x_r == 0.0
    assert mod.last_pid_debug['dt'] == 0.0


def test_assist_rest_radius_silences_near_center():
    mod = make_assist_module(assist_rest_radius=4.0)
    target = Target('ball', 0, (180, 180), (220, 220))
    mod._assist_prev_time = time.time() - 0.01
    x_r, _ = mod.calculate_assist_movement(target, (200, 200), (197, 200), (197, 200))
    assert x_r == 0.0                                          # 3px < 静止半径 4px

    mod._assist_prev_time = time.time() - 0.01
    x_r2, _ = mod.calculate_assist_movement(target, (200, 200), (190, 200), (190, 200))
    dt = mod.last_pid_debug['dt']
    assert x_r2 == pytest.approx(6.0 * (1 - math.exp(-6.0 * dt)))   # 10px 误差 − 4px 静止带


def test_assist_max_speed_caps_pull():
    mod = make_assist_module(assist_max_speed=3.0, assist_rest_radius=0.0)
    target = Target('ball', 0, (180, 180), (220, 220))
    mod._assist_prev_time = time.time() - 0.01
    x_r, _ = mod.calculate_assist_movement(target, (2000, 200), (100, 100), (100, 100))
    assert x_r == pytest.approx(3.0)


def test_assist_pull_is_frame_rate_independent():
    """闭环轨迹：误差按 e·exp(−k·dt) 衰减，60Hz 与 300Hz 走完 0.1s 剩余误差一致。"""
    def remaining(frames):
        mod = make_assist_module(assist_pull=6.0, assist_rest_radius=0.0, assist_max_speed=1000.0)
        target = Target('ball', 0, (180, 180), (220, 220))
        dt = 0.1 / frames
        mouse = 100.0
        for _ in range(frames):
            mod._assist_prev_time = time.time() - dt
            x_r, _ = mod.calculate_assist_movement(target, (200, 200), (mouse, 200), (mouse, 200))
            mouse += x_r
        return 200 - mouse

    assert remaining(6) == pytest.approx(remaining(30), rel=1e-3)


# ---------------------------------------------------------------- 粘滞

def test_stick_only_damps_outward_component():
    """玩家往外推 10px → 粘滞回拉 stick×10；横向/往里不动。"""
    mod = make_assist_module(assist_stick=0.5, assist_pull=0.0)
    target = Target('ball', 0, (180, 180), (220, 220))       # 中心 (200,200)
    mod._assist_prev_pos = (210, 200)
    mod._assist_last_injected = (0, 0)
    mod._assist_prev_time = time.time() - 0.01
    # 本帧准星 (220,200)：玩家 +10px，背离中心
    x_r, y_r = mod.calculate_assist_movement(target, (200, 200), (220, 200), (220, 200))
    assert x_r == pytest.approx(-0.5 * 10.0)
    assert y_r == pytest.approx(0.0, abs=1e-9)


def test_stick_does_not_damp_inward_motion():
    mod = make_assist_module(assist_stick=0.5, assist_pull=0.0)
    target = Target('ball', 0, (180, 180), (220, 220))
    mod._assist_prev_pos = (210, 200)
    mod._assist_last_injected = (0, 0)
    mod._assist_prev_time = time.time() - 0.01
    # 本帧准星 (205,200)：玩家 −5px，朝中心推
    x_r, _ = mod.calculate_assist_movement(target, (200, 200), (205, 200), (205, 200))
    assert x_r == pytest.approx(0.0)


def test_stick_subtracts_our_own_injection():
    """我们上一帧注入的位移不能算成玩家位移。"""
    mod = make_assist_module(assist_stick=1.0, assist_pull=0.0)
    target = Target('ball', 0, (180, 180), (220, 220))
    mod._assist_prev_pos = (200, 200)
    mod._assist_last_injected = (20, 0)
    mod._assist_prev_time = time.time() - 0.01
    x_r, _ = mod.calculate_assist_movement(target, (200, 200), (220, 200), (220, 200))
    assert x_r == pytest.approx(0.0)


def test_stick_skips_when_player_delta_untrusted():
    mod = make_assist_module(assist_stick=1.0, assist_pull=0.0)
    target = Target('ball', 0, (0, 0), (1000, 1000))          # 大框，中心 (500,500)
    mod._assist_prev_pos = (400, 500)
    mod._assist_last_injected = (0, 0)
    mod._assist_prev_time = time.time() - 0.01
    # 玩家单帧甩 400px（> ASSIST_MAX_PLAYER_DELTA），且准星仍在框内
    x_r, _ = mod.calculate_assist_movement(target, (500, 500), (800, 500), (800, 500))
    assert x_r == pytest.approx(0.0)


def test_stick_only_inside_box():
    mod = make_assist_module(assist_stick=1.0, assist_pull=0.0)
    target = Target('ball', 0, (180, 180), (220, 220))        # 框内 x ∈ [180,220]
    mod._assist_prev_pos = (230, 200)
    mod._assist_last_injected = (0, 0)
    mod._assist_prev_time = time.time() - 0.01
    x_r, _ = mod.calculate_assist_movement(target, (200, 200), (240, 200), (240, 200))
    assert x_r == pytest.approx(0.0)                          # 框外不粘


def test_stick_disabled_by_default():
    mod = make_assist_module(assist_stick=0.0, assist_pull=0.0)
    target = Target('ball', 0, (180, 180), (220, 220))
    mod._assist_prev_pos = (210, 200)
    mod._assist_last_injected = (0, 0)
    mod._assist_prev_time = time.time() - 0.01
    x_r, _ = mod.calculate_assist_movement(target, (200, 200), (220, 200), (220, 200))
    assert x_r == pytest.approx(0.0)


# ---------------------------------------------------------------- 分派 / 记账 / 调试

def test_assist_keeps_sticky_target_until_it_disappears(monkeypatch):
    """一次瞄准期间只跟一个目标：准星挪到别的目标附近也不换；旧目标消失才换最近目标。"""
    mod = make_assist_module(assist_pull=0.0)
    mod.view_range_start = (0, 0)
    near = Target('ball', 0, (100, 100), (140, 140))    # 中心 (120,120)
    far = Target('ball', 1, (300, 300), (340, 340))     # 中心 (320,320)
    monkeypatch.setattr(aa.pyautogui, 'position', lambda: (125, 125))
    mod.auto_aim([near, far])
    assert mod.tracking_target_id == 0
    monkeypatch.setattr(aa.pyautogui, 'position', lambda: (315, 315))
    mod.auto_aim([near, far])
    assert mod.tracking_target_id == 0                  # 目标还在列表里 → 不换
    mod.auto_aim([far])
    assert mod.tracking_target_id == 1                  # 旧目标消失 → 换当前最近


def test_release_clears_target_memory_and_next_press_relocks_nearest(monkeypatch):
    mod = make_assist_module(assist_pull=0.0)
    mod.view_range_start = (0, 0)
    near = Target('ball', 0, (100, 100), (140, 140))
    far = Target('ball', 1, (300, 300), (340, 340))
    monkeypatch.setattr(aa.pyautogui, 'position', lambda: (125, 125))
    mod.update_targets(None, [near, far])               # 按下：锁最近
    assert mod.tracking_target_id == 0

    mod.enable_auto_aim = False                         # 松开左键
    mod.update_targets(None, [near, far])
    assert mod.tracking_target_id is None
    assert mod._assist_prev_pos is None                 # 控制历史也清

    mod.enable_auto_aim = True                          # 再按下
    monkeypatch.setattr(aa.pyautogui, 'position', lambda: (315, 315))
    mod.update_targets(None, [near, far])
    assert mod.tracking_target_id == 1                  # 重新锁最近


def test_lock_mode_release_also_clears_target_memory(monkeypatch):
    """两种模式共用目标生命周期：死锁模式松开左键同样清记忆。"""
    mod = DeadEyeAutoAimingModule(VIEW, enable_auto_aim=True, enable_auto_shoot=False,
                                  auto_aim_range_x=10.0, auto_aim_range_y=10.0)
    mod.view_range_start = (0, 0)
    near = Target('ball', 0, (100, 100), (140, 140))
    far = Target('ball', 1, (300, 300), (340, 340))
    monkeypatch.setattr(aa.pyautogui, 'position', lambda: (125, 125))
    mod.update_targets(None, [near, far])
    assert mod.tracking_target_id == 0
    mod.enable_auto_aim = False
    mod.update_targets(None, [near, far])
    assert mod.tracking_target_id is None


def test_assist_out_of_range_no_movement_but_bookkeeping_advances(monkeypatch):
    mod = make_assist_module(auto_aim_range_x=0.5, auto_aim_range_y=0.5)
    mod.view_range_start = (0, 0)
    target = Target('ball', 0, (100, 100), (300, 300))   # 中心 (200,200)，门限 100px
    monkeypatch.setattr(aa.pyautogui, 'position', lambda: (0, 0))
    assert mod.auto_aim([target]) == (0, 0)
    assert mod._assist_prev_pos == (0, 0)
    assert mod._assist_last_injected == (0, 0)


def test_empty_target_list_advances_bookkeeping(monkeypatch):
    mod = make_assist_module()
    mod.view_range_start = (0, 0)
    monkeypatch.setattr(aa.pyautogui, 'position', lambda: (10, 20))
    mod.update_targets(None, [])
    assert mod._assist_prev_pos == (10, 20)
    assert mod._assist_last_injected == (0, 0)
    assert mod.tracking_target_id is None


def test_assist_fills_debug_dict_and_csv_writes(monkeypatch, tmp_path):
    mod = make_assist_module(assist_stick=0.5)
    mod.view_range_start = (0, 0)
    mod.debug_log = True
    target = Target('ball', 0, (180, 180), (220, 220))
    monkeypatch.setattr(aa.pyautogui, 'position', lambda: (205, 205))
    mod.auto_aim([target])

    dbg = mod.last_pid_debug
    assert set(dbg) == {'e_raw', 'e_shaped', 'p', 'i', 'd', 'ff', 'out', 'dt'}
    assert dbg['i'] == (0.0, 0.0) and dbg['ff'] == (0.0, 0.0)
    assert len(mod._debug_rows) == 1

    monkeypatch.setattr(aa.paths, 'output_path', lambda name: str(tmp_path / name))
    mod.on_exit()
    assert (tmp_path / 'aim_debug.csv').is_file()


# ---------------------------------------------------------------- 亚像素累积与运行期统计

def test_assist_subpixel_pull_accumulates_into_whole_pixels(monkeypatch):
    """误差很小时浮点牵引 < 1px：必须累积余数，否则取整后恒为 0，辅助等于没有。"""
    mod = make_assist_module(assist_pull=6.0, assist_rest_radius=0.0, assist_max_speed=50.0)
    mod.view_range_start = (0, 0)
    target = Target('ball', 0, (280, 280), (320, 320))       # 中心 (300,300)
    monkeypatch.setattr(aa.pyautogui, 'position', lambda: (295, 300))   # 误差 5px
    sent = []
    mod.mouse_controller.move_mouse = lambda x, y: sent.append((x, y))

    for _ in range(60):
        mod._assist_prev_time = time.time() - 0.004
        mod.auto_aim([target])

    total = sum(x for x, _ in sent)
    assert total > 0, '60 帧内必须真的动过（否则辅助等于没有）'
    assert all(x in (0, 1) for x, _ in sent), '单帧位移只能是 0/1px'
    # 平均速度与浮点输出量级一致：5px 误差 × 2.4%/帧 × 60 帧 ≈ 7px
    assert 3 <= total <= 10


def test_subpixel_accumulator_resets_on_release(monkeypatch):
    mod = make_assist_module()
    mod._assist_frac_x = 0.8
    mod._assist_frac_y = -0.8
    mod.enable_auto_aim = False
    mod.update_targets(None, [])
    assert mod._assist_frac_x == 0.0 and mod._assist_frac_y == 0.0


def test_runtime_stats_explain_why_nothing_moved(monkeypatch, capsys):
    """退出时打印的统计要能区分：开关没开 / 没目标 / 出圈 / 真的动了。"""
    mod = make_assist_module()
    mod.view_range_start = (0, 0)
    target = Target('ball', 0, (180, 180), (220, 220))
    monkeypatch.setattr(aa.pyautogui, 'position', lambda: (200, 200))

    mod.enable_auto_aim = False
    mod.update_targets(None, [target])          # 开关没开
    mod.enable_auto_aim = True
    mod.update_targets(None, [])                # 没有目标
    mod.update_targets(None, [target])           # 有目标

    assert mod._stats['frames'] == 3
    assert mod._stats['aim_on'] == 1
    assert mod._stats['no_target'] == 1

    mod.on_exit()
    assert '瞄准统计' in capsys.readouterr().out


# ---------------------------------------------------------------- 让位 / 爬升

def _pull_with_player_motion(mod, prev_x, now_x):
    """玩家从 prev_x 动到 now_x（目标中心在 x=200，准星在 now_x），返回本帧牵引。"""
    target = Target('ball', 0, (180, 180), (220, 220))      # 中心 (200,200)
    mod._assist_prev_pos = (prev_x, 200)
    mod._assist_last_injected = (0, 0)
    mod._assist_prev_time = time.time() - 0.01
    x_r, _ = mod.calculate_assist_movement(target, (200, 200), (now_x, 200), (now_x, 200))
    return x_r, mod.last_pid_debug['dt']


def test_assist_yields_to_player_closing_in():
    """玩家自己在往目标靠 → 辅助降档到 assist_yield，把调整权交回玩家。"""
    mod = make_assist_module(assist_yield=0.2, assist_ramp=0.0)
    x_r, dt = _pull_with_player_motion(mod, 310, 300)      # 玩家 −10px，靠近中心
    closing_speed = 10.0 / dt
    t = closing_speed / (closing_speed + aa.ASSIST_YIELD_REF_SPEED)
    scale = 1.0 - (1.0 - 0.2) * t
    assert x_r == pytest.approx(-100.0 * (1 - math.exp(-6.0 * dt)) * scale, rel=1e-6)
    assert abs(x_r) < 100.0 * (1 - math.exp(-6.0 * dt))     # 确实比满强度弱


def test_assist_full_strength_when_player_moving_away():
    """玩家正在离开目标 → 辅助保持满强度（这就是吸附该起作用的时候）。"""
    mod = make_assist_module(assist_yield=0.2, assist_ramp=0.0)
    x_r, dt = _pull_with_player_motion(mod, 290, 300)      # 玩家 +10px，离开中心
    assert x_r == pytest.approx(-100.0 * (1 - math.exp(-6.0 * dt)), rel=1e-6)


def test_assist_full_strength_when_player_still():
    """玩家不动 → 辅助满强度（吸附把准星轻轻带过去）。"""
    mod = make_assist_module(assist_yield=0.2, assist_ramp=0.0)
    x_r, dt = _pull_with_player_motion(mod, 300, 300)
    assert x_r == pytest.approx(-100.0 * (1 - math.exp(-6.0 * dt)), rel=1e-6)


def test_assist_ramp_eases_in_over_time():
    """辅助强度慢慢涨到位（近似人手），不是一上来就满力。"""
    mod = make_assist_module(assist_ramp=0.2)
    x_r, dt = _pull_with_player_motion(mod, 300, 300)
    full = 100.0 * (1 - math.exp(-6.0 * dt))
    assert abs(x_r) < full * 0.2                          # 首帧只到很小一部分
    for _ in range(300):
        mod._assist_prev_time = time.time() - 0.01
        mod.calculate_assist_movement(Target('ball', 0, (180, 180), (220, 220)),
                                      (200, 200), (300, 200), (300, 200))
    assert mod._assist_gain == pytest.approx(1.0, abs=0.05)


def test_assist_gain_resets_on_target_change(monkeypatch):
    """换目标 = 新的辅助会话：强度重新爬升，不会一上来就满力拉。"""
    mod = make_assist_module(assist_ramp=0.2)
    mod.view_range_start = (0, 0)
    mod._assist_gain = 1.0
    mod._assist_target_id = 0
    mod.tracking_target_id = 1
    t0 = Target('ball', 0, (180, 180), (220, 220))
    t1 = Target('ball', 1, (300, 300), (340, 340))
    monkeypatch.setattr(aa.pyautogui, 'position', lambda: (200, 200))
    mod.auto_aim([t0, t1])
    assert mod._assist_target_id == 1
    assert mod._assist_gain < 0.5

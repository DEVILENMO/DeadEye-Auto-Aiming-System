# 辅助吸附模式 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 给 `DeadEyeAutoAimingModule` 增加一个「辅助吸附」瞄准模式（牵引 + 粘滞，4 个参数），与现有「死锁模式」并列，由 `aim_mode` 选择且运行中可热切；界面按模式收起无关参数。

**Architecture:** 辅助吸附是一条**独立控制律**（`calculate_assist_movement`），与现有 PID 并列，由 `auto_aim()` 按 `aim_mode` 分派；死锁路径除「范围门抽成共用纯函数」外一行不改。玩家位移靠「准星位置差 − 我们自己注入的位移」反推，因此每帧必须推进记账。界面侧只在 `i18n` 加可见性规则与下拉标签，`ParamForm` 按规则显隐行（不重建表单），`Controller` 把 `aim_mode` 写回运行中的模块。

**Tech Stack:** Python 3.12（`C:\Users\DEVILENMO\miniforge3\envs\deadeye\python.exe`）、pytest、PySide6-Essentials 6.12.1（仅界面任务用）。

**规格文档：** `docs/superpowers/specs/2026-12-04-aim-assist-mode-design.md`（本计划的唯一依据；公式与参数以它为准）

## Global Constraints

- **Python 解释器（唯一可用）**：`C:\Users\DEVILENMO\miniforge3\envs\deadeye\python.exe`
- **全量测试命令**：`& C:\Users\DEVILENMO\miniforge3\envs\deadeye\python.exe -m pytest tests\ -q`（改前 92 passed，改后必须全绿且不得少于 92）
- **死锁模式零改动**：默认 `aim_mode='lock'`；现有 `tests/test_aim_pid.py` 必须一字不改地全过。
- **测试不得写真实配置**：`tests/conftest.py` 已把 `DEADEYE_UI_SETTINGS` 指向临时目录；**不要**改它，也不要在测试里读写 `config/ui_settings.json`。
- **探针直接调运行期函数**：断言用 `aa._subtractive_deadband` / `mod.calculate_assist_movement` / `mod.last_pid_debug['dt']` 等运行期产物，**不要**在测试里另写一份被测公式的实现。
- **异常会被静默吞掉**：`deadeye/core/dead_eye_core.py` 对 `update_targets` 是 `except Exception: continue`，新代码必须保守，测试必须覆盖首帧 / 空帧 / 范围外 / 超阈值四类边界。
- **界面文案中英双语**：全部放 `deadeye/ui/i18n.py`；本计划不改任何颜色，不写死色值。
- **只提交自己改的文件**：仓库里有用户未提交的改动（`README.md`、`main.py`、`requirements*.txt`、`deadeye/ui/`、`tests/`、`tools/` 等）。每个任务只 `git add -- <本任务文件>`，**绝不** `git add -A` / `git commit -a`。
- **每个任务结束前**跑一次自检（防插件发现静默吞导入错误）：
  `& C:\Users\DEVILENMO\miniforge3\envs\deadeye\python.exe -W error::SyntaxWarning -c "import warnings; warnings.simplefilter('error', SyntaxWarning); from deadeye.ui.controller import build_module_maps; print(build_module_maps({}))"`
- **Shell**：Windows PowerShell 5.1，不支持 `&&`；多条命令分行写，检查 `$LASTEXITCODE`。

---

### Task 1: 参数注册 + 模式状态 + 共用纯函数

**Files:**
- Modify: `deadeye/execution_module/auto_aim.py`（常量区、`declare_config`、`__init__`、`_shape_error`、`auto_aim` 范围门；新增 `set_aim_mode` / `clear_assist_history` / `_within_aim_range` / `_inside_box` / 模块级 `_subtractive_deadband`）
- Create: `tests/test_aim_assist.py`

**Interfaces:**
- Consumes: 无（首个任务）
- Produces:
  - 常量 `AIM_MODES = ('lock', 'assist')`、`ASSIST_MAX_PLAYER_DELTA = 200.0`、`ASSIST_DT_EXPIRE = 0.5`
  - 模块级 `aa._subtractive_deadband(error: float, deadzone: float) -> float`
  - `DeadEyeAutoAimingModule.set_aim_mode(mode: str) -> None`
  - `DeadEyeAutoAimingModule.clear_assist_history() -> None`
  - `DeadEyeAutoAimingModule._within_aim_range(target, rel_x, rel_y) -> bool`
  - `DeadEyeAutoAimingModule._inside_box(target, rel_x, rel_y) -> bool`（staticmethod）
  - 实例属性 `aim_mode` / `assist_pull` / `assist_max_speed` / `assist_rest_radius` / `assist_stick` / `_assist_prev_pos` / `_assist_last_injected` / `_assist_prev_time`

- [ ] **Step 1: 写失败测试**

创建 `tests/test_aim_assist.py`：

```python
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
    """辅助模式模块：默认关掉限速与静止带，方便断言公式。"""
    params = dict(
        aim_mode='assist',
        assist_pull=6.0, assist_max_speed=50.0, assist_rest_radius=0.0, assist_stick=0.0,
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
```

- [ ] **Step 2: 跑测试确认失败**

Run: `& C:\Users\DEVILENMO\miniforge3\envs\deadeye\python.exe -m pytest tests\test_aim_assist.py -q`
Expected: FAIL（`AttributeError: module 'deadeye.execution_module.auto_aim' has no attribute '_subtractive_deadband'` / `TypeError: __init__() got an unexpected keyword argument 'aim_mode'`）

- [ ] **Step 3: 加常量**

在 `deadeye/execution_module/auto_aim.py` 的 `DEFAULT_DEADZONE = 0.5` 之后追加：

```python
AIM_MODES = ('lock', 'assist')
ASSIST_MAX_PLAYER_DELTA = 200.0   # 玩家单帧位移超过它就视为估计不可信，本帧不粘滞
ASSIST_DT_EXPIRE = 0.5            # 与 PID 的过期保护一致
```

- [ ] **Step 4: 声明 5 个新配置项**

`declare_config()` 里，在 `cls.register_bool('enable_auto_aim', ...)` **之前**插入 `aim_mode`；在最后一行 `rebound_strength` **之后**追加 4 个辅助参数（其余 24 项一行不动）：

```python
        cls.register_choice('aim_mode', 'lock', label='瞄准模式', choices=['lock', 'assist'])
```

```python
        cls.register_float('assist_pull', 6.0, label='牵引强度(1/s)', min_value=0.0, max_value=30.0, step=0.5)
        cls.register_float('assist_max_speed', 3.0, label='牵引限速(px/帧)', min_value=0.5, max_value=50.0, step=0.5)
        cls.register_float('assist_rest_radius', 4.0, label='牵引静止半径(px)', min_value=0.0, max_value=30.0, step=0.5)
        cls.register_float('assist_stick', 0.0, label='粘滞强度(0=关)', min_value=0.0, max_value=1.0, step=0.05)
```

- [ ] **Step 5: `__init__` 收参数 + 建状态**

签名在 `rebound_strength: float = DEFAULT_R,` 之后追加：

```python
        aim_mode: str = 'lock',
        assist_pull: float = 6.0,
        assist_max_speed: float = 3.0,
        assist_rest_radius: float = 4.0,
        assist_stick: float = 0.0,
```

函数体在 `self.rebound_strength = float(rebound_strength)` 之后追加：

```python
        self.aim_mode = str(aim_mode) if str(aim_mode) in AIM_MODES else 'lock'
        self.assist_pull = float(assist_pull)
        self.assist_max_speed = float(assist_max_speed)
        self.assist_rest_radius = float(assist_rest_radius)
        self.assist_stick = min(1.0, max(0.0, float(assist_stick)))
        # 玩家位移估计用：上一帧准星绝对位置 / 上一帧实际下发的位移 / 上一帧时刻
        self._assist_prev_pos = None
        self._assist_last_injected = (0, 0)
        self._assist_prev_time = None
```

- [ ] **Step 6: 加模块级 `_subtractive_deadband` 并让 `_shape_error` 复用它**

在 `class DeadEyeAutoAimingModule` **之前**（常量区之后）插入：

```python
def _subtractive_deadband(error: float, deadzone: float) -> float:
    """削减式死区：sign(e)·max(0, |e| − dz)，边界处连续过零。死锁与辅助共用。"""
    magnitude = abs(error)
    if magnitude <= deadzone:
        return 0.0
    return math.copysign(magnitude - deadzone, error)
```

把 `_shape_error` 的方法体改成（保留原 docstring）：

```python
        magnitude = abs(error)
        if magnitude <= deadzone:
            return 0.0
        if self.shaping != 'atan':
            return _subtractive_deadband(error, deadzone)
        reduced = magnitude - deadzone
        b = 2.0 * self.atan_ceiling / math.pi
        a = self.atan_slope * math.pi / (4.0 * self.atan_ceiling)
        return math.copysign(b * math.atan(a * 2.0 * reduced), error)
```

- [ ] **Step 7: 加 4 个方法**

在 `clear_pid_history` 之后插入：

```python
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
```

- [ ] **Step 8: `auto_aim` 改用共用范围门**

把 `auto_aim()` 里这一段：

```python
        distance_x = abs((aim_target.left_top[0] + aim_target.right_bottom[0]) / 2 - rel_mouse_x)
        distance_y = abs((aim_target.left_top[1] + aim_target.right_bottom[1]) / 2 - rel_mouse_y)
        if distance_x > width * self.auto_aim_range_x or distance_y > height * self.auto_aim_range_y:
            return 0, 0
```

替换为（`width` / `height` 两行保留，后面 `deadzone_box_ratio` 还要用）：

```python
        if not self._within_aim_range(aim_target, rel_mouse_x, rel_mouse_y):
            return 0, 0
```

- [ ] **Step 9: 跑测试确认通过**

Run: `& C:\Users\DEVILENMO\miniforge3\envs\deadeye\python.exe -m pytest tests\test_aim_assist.py tests\test_aim_pid.py -q`
Expected: PASS（7 + 24 项）

- [ ] **Step 10: 跑全量 + 自检**

Run: `& C:\Users\DEVILENMO\miniforge3\envs\deadeye\python.exe -m pytest tests\ -q`
Expected: 全部 passed（≥ 92）
Run: Global Constraints 里的 `-W error::SyntaxWarning` 自检
Expected: 打印模块映射，无 SyntaxWarning

- [ ] **Step 11: 提交**

```powershell
git add -- 'deadeye/execution_module/auto_aim.py' 'tests/test_aim_assist.py'
git commit -m 'aim: register aim_mode + assist params, shared range gate and deadband'
```

---

### Task 2: 牵引控制律

**Files:**
- Modify: `deadeye/execution_module/auto_aim.py`（新增 `calculate_assist_movement` + `_assist_commit`）
- Modify: `tests/test_aim_assist.py`（追加 5 个测试）

**Interfaces:**
- Consumes: Task 1 的 `_subtractive_deadband` / `ASSIST_DT_EXPIRE` / `clear_assist_history` / `_inside_box` / 实例状态
- Produces:
  - `calculate_assist_movement(target, center_rel, mouse_rel, mouse_abs) -> tuple[float, float]`
    （**读** `_assist_prev_pos` / `_assist_last_injected`，**写** `_assist_prev_time` 与 `last_pid_debug`）
  - `_assist_commit(mouse_abs, injected) -> None`（写 `_assist_prev_pos` / `_assist_last_injected`）

- [ ] **Step 1: 写失败测试**

追加到 `tests/test_aim_assist.py` 末尾：

```python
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
```

- [ ] **Step 2: 跑测试确认失败**

Run: `& C:\Users\DEVILENMO\miniforge3\envs\deadeye\python.exe -m pytest tests\test_aim_assist.py -q`
Expected: FAIL（`AttributeError: 'DeadEyeAutoAimingModule' object has no attribute 'calculate_assist_movement'`）

- [ ] **Step 3: 实现牵引**

在 `clear_assist_history` 之后插入：

```python
    def calculate_assist_movement(self, target: Target, center_rel, mouse_rel, mouse_abs):
        """
        辅助吸附控制律：牵引（比例 + 静止带 + 限速）+ 粘滞（只衰减离开中心的玩家位移）。

        center_rel / mouse_rel 为视口内坐标；mouse_abs 为屏幕绝对坐标（玩家位移估计用）。
        读 _assist_prev_pos / _assist_last_injected，写 _assist_prev_time 与 last_pid_debug；
        prev_pos 与 last_injected 由调用方在 move_mouse 之后用 _assist_commit 记账。
        """
        now = time.time()
        dt = 0.0
        if self._assist_prev_time is not None:
            dt = now - self._assist_prev_time
            if dt > ASSIST_DT_EXPIRE:
                self.clear_assist_history()
                dt = 0.0

        gain = 1.0 - math.exp(-self.assist_pull * dt) if dt > 0.0 else 0.0
        e_raw = (center_rel[0] - mouse_rel[0], center_rel[1] - mouse_rel[1])
        e_shaped = (_subtractive_deadband(e_raw[0], self.assist_rest_radius),
                    _subtractive_deadband(e_raw[1], self.assist_rest_radius))
        pull = (self._clamp(e_shaped[0] * gain, self.assist_max_speed),
                self._clamp(e_shaped[1] * gain, self.assist_max_speed))

        stick = (0.0, 0.0)   # Task 3 填入粘滞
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
```

- [ ] **Step 4: 跑测试确认通过**

Run: `& C:\Users\DEVILENMO\miniforge3\envs\deadeye\python.exe -m pytest tests\test_aim_assist.py -q`
Expected: PASS（12 项）

- [ ] **Step 5: 跑全量**

Run: `& C:\Users\DEVILENMO\miniforge3\envs\deadeye\python.exe -m pytest tests\ -q`
Expected: 全部 passed

- [ ] **Step 6: 提交**

```powershell
git add -- 'deadeye/execution_module/auto_aim.py' 'tests/test_aim_assist.py'
git commit -m 'aim: assist pull control law (rest radius, dt-normalised gain, px/frame cap)'
```

---

### Task 3: 粘滞（只衰减离开中心的玩家位移）

**Files:**
- Modify: `deadeye/execution_module/auto_aim.py`（`calculate_assist_movement` 里的 `stick` 块）
- Modify: `tests/test_aim_assist.py`（追加 6 个测试）

**Interfaces:**
- Consumes: Task 2 的 `calculate_assist_movement`、Task 1 的 `_inside_box` / `ASSIST_MAX_PLAYER_DELTA`
- Produces: 无新接口（只改 `stick` 的计算）

- [ ] **Step 1: 写失败测试**

追加到 `tests/test_aim_assist.py` 末尾：

```python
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
```

- [ ] **Step 2: 跑测试确认失败**

Run: `& C:\Users\DEVILENMO\miniforge3\envs\deadeye\python.exe -m pytest tests\test_aim_assist.py -q`
Expected: FAIL（6 个粘滞测试失败：`test_stick_only_damps_outward_component` 期望 −5.0 实得 0.0）

- [ ] **Step 3: 实现粘滞**

把 `calculate_assist_movement` 里的这一行：

```python
        stick = (0.0, 0.0)   # Task 3 填入粘滞
```

替换为：

```python
        stick = (0.0, 0.0)
        if self.assist_stick > 0.0 and self._assist_prev_pos is not None \
                and self._inside_box(target, mouse_rel[0], mouse_rel[1]):
            px = (mouse_abs[0] - self._assist_prev_pos[0]) - self._assist_last_injected[0]
            py = (mouse_abs[1] - self._assist_prev_pos[1]) - self._assist_last_injected[1]
            if math.hypot(px, py) <= ASSIST_MAX_PLAYER_DELTA:
                # n 指向背离中心的方向（取本帧准星位置）
                nx, ny = -e_raw[0], -e_raw[1]
                norm = math.hypot(nx, ny)
                if norm > 1e-6:
                    nx, ny = nx / norm, ny / norm
                    outward = px * nx + py * ny          # >0 = 玩家正在离开中心
                    if outward > 0.0:
                        stick = (-self.assist_stick * outward * nx,
                                 -self.assist_stick * outward * ny)
```

- [ ] **Step 4: 跑测试确认通过**

Run: `& C:\Users\DEVILENMO\miniforge3\envs\deadeye\python.exe -m pytest tests\test_aim_assist.py -q`
Expected: PASS（18 项）

- [ ] **Step 5: 跑全量**

Run: `& C:\Users\DEVILENMO\miniforge3\envs\deadeye\python.exe -m pytest tests\ -q`
Expected: 全部 passed

- [ ] **Step 6: 提交**

```powershell
git add -- 'deadeye/execution_module/auto_aim.py' 'tests/test_aim_assist.py'
git commit -m 'aim: assist stickiness damps only the outward component of player motion'
```

---

### Task 4: 模式分派 + 每帧记账 + 调试 CSV 共用

**Files:**
- Modify: `deadeye/execution_module/auto_aim.py`（新增 `_auto_aim_assist` / `_append_debug_row`；改 `auto_aim` 分派、`update_targets` 空帧记账、死锁路径的调试行改调 `_append_debug_row`）
- Modify: `tests/test_aim_assist.py`（追加 5 个测试）

**Interfaces:**
- Consumes: Task 2/3 的 `calculate_assist_movement` / `_assist_commit`、Task 1 的 `_within_aim_range`
- Produces:
  - `_select_aim_target(target_list, rel_x, rel_y) -> Target`（两种模式共用的 sticky 选目标）
  - `_auto_aim_assist(target_list, mouse_x, mouse_y) -> tuple[int, int]`
  - `_append_debug_row(target_index, position_fixed, rel_mouse, out) -> None`

- [ ] **Step 1: 写失败测试**

追加到 `tests/test_aim_assist.py` 末尾：

```python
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
```

- [ ] **Step 2: 跑测试确认失败**

Run: `& C:\Users\DEVILENMO\miniforge3\envs\deadeye\python.exe -m pytest tests\test_aim_assist.py -q`
Expected: FAIL（`test_release_clears_target_memory_and_next_press_relocks_nearest` 拿到 `0` 而非 `None` / `1`；`test_assist_keeps_sticky_target_until_it_disappears` 拿到 `1` 而非 `0`）

- [ ] **Step 3: 加 `_select_aim_target`（共用 sticky 选目标）与 `_append_debug_row`**

在 `clear_assist_history` 之后插入共用的选目标方法：

```python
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
```

在 `on_exit` 之前插入：

```python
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
```

把 `auto_aim()` 里 `if self.debug_log:` 那一整块（构造 `self._debug_rows.append([...])` 的部分）替换为：

```python
        if self.debug_log:
            self._append_debug_row(aim_target.index, position_fixed,
                                   (rel_mouse_x, rel_mouse_y), (x_r, y_r))
```

- [ ] **Step 4: 加 `_auto_aim_assist`**

在 `_append_debug_row` 之后插入：

```python
    def _auto_aim_assist(self, target_list: list[Target], mouse_x: int, mouse_y: int) -> tuple[int, int]:
        rel_mouse_x = mouse_x - self.view_range_start[0]
        rel_mouse_y = mouse_y - self.view_range_start[1]

        aim_target = self._select_aim_target(target_list, rel_mouse_x, rel_mouse_y)

        if not self._within_aim_range(aim_target, rel_mouse_x, rel_mouse_y):
            self._assist_commit((mouse_x, mouse_y), (0, 0))
            return 0, 0

        position_fixed = (round((aim_target.left_top[0] + aim_target.right_bottom[0]) * 0.5),
                          round((aim_target.left_top[1] + aim_target.right_bottom[1]) * 0.5))
        x_r, y_r = self.calculate_assist_movement(
            aim_target, position_fixed, (rel_mouse_x, rel_mouse_y), (mouse_x, mouse_y))
        x_r = round(x_r * self.aim_sensitive)
        y_r = round(y_r * self.aim_sensitive)

        self.mouse_controller.move_mouse(x_r, y_r)
        self._assist_commit((mouse_x, mouse_y), (x_r, y_r))
        if self.debug_log:
            self._append_debug_row(aim_target.index, position_fixed,
                                   (rel_mouse_x, rel_mouse_y), (x_r, y_r))
        return x_r, y_r
```

- [ ] **Step 5: `auto_aim` 分派 + 死锁路径改用共用选目标 + `update_targets` 目标生命周期**

`auto_aim()` 里，把：

```python
        if not len(target_list):
            self.set_tracking_target_id(None)
            return 0, 0
        rel_mouse_x = mouse_x - self.view_range_start[0]
```

改成：

```python
        if not len(target_list):
            self.set_tracking_target_id(None)
            return 0, 0

        if self.aim_mode == 'assist':
            return self._auto_aim_assist(target_list, mouse_x, mouse_y)

        rel_mouse_x = mouse_x - self.view_range_start[0]
```

再把死锁路径里这一整段（`aim_target = None` 起、到第二个 `set_tracking_target_id(aim_target.index)` 止）：

```python
        aim_target = None
        if self.tracking_target_id is None:
            aim_target = self.find_closest_target(target_list, rel_mouse_x, rel_mouse_y)
            self.set_tracking_target_id(aim_target.index)
        else:
            for target in target_list:
                if target.index == self.tracking_target_id:
                    aim_target = target
                    break
            if aim_target is None:
                aim_target = self.find_closest_target(target_list, rel_mouse_x, rel_mouse_y)
                self.set_tracking_target_id(aim_target.index)
```

替换为（行为不变，抽成共用方法）：

```python
        aim_target = self._select_aim_target(target_list, rel_mouse_x, rel_mouse_y)
```

`update_targets()` 整个方法替换为（松开左键清目标记忆 + 控制历史；`auto_shoot` 仍独立）：

```python
    def update_targets(self, image, target_list: list[Target]) -> None:
        # image 参数在该模块中不使用，保留以满足统一接口
        if not self.enable_auto_aim:
            # 松开左键 / 开关关闭：清目标记忆与控制历史，下次按下重新锁最近目标
            if self.tracking_target_id is not None:
                self.set_tracking_target_id(None)
            self.clear_assist_history()
        elif not target_list:
            self.set_tracking_target_id(None)
            if self.aim_mode == 'assist':
                # 空帧也要推进记账，否则下一帧的玩家位移估计会跨帧累积
                self._assist_commit(pyautogui.position(), (0, 0))
        else:
            self.auto_aim(target_list)
        if self.enable_auto_shoot and target_list:
            self.auto_shoot(target_list)
```

- [ ] **Step 6: 跑测试确认通过**

Run: `& C:\Users\DEVILENMO\miniforge3\envs\deadeye\python.exe -m pytest tests\test_aim_assist.py tests\test_aim_pid.py -q`
Expected: PASS（24 + 24 项）

- [ ] **Step 7: 跑全量 + 自检**

Run: `& C:\Users\DEVILENMO\miniforge3\envs\deadeye\python.exe -m pytest tests\ -q`
Expected: 全部 passed
Run: Global Constraints 的 `-W error::SyntaxWarning` 自检
Expected: 无 SyntaxWarning

- [ ] **Step 8: 提交**

```powershell
git add -- 'deadeye/execution_module/auto_aim.py' 'tests/test_aim_assist.py'
git commit -m 'aim: dispatch assist mode, per-frame bookkeeping, shared debug row'
```

---

### Task 5: 界面元数据（字段标签 / 分组 / 可见性规则 / 下拉标签）

**Files:**
- Modify: `deadeye/ui/i18n.py`（`UI_TEXT` 两处新增 key、`GROUPS` 新增 `assist`、`FIELD_META` 新增 5 项、新增 `CHOICE_LABELS` / `FIELD_VISIBILITY` 与两个访问器）
- Modify: `tests/test_ui_i18n.py`（追加 2 个测试 + 1 个辅助函数）

**Interfaces:**
- Consumes: Task 1 的 5 个新配置项（key 必须与 `declare_config` 一致）
- Produces:
  - `i18n.choice_label(lang, class_name, key, value) -> str`
  - `i18n.field_visible(class_name, key, values: dict) -> bool`
  - `i18n.CHOICE_LABELS` / `i18n.FIELD_VISIBILITY`
  - `i18n.UI_TEXT[lang]['params_live_note']`

- [ ] **Step 1: 写失败测试**

`tests/test_ui_i18n.py` 顶部（`_all_configurable_classes` 之后）加辅助函数：

```python
def _class_by_name(name: str):
    class_maps, _ = build_module_maps({})
    for stage_map in class_maps.values():
        for cls in stage_map.values():
            if cls.__name__ == name:
                return cls
    raise AssertionError(f'找不到模块类 {name}')
```

文件末尾追加：

```python
def test_field_visibility_rules_reference_real_choice_fields():
    for (class_name, key), (depends_on, allowed) in i18n.FIELD_VISIBILITY.items():
        spec = {f.key: f for f in _class_by_name(class_name).get_config_spec()}
        assert key in spec, f'{class_name}.{key} 不在 spec 里'
        assert depends_on in spec, f'{class_name}.{depends_on} 不在 spec 里'
        assert spec[depends_on].field_type == 'choice'
        assert set(allowed) <= set(spec[depends_on].choices or [])


def test_choice_labels_are_valid_choices():
    for (class_name, key), mapping in i18n.CHOICE_LABELS.items():
        spec = {f.key: f for f in _class_by_name(class_name).get_config_spec()}
        assert spec[key].field_type == 'choice'
        assert set(mapping) <= set(spec[key].choices or [])
        for value, labels in mapping.items():
            assert labels.get('zh') and labels.get('en'), f'{class_name}.{key}={value} 缺中/英标签'
```

- [ ] **Step 2: 跑测试确认失败**

Run: `& C:\Users\DEVILENMO\miniforge3\envs\deadeye\python.exe -m pytest tests\test_ui_i18n.py -q`
Expected: FAIL（`AttributeError: module 'deadeye.ui.i18n' has no attribute 'FIELD_VISIBILITY'`；另 `test_every_field_has_bilingual_label_and_valid_group` 报 5 个新字段缺元数据）

- [ ] **Step 3: `UI_TEXT` 加 `params_live_note`**

`UI_TEXT['en']` 里加：

```python
        'params_live_note': 'The mode dropdown applies live; other parameters apply on next start.',
```

`UI_TEXT['zh']` 里加：

```python
        'params_live_note': '模式下拉实时生效；其余参数改动在下次启动生效。',
```

- [ ] **Step 4: `GROUPS` 加 `assist`**

在 `'aim_range'` 那一行之后插入：

```python
    'assist': {'zh': '辅助吸附', 'en': 'Aim assist'},
```

- [ ] **Step 5: `FIELD_META['DeadEyeAutoAimingModule']` 加 5 项**

在 `'enable_auto_aim'` 那一行**之前**插入：

```python
        'aim_mode': _f('瞄准模式', 'Aim mode', 'general'),
```

在 `'debug_log'` 那一行**之前**插入：

```python
        'assist_pull': _f('牵引强度(1/s)', 'Pull strength (1/s)', 'assist'),
        'assist_max_speed': _f('牵引限速(px/帧)', 'Pull speed cap (px/frame)', 'assist'),
        'assist_rest_radius': _f('牵引静止半径(px)', 'Pull rest radius (px)', 'assist'),
        'assist_stick': _f('粘滞强度(0=关)', 'Stickiness (0 = off)', 'assist'),
```

- [ ] **Step 6: 加 `CHOICE_LABELS` / `FIELD_VISIBILITY` 与访问器**

在 `HIDDEN_FIELDS` 定义**之后**插入：

```python
# 下拉项的显示文案：值本身是配置值，界面显示本地化文本
CHOICE_LABELS: dict[tuple[str, str], dict[str, dict[str, str]]] = {
    ('DeadEyeAutoAimingModule', 'aim_mode'): {
        'lock': {'zh': '死锁模式', 'en': 'Lock mode'},
        'assist': {'zh': '辅助吸附', 'en': 'Aim assist'},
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
}
```

在 `field_group` 之后插入两个访问器：

```python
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
```

- [ ] **Step 7: 跑测试确认通过**

Run: `& C:\Users\DEVILENMO\miniforge3\envs\deadeye\python.exe -m pytest tests\test_ui_i18n.py -q`
Expected: PASS（8 项）

- [ ] **Step 8: 跑全量**

Run: `& C:\Users\DEVILENMO\miniforge3\envs\deadeye\python.exe -m pytest tests\ -q`
Expected: 全部 passed

- [ ] **Step 9: 提交**

```powershell
git add -- 'deadeye/ui/i18n.py' 'tests/test_ui_i18n.py'
git commit -m 'ui i18n: aim mode labels, assist group, field visibility rules'
```

---

### Task 6: 表单按模式显隐 + 下拉本地化

**Files:**
- Modify: `deadeye/ui/param_form.py`（`ChoiceRow` 本地化；`ParamForm` 拆 `_all_fields` / `_visible_fields`、新增 `_make_row` / `refresh_visibility` / `_is_visibility_dependency`、改 `modified_count` / `reset_all` / `_on_row_changed` / `rebuild`）
- Modify: `tests/test_ui_smoke.py`（追加 3 个测试）

**Interfaces:**
- Consumes: Task 5 的 `i18n.choice_label` / `i18n.field_visible` / `i18n.FIELD_VISIBILITY` / `params_live_note`
- Produces:
  - `ParamForm._all_fields() -> list[ConfigField]`（= spec 减去 `HIDDEN_FIELDS`）
  - `ParamForm.refresh_visibility() -> None`
  - `ParamForm._group_titles: dict[str, QLabel]`、`ParamForm._group_fields: dict[str, list[str]]`
  - `ChoiceRow.value()` 返回**原始配置值**（不是显示文案）

- [ ] **Step 1: 写失败测试**

追加到 `tests/test_ui_smoke.py` 末尾：

```python
def test_mode_switch_hides_irrelevant_params_without_losing_values(window):
    panel = window.panel
    panel.set_stage('exec')
    form = panel._forms['exec']
    form.set_value('k_p', 0.5, emit=True)
    assert not form._rows['k_p'].isHidden()
    assert form._rows['assist_pull'].isHidden()          # 默认 lock
    assert form._group_titles['assist'].isHidden()

    form.set_value('aim_mode', 'assist', emit=True)
    assert form._rows['k_p'].isHidden()
    assert not form._rows['assist_pull'].isHidden()
    assert form._group_titles['pid'].isHidden()
    assert not form._group_titles['assist'].isHidden()
    # 隐藏行的值仍在：切模式不能丢已调的 PID 值
    assert form.values()['k_p'] == 0.5
    assert panel.params['DeadEyeAutoAimingModule']['k_p'] == 0.5
    # 「已修改」只数可见行：此时只有 aim_mode 一项
    assert form.modified_count() == 1

    form.set_value('aim_mode', 'lock', emit=True)
    assert not form._rows['k_p'].isHidden()
    assert form.values()['k_p'] == 0.5
    assert form.modified_count() == 1                     # 只剩 k_p
    form.reset_all()


def test_choice_row_shows_localized_labels(window):
    window.controller.set_language('zh')
    window.panel.set_stage('exec')
    combo = window.panel._forms['exec']._rows['aim_mode']._combo
    assert [combo.itemText(i) for i in range(combo.count())] == ['死锁模式', '辅助吸附']
    assert window.panel._forms['exec'].values()['aim_mode'] == 'lock'

    window.controller.set_language('en')
    combo_en = window.panel._forms['exec']._rows['aim_mode']._combo
    assert [combo_en.itemText(i) for i in range(combo_en.count())] == ['Lock mode', 'Aim assist']
    window.controller.set_language('zh')


def test_exec_form_shows_live_note_and_keeps_switch_note(window):
    window.panel.set_stage('exec')
    form = window.panel._forms['exec']
    labels = [w.text() for w in form.findChildren(type(form._count_label))]
    assert i18n.t(window.controller.lang, 'params_live_note') in labels
    assert i18n.t(window.controller.lang, 'exec_switch_note') in labels
```

- [ ] **Step 2: 跑测试确认失败**

Run: `& C:\Users\DEVILENMO\miniforge3\envs\deadeye\python.exe -m pytest tests\test_ui_smoke.py -q`
Expected: FAIL（`KeyError: 'assist'` / `AttributeError: 'ParamForm' object has no attribute '_group_titles'`）

- [ ] **Step 3: `ChoiceRow` 显示本地化文案、值仍是原始值**

把整个 `ChoiceRow` 类替换为：

```python
class ChoiceRow(ParamRow):
    def __init__(self, field, class_name, lang, parent=None):
        super().__init__(field, class_name, lang, parent)
        self._combo = QComboBox()
        for value in (field.choices or []):
            self._combo.addItem(i18n.choice_label(lang, class_name, field.key, value), value)
        self._combo.currentIndexChanged.connect(lambda _i: self._emit())
        self._assemble(self._combo)
        self.set_value(field.default)

    def value(self) -> str:
        return self._combo.currentData() or self._combo.currentText()

    def set_value(self, value, emit=False):
        index = self._combo.findData(str(value))
        if index < 0:
            index = self._combo.findData(str(self._field.default))
        if index < 0:
            index = 0
        self._combo.blockSignals(True)
        self._combo.setCurrentIndex(index)
        self._combo.blockSignals(False)
        if emit:
            self._emit()
        else:
            self.refresh_modified()
```

- [ ] **Step 4: `ParamForm.__init__` 建分组索引**

把 `ParamForm.__init__` 里 `self._count_label: QLabel | None = None` 之后补两行：

```python
        self._group_titles: dict[str, QLabel] = {}
        self._group_fields: dict[str, list[str]] = {}
```

- [ ] **Step 5: 拆 `_all_fields` / `_visible_fields` + 加 `_make_row`**

把现有 `_visible_fields` 方法替换为：

```python
    def _all_fields(self) -> list[ConfigField]:
        if self._cls is None or not issubclass(self._cls, ConfigurableMixin):
            return []
        class_name = self._cls.__name__
        return [f for f in self._cls.get_config_spec() if (class_name, f.key) not in i18n.HIDDEN_FIELDS]

    def _visible_fields(self) -> list[ConfigField]:
        class_name = self._cls.__name__ if self._cls is not None else ''
        fields = self._all_fields()
        # 依赖字段（如 aim_mode）可能还没被改过，用默认值兜底再判断
        values = {f.key: f.default for f in fields}
        values.update(self._values)
        return [f for f in fields if i18n.field_visible(class_name, f.key, values)]

    def _make_row(self, field: ConfigField, class_name: str) -> ParamRow:
        row_cls = _ROW_TYPES.get(field.field_type, TextRow)
        row = row_cls(field, class_name, self._lang, self)
        row.set_value(self._values.get(field.key, field.default))
        row.valueChanged.connect(lambda value, k=field.key: self._on_row_changed(k, value))
        return row
```

- [ ] **Step 6: `rebuild` 建全部行 + 记分组 + 加提示行 + 末尾刷新可见性**

把 `rebuild()` 里从 `fields = self._visible_fields()` 到 `self._refresh_count()` 的整段替换为：

```python
        fields = self._all_fields()
        class_name = self._cls.__name__ if self._cls is not None else ''

        if not fields:
            empty = QLabel(i18n.t(self._lang, 'no_params'))
            empty.setObjectName('Muted')
            root.addWidget(empty)
            root.addStretch(1)
            return

        # 开关被运行条接管的提示：按 spec 与 _all_fields 的差判断，不能用可见字段数
        if len(fields) < len(self._cls.get_config_spec()):
            note = QLabel(i18n.t(self._lang, 'exec_switch_note'))
            note.setObjectName('Hint')
            note.setWordWrap(True)
            root.addWidget(note)

        # 模式热切提示：只要该类有可见性规则就显示
        if any((class_name, f.key) in i18n.FIELD_VISIBILITY for f in fields):
            live = QLabel(i18n.t(self._lang, 'params_live_note'))
            live.setObjectName('Hint')
            live.setWordWrap(True)
            root.addWidget(live)

        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(14)
        grid.setVerticalSpacing(2)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)

        groups: dict[str, list[ConfigField]] = {}
        for field in fields:
            groups.setdefault(i18n.field_group(class_name, field.key), []).append(field)

        self._group_titles = {}
        self._group_fields = {}
        line = 0
        for group, group_fields in groups.items():
            title = QLabel(i18n.group_label(self._lang, group))
            title.setObjectName('GroupTitle')
            grid.addWidget(title, line, 0, 1, 2)
            self._group_titles[group] = title
            self._group_fields[group] = [f.key for f in group_fields]
            line += 1
            column = 0
            for field in group_fields:
                row = self._make_row(field, class_name)
                grid.addWidget(row, line, column)
                self._rows[field.key] = row
                column += 1
                if column > 1:
                    column = 0
                    line += 1
            if column == 1:
                line += 1

        root.addLayout(grid)

        footer = QHBoxLayout()
        footer.setContentsMargins(0, 4, 0, 0)
        self._reset_all = QPushButton(i18n.t(self._lang, 'reset_section'))
        self._reset_all.clicked.connect(self.reset_all)
        self._count_label = QLabel()
        self._count_label.setObjectName('Muted')
        footer.addWidget(self._reset_all)
        footer.addStretch(1)
        footer.addWidget(self._count_label)
        root.addLayout(footer)
        root.addStretch(1)

        self.refresh_visibility()
```

- [ ] **Step 7: 加 `refresh_visibility` / `_is_visibility_dependency`，改 `_on_row_changed` / `modified_count` / `reset_all`**

把 `_on_row_changed` 替换为：

```python
    def _is_visibility_dependency(self, key: str) -> bool:
        class_name = self._cls.__name__ if self._cls is not None else ''
        return any(dep == key and cls == class_name
                   for (cls, _k), (dep, _allowed) in i18n.FIELD_VISIBILITY.items())

    def refresh_visibility(self) -> None:
        """按 FIELD_VISIBILITY 显隐行与分组标题（不重建表单，焦点与滚动位置保持）。"""
        class_name = self._cls.__name__ if self._cls is not None else ''
        for key, row in self._rows.items():
            row.setVisible(i18n.field_visible(class_name, key, self._values))
        for group, keys in self._group_fields.items():
            title = self._group_titles.get(group)
            if title is not None:
                title.setVisible(any(not self._rows[k].isHidden() for k in keys if k in self._rows))
        self._refresh_count()

    def _on_row_changed(self, key: str, value: Any) -> None:
        self._values[key] = value
        if self._is_visibility_dependency(key):
            self.refresh_visibility()
        else:
            self._refresh_count()
        self.changed.emit(key, value)
```

把 `reset_all` 与 `modified_count` 替换为：

```python
    def reset_all(self) -> None:
        for row in self._rows.values():
            if not row.isHidden():
                row.set_value(row._field.default, emit=True)

    def modified_count(self) -> int:
        return sum(1 for row in self._rows.values()
                   if not row.isHidden() and row._is_modified())
```

- [ ] **Step 8: 跑测试确认通过**

Run: `& C:\Users\DEVILENMO\miniforge3\envs\deadeye\python.exe -m pytest tests\test_ui_smoke.py tests\test_ui_i18n.py -q`
Expected: PASS（12 + 8 项）

- [ ] **Step 9: 跑全量 + 自检**

Run: `& C:\Users\DEVILENMO\miniforge3\envs\deadeye\python.exe -m pytest tests\ -q`
Expected: 全部 passed
Run: Global Constraints 的 `-W error::SyntaxWarning` 自检
Expected: 无 SyntaxWarning

- [ ] **Step 10: 提交**

```powershell
git add -- 'deadeye/ui/param_form.py' 'tests/test_ui_smoke.py'
git commit -m 'ui form: mode-conditional field visibility, localized choice labels'
```

---

### Task 7: 模式热切写回运行中的模块

**Files:**
- Modify: `deadeye/ui/controller.py`（`paramChanged` 改接 `_on_param_changed`）
- Modify: `tests/test_ui_smoke.py`（追加 1 个测试）

**Interfaces:**
- Consumes: Task 1 的 `DeadEyeAutoAimingModule.set_aim_mode`、Task 6 的 `ParamForm.changed`
- Produces: `Controller._on_param_changed(stage_id, class_name, key, value) -> None`

- [ ] **Step 1: 写失败测试**

追加到 `tests/test_ui_smoke.py` 末尾：

```python
def test_mode_hot_switch_reaches_running_module(window):
    import types
    controller = window.controller
    module = DeadEyeAutoAimingModule((640, 640), enable_auto_aim=False, enable_auto_shoot=False)
    controller.core = types.SimpleNamespace(execution_modules=[module], if_paused=False)
    try:
        window.panel.set_stage('exec')
        form = window.panel._forms['exec']
        form.set_value('aim_mode', 'assist', emit=True)
        assert module.aim_mode == 'assist'
        form.set_value('aim_mode', 'lock', emit=True)
        assert module.aim_mode == 'lock'
    finally:
        controller.core = None
        form.reset_all()
```

- [ ] **Step 2: 跑测试确认失败**

Run: `& C:\Users\DEVILENMO\miniforge3\envs\deadeye\python.exe -m pytest tests\test_ui_smoke.py::test_mode_hot_switch_reaches_running_module -q`
Expected: FAIL（`assert 'lock' == 'assist'`）

- [ ] **Step 3: 接真实处理函数**

`deadeye/ui/controller.py` 的 `_connect()` 里，把：

```python
        self.panel.paramChanged.connect(lambda *_args: self._schedule_save())
```

替换为：

```python
        self.panel.paramChanged.connect(self._on_param_changed)
```

在 `_schedule_save` 之后插入：

```python
    def _on_param_changed(self, stage_id: str, class_name: str, key: str, value: Any) -> None:
        """参数改动：先存设置；aim_mode 是唯一热生效的参数，写回运行中的模块。"""
        self._schedule_save()
        if class_name == 'DeadEyeAutoAimingModule' and key == 'aim_mode':
            module = self._aim_module()
            if module is not None:
                module.set_aim_mode(str(value))
```

- [ ] **Step 4: 跑测试确认通过**

Run: `& C:\Users\DEVILENMO\miniforge3\envs\deadeye\python.exe -m pytest tests\test_ui_smoke.py -q`
Expected: PASS（13 项）

- [ ] **Step 5: 跑全量 + 自检**

Run: `& C:\Users\DEVILENMO\miniforge3\envs\deadeye\python.exe -m pytest tests\ -q`
Expected: 全部 passed
Run: Global Constraints 的 `-W error::SyntaxWarning` 自检
Expected: 无 SyntaxWarning

- [ ] **Step 6: 提交**

```powershell
git add -- 'deadeye/ui/controller.py' 'tests/test_ui_smoke.py'
git commit -m 'ui controller: aim mode hot-switches the running module'
```

---

### Task 8: 文档 + 全量回归 + 截图验收

**Files:**
- Modify: `README.md`（「辅助瞄准控制律 / Aim control law」小节 + 使用指南）
- Create: `output/ui_shots/assist_*.png`（由 `tools/ui_screenshot.py` 生成，不入库）

**Interfaces:**
- Consumes: 全部前序任务
- Produces: 无代码接口

- [ ] **Step 1: README 加「辅助吸附模式」小节**

在 `README.md` 的「辅助瞄准控制律 / Aim control law」小节末尾（现有参数表之后、下一节之前）追加：

```markdown
#### 辅助吸附模式 / Aim assist adhesion mode

`aim_mode` 选 `assist` 时走另一条独立控制律，参数只有 4 个（界面上 PID 那 18 项自动收起）：

| | 死锁模式 `lock` | 辅助吸附 `assist` |
|---|---|---|
| 目标选择 | sticky：锁定到目标消失 | 同左（两种模式共用） |
| 生效范围 | 中心距离 > 框宽×`auto_aim_range_x` 不动 | 同一条范围门，此时语义是**吸附圈** |
| 控制律 | 双轴 PID（18 项） | 牵引 + 粘滞（4 项） |

两种模式共用目标生命周期：**一次瞄准期间只跟一个目标**——按下左键锁最近目标，之后准星挪到哪、
目标出不出圈都不换；只有旧目标从列表里消失才换当前最近目标。**松开鼠标左键会清目标记忆**，
再按下时重新锁最近目标（想换目标就松开再按）。

牵引（每帧）：

```
e     = 目标中心 − 准星
e_eff = sign(e)·max(0, |e| − assist_rest_radius)   # 削减式静止带：没有它牵引会把准星吸到正中心
pull  = e_eff · (1 − exp(−assist_pull · dt))        # dt 归一化，60↔300Hz 手感一致
out   = clamp(pull, ±assist_max_speed)              # px/帧硬顶
```

粘滞（仅 `assist_stick > 0` 且准星在目标框内）：

```
player = (pos − pos_prev) − last_injected           # 反推玩家自己的位移
if |player| ≤ 200:                                  # 超阈值视为估计不可信（甩枪 / 丢帧）
    n       = 单位向量(准星 − 目标中心)              # 背离中心方向
    outward = player · n                            # >0 = 正在离开中心
    if outward > 0: out −= assist_stick · outward · n   # 只衰减「离开」分量
```

| 参数 | 默认 | 范围 | 作用 |
|---|---|---|---|
| `assist_pull` | 6.0 | 0~30（1/s） | 牵引强度 |
| `assist_max_speed` | 3.0 | 0.5~50（px/帧） | 牵引限速 |
| `assist_rest_radius` | 4.0 | 0~30（px） | 牵引静止半径 |
| `assist_stick` | 0.0 | 0~1 | 粘滞强度（0 = 关） |

粘滞依赖 `move_mouse` 精确按注入量移动光标；驱动不精确时会有轻微漂移，所以默认关闭。
模式可在运行中热切（模式下拉实时生效），其余参数仍是下次启动生效。
```

- [ ] **Step 2: README 使用指南补一句**

在 `README.md` 第 150 行附近「默认快捷键」那一条之后追加一条：

```markdown
3. 执行段的「瞄准模式」下拉可在运行中切换：`死锁模式`（完整 PID 锁定）/ `辅助吸附`（牵引 + 粘滞，参数只有 4 项）。
```

- [ ] **Step 3: 跑全量测试**

Run: `& C:\Users\DEVILENMO\miniforge3\envs\deadeye\python.exe -m pytest tests\ -q`
Expected: 全部 passed（≥ 92 + 新增）

- [ ] **Step 4: 确认真实设置没被测试改动**

Run: `(Get-FileHash config\ui_settings.json -Algorithm SHA256).Hash`
Expected: 与任务开始前记录的值一致（若不一致，说明有测试写到了真实配置，必须先修复再继续）

- [ ] **Step 5: 抓界面截图验收**

Run: `& C:\Users\DEVILENMO\miniforge3\envs\deadeye\python.exe tools\ui_screenshot.py --out output\ui_shots`
Expected: 生成 `output/ui_shots/` 下的截图；**必须人工看一眼**执行段在两种模式下的字段是否正确（死锁模式显示 PID 组、辅助吸附模式只显示 4 个辅助参数 + 共用项），并把截图贴给用户验收。

- [ ] **Step 6: 提交**

```powershell
git add -- 'README.md'
git commit -m 'docs: aim assist adhesion mode (pull + stickiness, 4 params, hot-switchable)'
```

---

## 自检清单（写完计划后已核对）

- **规格覆盖**：§3.0 目标生命周期 + §3.1 牵引 + §3.2 粘滞 + §3.3 记账 → Task 2/3/4（生命周期与记账都在 Task 4）；§4 参数表 → Task 1；§5 模块改动 16 项 → Task 1/2/3/4；§6 界面三处 → Task 5/6/7；§7 测试计划 18 项 → 各任务的测试步骤；§8 文档 → Task 8；§9 风险 → Global Constraints + Task 8 Step 1 的前提说明。
- **无占位符**：每个代码步骤都给了完整代码；没有 "TBD" / "类似 Task N" / "自行处理"。
- **命名一致**：`calculate_assist_movement` / `_assist_commit` / `clear_assist_history` / `_within_aim_range` / `_inside_box` / `_append_debug_row` / `_auto_aim_assist` / `set_aim_mode` 在各任务间签名一致；`i18n.choice_label` / `i18n.field_visible` / `FIELD_VISIBILITY` / `CHOICE_LABELS` / `params_live_note` 一致。
- **符号**：`n = 单位向量(准星 − 目标中心)`（背离中心），`outward = player · n > 0` 表示正在离开——与规格 §3.2 修正后一致。

### 后续变更（执行后追加，非原计划内容）

1. **亚像素累积**：浮点牵引在 5~20px 误差下只有 0.02~0.38 px/帧，取整后全丢 → 辅助等于没有。
   实现改为累进 `_assist_frac_x/_assist_frac_y` 后用 `trunc` 取整下发（平均速度不变）。
2. **让位 + 爬升**（用户反馈"要像人、够平滑"）：新增 `assist_yield`（玩家自己靠近目标时辅助保留的比例，
   默认 0.2）与 `assist_ramp`（有效强度时间常数，默认 0.15s）。趋势只看玩家自己的位移
   （已扣掉辅助注入），不看准星-目标总距离——否则辅助会把自己判定成"在靠近"而反复降档、产生周期抖动。
3. **运行期统计**：退出时打印「收到帧数 / 瞄准开启 / 无目标 / 目标出圈 / 实际位移」，
   用于判断"没吸附"到底卡在哪一环。

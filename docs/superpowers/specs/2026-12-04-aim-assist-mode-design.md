# 辅助吸附模式（aim assist adhesion）设计规格

日期：2026-12-04
目标模块：`deadeye/execution_module/auto_aim.py`（`DeadEyeAutoAimingModule`）+ `deadeye/ui/`

## 1. 背景与目标

现有执行模块只有一套完整 PID 控制律（用户称之为「死锁模式」），共 24 个配置项，
在 ~260Hz 的瞄准环下把准星收敛并锁在目标中心。

需要新增一个**辅助吸附模式**：效果类似手柄辅助瞄准的吸附——准星靠近目标时有轻微牵引、
压在目标上时抵抗离开，但**不接管**、不追远目标、玩家一推就能甩开。参数数量要少。

已确认的四项决定（用户拍板）：

| 决定 | 结论 |
|---|---|
| 行为构成 | 牵引 + 粘滞；粘滞强度可设 0，默认关 |
| 生效条件 | 沿用现有「按住鼠标左键」开关（`enable_auto_aim`），与死锁模式一致 |
| 界面呈现 | 按模式收起无关参数：选辅助吸附时只显示辅助参数 + 共用项 |
| 切换时机 | 模式运行中可热切；其余参数仍是下次启动生效 |

## 2. 范围

### 做

- `aim_mode` 选择项（`lock` / `assist`，默认 `lock`）。
- 辅助吸附控制律：牵引 + 粘滞，4 个专属参数。
- 模式下拉热切（写进运行中的模块实例）。
- 界面按模式条件显示字段；下拉显示本地化文案。
- 新增测试；README 控制律章节补辅助吸附小节。

### 明确不做

- 不改死锁模式的任何行为与默认值（默认 `lock`，现有测试必须全过）。
- 不做「玩家移动鼠标时才生效」。
- 不让 `aim_mode` 以外的参数热生效。
- 不做粘滞的自动校准（驱动精度问题靠默认 0 + 文档说明）。
- 不改 `SimpleMouseController`（它仍是用户自行实现的桩）。

## 3. 行为规格

两种模式共用：目标列表输入、`view_range_start` 换算、`aim_sensitive` 乘在输出上、
`enable_auto_aim` / `enable_auto_shoot` 运行条开关、`debug_log` 逐帧 CSV。

| | 死锁模式 `lock` | 辅助吸附 `assist` |
|---|---|---|
| 目标选择 | sticky：锁定 `tracking_target_id` 直到目标消失 | 同左（两种模式共用 `_select_aim_target`） |
| 生效范围 | 中心距离 > 框宽×`auto_aim_range_x`（Y 同理）→ 不动 | 同一条范围门，语义是**吸附圈** |
| 控制律 | `calculate_mouse_movement_by_pid`（18 个参数） | `calculate_assist_movement`（4 个参数） |
| 输出取整 | `int()` 截断（不变） | `round()`（牵引量级小，截断会吃掉 0.5~0.99px 造成不对称） |
| 自动扳机 | 不变 | 不变（与模式无关） |

### 3.0 目标生命周期（两种模式共用，用户明确要求）

- **一次瞄准期间只跟一个目标**：按下左键 → 锁最近目标；之后无论准星挪到哪、目标是否出圈，
  都不换目标（出圈只是不干预，目标记忆保留）。
- **换目标只有两条路**：① 旧目标从目标列表里消失（漏检超上限被追踪层删除）→ 换当前最近目标；
  ② 玩家**松开鼠标左键**（`enable_auto_aim` 变 False）→ 清目标记忆与控制历史，
  再按下时重新锁最近目标。
- 实现位置在 `update_targets`：只要 `enable_auto_aim` 为 False，就把 `tracking_target_id` 清成
  `None` 并清辅助状态（幂等，每帧都执行也无副作用）。

### 3.1 牵引（pull）+ 让位（yield）+ 爬升（ramp）

每帧，准星 = `pyautogui.position()`，目标中心与准星均换算到视口内坐标：

```
# 牵引：圈内有感
e     = 目标中心 − 准星                                  # 每轴
e_eff = sign(e) · max(0, |e| − assist_rest_radius)        # 削减式静止带
pull  = e_eff · (1 − exp(−assist_pull · dt)) · gain        # dt 归一化 × 有效强度
out   = clamp(pull, ±assist_max_speed)                    # px/帧硬顶
```

**让位（yield）**：玩家自己正在朝目标靠近时，辅助降档，把调整权交回玩家；玩家不动或正在
离开时，辅助保持满强度。趋势只看**玩家自己的位移**（准星位置差 − 我们自己注入的位移），
不看准星-目标总距离——总距离里混着我们自己的牵引，会形成自反馈与周期抖动。

```
player = (pos − pos_prev) − last_injected        # 玩家自己的位移
n_away = 单位向量(准星 − 目标中心)                # 背离中心方向
radial = player · n_away                        # >0 离开，<0 靠近（px/帧）
if radial < 0:                                  # 玩家正在靠近
    closing = −radial / dt                      # px/s
    t = closing / (closing + ASSIST_YIELD_REF_SPEED)   # 参考尺度 400 px/s
    scale = 1 − (1 − assist_yield) · t          # 最多降到 assist_yield 倍
else:
    scale = 1                                   # 离开 / 不动 → 满强度
```

**爬升（ramp）**：有效强度以 `assist_ramp` 为时间常数缓慢逼近 `scale`（人手的渐进修正），
而不是一上来就满力拉。首帧（`dt = 0`）不跳变；换目标、出圈、松开左键时强度归零，
下次再从 0 爬起。

```
gain += (scale − gain) · (1 − exp(−dt / assist_ramp))
```

- **静止带是「辅助而非锁定」的保证**：没有它，牵引会把准星慢慢吸到正中心。
- `dt` 归一化让 60↔300Hz 手感一致（死锁模式的 P 项是按帧的，这里刻意不同）。
- 首帧 `dt = 0` → `gain = 0` → 首帧无牵引，避免跳变。
- **亚像素必须累积**：浮点牵引在 5~20px 误差下只有 0.02~0.38 px/帧，直接取整会全部丢失
  （输出恒为 0，辅助等于没有）。实现上把浮点输出累进 `_assist_frac_x/_assist_frac_y`，
  用 `trunc` 取整下发、余数留到下一帧，平均速度与浮点输出一致。
- `assist_max_speed` 是 px/帧（与死锁模式 `max_step_per_frame` 同一语言），
  帧率越高每秒上限越大；默认 3 px/帧在 260Hz 下约 780 px/s，玩家自身移动远大于此，甩得开。

### 3.2 粘滞（stick）

仅当 `assist_stick > 0` 且**准星在目标框内**（`left_top ≤ rel_mouse ≤ right_bottom`）：

```
player = (pos − pos_prev) − last_injected        # 反推玩家自己的位移（px，本帧）
if |player| ≤ ASSIST_MAX_PLAYER_DELTA (=200):    # 超阈值=估计不可信（甩枪/丢帧），本帧不粘
    n       = 单位向量(准星 − 目标中心)           # 背离中心方向，取本帧准星位置；重合（norm≈0）时跳过
    outward = player · n                          # >0 表示玩家正在离开中心
    if outward > 0:
        out −= assist_stick · outward · n         # 只衰减「离开」分量，往里推不管
```

- 粘滞**不参与** `assist_max_speed` 限速：它是对玩家动作的按比例衰减，限速会削弱它。
  上限由 `ASSIST_MAX_PLAYER_DELTA × assist_stick` 兜住。
- **前提**：粘滞依赖 `move_mouse` 精确按注入量移动 OS 光标。驱动不精确时会有轻微漂移，
  所以默认 0（关），需要时再调。

### 3.3 状态记账（关键不变量）

玩家位移估计依赖两个状态：`_assist_prev_pos`（上一帧准星绝对位置）与
`_assist_last_injected`（上一帧**实际下发**的 int 位移）。

**必须每帧推进，包括空目标帧与范围外帧**——否则 `pos − pos_prev` 会跨越多帧，
把一段时间的玩家位移当成单帧位移，粘滞会误动作：

- 空目标帧：`update_targets` 在 `target_list` 为空时也要读一次 position，
  推进 `prev_pos`、`last_injected = (0, 0)`。
- 范围外帧：不下发鼠标（返回 `0, 0`），但同样推进记账。
- 过期保护：`dt > 0.5s` → 清空辅助状态（本帧视为首帧），与 PID 的过期保护一致。

## 4. 参数表

新增 5 项（`declare_config`）：

| key | 类型 | 默认 | 范围 / step | 标签（zh） | 说明 |
|---|---|---|---|---|---|
| `aim_mode` | choice | `lock` | `lock` / `assist` | 瞄准模式 | 唯一热生效的参数 |
| `assist_pull` | float | 6.0 | 0~30，step 0.5 | 牵引强度(1/s) | 每秒闭合速率 |
| `assist_max_speed` | float | 3.0 | 0.5~50，step 0.5 | 牵引限速(px/帧) | 牵引硬顶 |
| `assist_rest_radius` | float | 4.0 | 0~30，step 0.5 | 牵引静止半径(px) | 准星离中心这么近就不再拉 |
| `assist_stick` | float | 0.0 | 0~1，step 0.05 | 粘滞强度(0=关) | 只衰减离开分量 |
| `assist_yield` | float | 0.2 | 0~1，step 0.05 | 让位系数(玩家靠近时) | 玩家自己朝目标靠近时辅助保留的比例（1=不让位，0=完全让位） |
| `assist_ramp` | float | 0.15 | 0~1（秒），step 0.05 | 辅助爬升时间 | 有效强度的时间常数（0=立即到位），人手式渐进修正 |

共用（两种模式都可见）：`auto_aim_range_x/y`（辅助模式下即吸附圈）、
`aim_sensitive`、`debug_log`。
`enable_auto_aim` / `enable_auto_shoot` 仍由底部运行条接管（`HIDDEN_FIELDS` 不变）。

`lock` 专属（18 项，界面上收起）：`max_movement`、`max_step_per_frame`、`k_p`、`k_i`、
`k_d`、`k_d_y`、`max_integral_output`、`output_smoothing`、`deadzone_x`、`deadzone_y`、
`deadzone_box_ratio`、`shaping`、`atan_slope`、`atan_ceiling`、`velocity_gain_schedule`、
`velocity_feedforward_x`、`velocity_feedforward_y`、`rebound_strength`。

## 5. 模块改动清单（`auto_aim.py`）

1. **常量**：`ASSIST_MAX_PLAYER_DELTA = 200.0`、`ASSIST_DT_EXPIRE = 0.5`。
2. **`declare_config`**：按 §4 注册 5 个字段，`aim_mode` 放最前。
3. **`__init__`**：对应关键字参数；`aim_mode` 非法值回退 `lock`；
   `assist_stick` 夹到 `[0, 1]`；新增状态
   `_assist_prev_pos = None`、`_assist_last_injected = (0, 0)`、`_assist_prev_time = None`。
4. **新增 `set_aim_mode(mode)`**：非法值忽略；同值不重置；否则赋值 +
   `clear_pid_history()` + `clear_assist_history()`。
5. **新增 `clear_assist_history()`**：清上述三个状态。
6. **新增 `_subtractive_deadband(error, deadzone)`**（模块级函数）：
   `sign(e)·max(0, |e| − dz)`。`_shape_error` 的 linear 分支改为调它（行为不变），
   辅助模式也调它——**不复制公式**。
7. **新增 `_within_aim_range(target, rel_x, rel_y) -> bool`**：把现有范围门抽成纯函数，
   死锁与辅助共用（行为不变，新增测试钉住）。
8. **新增 `_inside_box(target, rel_x, rel_y) -> bool`**：粘滞的框内判定。
9. **新增 `calculate_assist_movement(target, center_rel, mouse_rel, mouse_abs)`**：
   按 §3.1/§3.2 计算；**读** `prev_pos` / `last_injected`，**写** `_assist_prev_time`；
   填同构的 `last_pid_debug`（`p`=牵引、`d`=粘滞、`i`/`ff`=0、`e_raw`/`e_shaped`/`out`/`dt` 照实）。
10. **新增 `_assist_commit(mouse_abs, injected)`**：记账（`prev_pos` + `last_injected`）。
11. **新增 `_auto_aim_assist(target_list, mouse_x, mouse_y)`**：
    用共用的 `_select_aim_target` 选目标（sticky，与死锁一致）
    → 范围门（不通过则不下发鼠标，但仍 `_assist_commit(mouse_abs, (0, 0))` 后返回 `0, 0`）
    → `calculate_assist_movement` → `round(x × aim_sensitive)` → `move_mouse`
    → `_assist_commit(mouse_abs, 实际下发的 int)` → 调试行。
12. **`auto_aim()`**：`aim_mode == 'assist'` 时分派到 `_auto_aim_assist`；否则**原样**走死锁路径
    （目标选择改调 `_select_aim_target`、范围门改调 `_within_aim_range`，行为不变）。
13. **`update_targets()`** 改成三分支（`auto_shoot` 仍独立、行为不变）：
    - `enable_auto_aim` 为 False（松开左键 / 开关关）→ `tracking_target_id` 非 None 就
      `set_tracking_target_id(None)`，并 `clear_assist_history()`；**不**因此跳过 `auto_shoot`。
    - 否则 `target_list` 为空 → `set_tracking_target_id(None)`；辅助模式再推进一次记账。
    - 否则 → `auto_aim(target_list)`。
14. **新增 `_append_debug_row(...)`**：两种模式共用同一套 CSV 行构造（读 `last_pid_debug`），
    表头不变。
15. **`on_exit()`**：不变（辅助模式填了同构 debug 字典，CSV 照常写出、不抛 KeyError）。
16. **新增 `_select_aim_target(target_list, rel_x, rel_y) -> Target`**（两种模式共用）：
    `tracking_target_id` 非 None 且该目标仍在列表里 → 直接返回它；否则
    `find_closest_target` 并 `set_tracking_target_id(...)`（换目标时清 PID 历史）。
    **不**清辅助状态——辅助状态记的是准星轨迹，与目标无关。

## 6. 界面改动

### `deadeye/ui/i18n.py`

- `GROUPS` 新增 `assist`：`{'zh': '辅助吸附', 'en': 'Aim assist'}`。
- `FIELD_META['DeadEyeAutoAimingModule']` 新增 5 项（`aim_mode` → `general`，其余 → `assist`）。
- 新增 `CHOICE_LABELS`：`{('DeadEyeAutoAimingModule','aim_mode'): {'lock': {...}, 'assist': {...}}}`
  与访问器 `choice_label(lang, class_name, key, value)`（缺映射回退原值，
  `shaping` / `capture_backend` 等现有下拉不受影响）。
  `lock` → 「死锁模式 / Lock mode」，`assist` → 「辅助吸附 / Aim assist」。
- 新增 `FIELD_VISIBILITY`：`{(class, key): (依赖字段, 允许取值元组)}` 与访问器
  `field_visible(class_name, key, values)`（无规则 → 始终可见）。18 项 lock 专属 →
  `('aim_mode', ('lock',))`；4 项 assist 专属 → `('aim_mode', ('assist',))`。
- `UI_TEXT` 新增 `params_live_note`（zh/en）：
  「模式下拉实时生效；其余参数改动在下次启动生效。」

### `deadeye/ui/param_form.py`

- 拆出 `_all_fields()`（= spec 减去 `HIDDEN_FIELDS`，与现在一致）；
  `_visible_fields()` = `_all_fields()` 再按 `field_visible` 过滤。
- `exec_switch_note`（「辅助瞄准 / 自动扳机开关在底部运行条」）的显示条件改为
  `len(_all_fields()) < len(spec)`，**不能**用可见字段数判断——否则切到辅助模式、
  PID 行收起后这行提示会跟着消失。
- `rebuild()`：为**所有**字段建行；不可见行 `hide()` 且不加入网格；
  `self._rows` 保留全部（**否则切模式会丢已调的 PID 值**）。
- `values()`：返回全部行（含隐藏）→ 持久化不丢数据。
- `modified_count()` / `reset_all()`：只作用于**可见**行（隐藏行保持原值）。
- `_on_row_changed`：若该 key 是某条可见性规则的依赖字段 → `rebuild()`，
  并把焦点还给同 key 的新控件。
- `ChoiceRow`：显示 `i18n.choice_label(...)`，`value()` 仍返回原始值（`currentData`）。
- 表单顶部：当该类存在任何可见性规则时，显示 `params_live_note` 提示行。

### `deadeye/ui/controller.py`

- `panel.paramChanged` 改接真实处理函数 `_on_param_changed(stage_id, class_name, key, value)`：
  先 `_schedule_save()`；若 `class_name == 'DeadEyeAutoAimingModule' and key == 'aim_mode'`
  且存在运行中的模块实例 → `module.set_aim_mode(value)`。
- 启动时的模式仍来自 `parse_config`（无需额外处理）。

## 7. 测试计划

### 新增 `tests/test_aim_assist.py`（探针一律调运行期函数，不重写公式）

牵引：
1. `test_assist_pull_matches_formula` — 固定 dt，断言 `out == e_eff·(1−exp(−pull·dt))`。
2. `test_assist_rest_radius_silences_near_center` — `|e| ≤ rest` → 0；超出部分按比例。
3. `test_assist_max_speed_caps_pull` — 大偏移被截到 `assist_max_speed`。
4. `test_assist_pull_is_frame_rate_independent` — 1/60 与 1/260 两帧，总位移对账一致。
5. `test_first_frame_has_no_pull` — 首帧 dt=0 → 无牵引。

粘滞：
6. `test_stick_only_damps_outward_component` — 构造 player delta：outward 被衰减、inward 不变。
7. `test_stick_skips_when_player_delta_untrusted` — `|player| > 200` → 无粘滞。
8. `test_stick_only_inside_box` — 准星在框外 → 无粘滞。
9. `test_stick_disabled_by_default` — `assist_stick=0` → 输出只含牵引。

目标选择与记账：
10. `test_assist_keeps_sticky_target_until_it_disappears` — 两目标：准星挪到另一个目标附近**不换**；
    旧目标从列表消失才换当前最近目标。
11. `test_release_clears_target_memory_and_next_press_relocks_nearest` — 关掉 `enable_auto_aim`
    跑一帧 → `tracking_target_id is None` 且辅助状态清空；再打开 → 重新锁最近目标。
12. `test_lock_mode_release_also_clears_target_memory` — 死锁模式同样在松开时清记忆（钉住共用生命周期）。
13. `test_assist_out_of_range_no_movement_but_bookkeeping_advances`。
14. `test_empty_target_list_advances_bookkeeping` — 空帧后不产生虚假 player delta。

模式与调试：
15. `test_set_aim_mode_resets_both_histories` — 切模式清 PID 与辅助状态；非法值忽略；同值不重置。
16. `test_assist_fills_debug_dict_and_csv_writes` — `last_pid_debug` 同构，`on_exit()` 写 CSV 不抛。
17. `test_default_mode_is_lock_and_spec_has_new_fields` — 默认 `lock`；spec 含 5 个新字段。
18. `test_lock_mode_out_of_range_returns_zero` — 钉住共用的范围门抽取后行为不变。

### `tests/test_ui_smoke.py` 增补（不改现有断言）

- 模式行默认 `lock`；切 `assist` → PID 行隐藏、assist 行显示；
  `form.values()` 与 `panel.params` 里 `k_p` 的值不丢；切回 `lock` 恢复且值还在。
- assist 模式下 `modified_count()` 不计隐藏的 PID 行。
- 中文界面下 `aim_mode` 行显示「死锁模式 / 辅助吸附」，`value()` 仍是 `lock` / `assist`。
- 热切：`controller.core` 换成 `SimpleNamespace(execution_modules=[真模块], if_paused=False)`，
  触发 `paramChanged('exec', 'DeadEyeAutoAimingModule', 'aim_mode', 'assist')` →
  运行中模块的 `aim_mode` 变为 `assist`。

### `tests/test_ui_i18n.py` 增补

- `FIELD_VISIBILITY` 引用的字段都存在于 spec，依赖字段是 `choice` 类型。
- `CHOICE_LABELS` 的每个值都在对应字段的 `choices` 里。
- （现有 `test_every_field_has_bilingual_label_and_valid_group` 自动覆盖 5 个新字段。）

### 回归

`pytest tests/ -q` 全绿（现有 92 项 + 新增）；测试前后 `config/ui_settings.json` 哈希一致。

## 8. 文档更新

- README「辅助瞄准控制律 / Aim control law」新增「辅助吸附模式」小节：
  两种模式的差异、牵引/粘滞公式、4 个参数表、粘滞的驱动精度前提、模式可热切。
- README 使用指南补一句：执行段可选模式，运行中切换立即生效。

## 9. 风险与前提

1. **粘滞依赖驱动精度**：`move_mouse` 不精确时会有漂移 → 默认 `assist_stick = 0`。
2. **异常被静默吞掉**：`dead_eye_core.py` 对 `update_targets` 是 `except Exception: continue`，
   新代码必须保守；测试要覆盖首帧 / 空帧 / 范围外 / 超阈值四类边界。
3. **吸附圈默认偏大**：`auto_aim_range_x/y` 默认 1.5（1.5 倍框宽），辅助模式下可能觉得"太远就有感"，
   调小即可；文档写明该参数在两种模式下的语义。
4. **`aim_sensitive` 共用**：辅助模式同样乘在输出上（默认 1.0，无影响）。
5. **牵引限速是 px/帧**：与死锁模式同一语言，帧率越高每秒上限越大。
6. **死锁模式的行为变化（有意为之）**：目标生命周期改成共用后，死锁模式在「松开左键再按下」时
   也会清目标记忆、重新锁最近目标（原来会续锁旧目标）。这是用户明确要求的「逻辑一样」；
   若只想改辅助模式，把 `update_targets` 里清记忆那段限定在 `self.aim_mode == 'assist'` 即可。

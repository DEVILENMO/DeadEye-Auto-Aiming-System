# AGENTS.md

## 仓库两条线

- `master`（远端 `origin`，**公开**）：只跟踪对外框架代码（检测 / 追踪 / 界面 / 基础 PID 瞄准示例）。
- `private`（远端 `private`，**私有仓库** DeadEye-Auto-Aiming-System-private）：工作区完整快照 = master 的树 + 全部私有内容。两条线不共享历史（公开旧历史含 557MB 权重，不能带进私有仓库）。

日常改动直接在工作区做；公开改动提交到 `master` 并推送 `origin`；
私有改动用 `python tools/sync_private.py` 快照进 `private` 分支并推送 `private` 远端（脚本不切分支、不动 master）。

## 私有保密清单（绝不能进 master / 公开远端）

以下内容由 `.gitignore` 挡在公开线之外，**只能存在于私有仓库与本地磁盘**：

1. **模型权重**：`weights/` 全目录（`.pt` / `.onnx` / `.engine` 及 sidecar）。训练数据集同样不外传。
2. **高级自动瞄准模块**（公开仓库只带 `simple_pid_aim.py` 基础示例）：
   - `deadeye/execution_module/advanced_auto_aim.py`（完整控制律：吸附 / 粘滞 / 让位 / 爬升 / 自动扳机 / 瞄准点比例 / 压枪集成）
   - `deadeye/execution_module/aim_debug_video.py`（逐帧调试录像）
   - `deadeye/execution_module/apex_recoil.py`（APEX 压枪引擎：弹道回放 / 武器栏识别 / 切枪状态机）
   - `deadeye/execution_module/apex_recoil_module.py`（压枪独立执行模块：单独选「只压枪」用，含 1kHz 回放线程模式）
   - `tools/recoil_capture_template.py`（武器识别模板截取工具）
   - `config/recoil_weapons.json` + `config/trajectories/`（压枪武器名册与弹道数据）
   - `res/recoil_templates/` + `res/recoil_status_templates/`（武器识别/状态判别模板图）
   - `tests/test_apex_recoil.py`（压枪测试）
3. **内核虚拟鼠标驱动及装配**（含 .sys/.inf/.cat 驱动安装包）：
   - `deadeye/execution_module/mouse_control/` 整目录
   - `deadeye/execution_module/mouse_control_wiring.py`
4. **瞄准模块的界面元数据与测试**：
   - `deadeye/ui/i18n_local.py`（高级模块的字段中英文名）
   - `tests/test_aim_*.py`（test_aim_assist / test_aim_debug_video / test_aim_pid）
5. **本机配置**：`config/`（ui_settings.json 含本机路径与参数）。
6. **设计文档**：`docs/superpowers/**/2026-12-04-aim-assist-*`（辅助瞄准设计稿）。
7. **私有线工具与说明**：`tools/sync_private.py`、`PRIVATE.md`。
8. **大体量媒体素材**：`res/videos/aimlab_test_2.mp4` 等超 GitHub 限制的视频。

## 硬性规则

- 提交到 master 前先跑 `git status` 核对：上述路径**绝不允许**出现在待提交列表里（它们正常情况下被 ignore，若被 `git add -f` 强加进来必须立刻撤销）。
- 公开仓库的定位是"通用目标检测与追踪框架"；瞄准控制律的具体实现、驱动、权重一律留在私有线。
- 新增私有文件时：先加进 `.gitignore`，再按需补进 `tools/sync_private.py` 的 `FORCE_PATHS`，并同步更新本清单。

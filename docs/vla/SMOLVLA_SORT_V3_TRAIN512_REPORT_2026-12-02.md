# SmolVLA 指令分拣课程 — `protocol_v3` 交接与统一 `train512` 10k 实验报告（2026-12-02）

依据 [SMOLVLA_SORT_OPTB_REPORT_2026-12-02.md](file:///E:/digital_twin_armigo/docs/vla/SMOLVLA_SORT_OPTB_REPORT_2026-12-02.md) 与修订指令完成全部三项工作，严格遵守课程冻结边界：**`dev128` 仅用于开发，完全未触碰 400 个确认布局，不进 DAgger，不碰 GRPO/PPO**，不改动原有权重（`F:/scratch/smolvla-probe/*`、`lerobot/smolvla_base` 缓存）、Batch-1 / Option B 已有权重（`bc/bc_base`、`bc_v2/bc_base_10k`）、`train128` 原始数据（`datasets/train128`、`starts/train128`）、旧协议文件（`protocol_frozen.json`、`protocol_v2.json`）及旧套件与核心脚本（[models.py](file:///E:/digital_twin_armigo/src/digital_twin_armigo/vla/models.py)、[contract.py](file:///E:/digital_twin_armigo/src/digital_twin_armigo/vla/contract.py)、[dataset.py](file:///E:/digital_twin_armigo/src/digital_twin_armigo/vla/dataset.py) 均未修改）。

- **Git 基线提交号**：`d70aaeaa777ad5d87c0c5d9760ddf6aa25f8ae7f`（`starts/` 目录仅含 `calib64`、`dev128`、`train128`、`train512`，确认零新建确认布局）
- **仿真环境**：`E:/digital_twin_armigo/.venv/Scripts/python.exe`（`mujoco 4.0.1`）
- **训练/推理环境**：`E:/il/lerobot-cuda/Scripts/python.exe`（`torch 2.11.0+cu130`, `NVIDIA GeForce RTX 5090` 32 GiB）
- **核心产物目录**：`F:/scratch/smolvla-sort-2026-12-02/`

---

## 执行摘要（TL;DR）

1. **① 预先写定并实现 `protocol_v3`（READY 后静态保持 ≤ 15 帧）并零训练重评 `dev128`**：
   - 规则已冻结于 [protocol_v3.json](file:///F:/scratch/smolvla-sort-2026-12-02/protocol_v3.json) 并在 [sort_carry.py](file:///E:/digital_twin_armigo/src/digital_twin_armigo/vla/sort_carry.py) 与 [sort_eval.py](file:///E:/digital_twin_armigo/scripts/vla/sort_eval.py) 中统一接入策略与脚本对照：触发 `READY` 后锁定当前手臂指令 `ex.last[:5] + held_grip_cmd` 不做任何纠偏最多保持 `15` 帧，在首个（含第 0 帧）满足 `AbovePlateHandoffMonitor` 时立即接受并开爪，通过 [test_vla_sort_carry.py](file:///E:/digital_twin_armigo/tests/test_vla_sort_carry.py) 全部 **6 项** 单元测试（`lerobot-cuda 6/6 PASS`，`.venv 3 passed / 3 skipped`）。
   - **脚本对照 `scripted @ dev128 (v3)`**：**`127/128 (99.22%)`** 双指令成功与落盘稳停、`0` 碰撞、`0` 掉砖（最大额外保持仅 `3` 帧：0 帧 `48` 枝、1 帧 `183` 枝、2 帧 `22` 枝、3 帧 `2` 枝、1 枝 `far_green` 超时），完全验证交接规则无伤且安全。
   - **策略零训练重评 `bc_base_10k @ dev128 (v3 vs v2)`**：双指令成功率从 `0/128 (0.00%)` 跃升至 **`23/128 (17.97%, Wilson 95% CI [12.28%, 25.52%])`**，配对提升 **`+17.97 pp [95% CI +11.72, +25.00 pp]`**；分枝成功与落盘稳停率由 `0/256` 升至 **`94/256 (36.72%)`**（配对提升 **`+36.72 pp [+30.86, +42.58 pp]`**），`moving` 与 `unsettled_lt_5_frames` 拒判全部清零（`77` 条 `moving` + `14` 条 `unsettled` + `3` 条临界低高经保持均稳入窗成功），剩余 `104` 条拒判中 `102` 条均为低侧 `height_out_of_range`。

2. **② `train128` READY 真值高度分布与远盘加速度 / 块边界跳变审计**：
   - **真值高度差距**：在 `train128` 未掉砖 `213` 条配对分枝上，教师示范 READY 真值净空中位为 **`15.65 mm`**（全 256 枝 `16.05 mm`，`41.31% < 14 mm`）；`bc_base_10k` 真值净空中位只有 **`10.09 mm`**（配对差 **`-4.15 mm`** 中位 / **`-5.14 mm`** 均值，`远盘 -6.98 mm` vs `近盘 -3.11 mm`，`82.16% < 14 mm`、`2.82% < 0 mm`）。除旧教师本身 `-3.8 mm` 偏低外，学生端在远盘 READY 时仍以下降速度 `vz = -22.87 mm/s` 下降，且动态 CARRY 抖动使夹爪估计相对真值高估均值 **`+8.50 mm`**（大于标称 `+3.8 mm` 静态偏置）。
   - **远盘加速度爆表但并未集中在块边界**：`bc_base_10k` 远盘轨迹峰值指令二阶差分 `|Δ²cmd| P50 = 159.38 rad/s²`（教师 `1.73 rad/s²`，**`92.2×`**）、TCP 峰值加速度 `6.23 m/s²`（教师 `0.309 m/s²`，**`20.1×`**）、关节加速度 `40.10 rad/s²`（教师 `1.65 rad/s²`，**`24.3×`**）。但逐帧按 `step % 10` 检查，边界 `{0, 1}` 与块内部 `{2..9}` 之比在 **`0.974–1.000`**（`|Δcmd|` 模 10 边界/内部比 `0.953`、`TCP` 加速度比 `1.000`），峰值落在 `{0, 1}` 仅 `17.97%–21.88%`（贴近随机期望 `20%`），`35` 条远盘掉砖与零夹持力滑移起始帧的模 10 分布也完全均匀。高频抖动来自 **每帧 Chunk 内部本身的高频动作噪声（`66.27 rad/s²`）** 而非块边界跳变，因此依条件跳过只平滑边界 4 帧的零训练实验。

3. **③ 重采统一 `train512`（全部 23.8 mm + 终帧）并从 `lerobot/smolvla_base` 训 10k 步 @ `dev128`**：
   - 已重采原复用的 `128` 条旧布局（`128/128` 一次通过、零替换，不改动 `train128`），统一后全部 `512` 布局（`1,024` 回合 / `208,275` 样本）`height_m == 0.0238`、`has_terminal_zero_frame == True`、`64×8` 均衡、`verify_masks pass=True`、与 `calib64/dev128` 零重叠。
   - **新模型 `bc_base_train512_10k` 全面突破（`dev128`, `protocol_v3`）**：
     - **开环首块分开率（`k=50`）**：**`122/128 (95.31%, CI [90.15%, 97.83%])`**，配对超越 `bc_base_10k` **`+3.91 pp [95% CI +0.78, +7.81 pp]`**；`k=10` 达 **`118/128 (92.19%)`**，近盘 `near_green / near_pink` 方向正确率双双达到 **`100.00%`**。
     - **闭环双指令成功与落盘稳停**：由 `bc_base_10k (v3)` 的 `23/128 (17.97%)` 倍增至 **`53/128 (41.41%, Wilson 95% CI [33.25%, 50.07%])`**，配对提升 **`+23.44 pp [95% CI +14.82, +32.81 pp]`**；分枝成功/落盘稳停率由 `94/256 (36.72%)` 跃升至 **`163/256 (63.67%, CI [57.62%, 69.32%])`**（配对提升 **`+26.95 pp [+19.92, +33.98 pp]`**，`near = 94/128 (73.44%)`，`far = 69/128 (53.91%)`），**`0` 碰撞、`0` 错盘、`0` 盘外误触、`0` 超时**。
     - **高度对齐效果明确**：闭环真值净空中位从 `9.24 mm` 抬升至 **`13.30 mm`**（校正估算中位 `17.86 mm`），`height_out_of_range` 拒判从 `102 → 39` 骤降 **62%**（仍全部为偏低），使剩余唯二物理瓶颈清晰收拢至 **偏低高度残差（`39/256`）** 与 **远盘块内高频抖动掉砖（`41/128 = 32.03%`，整体 `54/256 = 21.09%`）**。

---

## ① `protocol_v3` 交接规则定义、单测与 `dev128` 零训练重评

### 1.1 预先冻结的交接协议（[protocol_v3.json](file:///F:/scratch/smolvla-sort-2026-12-02/protocol_v3.json)）
在完整继承 [protocol_v2.json](file:///F:/scratch/smolvla-sort-2026-12-02/protocol_v2.json) 参数（`replan_interval = 10`、`clearance_bias_m = 0.0038`、校正高度窗口 `[14.0, 35.0] mm`、`edge_margin_mm = 12.0`、`max_horiz_speed_mm_s = 20.0`、`hold_frames = 5`）之上，新增并冻结以下两条规格：
- `teacher_height_m = 0.0238`（`23.8 mm`），同时用于 `scripted` 对照（与新 `train512` 示范一致）。
- `post_ready_hold_frames = 15`（`chunk_blend_frames = 0`）：**策略或脚本一旦发出 `READY` 信号（策略：`step_idx >= planned_stop_step`；脚本：Min-Jerk 规划末端 `step_idx >= n_planned`），若第 0 帧已满足 `AbovePlateHandoffMonitor` 则立即接受并开爪；否则冻结当前发送的末端指令 `ex.last[:5] + held_grip_cmd`（不做任何视觉/逆解/伺服纠偏）最多前推 15 帧，在首次满足监视器的那一帧立即接受并执行 `open-jaw-only` 释放；期间若掉砖或故障立即终止；15 帧耗尽仍未满足则以末帧监视器原因拒判。**

### 1.2 单元测试验证（2026-12-02 终版代码实测）
- 新增辅助函数 `blend_action_chunk_prefix`、`_post_ready_passive_hold` 与轨迹采样开关 `record_trace` 于 [sort_carry.py](file:///E:/digital_twin_armigo/src/digital_twin_armigo/vla/sort_carry.py)，并在 [test_vla_sort_carry.py](file:///E:/digital_twin_armigo/tests/test_vla_sort_carry.py) 新增两项单元测试：
  - `test_post_ready_passive_hold_rules`：覆盖（a）`moving` 触发后在第 ≤7 帧首次满足即提前开爪且每帧指令严格恒等；（b）高度持续出窗满 15 帧后按 `height_out_of_range` 拒判；（c）保持第 3 帧掉砖立即中止为 `brick_lost`；（d）错盘稳停判为 `wrong_plate_ready:pink`。
  - `test_chunk_blend_prefix`：验证余弦混合仅平缓插值前 `K` 帧第 `0..4` 关节，第 `K` 帧之后与第 6 轴夹爪指令完全不变。
- **实测命令与结果**：
  - `E:/digital_twin_armigo/.venv/Scripts/python.exe -m pytest tests/test_vla_sort_carry.py -v` → **`3 passed, 3 skipped`**（`.venv` 无 `torch` 属预期跳过）。
  - `$env:PYTHONPATH='src'; E:/il/lerobot-cuda/Scripts/python.exe tests/test_vla_sort_carry.py` → **`6/6 PASS`（`{"passed": 6, "total": 6}`）**。

### 1.3 `scripted` 与 `bc_base_10k` @ `dev128` 零训练重评结果
- **命令**：
  - `E:/digital_twin_armigo/.venv/Scripts/python.exe -u scripts/vla/sort_eval.py --name scripted_dev128_v3 --arm-type scripted --protocol F:/scratch/smolvla-sort-2026-12-02/protocol_v3.json --starts-root F:/scratch/smolvla-sort-2026-12-02/starts/dev128 --workers 6 --out F:/scratch/smolvla-sort-2026-12-02/eval_bc_v3/scripted_dev128`
  - `E:/digital_twin_armigo/.venv/Scripts/python.exe -u scripts/vla/sort_eval.py --name bc_base_10k_dev128_v3 --arm-type policy --ckpt F:/scratch/smolvla-sort-2026-12-02/bc_v2/bc_base_10k/last --protocol F:/scratch/smolvla-sort-2026-12-02/protocol_v3.json --starts-root F:/scratch/smolvla-sort-2026-12-02/starts/dev128 --replicas 4 --aa-repeat-n 32 --out F:/scratch/smolvla-sort-2026-12-02/eval_bc_v3/bc_base_10k_dev128`

| 评测臂 & 协议 | 双指令成功 | 95% Wilson CI | 双盘落稳 | 分枝成功 (256) | 掉砖 (256) | 碰撞 / 错盘 / 超时 | READY 拒判 (256) | 信号速度 P50 → 末帧速度 P50 (mm/s) | 墙钟 (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `scripted` @ `dev128` (`v3`) | **127/128 (99.22%)** | [0.9571, 0.9986] | **127/128 (99.22%)** | 255/256 (99.61%) | 0 | 0 / 0 / 1 | 0 | 5.07 → 3.08 | 207.9 |
| `bc_base_10k` @ `dev128` (`v2`) | 0/128 (0.00%) | [0.0000, 0.0291] | 0/128 (0.00%) | 0/256 (0.00%) | 57 (22.27%) | 0 / 0 / 0 | 199 (`moving`:104, `height`:77, `unsettled`:14, `grip`:3, `out`:1) | — → 42.81 | 1,282.8 |
| **`bc_base_10k` @ `dev128` (`v3`)** | **23/128 (17.97%)** | [0.1228, 0.2552] | **23/128 (17.97%)** | **94/256 (36.72%)** | 58 (22.66%) | **0 / 0 / 0** | **104** (**`height`:102**, `outside`:2, `moving`:0, `unsettled`:0) | 50.74 → **0.32** | 1,295.4 |

- **READY 触发时刻状态 → 15 帧被动保持终态转移矩阵与保持帧数分布（[v3_comparison.json](file:///F:/scratch/smolvla-sort-2026-12-02/eval_bc_v3/v3_comparison.json)）**：
  - `bc_base_10k (v3)`：`moving → ready_accepted` **77**、`unsettled_lt_5_frames → ready_accepted` **14**、`height_out_of_range → ready_accepted` **3**（总计 **94** 枝通过，**全部 94/94 落稳目标盘**）；`height_out_of_range → height_out_of_range` **68**、`moving → height_out_of_range` **31**、`unsettled → height_out_of_range` **3**（剩余高度拒判 **102** 枝中 **0 高 / 102 低**）；`outside_plate → outside_plate` **2**；`grip_lost → brick_lost` **5**；途中掉砖 **53**。
  - 被动保持帧数分布（`94` 条通过分枝）：`3` 帧: `1`、`4` 帧: `13`、`5` 帧: `9`、`6` 帧: `27`、`7` 帧: `34`、`8` 帧: `9`、`9` 帧: `1`（最大仅 `9` 帧，无一超过 `9` 帧；全部 `256` 枝中 `0` 帧: `53`、`15` 帧: `104`）。
  - 配对 Bootstrap（10,000 次，seed `20261202`）：`bc_base_10k (v3 - v2)` 在双指令成功率净增 **`+17.97 pp` `[+11.72, +25.00 pp]`**，分枝成功率净增 **`+36.72 pp` `[+30.86, +42.58 pp]`**；A/A 重复性（`n=32`）为 `success_agree = 18/32 (56.25%)`、`outcome_agree = 14/32 (43.75%)`、`TCP 漂移中位 63.90 mm`。

---

## ② `train128` READY 真值高度与远盘加速度 / 块边界跳变审计

- **诊断命令**：`E:/digital_twin_armigo/.venv/Scripts/python.exe -u scripts/vla/sort_diag_train128.py --workers 6 --replicas 4 --out F:/scratch/smolvla-sort-2026-12-02/diag_v3/train128_diag.json`
- **结果文件**：[train128_diag.json](file:///F:/scratch/smolvla-sort-2026-12-02/diag_v3/train128_diag.json)（教师旧协议重放与 `datasets/train128` 记录 `ready_frame` 实现 **`256/256` 精确零误差匹配**，`wall_s = 824.1 s`）。

### 2.1 `train128` 上 `bc_base_10k` vs 教师示范 READY 真值净空分布（全 213 条非掉砖分枝配对）

| 分组 (`n` 配对) | 学生真值 Min / P10 / P25 / **P50** / P75 / P90 / Max (mm) | 教师真值 Min / P10 / P25 / **P50** / P75 / P90 / Max (mm) | 配对差 `(学生 - 教师)` 均值 / P10 / **P50** / P90 (mm) | 学生 `<14` / `<10` / `<0 mm` 占比 | 教师 `<14 mm` 占比 | 学生 `est - true` 均值 / P50 (mm) |
| --- | --- | --- | --- | --- | --- | --- |
| 教师全部 (`n=256`) | — | 6.08 / 10.62 / 12.67 / **16.05** / 17.31 / 18.30 / 20.57 | — | — | 41.31% | — |
| **全部配对 (`n=213`)** | -19.29 / 4.69 / 7.37 / **10.09** / 12.99 / 15.48 / 23.68 | 6.08 / 10.63 / 12.55 / **15.65** / 17.33 / 18.15 / 20.57 | **-5.14** / -11.79 / **-4.15** / +1.18 | **82.16% / 48.36% / 2.82%** | 41.31% | **+8.50 / +8.54** |
| 近盘 `near` (`n=120`) | 0.19 / 5.76 / 8.23 / **10.75** / 13.26 / 15.48 / 19.07 | 6.16 / 10.19 / 12.09 / **13.82** / 16.83 / 17.76 / 19.98 | -3.48 / -9.67 / **-3.11** / +2.03 | 79.17% / 40.83% / 0.00% | 53.33% | +7.56 / +7.83 |
| 远盘 `far` (`n=93`) | -19.29 / 2.92 / 6.64 / **8.93** / 12.35 / 15.42 / 23.68 | 6.08 / 11.06 / 13.86 / **16.70** / 17.63 / 18.35 / 20.57 | **-7.29** / -13.72 / **-6.98** / -0.24 | 86.02% / 58.06% / **6.45%** | 25.81% | **+9.72 / +9.25** |
| 拒判=`height_out_of_range` (`n=90`) | -1.58 / 3.19 / 5.75 / **7.64** / 11.29 / 13.25 / 16.56 | 7.34 / 10.62 / 12.92 / **15.75** / 17.57 / 18.87 / 20.57 | -6.99 / -13.01 / **-7.30** / -0.26 | 94.44% / 67.78% / 2.22% | 41.11% | +7.22 / +7.52 |
| 拒判=`moving` (`n=108`) | 2.83 / 7.90 / 9.06 / **11.72** / 14.55 / 15.80 / 23.68 | 6.08 / 10.48 / 12.48 / **15.61** / 17.06 / 17.89 / 19.01 | -2.86 / -7.87 / **-2.59** / +1.86 | 73.15% / 32.41% / 0.00% | 41.67% | +8.56 / +9.24 |

> **关键机理解释**：旧 `train128` 教师自身已有 `41.31% < 14 mm`；在此基础上，学生 `bc_base_10k` 又系统低 **`4.15–5.14 mm`**，尤其远盘低 **`-6.98 mm`**（`P50 = 8.93 mm`）。`train128_diag.json` 同时给出两个动力学原因：① 学生远盘 `READY` 触发时砖块仍在明显下降（`student_far_ready_vz_mm_s`: `均值 -19.44 mm/s`、`P50 = -22.87 mm/s`、`P10 = -55.89 mm/s`）；② 剧烈搬运抖动使砖块在爪内略有下移，传感器估算相对真值存在均值 **`+8.50 mm`**（远盘 **`+9.72 mm`**）的正向高估（高于教师静态标定的 `3.8 mm` 偏置），导致策略以为已到目标高度实则真值偏低约 `4–5 mm`。

### 2.2 远盘分支（`n=128`）峰值加速度、块边界跳变与掉砖时刻对齐分析

| 轨迹分组 (`n`) | 块拼接 raw 跳变 L2 / L∞ P50 (rad) | 帧内指令阶跃 `\|Δcmd\|` `mod0` vs `int` P50 (比) | `\|Δ²cmd\|` 边界 `{0,1}` vs 内部 `{2..9}` P50 / P90 (rad/s²) | `\|Δ²cmd\|` 比值 `bdy01/int` (P50 / P90) | `\|Δ²tcp\|` 边界 `{0,1}` vs 内部 `{2..9}` P50 (m/s²) | `\|Δ²tcp\|` 比值 `bdy01/int` (P50 / P90) | 回合峰值 `peak\|Δ²cmd\|` P50 / P90 (rad/s²) | 回合峰值 `peak\|Δ²tcp\|` P50 / Max (m/s²) | 回合峰值 `peak\|Δ²q\|` P50 (rad/s²) | 峰值落边界 `{0,1}` 占比 (`cmd` / `tcp`) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 教师示范 `far` (`128`) | — | 0.0113 vs 0.0105 (`1.076`) | 1.13 vs 1.11 / 1.66 vs 1.66 | 1.011 / 1.003 | 0.177 vs 0.170 (`1.036`) | 1.036 / 0.992 | **1.73** / 1.99 | **0.309** / 0.393 | **1.65** | 21.09% / 18.75% |
| **学生全远盘 `far` (`128`)** | 0.0535 / 0.0390 | 0.0422 vs 0.0443 (**`0.953`**) | 64.85 vs 66.27 / 103.05 vs 105.85 | **0.979 / 0.974** | 2.278 vs 2.279 (**`1.000`**) | **1.000 / 0.985** | **159.38** / 189.87 (**`92.2×`**) | **6.227** / 9.116 (**`20.1×`**) | **40.10** (**`24.3×`**) | 17.97% / 21.88% |
| 学生掉砖 `far_lost` (`35`) | 0.0557 / 0.0401 | 0.0434 vs 0.0452 (`0.960`) | 67.00 vs 67.75 / 104.85 vs 108.40 | 0.989 / 0.967 | 2.302 vs 2.305 (`0.999`) | 0.999 / 1.002 | 163.25 / 200.88 | 6.371 / 9.116 | 41.92 | 20.00% / 20.00% |
| 学生留存 `far_kept` (`93`) | 0.0527 / 0.0388 | 0.0419 vs 0.0439 (`0.954`) | 63.97 vs 65.72 / 102.34 vs 105.23 | — | 2.273 vs 2.271 | 1.001 / 0.978 | 157.25 / 184.99 | 6.087 / 8.673 | 39.51 | 17.20% / 22.58% |

- **掉砖与滑移模 10 分布（`n = 35` 远盘掉砖，均值/中位持续帧 `lost = 185.0` vs `survived = 223.0`）**：
  - `lost_frame % 10`：`0:5, 1:2, 2:2, 3:5, 4:5, 5:5, 6:2, 7:2, 8:3, 9:4`（`{0,1}` 共 `7/35 = 20.0%`，严格等于均匀预期）。
  - `first_zero_grip % 10`（首次归零滑脱帧）：`0:4, 1:5, 2:3, 3:3, 4:4, 5:4, 6:5, 7:2, 8:2, 9:3`（同样平坦均匀）。
- **结论（为什么跳过只针对块边界的平滑）**：
  虽然 `bc_base_10k` 远盘加速度极高（指令二阶差分是教师 **`92.2×`**、TCP 加速度 **`20.1×`**），但 **加速度峰值与阶跃完全不集中在块边界（`bdy/int` 在 `0.953–1.000`）**：Chunk 内部 `2..9` 帧每帧自带 `0.0443 rad/frame` 的高频流匹配采样锯齿（`66.27 rad/s²`），而跨块边界 `step % 10 == 0` 的单步变化 `0.0422 rad/frame` 甚至略低于块内噪声。由于“跳变集中在块边界”的前提不成立，按计划不运行仅作用于块边界前 4 帧的零训练平滑（后续若降掉砖，应聚焦 **全步内动作平滑 / 时序 EMA 滤波或平滑正则损失**）。

---

## ③ 统一 `train512`（23.8 mm + 终帧）、10k 步训练与 `dev128` 评测

### 3.1 `train512` 旧 128 布局重采与全局一致性核验
- **脚本与命令**：[sort_recollect_train512_old128.py](file:///E:/digital_twin_armigo/scripts/vla/sort_recollect_train512_old128.py) → `E:/digital_twin_armigo/.venv/Scripts/python.exe -u scripts/vla/sort_recollect_train512_old128.py --workers 6`（耗时 `847.5 s` ≈ `14.1 min`，**完全未修改 `datasets/train128` 与 `starts/train128`**）。
- **结果文件**：[collection_summary.json](file:///F:/scratch/smolvla-sort-2026-12-02/datasets/train512/collection_summary.json)（重采前备份保留于 [collection_summary_pre_recollect.json](file:///F:/scratch/smolvla-sort-2026-12-02/datasets/train512/collection_summary_pre_recollect.json)）。
- **核验结论（全部通过）**：
  - 原 `128` 个复用布局按 `23.8 mm + 终帧` 重采实现 **`128/128` 一次全部通过、`0` 次替换**（`reused_layouts = 0`, `reused_old128_recollected = true`）。
  - 全部 `512` 布局 / `1,024` 回合严格统一：`heights_seen_m = [0.0238]`、`monitor_heights_seen_m = [0.02]`、`has_terminal_zero_frame = True (1024/1024)`、`n_frames == ready_frame + 1 (1024/1024)`、`strata_counts = [64, 64, 64, 64, 64, 64, 64, 64]`，与 `calib64`、`dev128` 及历史/封存/3M 种子零重叠。
  - `SortCarryDataset(train512).verify_masks()`：**`pass = True`**，总样本 **`208,275`**（其中 **`1,024` 条 `cvl == 0` 终帧**、`51,200` 条视界外样本、`156,051` 条视界内样本、`max_supervised_gripper_action_rad = 0.06`、`max_state_bowl_onehot_abs = 0.0`）。

### 3.2 `bc_base_train512_10k` 训练与 `end_head` 推理校准审计
- **训练命令**：`$env:PYTHONPATH='src'; E:/il/lerobot-cuda/Scripts/python.exe -u scripts/vla/sort_bc_train.py --dataset F:/scratch/smolvla-sort-2026-12-02/datasets/train512 --normalizer F:/scratch/smolvla-sort-2026-12-02/frozen_normalizer.json --init-from lerobot/smolvla_base --out F:/scratch/smolvla-sort-2026-12-02/bc_v3/bc_base_train512_10k --steps 10000 --batch-size 32 --num-workers 4 --save-every 2000 --log-every 200 --seed 20261202 --end-weight-mode group_balanced --end-max-weight 3.0 --end-label-sigma 1.5 --lambda-done 0.2`
- **结果文件**：[final_summary.json](file:///F:/scratch/smolvla-sort-2026-12-02/bc_v3/bc_base_train512_10k/final_summary.json)、[metrics.jsonl](file:///F:/scratch/smolvla-sort-2026-12-02/bc_v3/bc_base_train512_10k/metrics.jsonl)、[bc_base_train512_10k_end_head_audit.json](file:///F:/scratch/smolvla-sort-2026-12-02/eval_bc_v3/bc_base_train512_10k_end_head_audit.json)。
- **训练曲线（`8,033.5 s` / `133.9 min`, `0.8033 s/step`, `10.11 / 12.79 GiB`）**：`step 1 → 2000 → 4000 → 6000 → 8000 → 10000`：
  - `l_act`: `6.6134 → 0.1548 → 0.1166 → 0.0735 → 0.1050 → 0.0683`；
  - `l_done` (`gb_ordinal`) / `l_done_unw`: `3.9396 (3.9115) → 1.1191 (0.5779) → 1.2934 (0.5990) → 1.0572 (0.5429) → 0.9618 (0.4400) → 1.5108 (0.6996)`；终点 `end_acc_51 = 1.0, end_in_recall = 1.0, end_mae_in = 2.80`。
- **同源对照 `end_head` 离线审计**（在按 `23.8 mm + 终帧` 重采的 `train512` ep0–1 与按 `dev128/case-0000` 生成的 `dev128_case0` ep0–1 上）：

| 模型 | 评估切片 (`n`) | `unw_nll` | 熵 (`ln 52=3.951`) | `gb_ordinal` CE | `class 51` 准确率 | 域外误报 `false_early` | 域内召回 | 域内 MAE (帧) | `±5` 帧命中 | 域内有符号误差 (帧) | 最后10帧均值 (Pred / Tgt) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `bc_base_10k` (train128) | `train512_ep0_1` (`371`) | 0.7450 | 0.7517 | 1.4037 | 1.0000 | 0.0000 | 0.9510 | 3.54 | 0.8137 | +3.54 | 8.18 / 5.00 |
| **`bc_base_train512_10k`** | `train512_ep0_1` (`371`) | **0.6458** | 0.8413 | **1.1748** | 0.9963 | 0.0037 | **0.9706** | **1.68** | **0.9118** | **-0.91** | **4.00 / 5.00** |
| `bc_base_10k` (train128) | `dev128_case0_ep0_1` (`415`) | 0.5477 | 0.6238 | 1.1484 | 0.9904 | 0.0096 | 1.0000 | 2.01 | 0.9020 | +1.50 | 6.95 / 5.00 |
| **`bc_base_train512_10k`** | `dev128_case0_ep0_1` (`415`) | 0.7342 | 0.6704 | 1.4339 | 0.9744 | 0.0256 | 1.0000 | 3.85 | 0.8235 | **-3.77** | 2.86 / 5.00 |

### 3.3 `dev128` 开环首块分开率（`bc_base_train512_10k` vs `bc_base_10k`）
- **命令**：`E:/digital_twin_armigo/.venv/Scripts/python.exe -u scripts/vla/sort_openloop_diag.py --name bc_base_train512_10k_dev128 --ckpt F:/scratch/smolvla-sort-2026-12-02/bc_v3/bc_base_train512_10k/last --starts-root F:/scratch/smolvla-sort-2026-12-02/starts/dev128 --out F:/scratch/smolvla-sort-2026-12-02/openloop_bc_v3/bc_base_train512_10k_dev128.json`
- **产物**：[bc_base_train512_10k_dev128.json](file:///F:/scratch/smolvla-sort-2026-12-02/openloop_bc_v3/bc_base_train512_10k_dev128.json)

| 模型 (`@ dev128`) | `k=50` 分开率 | `k=50` Wilson 95% CI | `k=50` 间距 Med / Mean (mm) | `k=10` 分开率 | `k=10` Wilson 95% CI | `k=10` 间距 Med (mm) | 近=`green`/`pink` (`k=50`整布局) | 分枝方向正确率 `near_g / near_p / far_g / far_p` (`k=50`) | A/A 最大差 | 墙钟 (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `bc_base_10k` (`train128`) | 117/128 (91.41%) | [0.8527, 0.9513] | **156.31** / 148.36 | 115/128 (89.84%) | [0.8340, 0.9397] | **37.98** | 87.50% / 95.31% | 93.75% / 96.88% / 98.44% / 90.62% | 0.0 | 643.4 |
| **`bc_base_train512_10k`** | **122/128 (95.31%)** | **[0.9015, 0.9783]** | 152.80 / 147.12 | **118/128 (92.19%)** | **[0.8622, 0.9570]** | 36.52 | **92.19% / 98.44%** | **100.00% / 100.00%** / 98.44% / **92.19%** | **0.0** | 649.8 |

> **配对 Bootstrap（`10,000` 次，seed `20261202`）**：`bc_base_train512_10k - bc_base_10k` 在 `k=50` 分开率提升 **`+3.91 pp` `[+0.78, +7.81 pp]`**（`5` 胜 `0` 负），`k=10` 提升 **`+2.34 pp` `[-0.78, +6.25 pp]`**。近盘绿色与粉色首块方向正确率已双双达到 **64/64 (100.00%)**。

### 3.4 `dev128` 闭环评测总表与 `近/远 × 绿/粉` 全分层（`protocol_v3`，`--replicas 4 --aa-repeat-n 32`）
- **命令**：`E:/digital_twin_armigo/.venv/Scripts/python.exe -u scripts/vla/sort_eval.py --name bc_base_train512_10k_dev128_v3 --arm-type policy --ckpt F:/scratch/smolvla-sort-2026-12-02/bc_v3/bc_base_train512_10k/last --protocol F:/scratch/smolvla-sort-2026-12-02/protocol_v3.json --starts-root F:/scratch/smolvla-sort-2026-12-02/starts/dev128 --replicas 4 --aa-repeat-n 32 --out F:/scratch/smolvla-sort-2026-12-02/eval_bc_v3/bc_base_train512_10k_dev128`
- **产物**：[bc_base_train512_10k_dev128/eval_summary.json](file:///F:/scratch/smolvla-sort-2026-12-02/eval_bc_v3/bc_base_train512_10k_dev128/eval_summary.json)、[v3_comparison.json](file:///F:/scratch/smolvla-sort-2026-12-02/eval_bc_v3/v3_comparison.json)。

| 评测臂 (`@ dev128`, `v3`) | 双指令成功 | 95% Wilson CI | 双盘落稳 | 分枝成功 (256) | 真值到目标盘 (256) | 掉砖 (256) | 碰撞 / 错盘 / 超时 | 拒判构成 (256) | READY 真值净空 P10/P50/P90 (mm) | A/A (`n=32`) | 墙钟 (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `scripted` (`v3`) | 127/128 (99.22%) | [0.9571, 0.9986] | 127/128 (99.22%) | 255/256 (99.61%) | 255/256 (99.61%) | 0 | 0 / 0 / 1 | `0` | 13.42 / 19.47 / 22.07 | — | 207.9 |
| `bc_base_10k` (`v3`) | 23/128 (17.97%) | [0.1228, 0.2552] | 23/128 (17.97%) | 94/256 (36.72%) | 198/256 (77.34%) | 58 (22.66%) | 0 / 0 / 0 | `height`:102 (0高/102低), `outside`:2 | 4.00 / **9.24** / 14.58 | 结果14/32 (TCP 63.90 mm) | 1,295.4 |
| **`bc_base_train512_10k` (`v3`)** | **53/128 (41.41%)** | **[0.3325, 0.5007]** | **53/128 (41.41%)** | **163/256 (63.67%)** | **207/256 (80.86%)** | **54 (21.09%)** | **0 / 0 / 0** | **`height`:39 (0高/39低)**, `outside`:0 | **6.37 / 13.30 / 19.89** | **结果20/32 (TCP 69.99 mm)** | **1,224.5** |

#### 近/远盘 × 绿/粉盘分层详情（每层 `n = 64` 分枝；按距离合并每层 `n = 128`）

| 分层 | `bc_base_10k` (`v3`) 成功/落稳 (率) | `bc_base_10k` (`v3`) 掉砖 / 拒判 / 真值到达 | **`bc_base_train512_10k` (`v3`) 成功/落稳 (95% Wilson CI)** | **`bc_base_train512_10k` (`v3`) 掉砖 / 拒判 / 真值到达** | `scripted` (`v3`) 成功/落稳 |
| --- | --- | --- | --- | --- | --- |
| `near_green` (64) | 25/64 (39.06%) | 掉 9 (14.06%) / 拒 30 / 到达 55 (85.94%) | **44/64 (68.75%)** [0.5661, 0.7877] | 掉 **6** (9.38%) / 拒 **14** / 到达 **59 (92.19%)** | 64/64 (100.00%) |
| `near_pink` (64) | 28/64 (43.75%) | 掉 9 (14.06%) / 拒 27 / 到达 55 (85.94%) | **50/64 (78.12%)** [0.6657, 0.8650] | 掉 **7** (10.94%) / 拒 **7** / 到达 **57 (89.06%)** | 64/64 (100.00%) |
| `far_green` (64) | 26/64 (40.62%) | 掉 20 (31.25%) / 拒 18 / 到达 46 (71.88%) | **40/64 (62.50%)** [0.5025, 0.7333] | 掉 **17** (26.56%) / 拒 **7** / 到达 **50 (78.12%)** | 63/64 (98.44%) |
| `far_pink` (64) | 15/64 (23.44%) | 掉 20 (31.25%) / 拒 29 / 到达 42 (65.62%) | **29/64 (45.31%)** [0.3373, 0.5743] | 掉 **24** (37.50%) / 拒 **11** / 到达 **41 (64.06%)** | 64/64 (100.00%) |
| **近盘合计 (128)** | **53/128 (41.41%)** | 掉 18 (14.06%) / 拒 57 / 到达 110 (85.94%) | **94/128 (73.44%)** [0.6518, 0.8032] | **掉 13 (10.16%)** / **拒 21** / **到达 116 (90.62%)** | 128/128 (100.00%) |
| **远盘合计 (128)** | **41/128 (32.03%)** | 掉 40 (31.25%) / 拒 47 / 到达 88 (68.75%) | **69/128 (53.91%)** [0.4528, 0.6230] | 掉 41 (32.03%) / **拒 18** / **到达 91 (71.09%)** | 127/128 (99.22%) |
| 绿盘合计 (128) | 51/128 (39.84%) | 掉 29 (22.66%) / 拒 48 | **84/128 (65.62%)** [0.5705, 0.7329] | 掉 **23 (17.97%)** / 拒 **21** | 127/128 (99.22%) |
| 粉盘合计 (128) | 43/128 (33.59%) | 掉 29 (22.66%) / 拒 56 | **79/128 (61.72%)** [0.5307, 0.6968] | 掉 31 (24.22%) / 拒 **18** | 128/128 (100.00%) |

- **`bc_base_train512_10k (v3)` 额外关键诊断**：
  - 信号→终态：`moving → ready_accepted` **133**、`unsettled_lt_5_frames → ready_accepted` **27**、`height_out_of_range → ready_accepted` **3**（合计 **163** 枝通过，**全部 163/163 落稳目标盘**）；`moving → height_out_of_range` **20**、`height_out_of_range → height_out_of_range` **17**、`unsettled → height_out_of_range` **2**（总计 **39** 枝偏低拒判）；`moving → brick_lost` **2**、`grip_lost → brick_lost` **3**、途中掉砖 **49**（总掉砖 `54/256`）。
  - 保持帧分布（`163` 条通过）：`3`: 3、`4`: 24、`5`: 25、`6`: 51、`7`: 45、`8`: 13、`9`: 1、`11`: 1（`handoff_frames P50 = 214.0`, 末帧水平速度 P50 = `1.84 mm/s`）。
  - **配对 Bootstrap 汇总（10,000 次，seed `20261202`）**：
    - `bc_base_train512_10k (v3) - bc_base_10k (v3)`：双指令成功 **`+23.44 pp` `[+14.82, +32.81 pp]`**（36 胜 6 负）；分枝成功 **`+26.95 pp` `[+19.92, +33.98 pp]`**（87 胜 18 负）；真值到达 `+3.52 pp` `[-1.56, +8.59 pp]`；掉砖 `-1.56 pp` `[-6.64, +3.52 pp]`。
    - `bc_base_train512_10k (v3) - scripted (v3)`：双指令成功 `-57.81 pp` `[-66.41, -49.22 pp]`（距离参考线仍差 `74` 个布局）。

---

## 预算总账与修改文件清单

| 环节 | 墙钟耗时 | 资源与产物 |
| --- | --- | --- |
| ① `scripted @ dev128 (protocol_v3)` | `207.9 s` (`3.5 min`) | 6 进程 CPU → [scripted_dev128](file:///F:/scratch/smolvla-sort-2026-12-02/eval_bc_v3/scripted_dev128/eval_summary.json) |
| ① `bc_base_10k @ dev128 (protocol_v3)` | `1,295.4 s` (`21.6 min`) | 4 并发 GPU 推理服务 → [bc_base_10k_dev128](file:///F:/scratch/smolvla-sort-2026-12-02/eval_bc_v3/bc_base_10k_dev128/eval_summary.json) |
| ② `train128` 高度与远盘运动学审计 | `824.1 s` (`13.7 min`) | 先 6 CPU 重放、后 4 并发 GPU → [train128_diag.json](file:///F:/scratch/smolvla-sort-2026-12-02/diag_v3/train128_diag.json) |
| ③ `train512` 复用 128 旧布局重采与核验 | `847.5 s` (`14.1 min`) | 6 进程 CPU → [collection_summary.json](file:///F:/scratch/smolvla-sort-2026-12-02/datasets/train512/collection_summary.json) |
| ③ `bc_base_train512_10k`（10k 步训练） | `8,033.5 s` (`133.9 min`) | RTX 5090 `10.11 GiB` → [bc_v3/bc_base_train512_10k](file:///F:/scratch/smolvla-sort-2026-12-02/bc_v3/bc_base_train512_10k/final_summary.json) |
| ③ `bc_base_train512_10k @ dev128` 开环 + 闭环 | `649.8 + 1,224.5 = 1,874.3 s` (`31.2 min`) | 顺序 GPU → [openloop_bc_v3](file:///F:/scratch/smolvla-sort-2026-12-02/openloop_bc_v3/bc_base_train512_10k_dev128.json)、[eval_bc_v3](file:///F:/scratch/smolvla-sort-2026-12-02/eval_bc_v3/bc_base_train512_10k_dev128/eval_summary.json) |

### 代码修改与新增文件清单
- 修改（仅限本次任务隔离模块）：[sort_carry.py](file:///E:/digital_twin_armigo/src/digital_twin_armigo/vla/sort_carry.py)、[sort_eval.py](file:///E:/digital_twin_armigo/scripts/vla/sort_eval.py)、[test_vla_sort_carry.py](file:///E:/digital_twin_armigo/tests/test_vla_sort_carry.py)
- 新增脚本与报告：[sort_diag_train128.py](file:///E:/digital_twin_armigo/scripts/vla/sort_diag_train128.py)、[sort_recollect_train512_old128.py](file:///E:/digital_twin_armigo/scripts/vla/sort_recollect_train512_old128.py)、[SMOLVLA_SORT_V3_TRAIN512_REPORT_2026-12-02.md](file:///E:/digital_twin_armigo/docs/vla/SMOLVLA_SORT_V3_TRAIN512_REPORT_2026-12-02.md)
- 新增实验协议：[protocol_v3.json](file:///F:/scratch/smolvla-sort-2026-12-02/protocol_v3.json)

---

## 停机等待确认与下一步建议

按指令已停止，**尚未进入 DAgger 或 RL，未触碰 400 个确认布局**。从目前证据看，`bc_base_train512_10k` 的非掉砖失败已 **100% 收敛为单一的 `height_out_of_range` 偏低拒判（39/39，0 碰撞、0 错盘、0 盘外、0 超时）**，而最大剩余损失源为 **远盘块内高频动作抖动导致的中途掉砖（`far` 32.03% vs `near` 10.16%）**。建议下一阶段优先在 `dev128` 上二选一或串联验证后，再决定是否启动 DAgger：
1. **零训练/低成本消除块内高频抖动（主攻 `54/256` 掉砖）**：由于诊断证明抖动均匀分布在 chunk 内部每一帧（`92×` 教师指令二阶差分、`bdy/int ≈ 0.98–1.00`），可优先在 `dev128` 测试 **推理侧块内因果平滑（EMA / 一阶低通或重规划步长收紧，保持 `chunk` 末端可达）**，并检验其是否能显著压低 `far_pink`（`37.50%`）/ `far_green`（`26.56%`）途中掉砖与 `+8.5 mm` 夹爪动态滑移高估；同时可将统一 `train512` 续训或加入二阶差分动作平滑惩罚 + 仅速度高度双入窗后监督 `class 0`。
2. **闭环纠错数据（DAgger）**：在统一 `train512`（`41.41%` 双指令成功率、`63.67%` 分枝成功）之上，针对 `far_pink` 掉砖分支与剩余 `39` 条偏低拒判分支做交互式教师纠正，预期可快速将剩余偏低与远盘滑脱轨道拉回稳态窗口。

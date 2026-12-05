# SmolVLA 指令分拣课程 — 第一批可执行工作实验报告（2026-12-02）

依据设计稿 [SMOLVLA_SORT_CURRICULUM_2026-12-01.md](file:///E:/digital_twin_armigo/docs/vla/SMOLVLA_SORT_CURRICULUM_2026-12-01.md) 第 5 节“第一批可执行工作”与 [SMOLVLA_SORT_AUDIT_2026-12-01.md](file:///E:/digital_twin_armigo/docs/vla/SMOLVLA_SORT_AUDIT_2026-12-01.md) 执行。全程不碰 GRPO/PPO，不改动原有权重、旧套件与旧评测脚本。

- **Git 提交号**：`d70aaeaa777ad5d87c0c5d9760ddf6aa25f8ae7f`（新增隔离模块 [sort_carry.py](file:///E:/digital_twin_armigo/src/digital_twin_armigo/vla/sort_carry.py)、[sort_dataset.py](file:///E:/digital_twin_armigo/src/digital_twin_armigo/vla/sort_dataset.py) 及 `scripts/vla/sort_*.py`）
- **仿真环境**：`E:/digital_twin_armigo/.venv/Scripts/python.exe`（`mujoco 4.0.1`）
- **训练/推理环境**：`E:/il/lerobot-cuda/Scripts/python.exe`（`torch 2.11.0+cu130`, `NVIDIA GeForce RTX 5090` 32 GiB）
- **实验产物根目录**：`F:/scratch/smolvla-sort-2026-12-02/`

---

## Step 1：64 布局交接校准

### 命令与种子
- **命令**：`E:/digital_twin_armigo/.venv/Scripts/python.exe -u scripts/vla/sort_calib_handoff.py --workers 6`
- **种子范围**：`6100001–6100145`（按 `损坏/好砖 × 绿盘在左/右 × 近盘为绿/粉` 2×2×2 分层，每层 8 个、共 64 个平衡布局，均通过可达性与顶视可见性检查，且与全部历史/封存套件零交集）
- **上游持砖起点统计**：尝试 `64`，成功建立持砖起点 `64`（`64/64 = 100.0%`，`0` 失败），用时 `187.5 s`。

### 校准说明与三高度对比
首次在 `max_carry_frames=300` 下试跑时，3 个高度各有 7–8 条分支在到达目标盘前于第 300 帧超时（教师按 `carry_peak_speed_rad_s=0.5` 规划的路径最长需 `324–357` 帧；所有到达 READY 的分支 100% 无碰撞并落入目标盘）。将搬运帧预算放宽至 `420`（14 s）后重测 `64` 布局 × `2` 盘 = `128` 分支：

| 设定高度 (mm) | 两盘均 READY | 两盘均落盘成功 | 布局落盘失败 | Wilson 95% CI | 碰撞分支 | 运动中误触发 | 错盘触发 | 搬运帧 P50 / P90 / Max | 真值净空 Min / Med / Max (mm) | 真值边缘余量 Min / Med (mm) | 估计绝对误差 Med / Max (mm) | 结论 | 耗时 (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 5 | 64/64 | 64/64 | 0 | [0.9434, 1.0000] | 0/128 | 56 | 0 | 214.0 / 281.7 / 355 | -8.68 / +0.91 / +4.31 | 53.29 / 72.82 | 3.81 / 12.97 | 未选（真值净空最小 -8.68 mm 低于盘缘） | 109.6 |
| 10 | 64/64 | 64/64 | 0 | [0.9434, 1.0000] | 0/128 | 19 | 0 | 211.5 / 278.7 / 352 | -3.58 / +5.84 / +9.26 | 53.30 / 72.84 | 3.81 / 12.89 | 未选（真值净空最小 -3.58 mm 低于盘缘） | 101.0 |
| **20** | **64/64** | **64/64** | **0** | **[0.9434, 1.0000]** | **0/128** | **5** | **0** | **205.0 / 271.3 / 346** | **+6.53 / +15.81 / +19.29** | **53.26 / 72.83** | **3.79 / 12.73** | **选中**（两盘全过、零碰撞、真值严格高于盘缘） | 101.3 |

- **误差审计**：在真实感知（`sensing="realistic"`）下，抓举后相对夹爪的位姿估计存在约 `3.8 mm` 中位向下偏移（估计比真值偏高约 `3.8–4.4 mm`）。因此 `5 mm` 和 `10 mm` 虽在离线仅松爪测试中未碰盘且全数落盘，但真值最小净空分别为 `-8.68 mm` 与 `-3.58 mm`（砖底低于 22 mm 盘缘）；**`20 mm`（容差 ±3 mm）** 是首个真值最小净空严格大于零（`+6.53 mm`）、运动中触发最少（`5` 次，均在到达目标盘上方减速尾段）、且 `64/64` 两盘可达、零碰撞、零落盘失败（Wilson 95% 下界 `94.34%` ≥ 92%）的合格高度，予以冻结。

---

## Step 2：冻结重规划间隔与交接协议

- **协议产物**：`F:/scratch/smolvla-sort-2026-12-02/protocol_frozen.json`
- **冻结参数**：
  - `replan_interval = 10`（同步 `mode = "sync"`，`stop_policy = "latest"`）
  - 交接目标高度：`20 mm ± 3.0 mm`（对应 `handoff_height_m = 0.02`），连续持稳 `hold_frames = 5`，边缘余量 `edge_margin_mm = 12.0`，水平速度上限 `20.0 mm/s`
  - 最大搬运帧预算：`max_carry_frames = 420`（教师校准最大帧 `346 + 60 = 406`，取 `420` = 14 s）
  - 输入契约：`v3`（`zero_bowl = true`，38 维状态，`state[31:34] == 0`，段类型 `carry` one-hot `state[28] == 1.0`，视图/腕转提示 `state[34], state[36:38] == 0`）
  - 指令模板：标准 `"Move the held brick above the {plate} plate and hold it there."`；未见改写 OOD `"Carry the gripped brick over the {plate} plate and keep it steady there."`
  - 统一归一化器：`F:/scratch/smolvla-sort-2026-12-02/frozen_normalizer.json`（SHA-256 `a3d89b02eb43bcbb2eb80587cb5cdf6fa617550684e866dc7c9b9c6c4a1c2a60`，复制自原始 20k 归一化器只读冻结）
- **起点权重 SHA-256 核对（全部与设计稿一致）**：
  - `base`（`lerobot/smolvla_base` 本地快照 `5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6`）：`7cd549ac2351fb069c0ddb3c34ad2d09cfc92b56a15dccdfc2e41467aaca01eb`
  - `junction`（`F:/scratch/smolvla-probe/init-hackjunction-sortdepth-best`）：`191ad036b5ef5e6fa9d24c37259c00daf82c0461bb8467e2b032fca437aa919e`
  - `armigo20k`（`F:/scratch/smolvla-probe/train-20k-warm/last`）：`2fcb36a5b61fbd304a4e5578b74fe56d5b9170b4af82b13c5c1a497ac40c9700`

---

## Step 3：`dev128` 起点生成与 12 组预检（A/A、换指令差分、越界掩码）

- **命令**：`E:/digital_twin_armigo/.venv/Scripts/python.exe -u scripts/vla/sort_preflight_checks.py --workers 6`
- **产物**：`F:/scratch/smolvla-sort-2026-12-02/starts/dev128/`、`F:/scratch/smolvla-sort-2026-12-02/preflight/preflight_report.json`
- **`dev128` 独立开发起点**：
  - 种子：`6200002–6200269`（按 2×2×2 分层每层 `16` 个、共 `128` 个平衡布局，与 `calib64` 及全部历史/封存套件零交集）
  - 上游持砖成功率：**`128/128`（`100.0%`）**，耗时 `384.7 s`
- **12 组预检结果（`all_gates_pass = true`）**：
  - **Check 3A（恢复与换指令输入差分，`n = 12`）**：**`12/12` 通过**；三相机（`top_rgb_v2`, `top_depth_v2`, `wrist`）在切换绿/粉指令后的 SHA-256 **12/12 完全一致**（最大像素差 `0`），`state` 最大绝对差 `0.0`，`state[31:34] == 0.0`、`carry` one-hot `state[28] == 1.0`、`state[34], state[36:38] == 0.0` 均为 `12/12`，仅语言指令不同。
  - **Check 3B（Armigo 20k @ `replan_interval = 10` 的 12 组 A/A 重复性）**：
    - 固定流噪声同观测开环确定性：最大动作差 **`0.0 rad`**（`12/12 ≤ 1e-4`）。
    - 固定流噪声闭环重复性（两次独立物理恢复）：结果一致 **`12/12`**，末端 TCP 偏差中位数/最大值 **`0.00 mm / 0.00 mm`**（全为同轨迹复现：`10` 组 `timeout @ 420`，`2` 组 `brick_lost @ 389/326`）。
    - 独立流噪声 A/A 重复性：结果一致 **`11/12`**（`10` 组同 `timeout`，`1` 组 `6200026` 一侧 `timeout`/一侧 `brick_lost`），TCP 散布中位数 `18.12 mm`、最大 `107.15 mm`。
  - **Check 3C（越界动作掩码与线上/线下状态对齐，`24` 条正向回合）**：**全部通过**；线上 `validate_predict_payload` 与离线 `encode_sort_state` 的 `state` 最大差 **`0.0`**，共 `4,887` 个训练样本（其中末端越界样本 `1,200` 个、`end_step` 范围内样本 `3,687` 个），`state[31:34]` 最大绝对值 **`0.0`**，受监督抓爪指令最大弧度 **`0.06 rad`**（严格锁定在闭合夹持，无松爪泄漏）。

---

## Step 4：脚本对照与三起点零更新闭环基线（`dev128`，`replan_interval = 10`）

统一从 `dev128` 的 `128` 个持砖起点（上游建立率 `128/128 = 100.0%`，`256` 条指令分支）评估，`v3` 输入契约（`state[31:34] == 0`），统一使用 `frozen_normalizer.json` 与同一盘上方交接监视器。

### 命令
- `scripted`：`E:/digital_twin_armigo/.venv/Scripts/python.exe -u scripts/vla/sort_eval.py --name scripted --arm-type scripted --workers 6 --out F:/scratch/smolvla-sort-2026-12-02/eval_zero/scripted`
- `zero_base`：`E:/digital_twin_armigo/.venv/Scripts/python.exe -u scripts/vla/sort_eval.py --name zero_base --arm-type policy --init-from lerobot/smolvla_base --normalizer F:/scratch/smolvla-sort-2026-12-02/frozen_normalizer.json --replicas 4 --out F:/scratch/smolvla-sort-2026-12-02/eval_zero/zero_base`
- `zero_junction`：`E:/digital_twin_armigo/.venv/Scripts/python.exe -u scripts/vla/sort_eval.py --name zero_junction --arm-type policy --init-from F:/scratch/smolvla-probe/init-hackjunction-sortdepth-best --normalizer F:/scratch/smolvla-sort-2026-12-02/frozen_normalizer.json --replicas 4 --out F:/scratch/smolvla-sort-2026-12-02/eval_zero/zero_junction`
- `zero_armigo20k`：`E:/digital_twin_armigo/.venv/Scripts/python.exe -u scripts/vla/sort_eval.py --name zero_armigo20k --arm-type policy --init-from F:/scratch/smolvla-probe/train-20k-warm/last --normalizer F:/scratch/smolvla-sort-2026-12-02/frozen_normalizer.json --replicas 4 --out F:/scratch/smolvla-sort-2026-12-02/eval_zero/zero_armigo20k`

### 汇总结果（`dev128`）

| 对照臂 | 双指令成功 (布局) | Wilson 95% CI | 系统双指令率 | 全分支成功 | 错盘 READY | 掉砖 | 碰撞 | 监视器拒判 | 超时 | 释放落入目标 | 交接耗时 P50 / P90 (s) | A/A 同指令一致 (n=32) | 推理次数 | 墙钟 (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **`scripted`** | **127/128 (99.22%)** | **[0.9571, 0.9986]** | **99.22%** | **255/256 (99.61%)** | 0/256 | 0/256 | 0/256 | 0/256 | 1/256 (0.39%) | 255/256 (99.61%) | 6.73 / 8.16 | — | 0 | 276.2 |
| `zero_base` | 0/128 (0.00%) | [0.0000, 0.0291] | 0.00% | 0/256 (0.00%) | 0/256 | 251/256 (98.05%) | 197/256 (76.95%) | 2/256 (`outside_plate`) | 3/256 (1.17%) | 0/256 | — | 成功 32/32 / 结果 32/32 (TCP 中位差 113.86 mm) | 3,850 | 1,141.6 |
| `zero_junction` | 0/128 (0.00%) | [0.0000, 0.0291] | 0.00% | 0/256 (0.00%) | 0/256 | 221/256 (86.33%) | 0/256 (0.00%) | 35/256 (`outside_plate`:29, `grip_lost`:6) | 0/256 | 0/256 | — | 成功 32/32 / 结果 19/32 (TCP 中位差 59.47 mm) | 4,595 | 1,088.7 |
| `zero_armigo20k` | 0/128 (0.00%) | [0.0000, 0.0291] | 0.00% | 0/256 (0.00%) | 0/256 | 15/256 (5.86%) | 0/256 (0.00%) | 1/256 (`outside_plate`) | 240/256 (93.75%) | 0/256 | — | 成功 32/32 / 结果 28/32 (TCP 中位差 13.36 mm) | 10,657 | 2,135.0 |

### 按盘色与近/远盘分层（`256` 分支）

| 对照臂 | `near_green` (64) | `near_pink` (64) | `far_green` (64) | `far_pink` (64) | 主要失败特征 |
| --- | --- | --- | --- | --- | --- |
| `scripted` | 64/64 | 64/64 | 63/64 (1 超时) | 64/64 | 仅 1 次 `far_green` 超过 420 帧预算，零碰撞/零掉砖 |
| `zero_base` | 0/64 (掉 63, 撞 49, 超 1) | 0/64 (掉 62, 撞 49, 拒 1, 超 1) | 0/64 (掉 62, 撞 50, 拒 1, 超 1) | 0/64 (掉 64, 撞 49) | 未经 Armigo 微调的底座随机摆臂并撞台/掉砖 |
| `zero_junction` | 0/64 (掉 52, 拒 12) | 0/64 (掉 58, 拒 6) | 0/64 (掉 54, 拒 10) | 0/64 (掉 57, 拒 7) | 随机初始化的结束头过早误触或动作失稳掉砖，零碰撞 |
| `zero_armigo20k` | 0/64 (掉 1, 拒 1, 超 62) | 0/64 (掉 4, 超 60) | 0/64 (掉 4, 超 60) | 0/64 (掉 6, 超 58) | 维持夹持不碰撞，但在 `state[31:34]=0` 与新终点下 93.75% 超时悬停 |

---

## Step 5：开环首块分开率诊断（零更新起点，`dev128`）

在同一第 0 帧持砖观测（`state[31:34] == 0`）与相同初始流噪声下分别查询绿/粉两条相反指令，评估预测动作块第 50 帧末端（`k=50`）与第 10 帧重规划点（`k=10`）是否向各自目标盘水平分离（`≥ 5 mm` 且投影严格偏向对应目标盘）。同时对前 12 个布局做同噪声同指令 A/A 对照以验证开环确定性。

### 命令
- `E:/digital_twin_armigo/.venv/Scripts/python.exe -u scripts/vla/sort_openloop_diag.py --name zero_base --init-from lerobot/smolvla_base --normalizer F:/scratch/smolvla-sort-2026-12-02/frozen_normalizer.json --out F:/scratch/smolvla-sort-2026-12-02/openloop_zero/zero_base.json`
- `E:/digital_twin_armigo/.venv/Scripts/python.exe -u scripts/vla/sort_openloop_diag.py --name zero_junction --init-from F:/scratch/smolvla-probe/init-hackjunction-sortdepth-best --normalizer F:/scratch/smolvla-sort-2026-12-02/frozen_normalizer.json --out F:/scratch/smolvla-sort-2026-12-02/openloop_zero/zero_junction.json`
- `E:/digital_twin_armigo/.venv/Scripts/python.exe -u scripts/vla/sort_openloop_diag.py --name zero_armigo20k --init-from F:/scratch/smolvla-probe/train-20k-warm/last --normalizer F:/scratch/smolvla-sort-2026-12-02/frozen_normalizer.json --out F:/scratch/smolvla-sort-2026-12-02/openloop_zero/zero_armigo20k.json`

### 诊断结果（`dev128`）

| 起点 | `k=50` 分开率 | `k=50` Wilson 95% CI | `k=50` 末端间距 Med / Mean (mm) | `k=10` 分开率 | `k=10` Wilson 95% CI | `k=10` 间距 Med (mm) | 动作块最大差 Med (rad) | A/A 对照最大差 (rad) | 近盘=`green` (`k=50`) | 近盘=`pink` (`k=50`) | 墙钟 (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `zero_base` | 0/128 (0.00%) | [0.0000, 0.0291] | 15.16 / 19.04 | 2/128 (1.56%) | [0.0043, 0.0552] | 7.25 | 0.24076 | 0.0 | 0/64 (0.00%) | 0/64 (0.00%) | 643.0 |
| `zero_junction` | 2/128 (1.56%) | [0.0043, 0.0552] | 7.09 / 7.93 | 0/128 (0.00%) | [0.0000, 0.0291] | 5.37 | 0.06015 | 0.0 | 2/64 (3.12%) | 0/64 (0.00%) | 637.5 |
| `zero_armigo20k` | 1/128 (0.78%) | [0.0014, 0.0429] | 5.63 / 6.52 | 0/128 (0.00%) | [0.0000, 0.0291] | 1.69 | 0.03709 | 0.0 | 0/64 (0.00%) | 1/64 (1.56%) | 638.6 |

- **结论**：三个起点在零更新且 `state[31:34]=0` 时均几乎不响应盘色文字指令（`k=50` 分开率 `0.00%–1.56%`，`k=10` `0.00%–1.56%`），固定流噪声 A/A 对照差全为 `0.0 rad`。后续需观察 BC 训练后开环分开率能否相对各自零更新基线显著提升（课程 §4 止损对照依据）。

---

## Step 6：小预算 BC 三起点筛选（128 布局 / 256 条正向示范）

### 6.1 `train128` 训练集采集与归一化差异

- **命令**：`E:/digital_twin_armigo/.venv/Scripts/python.exe -u scripts/vla/sort_collect_bc.py --workers 6`
- **产物**：`F:/scratch/smolvla-sort-2026-12-02/datasets/train128/`（与 `F:/scratch/smolvla-sort-2026-12-02/starts/train128/`）
- **采集统计**：
  - 种子起点 `6300001+`（与 `calib64`、`dev128` 及历史/封存套件严格零交集），共申请 `128` 个分层布局：上游持砖 **`128/128`（`100.0%`）**，绿盘与粉盘双分支均达标 **`128/128`**（`0` 拒绝、`0` 碰撞、`0` 掉砖、`0` 错盘），共写入 **`128` 布局 / `256` 条正向 FFV1 回合**（每层 `16` 布局），总墙钟耗时 **`1,743.1 s`（`29.1 min`）**。
  - **样本与掩码核验**：共 **`51,966`** 帧训练样本（其中跨越末端交接边界样本 `12,800` 个、`end_step` 视野内完整样本 `39,166` 个）；`state[31:34]` 最大绝对值 **`0.0`**，受监督抓爪动作最大弧度 **`0.06 rad`**，`verify_masks()` 通过。
- **冻结归一化器与新输入分布差异记录（仍按设计严格共用 `frozen_normalizer.json`）**：
  - `state[31:34]`（目标碗 one-hot）：旧归一化均值 `[0.7724, 0.0750, 0.1526]` vs 本轮新输入 **`[0.0, 0.0, 0.0]`**。
  - `action[5]`（抓爪指令）：旧全流程均值 `0.4677 rad` vs 本轮持砖搬运截断均值 **`0.0600 rad`**（标准差 `0.0`）。
  - `action[0:5]`（机械臂 5 轴均值）：旧 `frozen` `[0.0105, -0.2047, 0.2554, 0.8377, 0.0225]` vs 本轮 `train128` **`[-0.0488, 0.0071, -0.1503, 1.5509, -0.0077]`**；`std`：旧 `[0.4965, 0.5298, 0.5070, 0.9130, 0.7237]` vs 新 **`[0.7285, 0.1765, 0.2920, 0.0658, 0.3286]`**（`armigo20k` 已有部分适应旧统计，而三个起点统一使用该已冻结 Arc-rad 归一化器以公平比较并保持兼容）。

### 6.2 小预算 BC 三起点训练（2,000 步 × 3，总计 49.00 GPU 分钟）

统一在 `E:/il/lerobot-cuda/Scripts/python.exe`（`RTX 5090 32 GiB`）下使用同一批冻结超参数：冻结 VLM、训练动作专家 / `state_proj` / `end_head`，批大小 `32`，随机种子与批顺序种子 `20261202`，`lr = 1e-4`、`end_head_lr = 1e-4`，余弦学习率 + `100` 步预热，`lambda_done = 0.1`，对分叉后前 2 个动作块（`segment_frame < 20`）动作损失权重 `×2`，严格共用 `frozen_normalizer.json`。

#### 20 步冒烟检验
- **命令**：`$env:PYTHONPATH='src'; E:/il/lerobot-cuda/Scripts/python.exe -u scripts/vla/sort_bc_train.py --dataset F:/scratch/smolvla-sort-2026-12-02/datasets/train128 --normalizer F:/scratch/smolvla-sort-2026-12-02/frozen_normalizer.json --init-from lerobot/smolvla_base --out F:/scratch/smolvla-sort-2026-12-02/bc/_smoke --smoke-steps 20 --batch-size 32 --num-workers 6 --log-every 5`
- **结果**：第 1 步含 `DataLoader` 进程启动与首帧解码预热 `50.7 s`，第 2–20 步稳态速度 **`0.358 s/步`**，总损失 `6.7224 → 0.9832`，峰值分配显存 `10.11 GiB`（预留 `12.79 GiB`），无 OOM 或 NaN。

#### 三起点 2,000 步训练命令与指标
- `bc_base`：`$env:PYTHONPATH='src'; E:/il/lerobot-cuda/Scripts/python.exe -u scripts/vla/sort_bc_train.py --dataset F:/scratch/smolvla-sort-2026-12-02/datasets/train128 --normalizer F:/scratch/smolvla-sort-2026-12-02/frozen_normalizer.json --init-from lerobot/smolvla_base --out F:/scratch/smolvla-sort-2026-12-02/bc/bc_base --steps 2000 --batch-size 32 --num-workers 6 --save-every 1000 --log-every 100 --seed 20261202`
- `bc_junction`：将 `--init-from` 替换为 `F:/scratch/smolvla-probe/init-hackjunction-sortdepth-best`，输出至 `F:/scratch/smolvla-sort-2026-12-02/bc/bc_junction`
- `bc_armigo20k`：将 `--init-from` 替换为 `F:/scratch/smolvla-probe/train-20k-warm/last`，输出至 `F:/scratch/smolvla-sort-2026-12-02/bc/bc_armigo20k`

| 起点 | 训练步数 | 墙钟耗时 (s / GPU min) | 均步耗时 (s/step) | 峰值显存 (Alloc / Reserved GiB) | Step 1 `l_act` / `l_done` | Step 1000 `l_act` / `l_done` | Step 2000 `loss` | Step 2000 `l_act` (`early` / `late`) | Step 2000 `l_done` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `bc_base` | 2,000 | 984.78 s (**16.41 m**) | 0.4924 | 10.11 / 12.79 | 6.1587 / 5.6378 | 0.2330 / 3.2176 | 0.5419 | 0.1397 (`0.1503` / `0.1381`) | 4.0221 |
| `bc_junction` | 2,000 | 978.40 s (**16.31 m**) | 0.4892 | 10.11 / 12.79 | 5.5682 / 5.6393 | 0.2360 / 3.0765 | 0.5608 | 0.1639 (`0.2148` / `0.1563`) | 3.9689 |
| `bc_armigo20k` | 2,000 | 976.95 s (**16.28 m**) | 0.4885 | 10.11 / 12.79 | 0.5828 / 9.7742 | 0.1454 / 2.3662 | 0.4270 | 0.1117 (`0.1295` / `0.1091`) | 3.1531 |
| **合计** | **6,000** | **2,940.13 s (49.00 m)** | — | **10.11 GiB** | — | — | — | — | — |

> 三支 BC 训练总 GPU 耗时为 **`49.00 分钟`**，低于设计上限 **`1 GPU 小时（60 分钟）`**。

---

### 6.3 训练后开环/闭环评测、配对 Bootstrap 筛选与 OOD 检查

#### 1. 训练后开环首块分开率（`dev128`）
- **命令**：`E:/digital_twin_armigo/.venv/Scripts/python.exe -u scripts/vla/sort_openloop_diag.py --name <arm> --ckpt F:/scratch/smolvla-sort-2026-12-02/bc/<arm>/last --out F:/scratch/smolvla-sort-2026-12-02/openloop_bc/<arm>.json`

| 候选 | `k=50` 分开率 | `k=50` Wilson 95% CI | 较零更新 `k=50` 差值 [95% Bootstrap CI] | `k=50` 间距 Med / Mean (mm) | `k=10` 分开率 [Wilson 95%] | A/A 对照最大差 (rad) | 近盘=`green` / 近盘=`pink` (`k=50`) | 墙钟 (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **`bc_base`** | **35/128 (27.34%)** | **[0.2037, 0.3564]** | **+27.34 pp [+19.53, +35.16 pp]** | **24.23 / 48.73** | **15/128 (11.72%)** [0.0723, 0.1844] | **0.0** | 9/64 (14.06%) / 26/64 (40.62%) | 694.0 |
| `bc_junction` | 1/128 (0.78%) | [0.0014, 0.0429] | -0.78 pp [-3.91, +1.56 pp] | 5.16 / 7.80 | 0/128 (0.00%) [0.0000, 0.0291] | 0.0 | 0/64 (0.00%) / 1/64 (1.56%) | 640.2 |
| `bc_armigo20k` | 10/128 (7.81%) | [0.0430, 0.1378] | +7.03 pp [+3.12, +11.72 pp] | 6.01 / 16.17 | 4/128 (3.12%) [0.0122, 0.0776] | 0.0 | 2/64 (3.12%) / 8/64 (12.50%) | 639.3 |

- 开环配对比较（10,000 次重采样，seed `20261202`）：`bc_armigo20k - bc_base = -19.53 pp [-28.13, -11.72 pp]`；`bc_junction - bc_base = -26.56 pp [-34.38, -19.53 pp]`。**`bc_base` 的首块语言分开能力显著优于两支热启动**。

#### 2. 训练后 `dev128` 闭环评测（`replan_interval = 10`）
- **命令**：`E:/digital_twin_armigo/.venv/Scripts/python.exe -u scripts/vla/sort_eval.py --name <arm> --arm-type policy --ckpt F:/scratch/smolvla-sort-2026-12-02/bc/<arm>/last --replicas 4 --out F:/scratch/smolvla-sort-2026-12-02/eval_bc/<arm>`

| 候选 | 双指令成功 | 错盘 READY | 掉砖 (256 分支) | 碰撞 | 超时 | READY 拒判总数 | 拒判原因拆解 | A/A 同指令一致 (n=32) | 推理次数 | 墙钟 (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **`bc_base`** | 0/128 (0.00%) | 0/256 | **24/256 (9.38%)** | **0/256** | **0/256** | 232/256 | `height_out_of_range`:167, `moving`:30, `outside_plate`:29, `unsettled<5`:5, `grip_lost`:1 | 成功 32/32 / 结果 21/32 (`65.62%`, TCP 散度中位 21.58 mm) | 5,588 | 1,276.4 |
| `bc_junction` | 0/128 (0.00%) | 0/256 | 43/256 (16.80%) | 0/256 | 0/256 | 213/256 | `height_out_of_range`:119, `moving`:72, `outside_plate`:16, `unsettled<5`:5, `grip_lost`:1 | 成功 32/32 / 结果 14/32 (`43.75%`, TCP 散度中位 32.77 mm) | 5,772 | 1,303.7 |
| `bc_armigo20k` | 0/128 (0.00%) | 0/256 | 37/256 (14.45%) | 0/256 | 0/256 | 219/256 | `moving`:99, `height_out_of_range`:88, `unsettled<5`:24, `outside_plate`:6, `grip_lost`:2 | 成功 32/32 / 结果 13/32 (`40.62%`, TCP 散度中位 27.59 mm) | 5,800 | 1,299.8 |

##### 按盘色与近/远盘分层 + 拒判时刻离线真值诊断

| 候选 | `near_green` (64) | `near_pink` (64) | `far_green` (64) | `far_pink` (64) | READY 时真值到达目标盘（双指令完整 / 绿 / 粉 / 近 / 远） | READY 时真值净空 Q25 / Med / Q75 (mm) | READY 时真值水平速度 Med (mm/s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **`bc_base`** | 掉 7 / 拒 57 | 掉 4 / 拒 60 | 掉 8 / 拒 56 | 掉 5 / 拒 59 | **31/128 (24.22%)** / 69/128 / 70/128 / 95/128 / 44/128 | **16.17 / 20.40 / 24.63** | 69.12 |
| `bc_junction` | 掉 15 / 拒 49 | 掉 8 / 拒 56 | 掉 8 / 拒 56 | 掉 12 / 拒 52 | 9/128 (7.03%) / 55/128 / 49/128 / 80/128 / 24/128 | 9.35 / 14.94 / 19.72 | 62.09 |
| `bc_armigo20k` | 掉 15 / 拒 49 | 掉 7 / 拒 57 | 掉 7 / 拒 57 | 掉 8 / 拒 56 | 18/128 (14.06%) / 53/128 / 63/128 / 78/128 / 38/128 | 7.50 / 9.89 / 12.85 | 36.66 |

> **闭环 `0/128` 根因清晰**：
> 1. 仅 2,000 步 / 128 布局训练后，`bc_base` 已几乎消除物理掉砖（`98.05% → 9.38%`）与碰撞（`76.95% → 0.00%`），并无颜色偏置地使 `139/256`（`54.3%`）分支、**`31/128`（`24.22%`）完整布局**在首次触发 `READY` 时物理位于正确目标盘投影内（显著高于 `bc_armigo20k` `18/128` 和 `bc_junction` `9/128`）；而 `bc_armigo20k` 受旧 v2 `"lower it into the bowl"` 先验残留影响，READY 时真值净空中位低至 `9.89 mm`（偏离交接靶高 `20 mm`）。
> 2. 当前阻断首试通过的是**末段高度/刹停精度与过早触发交接**：`end_head` 验证尾端 `l_done` 仍为 `3.15–4.02`，导致策略在中高速度（中位 `36.7–69.1 mm/s > 20 mm/s` 上限）或高度未稳入 `20 ± 3 mm` 估算窗口（真实抓持下垂偏置使估算偏高约 `3.8 mm`，当真值在 `20.4 mm` 时估算已达 `~24.2 mm > 23 mm`）时提前报 `READY`（中位触发帧 `218–224`），从而被监视器 `height_out_of_range` / `moving` 一次拒判即终止。

#### 3. 配对 Bootstrap 95% CI 筛选对比（`n = 128` 布局，10,000 次重采样，seed `20261202`）
产物文件：`F:/scratch/smolvla-sort-2026-12-02/eval_bc/screening_comparison.json`

| 对比项 | 指标 | 率 A vs 率 B | 配对均值差 | 95% Bootstrap CI | 结论 |
| --- | --- | --- | --- | --- | --- |
| `bc_armigo20k - bc_base` | 闭环双指令成功 | 0.00% vs 0.00% | 0.00 pp | [0.00, 0.00 pp] | 无差异（含零 → §4 取 `base`） |
| `bc_junction - bc_base` | 闭环双指令成功 | 0.00% vs 0.00% | 0.00 pp | [0.00, 0.00 pp] | 无差异（含零 → §4 取 `base`） |
| `bc_base - scripted` | 闭环双指令成功 | 0.00% vs 99.22% | **-99.22 pp** | [-100.00, -97.66 pp] | 显著低于脚本对照 |
| `bc_armigo20k - bc_base` | 分支掉砖率 | 14.45% vs 9.38% | +5.08 pp | [-0.78, +10.94 pp] | `bc_base` 更低 |
| `bc_junction - bc_base` | 分支掉砖率 | 16.80% vs 9.38% | **+7.42 pp** | [+2.34, +12.89 pp] | **`bc_base` 显著更低** |
| `bc_base - zero_base` | 分支掉砖率 | 9.38% vs 98.05% | **-88.67 pp** | [-92.97, -83.98 pp] | 显著降掉砖 |
| `bc_base - zero_base` | 开环 `k=50` 分开率 | 27.34% vs 0.00% | **+27.34 pp** | [+19.53, +35.16 pp] | **显著高于零更新** |
| `bc_armigo20k - bc_base` | 开环 `k=50` 分开率 | 7.81% vs 27.34% | **-19.53 pp** | [-28.13, -11.72 pp] | **`bc_base` 显著更高** |
| `bc_junction - bc_base` | 开环 `k=50` 分开率 | 0.78% vs 27.34% | **-26.56 pp** | [-34.38, -19.53 pp] | **`bc_base` 显著更高** |

#### 4. 未见措辞 OOD 检验（`bc_base`，`32` 布局 / `64` 分支）
- **命令**：`E:/digital_twin_armigo/.venv/Scripts/python.exe -u scripts/vla/sort_eval.py --name bc_base_ood --arm-type policy --ckpt F:/scratch/smolvla-sort-2026-12-02/bc/bc_base/last --ood --max-layouts 32 --aa-repeat-n 0 --replicas 4 --out F:/scratch/smolvla-sort-2026-12-02/eval_bc_ood/bc_base`
- **结果**（`wall_s = 371.2 s`，`1,371` 次推理）：双指令成功 `0/32 (0.00%)`，掉砖 `3/64 (4.69%)`，碰撞 `1/64 (1.56%)`，拒判 `61/64`（`outside_plate`: **31**、`height_out_of_range`: 27、`moving`: 2、`unsettled<5`: 1）。在与这 32 个相同索引布局（按 8 分层每 4 个抽样、`near_plate="green"` 子集）的原措辞对比中：原措辞在 READY 时刻到达正确盘 **`28/64`（`43.75%`，双盘 `3/32`，`outside = 14/64`）**，未见改写措辞降至 **`13/64`（`20.31%`，双盘 `1/32`，`outside = 37/64`）**——说明单模板 2,000 步对句式改写尚敏感。

---

## 预算与止损总账（Batch 1）

| 预算项目 | 实测总耗 | 设计上限 | 状态 |
| --- | --- | --- | --- |
| 交接校准 + `dev128` + `train128` 采集总墙钟 | `187.5 + 311.9 + 384.7 + 1,743.1 ≈ 2,627.2 s`（**0.73 小时**） | ≤ 1 天墙钟 | 通过 |
| 三起点 BC 训练 GPU 时间（含 20 步冒烟） | 训练 **`49.00 GPU 分钟`**（`+ 0.96 m` 冒烟 = `49.96 m`） | ≤ 1 GPU 小时 | 通过 |
| 闭环 / 开环全套诊断墙钟（不在 BC GPU 预算内） | 闭环 8 轮 `9,619 s` + 开环 6 轮 `3,893 s` ≈ `3.75 小时` | — | 已记录 |
| GRPO / PPO / 原有权重与旧评测 | **未触碰** | 禁止触碰 | 合规 |

### Batch 1 总结与待确认决策点
1. **三起点筛选结果**：按第 4 节约定规则，三起点 `dev128` 闭环双指令成功率配对差异 95% 区间均包含零（均 `0/128`），先比错盘（均 `0/256`）再比掉砖（`bc_base` `9.38%` 最低，且显著优于 `bc_junction` `16.80%`），且开环首块分开率 `bc_base`（`27.34%` vs 零更新 `+27.34 pp`）显著高于 `bc_armigo20k`（`7.81%`）与 `bc_junction`（`0.78%`），READY 时物理到达正确目标盘率也最高（`31/128` vs `18/128` vs `9/128`）。**明确选定 `base`（`lerobot/smolvla_base`）为下一阶段唯一起点**。
2. **闭环 `0/128` 与下一步确认事项**：
   - 虽然 `bc_base` 开环分开率相对零更新显著上升（`0/128 → 35/128`）、碰撞清零、掉砖骤降至 `9.38%`，但 2,000 步 / 128 布局的闭环双指令成功仍为 `0/128`（远低于脚本对照 `99.22%` 与 §4 门槛），主要因为：① `end_head` `l_done = 4.02` 尚未收敛而在盘上方运动中 / 高度偏高时提前报 `READY`；② `train128` 仅 128 布局 / 2k 步且受抓持估计偏高 `~3.8 mm` 与真实净空方差影响，20 ± 3 mm 窗口过紧；③ 远盘到达率（`44/128`）仍明显落后于近盘（`95/128`）。
   - **按指令已停止在 Batch 1 终点等待确认**。请确认下一步方案：
     - **选项 A（按原第 4 节课程继续）**：锁定 `base`，先扩增至 `512` 布局并训练至 `10k` 步（建议同时检查是否提高 `lambda_done` 或修正/复核 `20 mm` 估计偏移），观察 `end_head` 与远盘收敛情况后再测 `dev128`；
     - **选项 B（先诊断并微调交接/末端训练细节再扩至 512）**：针对本轮暴露的 `height_out_of_range = 167` 与 `l_done = 4.02`，先做小步消融（如 `end_head` 仅在教师真正持稳帧监督并降噪、或校准估算净空补偿偏移 `~4 mm` 使估算与真值同心），再扩至 `512` 布局 / `10k` 步。

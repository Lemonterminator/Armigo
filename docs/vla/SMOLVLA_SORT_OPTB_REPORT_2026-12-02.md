# SmolVLA 指令分拣课程 — Option B 修订版实验报告（2026-12-02）

依据 [SMOLVLA_SORT_BATCH1_REPORT_2026-12-02.md](file:///E:/digital_twin_armigo/docs/vla/SMOLVLA_SORT_BATCH1_REPORT_2026-12-02.md) 第 224–225 节“选项 B 修订版”执行全部三项任务，全程遵守冻结边界：**不进 DAgger，不触碰 GRPO/PPO，不在 `train512` 上训练**，不改动原有权重（`F:/scratch/smolvla-probe/*`、`lerobot/smolvla_base` 缓存）、不改动 Batch-1 产物（`bc/bc_base`、`protocol_frozen.json`）及旧套件与旧评测脚本（[models.py](file:///E:/digital_twin_armigo/src/digital_twin_armigo/vla/models.py)、[contract.py](file:///E:/digital_twin_armigo/src/digital_twin_armigo/vla/contract.py)、[dataset.py](file:///E:/digital_twin_armigo/src/digital_twin_armigo/vla/dataset.py) 均未修改）。

- **Git 基线提交号**：`d70aaeaa777ad5d87c0c5d9760ddf6aa25f8ae7f`（工作区增量扩展隔离模块与脚本，见附录文件清单）
- **仿真环境**：`E:/digital_twin_armigo/.venv/Scripts/python.exe`（`mujoco 4.0.1`）
- **训练/推理环境**：`E:/il/lerobot-cuda/Scripts/python.exe`（`torch 2.11.0+cu130`, `NVIDIA GeForce RTX 5090` 32 GiB）
- **核心产物目录**：`F:/scratch/smolvla-sort-2026-12-02/`

---

## 执行摘要（TL;DR）

1. **① `end_head` 诊断、修复与单测验证**：
   - Batch-1 `l_done = 4.0221` 并非“未学到”（实际熵仅 `1.11–1.38 < ln 52 = 3.951`，`class 51` 准确率 `98.1%–100%`），而是两个工程缺陷共同造成：**15:1** 逆频率加权把稀疏的 `1..50` 类放大到 `3.372`、把 `class 51` 压到 `0.2248` 并导致加权交叉熵暴涨且产生 `-1.62 ~ -4.93` 帧提前抢停偏置；同时旧数据采集在进入首个 `READY` 帧前截断，使 `class 0` 样本数为 `0`。
   - 已在 [sort_dataset.py](file:///E:/digital_twin_armigo/src/digital_twin_armigo/vla/sort_dataset.py)、[sort_carry.py](file:///E:/digital_twin_armigo/src/digital_twin_armigo/vla/sort_carry.py) 与 [sort_bc_train.py](file:///E:/digital_twin_armigo/scripts/vla/sort_bc_train.py) 中改为 `group_balanced` 类权重（`max_weight=3.0` → `0..50` 权重 `2.0099`、`class 51` 权重 `0.6700`）、仅在 `0..H` 内平滑的截断高斯序数交叉熵（`sigma=1.5`，`H+1` 保持尖锐）、增加 `l_done_unw / end_acc_51 / end_false_early / end_in_recall / end_mae_in` 无偏指标与可选终帧 `cvl=0` 采样，并通过 [test_vla_sort_carry.py](file:///E:/digital_twin_armigo/tests/test_vla_sort_carry.py) 全部 4 项单元测试。
2. **② 交接窗口 `protocol_v2` 校准与零训练重评**：
   - 冻结 `clearance_bias_m = 0.0038`（`3.8 mm`）、校正后窗口 **`[14.0, 35.0] mm`**（对应原始估算 `[17.8, 38.8] mm`）至 [protocol_v2.json](file:///F:/scratch/smolvla-sort-2026-12-02/protocol_v2.json)。教师在 `calib64` 上跨越 `18.5 / 23.8 / 37.0 mm` 三档靶高均取得 **`64/64` 双盘 READY、`64/64` 双盘落稳、0 碰撞、0 拒判**。
   - 用新监视器对原封不动的 Batch-1 `bc_base` (2k) 做零训练重评：高侧/估算偏移误杀的 `height_out_of_range` 从 **`167 → 22`**，真实瓶颈完整暴露为 **运动中抢停**（`moving = 171`）与 **盘外误触**（`outside_plate = 30`），`dual_success = 0/128`。
3. **③ `bc_base_10k`（同 `train128` 10k 步）与 `train128` vs `dev128` 对比 + `train512` 采集完成**：
   - **语义分离与盘色泛化大幅突破，且未见显著过拟合**：
     - **开环首块分开率（`k=50`）**：`dev128` 从 `bc_base` (2k) 的 `35/128 (27.34%)` 跃升至 **`117/128 (91.41%)`**（`95% Wilson CI [85.27%, 95.13%]`，配对提升 **`+64.06 pp [95% CI +55.47, +72.66 pp]`**），与训练集 `train128` 的 `116/128 (90.62%)` 基本持平；`k=10` 也由 `11.72% → 89.84%`（`dev128`）。
     - **闭环 `READY` 触发时真值到达正确目标盘率**：`dev128` 由 `141/256 (55.08%)` 升至 **`196/256 (76.56%)`**（配对提升 **`+21.48 pp [95% CI +14.45, +28.12 pp]`**，`outside_plate` 从 `30` 降至 **`1`**，错盘 `wrong_plate_ready = 0`，碰撞 `0`）；训练集 `train128` 为 `211/256 (82.42%)`（泛化差仅 `5.86 pp`）。
   - **闭环通过率仍为 `0/128`，但原因较 Batch-1 发生结构性反转**：
     - `bc_base_10k` 受 `train128` 旧教师（原始 `20 mm` ≈ 真值 `~16 mm`）高度偏低影响，加上策略下落偏置，READY 时真值净空中位降至 **`9.94–10.09 mm`**，导致全部 `height_out_of_range` 拒判从 Batch-1 的偏高（`155 高 / 12 低`）完全反转为 **100% 偏低（`0 高 / 77 低` on `dev128`，`0 高 / 90 低` on `train128`）**；同时 `dev128` `end_head` 仍早报 `-3.32` 帧导致 `moving = 104`（速度中位 `42.81 mm/s > 20 mm/s`），以及远盘掉砖升至 `28.91%`（近盘 `15.62%`）。
   - **后台 `train512`（按新协议 `teacher_height=23.8 mm` + 终帧 `cvl=0`）已采集并校验完毕**（`512` 布局 / `1,024` 回合 / `208,629` 样本，`verify_masks pass=True`，与 `dev128`/`calib64` 零重叠）。按指令已停下等待确认。

---

## ① `end_head` 标签与损失排查、修复与单元测试证明

### 1.1 根因审计（对比原 `bc/bc_base/last` @ 2k 步）

对 Batch-1 训练日志与权重 [bc_base/last](file:///F:/scratch/smolvla-sort-2026-12-02/bc/bc_base/last) 做只读诊断，并与修后同起点 10k 权重 [bc_base_10k/last](file:///F:/scratch/smolvla-sort-2026-12-02/bc_v2/bc_base_10k/last) 在同批回合上按完全一致的预处理对齐复测：

| 诊断对象 & 模型 | 权重模式 | 未加权 NLL (`unw_nll`) | 预测熵 (`ln 52=3.951`) | `inv15` CE | `gb_ordinal` CE | `class 51` 准确率 | 域外误报 `false_early` | 域内召回 `in_recall` | 域内 MAE (帧) | `±5` 帧命中 | 域内有符号误差 | 最后10帧均值 (Pred / Tgt) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `train128` ep0–1 (`n=372`) — `bc_base` (2k) | 旧 `inverse_freq(15)` | 0.9561 | 1.3805 | 2.6489 | 1.8303 | 1.0000 | 0.0000 | 0.9200 | 4.08 | 0.7700 | -1.62 | 3.15 / 5.50 |
| **`train128` ep0–1 (`n=372`) — `bc_base_10k`** | **新 `group_balanced(3)`** | **0.5869** | **0.7643** | 1.7179 | **1.2298** | 0.9963 | 0.0037 | **0.9800** | **1.49** | **0.9200** | **-0.35** | **5.10 / 5.50** |
| `dev_mini` ep0–1 (`n=418`) — `bc_base` (2k) | 旧 `inverse_freq(15)` | 0.8428 | 1.1097 | 2.5827 | 1.6238 | 0.9811 | 0.0189 | 1.0000 | 5.17 | 0.6000 | -4.93 | 4.00 / 5.50 |
| **`dev_mini` ep0–1 (`n=418`) — `bc_base_10k`** | **新 `group_balanced(3)`** | **0.6994** | **0.6285** | 2.1591 | **1.3752** | 0.9717 | 0.0283 | **1.0000** | **3.36** | **0.8600** | **-3.32** | **4.05 / 5.50** |

> 关键发现：`train128` 上原始类别权重的真实比值为 `cw_inv[1..50] = 3.372` vs `cw_inv[51] = 0.2248`（**15.0:1 极端倾斜**，且因未采样终帧导致 `cw_inv[0] = 0.2248`），把占比约 24.6% 的 `1..50` 单帧稀疏目标损失放大到总表观 `l_done` 的主导项；经组平衡（`cw_gb[0..50] = 2.0099` vs `cw_gb[51] = 0.6700`，**3.0:1**）+ 截断高斯序数平滑 + 10k 步训练后，训练集域内 MAE 从 `4.08 → 1.49` 帧（`±5` 帧命中 `77% → 92%`，最后 10 帧均值精确贴合至 `5.10 vs 5.50`），`dev_mini` 域内 MAE 也由 `5.17 → 3.36` 帧（`±5` 帧命中 `60% → 86%`），但开发集仍有 **`-3.32` 帧**的早报倾向。

### 1.2 代码改动与标签对齐逻辑
- [sort_dataset.py](file:///E:/digital_twin_armigo/src/digital_twin_armigo/vla/sort_dataset.py)：
  - 统一用 `cvl = ready_frame - t` 对齐运行时停机语义（`t + end_target == ready_frame` 精确对应第一帧稳态 READY；当 `record_terminal_zero_frame=True` 时支持 `cvl == 0` 写入全 `False` 动作掩码与 `end_target == 0` 样本）。
  - `end_step_class_weights` 默认改为 `mode="group_balanced", max_weight=3.0`。
  - 新增 `compute_ordinal_end_step_loss(..., sigma=1.5)`（在 `0..H` 内截断高斯平滑，`H+1` 保持尖锐独热）与 `compute_end_head_diagnostics(...)`。
- [sort_carry.py](file:///E:/digital_twin_armigo/src/digital_twin_armigo/vla/sort_carry.py)：新增 `record_terminal_zero_frame`、`monitor_target_height_m` 与交接监视器偏置/不对称容差参数，日志新增 `clearance_corr_m`。
- [sort_bc_train.py](file:///E:/digital_twin_armigo/scripts/vla/sort_bc_train.py)：接入 `--end-weight-mode`、`--end-max-weight`、`--end-label-sigma` 与无偏诊断日志。

### 1.3 单元测试证明（2026-12-02 终版代码上实测重跑通过）
- 测试文件：[tests/test_vla_sort_carry.py](file:///E:/digital_twin_armigo/tests/test_vla_sort_carry.py)
  1. `test_end_step_alignment_and_action_masks`：校验 `include_terminal_zero in {False, True}` 两种采集形态下的 `verify_masks()`、`state[31:34]==0`、`state[28]==1.0`、越界帧零泄漏及每条样本逐帧模拟运行时停机条件 `t + k_hat == ready_frame`。
  2. `test_group_balanced_weights_eliminate_inverse_freq_skew`：证明 `group_balanced(max_weight=3.0)` 消除 `>10x` 倾斜，保持 `mean_weight=1.0` 且 `0..50` 等权、`w[1]/w[51] ≤ 3.05`。
  3. `test_ordinal_end_step_loss_and_end_head_grad`：验证 `sigma=0` 精确退化为 `F.cross_entropy`、序数单调性（邻类损失更低）、`H+1` 无泄漏至 `0..H`，以及 `EndStepHead` 小批量反传收敛（`l_done_unw < 1.2 < ln 12`、`end_acc_51 = 1.0`、`end_mae_in = 0.0`）。
  4. `test_calibrated_handoff_monitor_bias_and_asymmetric_window`：验证 `AbovePlateHandoffMonitor` 减去 `0.0038 m` 偏置后，`[14, 35] mm` 窗口接收 `30.0 mm` 并按 `height_out_of_range` 拒判 `12.2 mm` 与 `36.2 mm`。
- **实测命令与结果**：
  - `E:/digital_twin_armigo/.venv/Scripts/python.exe -m pytest tests/test_vla_sort_carry.py -v` → `1 passed, 3 skipped`（`.venv` 无 `torch` 属预期跳过）。
  - `$env:PYTHONPATH='src'; E:/il/lerobot-cuda/Scripts/python.exe tests/test_vla_sort_carry.py` → **`4/4 PASS`（`{"passed": 4, "total": 4}`）**。

---

## ② 交接窗口 `v2` 校准与 Batch-1 `bc_base` (2k) 零训练重评

### 2.1 `calib64` 偏移校准与教师新窗口验证
- **协议文件**：[protocol_v2.json](file:///F:/scratch/smolvla-sort-2026-12-02/protocol_v2.json)（原始 [protocol_frozen.json](file:///F:/scratch/smolvla-sort-2026-12-02/protocol_frozen.json) 未改动）
- **窗口参数**：`clearance_bias_m = 0.0038`（`3.8 mm`），`handoff_height_m = 0.020`，`tol_down_m = 0.006`，`tol_up_m = 0.015` ⇒ 校正后合格窗口 **`[14.0, 35.0] mm`**（对应原始估算 `[17.8, 38.8] mm`）。
- **验证命令**：`E:/digital_twin_armigo/.venv/Scripts/python.exe -u scripts/vla/sort_calib_window_v2.py --workers 6`
- **结果文件**：[window_v2_summary.json](file:///F:/scratch/smolvla-sort-2026-12-02/calib64_v2/window_v2_summary.json)

| 教师目标高度 (mm) | 期望校正高度 (mm) | 两盘均 READY | 两盘均落盘成功 | 95% Wilson CI | 碰撞 | 拒判 | 运动中触发 | 估算中位 / 校正中位 (mm) | 真值净空 Min / Med / Max (mm) | 耗时 (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 18.5 | 14.7 | **64/64** | **64/64** | [0.9434, 1.0000] | 0 | 0 | 5 | 18.07 / 14.27 | **+5.33** / 14.56 / 18.02 | 106.4 |
| **23.8** | **20.0** | **64/64** | **64/64** | [0.9434, 1.0000] | **0** | **0** | 4 | 23.28 / **19.48** | **+10.38** / 19.63 / 23.08 | 98.1 |
| 37.0 | 33.2 | **64/64** | **64/64** | [0.9434, 1.0000] | 0 | 0 | 2 | 36.47 / 32.67 | **+24.18** / 32.77 / 36.46 | 99.9 |

> 三档教师高度（涵盖 `[14, 35] mm` 窗口下沿、中心、上沿）全部通过门控（`all_gates_pass = true`），最低 `18.5 mm` 仍保证真值最小净空 `+5.33 mm > 0`。`train512` 采集采用中心高度 **`23.8 mm`**（校正净空精确居于 `~19.5 mm`）。

### 2.2 对原 Batch-1 `bc_base` (2k) 做零训练离线/闭环重评（`dev128`）
- **命令**：`E:/digital_twin_armigo/.venv/Scripts/python.exe -u scripts/vla/sort_eval.py --name bc_base_2k_newmon --arm-type policy --ckpt F:/scratch/smolvla-sort-2026-12-02/bc/bc_base/last --protocol F:/scratch/smolvla-sort-2026-12-02/protocol_v2.json --starts-root F:/scratch/smolvla-sort-2026-12-02/starts/dev128 --replicas 4 --aa-repeat-n 0 --out F:/scratch/smolvla-sort-2026-12-02/eval_bc_v2/bc_base_2k_newmon`
- **结果文件**：[bc_base_2k_newmon/eval_summary.json](file:///F:/scratch/smolvla-sort-2026-12-02/eval_bc_v2/bc_base_2k_newmon/eval_summary.json)（`wall_s = 1099.1 s`, `5,612` 次推理）

| 协议版本 | 双指令成功 | 掉砖 (256) | 碰撞 | 错盘 READY | `height_out_of_range` (高/低) | `moving` | `outside_plate` | `unsettled<5` | `grip_lost` | 真值到目标盘 (256) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Batch-1 `protocol_frozen` (`[17, 23]`) | 0/128 | 24 (9.38%) | 0 | 0 | **167** (155 高 / 12 低) | 30 | 29 | 5 | 1 | 139/256 (54.30%) |
| **Option B `protocol_v2` (`[14, 35]`)** | 0/128 | 17 (6.64%) | 0 | 0 | **22** (2 高 / 20 低) | **171** | **30** | **16** | 0 | 141/256 (55.08%) |

> 零训练重评证明：修正 3.8 mm 偏置并放宽上沿至 35 mm 后，原高侧误杀（155 次）几乎完全消失（仅剩 2 次），说明此前 `height_out_of_range=167` 确实被过窄/未校偏置窗口所掩盖，真正阻止 Batch-1 `bc_base` (2k) 交接的主因是 **到达盘上仍在运动中抢停（`moving = 171`，速度中位 `64.76 mm/s`）** 与 **尚未到达目标盘投影内即触发（`outside_plate = 30`）**。

---

## ③ `bc_base_10k` 训练、`train128` vs `dev128` 对比与 `train512` 采集

### 3.1 `bc_base_10k`（同 `train128` 训至 10,000 步，修后 `end_head` 损失）
- **训练命令**：`$env:PYTHONPATH='src'; E:/il/lerobot-cuda/Scripts/python.exe -u scripts/vla/sort_bc_train.py --dataset F:/scratch/smolvla-sort-2026-12-02/datasets/train128 --normalizer F:/scratch/smolvla-sort-2026-12-02/frozen_normalizer.json --init-from lerobot/smolvla_base --out F:/scratch/smolvla-sort-2026-12-02/bc_v2/bc_base_10k --steps 10000 --batch-size 32 --num-workers 4 --save-every 2000 --log-every 200 --seed 20261202 --end-weight-mode group_balanced --end-max-weight 3.0 --end-label-sigma 1.5 --lambda-done 0.2`
- **结果文件**：[final_summary.json](file:///F:/scratch/smolvla-sort-2026-12-02/bc_v2/bc_base_10k/final_summary.json)、[metrics.jsonl](file:///F:/scratch/smolvla-sort-2026-12-02/bc_v2/bc_base_10k/metrics.jsonl)
- **关键训练曲线与预算**：总耗时 **`7,657.9 s`（`127.6 min` / `0.7658 s/step`）**，峰值显存 **`10.11 / 12.79 GiB`**，`step 1 → 2000 → 4000 → 6000 → 8000 → 10000`：
  - `l_act`: `6.1587 → 0.1758 → 0.0985 → 0.0713 → 0.0661 → 0.0623`（较 Batch-1 2k 步的 `0.1397` 续降 55%）。
  - `l_done`（`gb_ordinal`）/ `l_done_unw`: `4.6378 (3.9725) → 2.0022 (0.9829) → 0.6796 (0.3517) → 1.6023 (0.7733) → 1.8024 (0.8171) → 0.4710 (0.2118)`；终点批内 `end_acc_51 = 1.0`，`end_false_early = 0.0`，`end_in_recall = 1.0`。

### 3.2 `train128` vs `dev128` 开环首块分开率对比
- **命令**：
  - `E:/digital_twin_armigo/.venv/Scripts/python.exe -u scripts/vla/sort_openloop_diag.py --name bc_base_10k_train128 --ckpt F:/scratch/smolvla-sort-2026-12-02/bc_v2/bc_base_10k/last --starts-root F:/scratch/smolvla-sort-2026-12-02/starts/train128 --out F:/scratch/smolvla-sort-2026-12-02/openloop_bc_v2/bc_base_10k_train128.json`
  - `E:/digital_twin_armigo/.venv/Scripts/python.exe -u scripts/vla/sort_openloop_diag.py --name bc_base_10k_dev128 --ckpt F:/scratch/smolvla-sort-2026-12-02/bc_v2/bc_base_10k/last --starts-root F:/scratch/smolvla-sort-2026-12-02/starts/dev128 --out F:/scratch/smolvla-sort-2026-12-02/openloop_bc_v2/bc_base_10k_dev128.json`

| 模型 & 评估集 | `k=50` 分开率 | `k=50` Wilson 95% CI | `k=50` 间距 Med / Mean (mm) | `k=10` 分开率 | `k=10` Wilson 95% CI | `k=10` 间距 Med (mm) | 动作块最大差 Med (rad) | 近盘=`green` / `pink` (`k=50`) | A/A 最大差 (rad) | 墙钟 (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `bc_base` (2k) @ `dev128` | 35/128 (27.34%) | [0.2037, 0.3564] | 24.23 / 48.73 | 15/128 (11.72%) | [0.0723, 0.1844] | 7.33 | 0.20384 | 14.06% / 40.62% | 0.0 | 694.0 |
| **`bc_base_10k` @ `train128`** | **116/128 (90.62%)** | [0.8433, 0.9456] | **166.73 / 149.87** | **116/128 (90.62%)** | [0.8433, 0.9456] | **43.34** | 0.79093 | 85.94% / 95.31% | 0.0 | 674.4 |
| **`bc_base_10k` @ `dev128`** | **117/128 (91.41%)** | [0.8527, 0.9513] | **156.31 / 148.36** | **115/128 (89.84%)** | [0.8340, 0.9397] | **37.98** | 0.77237 | 87.50% / 95.31% | 0.0 | 643.4 |

> **`dev128` 配对 Bootstrap（10,000 次，seed `20261202`）**：`bc_base_10k - bc_base(2k)` 在 `k=50` 分开率上净提升 **`+64.06 pp` `[+55.47, +72.66 pp]`**，在 `k=10` 上净提升 **`+78.12 pp` `[+70.31, +85.16 pp]`**；且 `train128 (90.62%)` 与 `dev128 (91.41%)` 完全一致，证明仅用 128 布局训至 10k 步后首帧视觉-语言分叉意图已牢固泛化。

### 3.3 `train128` vs `dev128` 闭环评测与近/远盘到达率对比（`protocol_v2`，`--replicas 4`）
- **命令**：
  - `E:/digital_twin_armigo/.venv/Scripts/python.exe -u scripts/vla/sort_eval.py --name bc_base_10k_train128 --arm-type policy --ckpt F:/scratch/smolvla-sort-2026-12-02/bc_v2/bc_base_10k/last --protocol F:/scratch/smolvla-sort-2026-12-02/protocol_v2.json --starts-root F:/scratch/smolvla-sort-2026-12-02/starts/train128 --replicas 4 --aa-repeat-n 0 --out F:/scratch/smolvla-sort-2026-12-02/eval_bc_v2/bc_base_10k_train128`
  - `E:/digital_twin_armigo/.venv/Scripts/python.exe -u scripts/vla/sort_eval.py --name bc_base_10k_dev128 --arm-type policy --ckpt F:/scratch/smolvla-sort-2026-12-02/bc_v2/bc_base_10k/last --protocol F:/scratch/smolvla-sort-2026-12-02/protocol_v2.json --starts-root F:/scratch/smolvla-sort-2026-12-02/starts/dev128 --replicas 4 --aa-repeat-n 32 --out F:/scratch/smolvla-sort-2026-12-02/eval_bc_v2/bc_base_10k_dev128`
- **总表（`optb_comparison.json`：[optb_comparison.json](file:///F:/scratch/smolvla-sort-2026-12-02/eval_bc_v2/optb_comparison.json)）**：

| 评测臂 & 分割 | 双指令成功 | 错盘 / 碰撞 / 超时 | 掉砖 (256) | READY 拒判 (256) | 拒判构成 | READY 真值到目标盘 (256) | READY 时真值净空 P10/P50/P90 (mm) | READY 速度 P10/P50/P90 (mm/s) | A/A (`n=32`) | 墙钟 (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `scripted` @ `dev128` | **127/128 (99.22%)** | 0 / 0 / 1 | 0 (0.00%) | 0 | — | 255/256 (99.61%) | — | — | — | 276.2 |
| `bc_base` (2k) @ `dev128` (`v2`) | 0/128 | 0 / 0 / 0 | 17 (6.64%) | 239 | `moving`:171, `outside`:30, `height`:22 (2高/20低), `unsettled`:16 | 141/256 (55.08%) | 9.36 / 19.68 / 27.89 | 22.89 / 64.66 / 114.57 | — | 1,099.1 |
| **`bc_base_10k` @ `train128`** | 0/128 | 0 / 0 / 0 | 43 (16.80%) | 213 | `moving`:108, **`height`:90 (0高/90低)**, `unsettled`:11, `grip`:4, **`outside`:0** | **211/256 (82.42%)** | 4.69 / **10.09** / 15.48 | 18.18 / 47.92 / 95.66 | — | 1,123.9 |
| **`bc_base_10k` @ `dev128`** | 0/128 | 0 / 0 / 0 | 57 (22.27%) | 199 | `moving`:104, **`height`:77 (0高/77低)**, `unsettled`:14, `grip`:3, **`outside`:1** | **196/256 (76.56%)** | 5.26 / **9.94** / 15.26 | 16.13 / **42.81** / 82.47 | 结果16/32 (TCP 9.59 mm) | 1,282.8 |

#### 近/远盘 × 绿/粉盘到达率与失败拆解（每层 `n = 64` 分支）

| 分层 (`dist × plate`) | `bc_base` (2k, `v2`) @ `dev128` 真值到达 / 掉砖 | `bc_base_10k` @ `train128` 真值到达 / 掉砖 / 主要拒判 | `bc_base_10k` @ `dev128` 真值到达 / 掉砖 / 主要拒判 |
| --- | --- | --- | --- |
| `near_green` (64) | 48/64 (75.00%) / 掉 3 | **63/64 (98.44%)** / 掉 1 / `moving`:39, `height(低)`:21, `unsettled`:3 | **54/64 (84.38%)** / 掉 10 / `moving`:37, `height(低)`:17 |
| `near_pink` (64) | 51/64 (79.69%) / 掉 4 | **57/64 (89.06%)** / 掉 7 / `height(低)`:28, `moving`:24, `unsettled`:5 | **53/64 (82.81%)** / 掉 10 / `moving`:29, `height(低)`:19, `unsettled`:5, `outside`:1 |
| `far_green` (64) | 24/64 (37.50%) / 掉 6 | **46/64 (71.88%)** / 掉 17 / `moving`:22, `height(低)`:20, `unsettled`:2, `grip`:3 | **47/64 (73.44%)** / 掉 17 / `moving`:27, `height(低)`:13, `unsettled`:5, `grip`:2 |
| `far_pink` (64) | 18/64 (28.12%) / 掉 4 | **45/64 (70.31%)** / 掉 18 / `moving`:23, `height(低)`:21, `grip`:1, `unsettled`:1 | **42/64 (65.62%)** / 掉 20 / `height(低)`:28, `moving`:11, `unsettled`:4, `grip`:1 |
| **近盘合计 (128)** | **99/128 (77.34%)** / 掉 7 (5.47%) | **120/128 (93.75%)** / 掉 8 (6.25%) | **107/128 (83.59%)** / 掉 20 (15.62%) |
| **远盘合计 (128)** | **42/128 (32.81%)** / 掉 10 (7.81%) | **91/128 (71.09%)** / 掉 35 (27.34%) | **89/128 (69.53%)** / 掉 37 (28.91%) |

- **`dev128` 闭环真值到达率配对 Bootstrap（10,000 次，seed `20261202`）**：
  - `bc_base_10k - bc_base(2k, v2)`：**`+21.48 pp` `[+14.45, +28.12 pp]`**（其中远盘从 `32.81% → 69.53%` 翻倍以上）；
  - `bc_base_10k - bc_base(2k, v1)`：**`+22.27 pp` `[+15.62, +28.91 pp]`**；
  - `bc_base_10k - scripted`（双指令成功）：`-99.22 pp` `[-100.00, -97.66 pp]`（到达率差 `-23.05 pp` `[-28.12, -17.97 pp]`）。

#### 为什么仍未拿分（`0/128`）？—— 三条可行动的精确定位
1. **旧 `train128` 教师高度偏低引发 `100%` 低侧截停（`77/77` & `90/90` 全低于 14 mm 下沿）**：Batch-1 采集 `train128` 时教师未扣除 `+3.8 mm` 偏置，示范末段真值停在 `~16 mm`；10k 步充分拟合后，`bc_base_10k` 在触发 READY 时真值净空中位只有 **`9.94–10.09 mm`**（仍严格高于盘缘、零碰撞，但校正估算中位 `12.09 / 12.46 mm < 14.0 mm` 下沿），导致 **全部** `height_out_of_range` 反转为偏低拒判，这与 `bc_base` (2k) 相比是个体态变化直接造成的数据集靶高对齐问题——已在新建 `train512` 中用 `teacher_height = 23.8 mm` 修正。
2. **`end_head` 仍倾向提前 ~3 帧报停（`moving = 104/108` + `unsettled<5 = 11/14`）**：`train128` 不含 `class 0` 终帧且仅 5 帧短持稳，策略到达盘内核心区（真值盘缘余量中位已达 **`49–59 mm`**，相比之下 `bc_base` 2k 为 `34–37 mm`）减速过程中，在水平速度仍约 `43–50 mm/s`（大于 `20 mm/s` 上限）时就报出停机，另有 `11–14` 条已减速到 `14–15 mm/s` 但因差 `1–4` 帧未满 5 帧持稳被拒绝。
3. **远盘途中掉砖上升（`train128` 远盘 `27.34%` vs 近盘 `6.25%`；`dev128` 远盘 `28.91%` vs 近盘 `15.62%`）**：远距离摆臂 + 较低高度飞行与块间延迟，放大了中途掉砖率（`2k` 6.64% → `10k` 22.27%）；相比之下到达盘后拒判中 **98.5%–99.1%** 都已经准确处于正确目标盘上空。

### 3.4 后台 `train512` 采集完成与离线校验（未在其上训练）
- **命令**：`E:/digital_twin_armigo/.venv/Scripts/python.exe -u scripts/vla/sort_collect_bc.py --split-name train512 --per-stratum 64 --workers 4 --seed-from-existing F:/scratch/smolvla-sort-2026-12-02/datasets/train128 --protocol F:/scratch/smolvla-sort-2026-12-02/protocol_v2.json --record-terminal-zero-frame`
- **结果文件**：[collection_summary.json](file:///F:/scratch/smolvla-sort-2026-12-02/datasets/train512/collection_summary.json)
- **统计与核验**：
  - 总墙钟 `7,758.7 s`（`129.3 min`，与 `bc_base_10k` 训练并行完成）；复用 `train128` 全部 `128` 布局（与 `starts/train128` 的 `case` 元组重合 **`128`**，与 `dev128` 重合 **`0`**，与 `calib64` 重合 **`0`**），新申请 `385` 个布局实现上游 `385/385`、双分支搬运 `384/385`（仅 1 次 `pink:timeout`），汇总为 **`512` 平衡布局（每层 64）/ `1,024` 回合**。
  - **样本与掩码门控（`dataset_verify.pass = true`）**：总样本 **`208,629`**（含新回放独有的 **`768` 个 `cvl == 0` 终帧样本**，`max_supervised_gripper_action_rad = 0.06`，`max_state_bowl_onehot_abs = 0.0`）。

---

## 预算总账与修改文件清单

### 耗时与资源统计（Option B 全程）
| 环节 | 墙钟耗时 | 备注 |
| --- | --- | --- |
| `calib64_v2` 三高度教师校准 | `304.4 s` (`5.1 min`) | 6 进程 CPU |
| `bc_base` 2k `protocol_v2` 零训练重评 | `1,099.1 s` (`18.3 min`) | GPU 4 并发 |
| **`bc_base_10k`（10k 步训练）** | **`7,657.9 s` (`127.6 min`)** | RTX 5090 `10.11 GiB`（与采集并行） |
| **`train512` 采集与校验** | **`7,758.7 s` (`129.3 min`)** | 4 进程 CPU（与训练并行） |
| `bc_base_10k` 开环 (`train128`+`dev128`) + 闭环 (`train128`+`dev128`) | `674.4 + 643.4 + 1,123.9 + 1,282.8 = 3,724.5 s` (`62.1 min`) | 顺序占用 GPU，零 OOM |

### 代码修改与新增文件
- 修改（仅限本次任务隔离模块）：[sort_carry.py](file:///E:/digital_twin_armigo/src/digital_twin_armigo/vla/sort_carry.py)、[sort_dataset.py](file:///E:/digital_twin_armigo/src/digital_twin_armigo/vla/sort_dataset.py)、[sort_bc_train.py](file:///E:/digital_twin_armigo/scripts/vla/sort_bc_train.py)、[sort_collect_bc.py](file:///E:/digital_twin_armigo/scripts/vla/sort_collect_bc.py)、[sort_eval.py](file:///E:/digital_twin_armigo/scripts/vla/sort_eval.py)、[sort_openloop_diag.py](file:///E:/digital_twin_armigo/scripts/vla/sort_openloop_diag.py)
- 新增脚本与测试：[sort_calib_window_v2.py](file:///E:/digital_twin_armigo/scripts/vla/sort_calib_window_v2.py)、[tests/test_vla_sort_carry.py](file:///E:/digital_twin_armigo/tests/test_vla_sort_carry.py)

---

## 停机等待确认与下一步建议

按指令已停止，**尚未开始 `train512` 训练、DAgger 或 RL**。结合本次对比结果，建议进入下阶段前确认以下两点：
1. **将已采好的 `train512`（`23.8 mm` 校正靶高 + `class 0` 终帧）做短程验证 / 全量训练**：
   - `train512` 中复用的前 `128` 条旧布局仍源自 `20 mm` 低靶高且无 `class 0` 终帧；若希望 `512` 条布局高度与 `end_head` 终帧完全一致，可在确认后仅重新生成 `128` 条复用布局（耗时约 `25 min`），或先观察现状直接微调/训 `train512`。
2. **抑制途中掉砖与早报 `READY` 的低成本改进（仍属纯 BC）**：
   - 复用本轮验证过的 `end_head` 诊断逻辑：考虑仅在速度与高度双入窗后监督 `class 0`，或在推理侧验证把动作分块执行间隔由 `replan_interval=10` 收紧 / 在 `end_head` 触发前要求连续两步低熵确认，看能否把 `98.5%` 已准确悬停到目标盘上空却因 `moving` 失败的分支直接转化为有效 `dual_success`，随后再进入 DAgger/RL。

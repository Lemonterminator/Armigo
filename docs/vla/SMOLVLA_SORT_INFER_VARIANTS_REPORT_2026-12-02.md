# SmolVLA 指令分拣课程 — 零训练推理变体对比、归一化核查与策略冻结报告（2026-12-02）

依据 [SMOLVLA_SORT_V3_TRAIN512_REPORT_2026-12-02.md](file:///E:/digital_twin_armigo/docs/vla/SMOLVLA_SORT_V3_TRAIN512_REPORT_2026-12-02.md) 与用户指令，在不做任何权重再训练的前提下，针对 [bc_v3/bc_base_train512_10k/last](file:///F:/scratch/smolvla-sort-2026-12-02/bc_v3/bc_base_train512_10k/last) 于 `dev128`（[protocol_v3.json](file:///F:/scratch/smolvla-sort-2026-12-02/protocol_v3.json)）系统评测全部 5 组推理变体并核查 `frozen_normalizer.json`。全程严格遵守冻结边界：**仅使用开发集 `dev128`，完全未触碰 400 个确认布局（`starts/` 仍仅含 `calib64`、`dev128`、`train128`、`train512`），不进 DAgger，不碰 GRPO/PPO**，不改动模型权重（`model.safetensors` 原封未动）及核心脚本（[models.py](file:///E:/digital_twin_armigo/src/digital_twin_armigo/vla/models.py)、[contract.py](file:///E:/digital_twin_armigo/src/digital_twin_armigo/vla/contract.py)、[dataset.py](file:///E:/digital_twin_armigo/src/digital_twin_armigo/vla/dataset.py) 均未修改）。

- **Git 基线提交号**：`d70aaeaa777ad5d87c0c5d9760ddf6aa25f8ae7f`
- **评测权重**：`F:/scratch/smolvla-sort-2026-12-02/bc_v3/bc_base_train512_10k/last`
- **协议与数据集**：[protocol_v3.json](file:///F:/scratch/smolvla-sort-2026-12-02/protocol_v3.json)（`replan_interval = 10`、`post_ready_hold_frames = 15`、`[14, 35] mm` 校正高度窗口）、`dev128`（`128` 布局 / `256` 分枝）
- **预注册规则**：[selection_rule.json](file:///F:/scratch/smolvla-sort-2026-12-02/eval_infer_v3/selection_rule.json)
- **核心汇总产物**：[inference_comparison.json](file:///F:/scratch/smolvla-sort-2026-12-02/eval_infer_v3/inference_comparison.json)、[normalizer_audit.json](file:///F:/scratch/smolvla-sort-2026-12-02/eval_infer_v3/normalizer_audit.json)、[inference_policy.json](file:///F:/scratch/smolvla-sort-2026-12-02/bc_v3/bc_base_train512_10k/last/inference_policy.json)

---

## 执行摘要（TL;DR）

1. **零训练因果一阶 EMA（`ema_a035`, $\alpha = 0.35$）完全胜出，双指令成功率由 `44.53% → 85.16%`（仅用推理滤波翻倍逼近脚本上限）**：
   - 在完全同一套检查点、协议与 `dev128` 128 个布局上，`ema_a035` 实现 **`109/128 (85.16%, Wilson 95% CI [77.98%, 90.29%])`** 双指令成功与落盘稳停，相对 `baseline`（`57/128 = 44.53%`）配对净提升 **`+40.62 pp` `[95% CI +30.47, +50.00 pp]`**（`57` 胜 `5` 负）；分枝成功率达 **`234/256 (91.41%, CI [87.33%, 94.26%])`**（`near = 89.06%`, **`far = 93.75%`**，近远差异彻底翻转并消除）。
   - **掉砖率从 `53/256 (20.70%)`（`far` 37/128 = 28.91%）直接清零至 `0/256 (0.00%)`**，`0` 碰撞、`0` 错盘、`moving` 末态拒判为 `0`、`moving` 信号时刻占比也从 `80.29% → 53.94%` 大幅下降；全部 `7` 次拒判均为偏低 `height_out_of_range`，另 `15` 次因一阶滞后温和到达 420 帧超时（`0` 坠落）。
   - 远盘峰值指令二阶差分 `peak |Δ²cmd|` 中位由 `158.69 → 43.06 rad/s²`（降幅 **`72.9%`**）、TCP 峰值加速度 `6.293 → 2.030 m/s²`（降 **`67.7%`**），同时消除了振动引发的爪内动态下沉，READY 真值净空中位从 `13.70 mm` 升至 **`18.28 mm`**（`< 14 mm` 从 `51.23%` 骤降至 `12.86%`）。
2. **`zero_noise` 与 `temporal_ensemble` 与 `ema_a055` 的机理对比**：
   - **① `zero_noise`**（初始流噪声置零）：同样实现 **`0/256` 掉砖**、把 `peak |Δ²cmd|` 压到全场最低 **`24.75 rad/s²`**（降 **`84.4%`**）、`dual_success = 91/128 (71.09%)`（`+26.56 pp`）；但因失去随机流噪声扰动、对特定几何姿态的偏低高度系统偏置缺少逃逸，留有 `31` 次偏低拒判与 `9` 次超时，故落后于 `ema_a035` 的 `109/128`。
   - **② `temporal_ensemble`**（`decay = 0.05` 重叠块加权平均）：`dual_success = 78/128 (60.94%)`（`+16.41 pp`），`brick_lost` 减半至 `28/256 (10.94%)`，但受限于每 10 帧重规划仅覆盖 5 个块且权重指数衰减，平滑强度不足（`far peak |Δ²cmd| = 111.61 rad/s²`）。
   - **③a `ema_a055`**（$\alpha = 0.55$）：`dual_success = 80/128 (62.50%)`，掉砖降至 `36/256 (14.06%)`，但出现 `1` 例 `wrong_plate_ready` 而被硬门控淘汰。
3. **`frozen_normalizer.json` 各关节 `action_std` 核查结论**：
   - **不存在导致锯齿放大的过小 `action_std`**（`too_small_std_detected = false`）。手臂 5 关节最小 `frozen_action_std` 为 `0.4965 rad`（`shoulder_pan`，为 `train512` 实测 std `0.7295` 的 `0.681×`）；恰恰相反，**4 个手臂关节的冻结 `action_std` 显著大于 `train512` 实际变化幅度**：其中 `shoulder_lift` 为 `2.892×`（`0.5298` vs `0.1832`），**`wrist_flex` 高达 `14.476×`**（冻结 `0.9130 rad` vs `train512` 实测仅 `0.0631 rad`，全程活动范围 `[1.3923, 1.6581]`）。流匹配解码在归一化空间呈近乎各向同性的高频噪声（`24.5–42.4 norm/s²`），乘以庞大的 `frozen_action_std`（尤其 `wrist_flex = 0.913 rad`）后被放大成 `115.7 rad/s²` 级别的物理级指令震颤。
4. **策略冻结与自动化验证**：
   - 依预注册规则唯一胜出变体 **`ema_a035`** 已冻结保存至 [bc_v3/bc_base_train512_10k/last/inference_policy.json](file:///F:/scratch/smolvla-sort-2026-12-02/bc_v3/bc_base_train512_10k/last/inference_policy.json)（同步留存 [frozen_inference_policy.json](file:///F:/scratch/smolvla-sort-2026-12-02/eval_infer_v3/frozen_inference_policy.json)），并通过 `sort_eval.py` 不传变体参数的 1 布局自动加载冒烟校验（`from_frozen_policy = true`, `ema_alpha = 0.35`, `dual_succ = 1/1`）。

---

## 一、预先写定的选择规则与变体实现

### 1.1 预注册选择规则（[selection_rule.json](file:///F:/scratch/smolvla-sort-2026-12-02/eval_infer_v3/selection_rule.json)）
在启动任何评估前写入 JSON 并严格执行：
- **5 个评测变体**（均仅作用于手臂关节 `0..4`，第 6 轴夹爪继续锁定 `held_grip_cmd`，推理阶段同步启用 `protocol_v3` 的 15 帧被动保持与 `replan_interval = 10`）：
  1. `baseline`（④）：默认高斯流噪声（`noise_seed`）、无时间集成、无 EMA。
  2. `zero_noise`（①）：在 [sort_policy_server.py](file:///E:/digital_twin_armigo/scripts/vla/sort_policy_server.py) 将 `noise` 置零（`torch.zeros((1, H, max_action_dim))`）。
  3. `temporal_ensemble`（②）：对每个时刻 `step_idx` 被历史所有已预测动作块覆盖的预测做指数衰减加权平均 $w = \exp(-0.05 \cdot (t - t_{\text{anchor}}))$（见 `temporal_ensemble_arm_cmd`）。
  4. `ema_a055`（③a）：因果一阶 EMA $u_t = \alpha u_t^{\text{raw}} + (1-\alpha) u_{t-1}$，$\alpha = 0.55$（群延迟 `0.82` 帧 / `27 ms`，见 `causal_ema_arm_cmd`）。
  5. `ema_a035`（③b）：因果一阶 EMA $\alpha = 0.35$（群延迟 `1.86` 帧 / `62 ms`）。
- **硬可行门控（全部必须成立）**：
  1. `collision_episodes == 0` 且 `wrong_plate_ready == 0`；
  2. `brick_lost <= baseline.brick_lost`（掉砖不增加）；
  3. `final_moving_rejects <= baseline.final_moving_rejects`（末态 `moving` 拒判不增加，基线为 `0`）**且** `signal_moving_rate_among_ready <= baseline.signal_moving_rate_among_ready`（在到达 `READY` 信号的分支中，信号首帧即处于 `moving` 的比例不增加）。
- **可行变体排序准则**：优先最大化 **`dual_success`**（128 布局）；平手时依次比较 `branch_success`、最小 `brick_lost`、最小远盘 `peak |Δ²cmd|` 中位。

---

## 二、5 组推理变体在 `dev128`（`protocol_v3`）全量定量对比

- **统一评测命令模板**：`E:/digital_twin_armigo/.venv/Scripts/python.exe -u scripts/vla/sort_eval.py --name infer_v3_<variant> --arm-type policy --ckpt F:/scratch/smolvla-sort-2026-12-02/bc_v3/bc_base_train512_10k/last --protocol F:/scratch/smolvla-sort-2026-12-02/protocol_v3.json --starts-root F:/scratch/smolvla-sort-2026-12-02/starts/dev128 --replicas 4 --aa-repeat-n 0 <flag> --out F:/scratch/smolvla-sort-2026-12-02/eval_infer_v3/<variant>`

### 2.1 主结果总表与门控判定

| 推理变体 | 门控可行 | 双指令成功 (`128`) | 95% Wilson CI | 配对差 vs `baseline` [95% CI] | 分枝成功 (`256`) | 分枝差 vs `baseline` [95% CI] | 掉砖 (`256`: 近 / 远) | 碰撞 / 错盘 | 拒判 (`height`) | 超时 | `signal_moving` (占比) | `final_moving` | 墙钟 (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ④ `baseline` | ✓ | 57/128 (44.53%) | [0.3621, 0.5318] | — | 171/256 (66.80%) | — | 53 (20.70%: 16 / 37) | 0 / 0 | 32 (0高/32低) | 0 | 167/208 (80.29%) | 0 | 1,192.8 |
| ① `zero_noise` | ✓ | 91/128 (71.09%) | [0.6272, 0.7824] | +26.56 pp [+14.84, +38.28] | 216/256 (84.38%) | +17.58 pp [+10.94, +24.22] | **0 (0.00%: 0 / 0)** | 0 / 0 | 31 (0高/31低) | 9 | **93/247 (37.65%)** | 0 | 1,279.0 |
| ② `temporal_ensemble` | ✓ | 78/128 (60.94%) | [0.5228, 0.6895] | +16.41 pp [+5.47, +27.34] | 200/256 (78.12%) | +11.33 pp [+4.69, +17.97] | 28 (10.94%: 7 / 21) | 0 / 0 | 28 (0高/28低) | 0 | 153/228 (67.11%) | 0 | 1,107.5 |
| ③a `ema_a055` | ✗ (`wrong=1`) | 80/128 (62.50%) | [0.5386, 0.7041] | +17.97 pp [+8.59, +27.34] | 196/256 (76.56%) | +9.77 pp [+3.52, +16.02] | 36 (14.06%: 9 / 27) | 0 / **1** | 21 (0高/21低) | 2 | 143/222 (64.41%) | 0 | 1,292.0 |
| **③b `ema_a035` (胜出)** | **✓** | **109/128 (85.16%)** | **[0.7798, 0.9029]** | **+40.62 pp [+30.47, +50.00]** | **234/256 (91.41%)** | **+24.61 pp [+18.36, +30.86]** | **0 (0.00%: 0 / 0)** | **0 / 0** | **7** (0高/7低) | 15 | **130/241 (53.94%)** | **0** | 1,431.3 |

### 2.2 近/远盘 × 绿/粉盘分层成功率（每层 `n = 64` 分枝；近/远合并 `n = 128`）

| 推理变体 | `near` 合计 (`128`) | `far` 合计 (`128`) | `near_green` (`64`) | `near_pink` (`64`) | `far_green` (`64`) | `far_pink` (`64`) |
| --- | --- | --- | --- | --- | --- | --- |
| ④ `baseline` | 97/128 (75.78%) [掉16] | 74/128 (57.81%) [掉37] | 47/64 (73.44%) [掉7] | 50/64 (78.12%) [掉9] | 39/64 (60.94%) [掉15] | 35/64 (54.69%) [掉22] |
| ① `zero_noise` | 109/128 (85.16%) [掉0/拒14/超5] | 107/128 (83.59%) [掉0/拒17/超4] | 51/64 (79.69%) [拒9/超4] | 58/64 (90.62%) [拒5/超1] | 50/64 (78.12%) [拒13/超1] | 57/64 (89.06%) [拒4/超3] |
| ② `temporal_ensemble` | 107/128 (83.59%) [掉7/拒14] | 93/128 (72.66%) [掉21/拒14] | 52/64 (81.25%) [掉3] | 55/64 (85.94%) [掉4] | 47/64 (73.44%) [掉10] | 46/64 (71.88%) [掉11] |
| ③a `ema_a055` | 107/128 (83.59%) [掉9/拒12] | 89/128 (69.53%) [掉27/错1] | 55/64 (85.94%) [掉3] | 52/64 (81.25%) [掉6] | 44/64 (68.75%) [掉13] | 45/64 (70.31%) [掉14] |
| **③b `ema_a035` (胜出)** | **114/128 (89.06%)** [掉0/拒5/超9] | **120/128 (93.75%)** [掉0/拒2/超6] | **56/64 (87.50%)** [拒2/超6] | **58/64 (90.62%)** [拒3/超3] | **61/64 (95.31%)** [拒2/超1] | **59/64 (92.19%)** [拒0/超5] |

### 2.3 READY 真值高度、`vz` 与平滑动力学指标

| 推理变体 | READY 真值净空 P10 / **P50** / P90 (mm) | 真值 `<14 mm` 占比 | 校正估算 P50 (mm) | 信号处 `ready_vz` P10 / **P50** / P90 (mm/s) | 交接帧 P50 / P90 | 全部 `peak \|Δ²cmd\|` P50 / P90 (rad/s²) | 远盘 `peak \|Δ²cmd\|` P50 / P90 (rad/s²) | 远盘帧间 `\|Δ²cmd\|` P50 (rad/s²) | 全部 `peak \|Δ²tcp\|` P50 (m/s²) | 远盘 `peak \|Δ²tcp\|` P50 / P90 (m/s²) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ④ `baseline` | 8.31 / **13.70** / 19.53 | 51.23% (`n=203`) | 17.42 | -51.71 / **-17.48** / +24.90 | 219.0 / 266.0 | 158.15 / 191.32 | 158.69 / 191.05 | 65.38 | 6.129 | 6.293 / 7.413 |
| ① `zero_noise` | **14.45** / **17.76** / 20.39 | **8.50%** (`n=247`) | 16.87 | -36.25 / -18.20 / -8.67 | 220.0 / 275.0 | **24.66 / 32.90** | **24.75 / 33.01** | **4.41** | **1.243** | **1.219 / 1.723** |
| ② `temporal_ensemble` | 8.93 / 13.29 / 18.94 | 55.70% (`n=228`) | 17.64 | -45.43 / -20.18 / +4.05 | **210.0 / 248.2** | 113.98 / 146.56 | 111.61 / 142.77 | 37.81 | 4.066 | 4.167 / 5.489 |
| ③a `ema_a055` | 9.17 / 14.53 / 19.80 | 44.50% (`n=218`) | 18.20 | -44.11 / -16.26 / +9.33 | 235.5 / 286.5 | 70.22 / 84.95 | 70.85 / 87.28 | 28.16 | 3.217 | 3.227 / 3.856 |
| **③b `ema_a035` (胜出)** | 13.28 / **18.28** / 21.84 | **12.86%** (`n=241`) | **18.86** | -31.50 / **-14.53** / +6.75 | 264.0 / 325.0 | **42.75 / 50.91** | **43.06 / 52.24** | **16.42** | **2.028** | **2.030 / 2.427** |

> **关键机理对比（为什么 `ema_a035` 胜过 `zero_noise` 与其他方法）**：
> 1. 两种高频抑制最强的方案（`zero_noise` 将 `|Δ²cmd|` 降 84.4%，`ema_a035` 降 72.9%）**同时把掉砖从 `53/256 (20.70%)` 彻底打至 `0/256 (0.00%)`**，且使 READY 真值净空自然抬回 `17.76–18.28 mm`（说明早先 `baseline` 的 ~4 mm 真值偏低相当一部分来自于振动导致的砖块在夹爪内滑脱下移！）。
> 2. 与 `zero_noise` 相比，`ema_a035` 把 `height_out_of_range` 偏低拒判从 **`31 → 7`**（降 **77.4%**），在 `baseline` 未平滑前常卡在低位且确定性流噪声无法跳出的样本上（尤其 `green` 方向：`zero_noise` `green` 有 `22` 次高度拒判、`ema_a035` 只有 **`4`** 次），`ema_a035` 更少触发抢停低高（`ready_vz P50 = -14.53 mm/s` vs `-18.20 mm/s`，`true_clearance P50 = 18.28 mm` vs `17.76 mm`）。二者完全正交的机理也意味着下一步可在确认后检验是否将两者进一步或短程微调结合，解决仅剩的 `15` 个 `timeout` 与 `7` 个偏低拒判。

---

## 三、`frozen_normalizer.json` 各关节 `action_std` 核查（[normalizer_audit.json](file:///F:/scratch/smolvla-sort-2026-12-02/eval_infer_v3/normalizer_audit.json)）

将 [frozen_normalizer.json](file:///F:/scratch/smolvla-sort-2026-12-02/frozen_normalizer.json) 与统一后 [train512/collection_summary.json](file:///F:/scratch/smolvla-sort-2026-12-02/datasets/train512/collection_summary.json) 的实测统计及 `baseline` 实测各关节二阶差分逐一核对：

| 关节 idx & 名称 | 冻结 `action_mean` | 冻结 `action_std` (rad) | `train512` 均值 | `train512` std (rad) | `train512` [min, max] | 冻结 / 实测 std 比值 | `baseline` 中位 `\|Δ²cmd\|` (rad/s² / 归一化单位) | `baseline` 峰值 `\|Δ²cmd\|` (rad/s² / 归一化单位) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `0 shoulder_pan` | +0.0105 | **0.4965** | -0.0508 | 0.7295 | [-1.2890, +1.3066] | `0.681×` | 21.073 / `42.44` | 102.572 / `206.60` |
| `1 shoulder_lift` | -0.2047 | **0.5298** | +0.0081 | 0.1832 | [-0.6159, +0.5159] | **`2.892×`** | 16.394 / `30.94` | 77.982 / `147.19` |
| `2 elbow_flex` | +0.2554 | **0.5070** | -0.1571 | 0.3018 | [-1.1179, +0.6946] | **`1.680×`** | 20.851 / `41.13` | 99.170 / `195.62` |
| **`3 wrist_flex`** | +0.8377 | **0.9130** | +1.5554 | **0.0631** | [+1.3923, +1.6581] | **`14.476×`（显著过大）** | **22.338** / `24.47` | **115.728** / `126.75` |
| `4 wrist_roll` | +0.0225 | **0.7237** | +0.0035 | 0.3780 | [-2.5033, +2.5852] | **`1.915×`** | 24.194 / `33.43` | 111.871 / `154.57` |
| `5 gripper` | +0.4677 | **0.3908** | +0.0600 | 0.0000 | [0.0600, 0.0600] | `—` (持握常量) | — | — |

**核查结论**：
1. **不存在“过小 `action_std` 放大锯齿”的问题**：5 个手臂关节均无小于 `0.49 rad` 的异常极小标准差（`too_small_std_detected = false`）。
2. **恰恰相反：`frozen_normalizer.json` 的全局 `action_std`（尤其是 `wrist_flex = 0.9130 rad`）对平举分拣子任务显著过大（`14.476×` 于 `train512` 实际 `std = 0.0631 rad`）**。因为 `smolvla_base` 在反归一化时直接乘以 `frozen_action_std`，流匹配网络在归一化动作空间上每步仅 `~0.024–0.042` 个单位的正常近似误差（各关节在归一化空间大小相近：`24.5–42.4 norm/s²` 中位），乘上 `0.9130 rad` 之后立即在垂直俯仰关节 `wrist_flex` 上变成 **`22.34 rad/s²`（峰值 `115.73 rad/s²`）的剧烈高频抖动**（尽管策略实际只需将该关节保持在 `1.39–1.66 rad` 极窄区间）。

---

## 四、将最优变体冻结为策略的一部分与自动加载校验

- **冻结文件**：
  - 检查点内生推理策略文件：[F:/scratch/smolvla-sort-2026-12-02/bc_v3/bc_base_train512_10k/last/inference_policy.json](file:///F:/scratch/smolvla-sort-2026-12-02/bc_v3/bc_base_train512_10k/last/inference_policy.json)
  - 评估留档副本：[F:/scratch/smolvla-sort-2026-12-02/eval_infer_v3/frozen_inference_policy.json](file:///F:/scratch/smolvla-sort-2026-12-02/eval_infer_v3/frozen_inference_policy.json)
  - 配置内容：`variant_name = "ema_a035"`, `ema_alpha = 0.35`, `zero_flow_noise = false`, `temporal_ensemble_decay = null`, `chunk_blend_frames = 0`, `replan_interval = 10`, `post_ready_hold_frames = 15`。
- **自动加载与单测验证（终版代码实测）**：
  - 在不传任何变体参数下运行 `sort_eval.py --ckpt .../bc_base_train512_10k/last --max-layouts 1 --replicas 1 --aa-repeat-n 0` 写入临时目录后清理：实测确认 `inference_variant` 自动读取 `from_frozen_policy = true`, `ema_alpha = 0.35`，且 1 布局双指令 `2/2` 全成功落盘稳停。
  - [tests/test_vla_sort_carry.py](file:///E:/digital_twin_armigo/tests/test_vla_sort_carry.py) 全部 9 项单测重跑通过：
    - `E:/digital_twin_armigo/.venv/Scripts/python.exe -m pytest tests/test_vla_sort_carry.py -v` → **`6 passed, 3 skipped`**
    - `$env:PYTHONPATH='src'; E:/il/lerobot-cuda/Scripts/python.exe tests/test_vla_sort_carry.py` → **`9/9 PASS`（`{"passed": 9, "total": 9}`）**

---

## 五、预算与修改文件清单

| 环节 | 墙钟耗时 | 产物路径 |
| --- | --- | --- |
| ④ `baseline` (`dev128`, `v3`) | `1,192.8 s` (`19.9 min`) | [baseline/eval_summary.json](file:///F:/scratch/smolvla-sort-2026-12-02/eval_infer_v3/baseline/eval_summary.json) |
| ① `zero_noise` (`dev128`, `v3`) | `1,279.0 s` (`21.3 min`) | [zero_noise/eval_summary.json](file:///F:/scratch/smolvla-sort-2026-12-02/eval_infer_v3/zero_noise/eval_summary.json) |
| ② `temporal_ensemble` (`dev128`, `v3`) | `1,107.5 s` (`18.5 min`) | [temporal_ensemble/eval_summary.json](file:///F:/scratch/smolvla-sort-2026-12-02/eval_infer_v3/temporal_ensemble/eval_summary.json) |
| ③a `ema_a055` (`dev128`, `v3`) | `1,292.0 s` (`21.5 min`) | [ema_a055/eval_summary.json](file:///F:/scratch/smolvla-sort-2026-12-02/eval_infer_v3/ema_a055/eval_summary.json) |
| ③b `ema_a035` (`dev128`, `v3`) | `1,431.3 s` (`23.9 min`) | [ema_a035/eval_summary.json](file:///F:/scratch/smolvla-sort-2026-12-02/eval_infer_v3/ema_a035/eval_summary.json) |
| **总推理评测开销（5 组顺序 GPU 评测）** | **`6,302.6 s` (`105.0 min`)** | — |

- **代码修改文件**：[sort_carry.py](file:///E:/digital_twin_armigo/src/digital_twin_armigo/vla/sort_carry.py)、[sort_policy_server.py](file:///E:/digital_twin_armigo/scripts/vla/sort_policy_server.py)、[sort_eval.py](file:///E:/digital_twin_armigo/scripts/vla/sort_eval.py)、[test_vla_sort_carry.py](file:///E:/digital_twin_armigo/tests/test_vla_sort_carry.py)
- **新增报告与冻结策略**：[SMOLVLA_SORT_INFER_VARIANTS_REPORT_2026-12-02.md](file:///E:/digital_twin_armigo/docs/vla/SMOLVLA_SORT_INFER_VARIANTS_REPORT_2026-12-02.md)、[inference_policy.json](file:///F:/scratch/smolvla-sort-2026-12-02/bc_v3/bc_base_train512_10k/last/inference_policy.json)

---

## 停机等待确认与下一步建议

按指令已停机，**未进入 DAgger/RL，未触碰 400 个确认布局**。仅靠推理端冻结 `ema_a035`，零训练已将 `bc_base_train512_10k @ dev128` 推至 **`109/128 (85.16%)` 双指令成功、`0/256` 掉砖、`0` 碰撞、`0` 错盘**；剩余 `19` 个未双通过布局拆解后仅剩 `7` 条偏低 `height_out_of_range` 与 `15` 条温和到达 `420` 帧超时。建议确认是否按以下顺序推进：
1. **快速开发验证（不碰确认集）**：在 `dev128` 上检验 `zero_flow_noise=true` 与 `ema_alpha=0.35` 或较轻 `ema_alpha=0.5` 组合能否在保持 `0` 掉砖的同时压缩 `15` 次滞后超时；或者直接测试用 `bc_base_train512_10k`（已冻结 `ema_a035`）推进后续流程。
2. **决定是否启动小规模闭环纠错（DAgger）或直接进入确认评估准备**：当前纯 BC 仅凭离线示范 + `ema_a035` 已达 `85.16%`（`far = 93.75%`），可与用户确认目标阈值后决定是先在 `dev128`/新开发布局用 DAgger/短程平滑微调冲刺 `>95%`，还是按课程阶段推进下一步评测或 RL。

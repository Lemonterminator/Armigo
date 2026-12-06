# SmolVLA 指令分拣 — 新开发集 dev128b、train512 归一化重训与候选选择（2026-12-02）

接续 [SMOLVLA_SORT_INFER_VARIANTS_REPORT_2026-12-02.md](SMOLVLA_SORT_INFER_VARIANTS_REPORT_2026-12-02.md)。全部新产物在 `F:/scratch/smolvla-sort-2026-12-02/` 下。未提交、未推送；旧权重、旧数据集、旧报告、`frozen_normalizer.json` 和旧 `inference_policy.json` 均未改动；400 个确认布局未采集、未触碰；未进行 DAgger、GRPO、PPO。

## 结论

1. **五个候选全部未通过预注册门控**，原因都是错盘 READY（1–3 次/256 枝），碰撞均为 0，掉砖均 ≤ 4。按规则不冻结新策略，保留现行 `bc_v3/bc_base_train512_10k/last` + `ema_a035`（其 `inference_policy.json` 原样）。
2. 现行策略在 dev128b 上双指令成功 **108/128 = 84.4%**（Wilson 95% [77.1%, 89.7%]），dev128 上为 109/128，差 −0.8 pp（非配对 95% 区间约 [−9.6, +8.0] pp），**没有看到赢家诅咒式的下滑**；但 dev128 上为 0 的错盘在 dev128b 出现 2 次。
3. **业务门槛（双指令 ≥95%、错盘 ≤2%、掉砖 ≤2%）在 dev128b 点估计上未达到**：最佳双指令 84.4%（错盘 0.8%、掉砖 0%）。脚本对照为 127/128。
4. train512 归一化重训的 `bc_v4` 未带来收益：不加滤波时掉砖从旧权重的约 20% 降到 4/256，证实旧归一化放大了动作噪声；但双指令只有 86/128，且一加零噪声或 EMA 就大量超时（52、73 枝，砖仍在半途），整体劣于现行策略（配对 −17.2 pp [−26.6, −7.8]）。
5. 错盘集中在 4 个布局（33、37、67、122），其中 3 个是 dev128b 里两盘间距最小的几个（204、230、230 mm；67 号为 272 mm 且近/远盘距离差仅 7 mm），两套权重都在这些布局上犯错。dev128 有同样多的近间距布局却没有错盘，因此更像小概率事件的抽样波动加上近间距的难例，不是分布偏移。
6. **DAgger 门控：P0 在 dev128b 上有错盘 READY → 按预注册规则不跑 DAgger**（见第 7 节）。

## 1. dev128b 采集与种子

- 命令：`.venv/Scripts/python.exe -u scripts/vla/sort_collect_dev_starts.py --split-name dev128b --start-seed 6700001 --range-stop 6710000 --workers 8 --forbid-summary <calib64> --forbid-summary <dev128> --forbid-summary <train128> --forbid-summary <train512>`（新脚本 [sort_collect_dev_starts.py](../../scripts/vla/sort_collect_dev_starts.py)，调用已有的 `collect_stratified_starts`）
- 结果：128/128 上游持砖成功（128 次尝试），每层 16（2×2×2：好/坏砖 × 绿盘左/右 × 近盘绿/粉），墙钟 370 s。种子 6700001–6700305，产物 `starts/dev128b/`、`starts/dev128b/starts_summary.json`、`starts/dev128b/overlap_check.json`。
- 重叠检查（全部为 0）：calib64（6100001–6100145）、dev128（6200002–6200269）、train128（6300002–6300254）、train512（6300002–6400835）；`assert_seeds_disjoint` 通过，覆盖 eval_seeds.py 全部保留区间（含 FINAL TEST 8100001–8200000 及其前 400、PPO 封存 8100401–8100800、RL dev 9740001–9749999）、旧 0–999999、v3 3M 段、`config/vla` 与 `config/agent_bench` 中全部已提交套件；块内无重复。
- 400 个确认布局尚未采集，也没有登记种子段。为了让以后的确认集无法与 dev128b 重叠，已在 [eval_seeds.py](../../src/digital_twin_armigo/vla/eval_seeds.py) 把 `SORT_DEV128B_RANGE = range(6700001, 6710000)` 加入 `RESERVED_RANGES`（任何训练或新划分采样都会被 `assert_seeds_disjoint` 拒绝）。

## 2. 预注册选择规则

`eval_dev128b/selection_rule_dev128b.json`（sha256 `c93ef21c…53a1f9`），在任何 dev128b 评测之前写好：门控为碰撞 = 0、错盘 READY = 0、掉砖 ≤ 2% 分枝（≤ 5/256）；通过者按双指令成功最大排序，平手比超时更少，再比 signal_moving 更低。候选固定为下表 5 个，脚本仅作参照。

## 3. 归一化（train512）

- 命令：`PYTHONPATH=src E:/il/lerobot-cuda/Scripts/python.exe scripts/vla/sort_fit_normalizer.py --dataset datasets/train512 --reference frozen_normalizer.json --out normalizer_train512.json --report bc_v4/normalizer_train512_vs_frozen.json`（新脚本 [sort_fit_normalizer.py](../../scripts/vla/sort_fit_normalizer.py)，统计方式同 `ActionNormalizer.fit`：1,024 回合 / 208,275 帧）
- `normalizer_train512.json` sha256 `64c22c43…42cb37`；`frozen_normalizer.json` 仍为 `a3d89b02…4c2a60`，未改动。

| 关节 | 旧 std (rad) | 新 std (rad) | 旧/新 | 旧 mean | 新 mean |
| --- | --- | --- | --- | --- | --- |
| shoulder_pan | 0.4965 | 0.7295 | 0.68× | +0.0105 | −0.0508 |
| shoulder_lift | 0.5298 | 0.1832 | 2.89× | −0.2047 | +0.0081 |
| elbow_flex | 0.5070 | 0.3018 | 1.68× | +0.2554 | −0.1571 |
| wrist_flex | 0.9130 | 0.0631 | 14.48× | +0.8377 | +1.5554 |
| wrist_roll | 0.7237 | 0.3780 | 1.91× | +0.0225 | +0.0035 |
| gripper | 0.3908 | 1.0（实测 ≈0，按 eps 规则替换） | — | +0.4677 | +0.0600 |

状态侧：train512 中 18 维常数（19–34、36、37）的 std 按 eps 规则替换为 1；另有 4 维 std 极小但大于 eps：5、11（夹爪位置，0.0041）和 17、18（夹爪指令，1.1e-4）。这几维在部署时只要稍有偏离，归一化后就会是几十个 σ，是 v4 的一个潜在风险（本轮未拆分验证）。

## 4. bc_v4 训练

- 命令：`PYTHONPATH=src E:/il/lerobot-cuda/Scripts/python.exe -u scripts/vla/sort_bc_train.py --dataset datasets/train512 --normalizer normalizer_train512.json --init-from lerobot/smolvla_base --out bc_v4/bc_base_train512_norm_10k --steps 10000 --batch-size 32 --num-workers 8 --save-every 2000 --log-every 200 --seed 20261202 --end-weight-mode group_balanced --end-max-weight 3.0 --end-label-sigma 1.5 --lambda-done 0.2`
- 超参与 `bc_base_train512_10k` 相同，只换归一化。`num-workers` 4→8 只影响读数速度：批次顺序由预生成的 seed 调度决定，增强在 GPU 上按 seed 进行。
- 用时 6,561.7 s = **1.82 GPU 小时**（上限 3 小时），0.656 s/步，峰值 10.11/12.79 GiB，数据等待占 3.4%。终点 l_act 0.113（新归一化空间，与旧值不可比），l_done 1.48（unw 0.70），end_acc_51 1.0，end_mae_in 2.3。

## 5. dev128b 闭环评测（protocol_v3，`--replicas 4 --aa-repeat-n 0`）

命令模板：`.venv/Scripts/python.exe -u scripts/vla/sort_eval.py --name <name> --arm-type policy --ckpt <ckpt> --protocol protocol_v3.json --starts-root starts/dev128b --replicas 4 --aa-repeat-n 0 <flags> --out eval_dev128b/<id>`；flags：v3_ema `--ema-alpha 0.35`，v3_zn_ema `--zero-flow-noise --ema-alpha 0.35`，v4_baseline `--ignore-frozen-inference`，v4_zero_noise `--zero-flow-noise`，v4_ema `--ema-alpha 0.35`。脚本对照 `--arm-type scripted --workers 6`。汇总：`scripts/vla/sort_compare_arms.py`（新）→ `eval_dev128b/comparison_dev128b.json`。v3 两组与 v4 训练共用 GPU，墙钟偏长（约 47 分钟/组）；v4 三组为 18–23 分钟/组。

### 5.1 主表（128 布局 / 256 分枝）

| 候选 | 门控 | 双指令 | Wilson 95% | 分枝 | Wilson 95% | 错盘 | 碰撞 | 掉砖 近/远 | 超时 | 高度拒判 高/低 | 其他拒判 | signal_moving |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v3 ema_a035（现行） | ✗ 错盘 | **108 (84.4%)** | [77.1, 89.7] | 231 (90.2%) | [86.0, 93.3] | 2 | 0 | 0/0 | 15 | 0/7 | 1 盘外 | 115/241 (47.7%) |
| v3 zero_noise+ema_a035 | ✗ 错盘 | 107 (83.6%) | [76.2, 89.0] | 229 (89.5%) | [85.1, 92.7] | 3 | 0 | 0/0 | 19 | 0/3 | 2 盘外 | 54/237 (22.8%) |
| v4 baseline | ✗ 错盘 | 86 (67.2%) | [58.7, 74.7] | 208 (81.3%) | [76.0, 85.6] | 1 | 0 | 0/4 | 0 | 0/4 | 38 盘外, 1 失握 | 157/252 (62.3%) |
| v4 zero_noise | ✗ 错盘 | 80 (62.5%) | [53.9, 70.4] | 196 (76.6%) | [71.0, 81.3] | 3 | 0 | 0/0 | 52 | 0/0 | 5 盘外 | 40/204 (19.6%) |
| v4 ema_a035 | ✗ 错盘 | 61 (47.7%) | [39.2, 56.3] | 171 (66.8%) | [60.8, 72.3] | 2 | 0 | 0/0 | 73 | 0/0 | 10 盘外 | 60/183 (32.8%) |
| 脚本对照（参照） | — | 127 (99.2%) | [95.7, 99.9] | 255 (99.6%) | [97.8, 99.9] | 0 | 0 | 0/0 | 1 | 0/0 | 0 | 0/255 |

### 5.2 高度、速度与平滑度

| 候选 | READY 真值净空 P10/P50/P90 (mm) | <14 mm | READY vz P10/P50/P90 (mm/s) | 远盘峰值 \|Δ²cmd\| P50/P90 (rad/s²) | 远盘峰值 TCP 加速度 P50/P90 (m/s²) |
| --- | --- | --- | --- | --- | --- |
| v3 ema_a035 | 14.0 / **18.3** / 21.4 | 10.4% | −33.2 / **−11.6** / +8.7 | 42.2 / 50.5 | 2.03 / 2.48 |
| v3 zero_noise+ema | 18.2 / 20.3 / 22.4 | 0.0% | −27.6 / −17.2 / −10.3 | 15.6 / 20.6 | 0.71 / 0.92 |
| v4 baseline | 10.6 / 16.4 / 20.6 | 30.6% | −34.0 / −12.3 / +4.4 | 124.3 / 162.6 | 5.05 / 5.97 |
| v4 zero_noise | 17.6 / 20.3 / 22.4 | 0.0% | −17.1 / −11.0 / −3.6 | 34.5 / 57.5 | 2.02 / 3.52 |
| v4 ema_a035 | 17.6 / 20.7 / 23.3 | 1.1% | −19.3 / −10.8 / −2.1 | 35.9 / 46.3 | 2.25 / 2.86 |
| 脚本对照 | 13.9 / 19.1 / 22.1 | 11.0% | — | — | — |

### 5.3 近/远 × 绿/粉分层（每层 64 分枝；成功 / 拒判 / 超时）

| 候选 | near_green | near_pink | far_green | far_pink |
| --- | --- | --- | --- | --- |
| v3 ema_a035 | 60 / 0 / 4 | 58 / 0 / 4 | 54 / 5 / 5 | 59 / 3 / 2 |
| v3 zero_noise+ema | 59 / 0 / 5 | 56 / 0 / 7 | 57 / 2 / 4 | 57 / 3 / 3 |
| v4 baseline | 57 / 7 / 0 | 57 / 7 / 0 | 44 / 17 / 0（掉 3） | 50 / 12 / 0（掉 1） |
| v4 zero_noise | 55 / 1 / 8 | 56 / 0 / 7 | 40 / 1 / 22 | 45 / 3 / 15 |
| v4 ema_a035 | 52 / 4 / 8 | 51 / 1 / 12 | 31 / 1 / 31 | 37 / 4 / 22 |
| 脚本对照 | 63 / 0 / 1 | 64 / 0 / 0 | 64 / 0 / 0 | 64 / 0 / 0 |

### 5.4 配对 bootstrap（按布局，10,000 次，seed 20261202；双指令差值 [95% CI]，胜/负布局）

| 对比 | 双指令差 | 胜/负 | 分枝差 |
| --- | --- | --- | --- |
| v3 ema_a035 − v3 zero_noise+ema | +0.8 pp [−5.5, +7.8] | 10/9 | +0.8 pp [−2.7, +4.7] |
| v4 baseline − v3 ema_a035 | −17.2 pp [−26.6, −7.8] | 10/32 | −9.0 pp [−14.5, −3.5] |
| v4 ema_a035 − v4 baseline | −19.5 pp [−28.9, −9.4] | 10/35 | −14.5 pp [−20.7, −8.2] |
| v4 ema_a035 − v3 ema_a035 | −36.7 pp [−46.1, −27.3] | 4/51 | −23.4 pp [−29.3, −18.0] |
| v3 ema_a035 − 脚本 | −14.8 pp [−21.1, −9.4] | 0/19 | −9.4 pp [−13.3, −5.9] |

两个 v3 变体统计上不可分；v4 的三种模式都显著差于现行策略。

### 5.5 错盘个案

| 布局 (种子) | 指令 / 近盘 | 两盘间距 | 出错的候选（READY 帧） |
| --- | --- | --- | --- |
| 33 (6700060) | 粉 / 粉 | 204 mm（全集最小） | v3 ema (326) |
| 37 (6700145) | 绿 / 粉 | 230 mm | v3 zn+ema (177)、v4 zn (127)、v4 ema (119) |
| 67 (6700150) | 粉 / 粉 | 272 mm，近/远差 7 mm | v3 ema (307)、v3 zn+ema (244)、v4 zn (258) |
| 122 (6700132) | 粉 / 绿 | 230 mm | v3 zn+ema (160)、v4 baseline (149)、v4 zn (209)、v4 ema (170) |

两盘间距 <240 mm 的布局，dev128b 有 4 个、dev128 有 6 个、train512 有 34 个。dev128 上同一策略没有错盘，所以这是近间距难例的小概率失败，不是数据集分布不同。

### 5.6 v4 的超时性质

v4 加零噪声或 EMA 后，超时分支的砖在第 420 帧时离目标盘中心中位 74–81 mm、高度中位 121 mm，也就是还在搬运途中；v3 ema 的 15 次超时中位 28 mm、75 mm，已在盘上方附近。新归一化把流噪声在物理空间缩小了（wrist_flex 缩小约 14 倍），v4 不加滤波已经足够平稳（掉砖 4/256），再加零噪声或 EMA 只会让运动变慢。v4 baseline 的主要失败是 38 次 `outside_plate` 拒判（停在盘缘），远盘真值净空偏低（<14 mm 占 30.6%）。

## 6. 开环首块分开率（dev128b）

命令：`.venv/Scripts/python.exe -u scripts/vla/sort_openloop_diag.py --name <v3|v4>_dev128b --ckpt <ckpt> --starts-root starts/dev128b --out openloop_dev128b/<...>.json`

| 权重 | k=50 分开 | Wilson 95% | 间距中位 (mm) | k=10 分开 | Wilson 95% | k=10 间距中位 (mm) | 近绿 / 近粉 k=50 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| v3 bc_base_train512_10k | 123/128 (96.1%) | [91.2, 98.3] | 155.4 | 122/128 (95.3%) | [90.2, 97.8] | 38.7 | 62/64, 61/64 |
| v4 bc_base_train512_norm_10k | 122/128 (95.3%) | [90.2, 97.8] | 151.7 | 118/128 (92.2%) | [86.2, 95.7] | 29.9 | 61/64, 61/64 |

配对（v4 − v3）：k=50 −0.8 pp [−2.3, 0]，k=10 −3.1 pp [−7.0, 0]。两者 A/A 最大差都是 0。语言条件在首块层面两套权重都很强；错盘发生在搬运后段（READY 帧 119–326），开环首块分开率看不出这类失败。

## 7. 选择、冻结与后续门控

- 规则结果：`winner = null`（5/5 因错盘被门控），见 `eval_dev128b/comparison_dev128b.json` 和 `eval_dev128b/frozen_inference_policy_dev128b.json`。按规则不写新的 `inference_policy.json`；现行策略仍为 `bc_v3/bc_base_train512_10k/last`（ema_a035）。
- 赢家诅咒检查（ema_a035）：dev128 109/128 = 85.2%，dev128b 108/128 = 84.4%，差 −0.8 pp（非配对正态近似 95% [−9.6, +8.0]）。成功率没有回落，但错盘从 0/256 变为 2/256。
- 业务门槛（dev128b 点估计）：双指令 84.4% < 95% **未达**；错盘 0.8% ≤ 2% 达到；掉砖 0% ≤ 2% 达到。所以门槛未达，不能进入确认。工程门槛（双指令 ≥85%、错盘 ≤5%、掉砖 ≤5%）同样差一点：84.4% 比 85% 少 1 个布局。
- **更新（2026-12-03）**：协调会话随后把 DAgger 入口门控放宽为"错盘 ≤2% 且 0 碰撞"，第 1 轮已运行并被拒收（双指令 59/128，配对 −38.3 pp），P0 保持不变。详见 [SMOLVLA_SORT_DAGGER_REPORT_2026-12-03.md](SMOLVLA_SORT_DAGGER_REPORT_2026-12-03.md)。下面一条是当时的原始记录。
- **DAgger**：按协调方的预注册门控（"P0 有任何碰撞或错盘 READY，或双指令 <50%：停止并报告，不跑 DAgger"），P0 在 dev128b 上有 2 次错盘，所以本轮**不跑 DAgger**。工具已备好但未执行（见第 8 节）。我的看法是，DAgger 的纠偏样本正好覆盖"走错方向"的学生状态，对这类错盘有针对性；是否放宽这条门控请 Linan 决定。

## 8. 代码改动（均未提交）

- 新增：[sort_collect_dev_starts.py](../../scripts/vla/sort_collect_dev_starts.py)、[sort_fit_normalizer.py](../../scripts/vla/sort_fit_normalizer.py)、[sort_compare_arms.py](../../scripts/vla/sort_compare_arms.py)、[sort_dagger_corrections.py](../../scripts/vla/sort_dagger_corrections.py)（DAgger 纠偏采集：按学生指令回放到还原点并核对砖位，再由教师示范；未运行）、[tests/test_vla_sort_dagger.py](../../tests/test_vla_sort_dagger.py)。
- 修改：[eval_seeds.py](../../src/digital_twin_armigo/vla/eval_seeds.py)（登记 `SORT_DEV128B_RANGE`）；[sort_eval.py](../../scripts/vla/sort_eval.py)（可选 `--record-trace`，默认行为不变）；[sort_bc_train.py](../../scripts/vla/sort_bc_train.py)（可选 `--extra-dataset/--extra-frac` 按批次槽位 1:1 混合，默认行为不变）。
- 测试：`.venv/Scripts/python.exe -m pytest tests/test_vla_sort_dagger.py tests/test_vla_sort_carry.py tests/test_scene_suite_v3.py tests/test_vla_g0_protocol.py tests/test_vla_grpo_driver.py -q` → 48 passed, 3 skipped。

## 9. 预算

| 环节 | 墙钟 |
| --- | --- |
| dev128b 采集 | 370 s |
| 归一化拟合 | 约 3 分钟 |
| bc_v4 训练 | 6,562 s（1.82 GPU h） |
| 脚本对照 dev128b | 343 s |
| v3 ema / v3 zn+ema（与训练共用 GPU） | 2,869 s / 2,813 s |
| v4 baseline / zero_noise / ema | 1,068 s / 1,234 s / 1,397 s |
| 开环 v3 / v4 | 1,037 s / 719 s |

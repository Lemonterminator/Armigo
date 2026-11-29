# ACT 抓取 r3（MuJoCo 接触随机化 + 闭合对中奖励）结果，2026-11-29

设计见 `docs/vla/ACT_GRASP_R3_DESIGN_2026-11-29.md`。分支 `claude/r3-mujoco-robust-5600d3`，未 push。

## 结论（一段）

**r3 没有比 r1 更好。** 对中误差基本没收窄：垂直开口轴偏移（`eff_offset`）中位数 r3 2.5 mm、r1 3.1 mm，p90 6.9 对 7.3 mm，>3 mm 的比例 42% 对 50%，>5 mm 的比例 23% 对 24%；脚本是 0.4 / 1.8 mm、5% / 3%，差距仍在。MuJoCo 400 种子举起 r3 382、r1 383、r2 379、B 365、脚本 395；r3 对 r1 逐种子 1:2（p=1.0），对 r2 8:5（p=0.58），对 B 21:4（p=0.0009），对脚本 0:13（p=0.0002）。Isaac（CPU PhysX、默认刚性接触、400 种子留出，只评测一次）：r3 举起 **370**，r1 374，r2 360，B 337，脚本 383；r3 对 r1 为 2:6（p=0.29，差 4 个，不显著），对脚本 9:22（p=0.029），对 r2 18:8（p=0.076），对 B 36:3（p<1e-7）。r3 在 Isaac 上与 r1 的差距是 −4 个种子（−1.0 个百分点），没有补上，也没有证据说明 r3 更差。

## 做了什么

- `mujoco_cell/contact_dr.py`：默认关闭的接触 / 夹爪随机化（solref、solimp、摩擦、夹爪 kp / 力上限 / 阻尼 / 闭合速度上限），预设 `off` / `wide` / `hard`；关闭时模型逐位不变。
- `agent/grasp_probe.py`：闭合瞬间的对中度量（沿 / 垂直开口轴偏移、闭合前后爪砖接触力）。
- `vla/grpo.py`：对中奖励（`center_coef`，只作用于举起的 episode）和"全成功但奖励有差别"的组也算有信息（`shaped_min_std`）。
- r3 = 从 B 起步，r1 的超参，`--contact-dr wide --center-coef 0.3 --shaped-min-std 0.05`，60 次迭代，**取最后一个 checkpoint**（事先定好；训练中 det_success 0.91–0.94，未发散）。

## 1. DR 在 MuJoCo 里是否复现 Isaac 的退化（新种子 9500001–100，每格 100）

| 物理 | 脚本 | B | r1 | r2 | r3 |
|---|---|---|---|---|---|
| off | 100 | 91 | 95 | 95 | 95 |
| hard | 99 | 87 | 95 | 93 | 95 |

方向对（B 退化最多，闭合前擦碰力 p90：B 17.8 N、r1 4.1 N、r2 0.1 N，r3 0.8 N；夹持力中位数从约 15 N 升到约 31 N），幅度远小于 Isaac（B 84%、r1 93.5%、脚本 95.8%）。所以 MuJoCo 的 DR 不能替代 Isaac 评测。

## 2. 对中误差（闭合起始帧，MuJoCo）

400 种子，G0 协议、名义物理：

| | n | eff 中位 mm | eff p90 | >3 mm | >5 mm | 垂直轴 |b| 中位 / p90 | 总偏移中位 |
|---|---|---|---|---|---|---|---|
| r3 | 397 | 2.5 | 6.9 | 42% | 23% | 2.5 / 6.7 | 4.6 |
| r1 | 397 | 3.1 | 7.3 | 50% | 24% | 2.7 / 6.9 | 6.6 |
| 脚本 | 397 | 0.4 | 1.8 | 5% | 3% | 0.4 / 1.7 | 1.3 |

新种子 100 个（含 B、r2；老的 B / r1 / r2 数据没有 `eff_offset` 字段，由 across / along 重算）：eff 中位 / p90 = B 2.7 / 9.6，r1 3.2 / 8.6，r2 2.3 / 9.8，r3 2.6 / 9.6，脚本 0.5 / 1.8。在这 100 个种子上 r3 和 B / r2 没有区别。
说明：r3 总偏移小于 r1 主要是沿开口轴部分更小（r1 沿轴偏 5.7 mm，我们认为无害，奖励没有惩罚它）；垂直轴偏移只改善了一点点。

## 3. MuJoCo 400 种子举起数（g0 5100001–200 + det200 7100001–200）

| | g0 | det200 | 合计 |
|---|---|---|---|
| 脚本 | 197 | 198 | 395 |
| r1 it60 | 192 | 191 | 383 |
| r2 it40 | 192 | 187 | 379 |
| **r3 it60** | 193 | 189 | **382** |
| B | 183 | 182 | 365 |

r1 / 脚本的重跑与旧结果逐种子完全一致（0 个不同）。注意 r1 / r2 的 checkpoint 就是在这两个种子集上挑的，对 r3 的比较偏保守；r3 没有在上面挑过。`final` 种子集没动。逐种子表见 `per_seed_r3.csv`，完整数字见 `analysis.json`，脚本 `analyze.py`。

## 4. Isaac 400 种子留出评测

Isaac CPU PhysX，默认刚性接触，`--split train --cameras drift --localise vote --drift-alarm --replan-interval 50 --prior-source perceived --precision fp32 --workers 6`，r3 iter-0060 只评测一次，没用它选 checkpoint 或调参。脚本：`F:/scratch/r3/run_isaac_rigid.sh`；原始结果 `F:/scratch/r3/isaac-rigid/{g0,det200}`（g0 约 36 min、det200 约 35 min，共 71 min）。r1 / r2 / B / 脚本是 2026-11-28 的 Isaac 结果（`results/act_grasp_isaac_cross_engine_400_2026-11-28/per_seed.csv`）。

| | g0 | det200 | 合计 | 对应 MuJoCo |
|---|---|---|---|---|
| 脚本 | 195 | 188 | 383 | 395 |
| r1 it60 | 187 | 187 | 374 | 383 |
| **r3 it60** | 186 | 184 | **370** | 382 |
| r2 it40 | 177 | 183 | 360 | 379 |
| B | 170 | 167 | 337 | 365 |

逐种子配对（精确 McNemar，a 独有 : b 独有）：

| 比较 | a:b | p |
|---|---|---|
| r3 vs r1 | 2:6 | 0.29 |
| r3 vs 脚本 | 9:22 | 0.029 |
| r1 vs 脚本 | 9:18 | 0.12 |
| r3 vs r2 | 18:8 | 0.076 |
| r3 vs B | 36:3 | 3.6e-8 |

失败类型（Isaac）：r3 BRICK_LOST 13 / no_clamp 12 / BRICK_NOT_FOUND 4 / SEGMENT_FRAME_BUDGET 1；r1 12 / 8 / 4 / 1（另 unknown 1）；脚本 4 / 6 / 4 / 0（unknown 3）；B 20 / 37 / 4 / 1；r2 19 / 16 / 4 / 1。r3 与 r1 只在 8 个种子上结果不同（r3 独有 5100050、5100125；r1 独有 5100108、5100158、5100199、7100042、7100046、7100072）。BRICK_NOT_FOUND 的 4 个种子三者相同，是感知问题，不是接触。

按"Isaac 举起数 / MuJoCo 举起数"看，r3 Isaac 比 MuJoCo 少 12 个，r1 少 9 个，r2 少 19 个，B 少 28 个，脚本少 12 个（脚本的 Isaac 退化是引擎本身的）。r3 相对 r1 的跨引擎退化略大，但差别在噪声内。

**未做**：柔性接触（`ARMIGO_ISAAC_ALIGN`）那一套没有跑。该开关在 isaac-gripper-align 分支，我没有合并；按该会话的要求，也没有再启动任何 Isaac 进程。

数据：`per_seed_isaac_rigid.csv`、`isaac_rigid_analysis.json`、`analyze_isaac.py`。

## 局限与可能的原因

- 结论依赖的前提：Isaac 评测和 MuJoCo 400 种子都是单次、单 checkpoint，r3 与 r1 的差（MuJoCo 1 个、Isaac 4 个种子）都在 McNemar 噪声内，所以更准确的说法是"r3 没有改善，也没有明显恶化"。
- DR 的范围在 MuJoCo 里只造成很小的退化，没有把策略推到 PhysX 那样的刚性端；wide 下训练的 r3 与 r1 没有可见差异，说明训练信号太弱。
- 对中奖励的期望强度偏小（约 0.09 的平均惩罚），且对中偏差主要来自垂直轴上的开环误差，60 次迭代、lr 1e-6 不足以把它拉下来；脚本的对中靠闭环 / 精确路径点，策略的残差输出可能够不到。
- 没试：更大的 `center_coef`、更长的训练、把对中偏差作为监督信号（DAgger 式）、闭合前的腕相机反馈。这些是下一步，而不是这个 checkpoint 能解决的。

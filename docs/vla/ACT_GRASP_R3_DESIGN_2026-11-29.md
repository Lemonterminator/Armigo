# ACT 抓取 r3 设计：MuJoCo 内的接触随机化 + 闭合对中奖励（2026-11-29）

目标：让 ACT 抓取策略在 Isaac（PhysX 硬接触）留出测试上更稳。Isaac 只做留出评测，不用来训练、选超参或挑 checkpoint；所有改进在 MuJoCo 里做。

## 1. 问题（来自 `results/act_grasp_isaac_cross_engine_400_2026-11-28`）

- 400 种子：MuJoCo 脚本 395 / r1 383 / r2 379 / B 365，Isaac 脚本 383 / r1 374 / r2 360 / B 337。Isaac 上 r1 显著好于 r2（20:6，p=0.009），MuJoCo 上两者打平。
- 原因是接触，不是时序：ACT 闭合时 xy 偏离 3–10 mm（脚本 ≤2 mm）。MuJoCo 的软接触容忍这种偏差（擦到 0.6 N，砖滑回两爪之间），PhysX 擦到就是 30–200 N，把砖推走或挤飞。闭合帧在两个引擎只差 1–2 帧。
- 所以有两条互补的路：(a) 让策略在更硬的接触下训练，使它对"擦到"有容忍；(b) 让它闭合时更对中，少擦到。

## 2. 接触 / 夹爪域随机化（`mujoco_cell/contact_dr.py`）

`Cell(contact_dr=ContactDR(...))`，默认 `None`，此时模型逐位不变（`tests/test_contact_dr.py`）。每个 episode 抽一次参数：

| 参数 | 作用对象 | 范围（`wide`） | 名义值 |
|---|---|---|---|
| `contact_tc_scale` | 夹爪 + 砖碰撞体的 solref 时间常数 | ×0.45–1.5（下限 2.2×物理步长 = 4.6 ms） | 0.01 / 0.009 s |
| `solimp_hard` | solimp 在名义 (0.9, 0.95, 0.001) 与硬 (0.99, 0.999, 0.0003) 之间插值 | 0–1 | 0 |
| `pad_friction_scale` / `brick_friction_scale` | 夹爪 / 砖滑动摩擦 | ×0.7–1.4 / ×0.8–1.25 | 1 |
| `gripper_kp_scale` | 夹爪位置执行器刚度 | ×0.7–3 | 30 |
| `gripper_effort_scale` | 夹爪力上限 | ×0.8–3.5 | 0.55 N·m |
| `gripper_damping_scale` | 夹爪阻尼 | ×0.6–2 | 2.5 |
| `close_rate_rad_per_frame` | 夹爪指令下降速度上限（40% 概率抽到） | 0.06–0.25 rad/帧 | 无上限 |

预设：`off`（默认）、`wide`（训练 / 鲁棒评测）、`hard`（只取硬端，压力测试）。参数由布局哈希得到，所以同一 seed 的 GRPO 组内 8 条 rollout 物理一致（组内相对优势只比较策略），重跑可复现。开关：`eval_act_grasp.py --contact-dr`、`eval_g0_protocol.py --contact-dr`、`grpo_act_grasp.py --contact-dr / --det-eval-contact-dr`。

范围参考 Isaac 遥测（擦到 31 N 对 MuJoCo 0.6 N，夹持 84–209 N 对 7 N，见 `rerun_tel.py` 的输出）：刚度和夹爪力往硬、强端拉到 ×2–3。夹爪驱动参数的最终取值由另一个会话（isaac-gripper-align）核对，这里只选宽范围，不依赖其结论。**验证**见 §5：DR 在 MuJoCo 里是否复现 Isaac 的退化与排序。

## 3. 对中误差的度量与奖励

**度量**（`agent/grasp_probe.py`，真值，只读）：在夹爪指令首次低于 0.3 rad（开始闭合）的那一帧，记录 TCP 到砖中心的水平偏移，分解为沿开口轴（定爪→动爪）和垂直开口轴，另记砖被推走的距离、闭合前 / 后的最大爪砖接触力。写进每个 `grasp_trial` 结果的 `centering` 字段，`eval_act_grasp` 汇总出中位数、p90、>3 mm、>5 mm 比例。

**奖励**（`vla/grpo.py::RewardConfig`）：`reward = lifted − center_coef × clip((eff_offset − 2 mm) / (8 mm − 2 mm), 0, 1)`，其中 `eff_offset = hypot(垂直轴偏移, max(|沿轴偏移| − 6 mm, 0))`。DR 验证时发现总偏移不能区分各组（r1 总偏移最大、沿轴 5.7 mm，却是 Isaac 上最稳的），沿开口轴的偏移基本无害，所以只惩罚垂直轴偏移和沿轴超过 6 mm 的部分，只作用于举起的 episode（失败仍是 0，所以对中奖励不会让"不夹"比"夹起来"更好；`center_coef < 1`）。r3 取 `center_coef = 0.3`：偏 8 mm 以上的举起比对中的举起少 0.3。

**组过滤**：r1 / r2 里全成功的组被丢弃（二值奖励无信号）。r3 加 `shaped_min_std = 0.05`：全部举起、但奖励（对中）在组内有差别的组也算有信息。全失败的组仍然丢弃。

为什么是奖励而不是监督 / DAgger：r1 的 DAgger 失败过（失败点没标签）；腕环 / 腕相机反馈需要改输入契约；奖励塑形只改训练，推理接口、checkpoint 格式、G0 评测都不变。

## 4. r3 训练配方

- 起点和 r1 / r2 相同：B（`C:/scratch/reverse-act/ablate/clean-lr1e-4/best`），这样 r3 对 r1 的差别只来自 DR + 对中奖励，而不是多训了几步。
- 超参照搬 r1（lr 1e-6，主干 2e-7，1 epoch，固定 β=0.02，σ=0.03，每次 8 个有信息的组，G=8，16 个 worker，种子从 6100001 起）。
- 新增：`--contact-dr wide --center-coef 0.3 --shaped-min-std 0.05`。确定性检查（`det_eval`，每 10 次迭代，det200 前 64 个种子）只看名义物理。
- **选 checkpoint 的规则事先定死**：先小规模跑通（2–3 次迭代），再跑 60 次迭代，**取最后一个**（iter-60，与 r1 的推荐点同样的迭代数）。不用 400 种子或 Isaac 结果挑选；训练日志里的 `det_success` 只用于确认训练没有发散。

## 5. 验证与评测计划

1. **DR 的有效性**（`F:/scratch/r3/drval`，100 个全新种子 9500001–9500100，不在任何保留区）：脚本 / B / r1 / r2 在 `off`、`wide`、`hard` 下的举起数和闭合对中分布。期望：`hard` / `wide` 下 B 退化最多、r1 好于 r2、脚本最稳——也就是复现 Isaac 的排序。
2. **对中误差分布**：在 off 下得到 r1 / r2 / 脚本的基线分布（中位数、p90、>3 mm 比例），r3 训练后和它们比较，看 3–10 mm 是否收窄。
3. **r3 的 MuJoCo 400 种子评测**（G0 协议，5100001–200 + 7100001–200）：和 r1、r2、B、脚本做逐种子配对 McNemar；另测 `wide` 物理下 r1 和 r3 的差。
4. **Isaac 400 种子留出**（`--engine isaac --isaac-physics cpu`，≤6 workers，约 360 trial/h，400 trial ≈ 1.1 h）：只评测一次 r3，与 r1 的 374 做配对。
5. 种子集说明：g0 / det200 已经是开发集（r1 / r2 的 checkpoint 就是在它们上挑的），所以在上面 r1 / r2 的数字带有选择偏差（对 r3 的比较偏保守）；`final`（8100001–8100400）保留给最终冻结后的单次测试，本轮没有动它。

## 6. 结果（2026-11-29，详见 `results/act_grasp_r3_2026-11-29/README.md`）

- r3（iter-60，事先定好取最后一个）：MuJoCo 400 种子 382（r1 383，r2 379，B 365，脚本 395），Isaac 刚性接触 370（r1 374，r2 360，B 337，脚本 383）。r3 对 r1 在两个引擎上都没有显著差别（MuJoCo 1:2，Isaac 2:6）。
- 对中误差没有明显收窄（垂直轴 `eff_offset` 中位 / p90：r3 2.5 / 6.9 mm，r1 3.1 / 7.3 mm，脚本 0.4 / 1.8 mm）；DR 在 MuJoCo 里只复现了退化的方向（B 最差），幅度远小于 Isaac。
- 结论：这版 r3（宽范围接触 DR + coef 0.3 的对中奖励，60 次迭代）没有改善 Isaac 上的鲁棒性。没试的方向：更强的对中奖励、更长训练、监督式的对中修正、腕相机闭环。

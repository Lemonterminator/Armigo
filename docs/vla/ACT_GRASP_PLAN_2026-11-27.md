# 用 agent 录制轨迹训练 ACT 抓取技能：计划（待独立审核）

日期：2026-11-27。状态：**计划，未开训**。作者：Claude（Armigo 项目线程），应 Linan 要求写成自包含文档，供其他 agent 独立审核。
架构图：[act_grasp_architecture.svg](act_grasp_architecture.svg)（同目录）。

审核者请注意：文中所有数字都给出了来源路径，可在 Linan 的机器（MonsterAI）上复核。路径中 `E:/digital_twin_armigo` 是代码仓库（GitHub `Lemonterminator/Armigo`），`E:/scratch` 和 `C:/scratch/reverse-act` 是实验输出，`D:/Armigo_data_v2/runs` 与 `E:/Armigo_data_v2_r2/runs` 是 agent 回合数据。

---

## 0. 一句话

把 Armigo 分拣任务中的 **抓取 + 抬升（pick）** 交给一个 ACT 策略，其余流程（定位、重标定、检测、选碗、放置）仍由现有 LangGraph agent 和脚本专家完成。训练数据来自约 7,500 条已录制 agent 成功回合中截取的抓取窗口（需在 MuJoCo 中重渲染图像），加上已有的 985 条"反演抓取示范"。ACT 额外接收控制器给出的抓取目标，负责最后几厘米的闭环对准与夹持。BC 先行，只有 BC 不过门槛时才上 DAgger，标签由反演规划器逐帧给出。

---

## 1. 背景：系统与任务

- **任务**：MuJoCo 中的 SO-101 六轴机械臂（5 关节 + 夹爪），从桌上抓起一块积木，经顶视和腕部相机检查六个面是否有十字缺陷，然后放进对应的碗（缺陷进 pink，正常进 green）。场景里有杂物、干扰物和随机光照。
- **控制频率** 30 Hz。动作 = 6 维绝对关节目标（rad），经 `TwinMujoco._apply_target`（关节限位 + 指令滤波）执行。
- **当前策略**：LangGraph agent（`src/digital_twin_armigo/agent/twin_graph.py`），节点为 `prepare → localize → choose_view ↔ scan_wrist / present_bottom → recover / place → evaluate`。运动由脚本专家生成，并切分成 12 类"片段"（`agent/student_rollout.py` 中的 `SEGMENT_KINDS`），包括 `grasp`、`lift`、`carry_to_bowl` 等。
- **感知条件（camera_condition）**：
  - `fixed`：顶视相机外参准确。
  - `recal`：外参带标定抖动（`jitter_extrinsic`）。
  - `drift`：相机在会话中物理漂移。现在默认开启漂移告警：腕环修正或桌面高度异常时触发一次重标定（`drift_alarm=True`）。
- **抓取片段的实际形态**（来自回合事件流）：`return_ready` 之后从 ready 姿态开始，`grasp` 段固定 89 帧，结束原因始终为 `done`，因为它是一段按时长执行的脚本，是否夹住要靠之后的夹持检查判断。随后是约 41 帧的 `lift`。控制器选定的腕部 roll 写在指令里，例如 "Use a wrist roll of -2.1 degrees"。

---

## 2. 已有证据

### 2.1 全流程分段 ACT（S9–S11，2026-11-19 至 11-22）

报告：`docs/vla/S10_ACT_BASELINE_02_REPORT_2026-11-20.md`、`S10_ACT_ROLL_03_REPORT_2026-11-20.md`、`S11_DAGGER_01_REPORT_2026-11-21.md`、`PILOT_COLLECTION_REPORT.md`。评测结果：`E:/scratch/*-eval/eval_summary.json`。

- 数据：pilot 248 条训练 / 52 条验证（31.7 万帧）。
- 一个 ACT 覆盖全部 12 类片段，在 60 个验证布局上的分拣成功数（教师 57/60，门槛 40/60）：

| 模型 | 分拣成功 |
|---|---|
| s9-act-baseline-02 | 0 |
| s9-act-roll-03（replan 50） | 2 |
| s11-control-01 | 7 |
| s11-long-03 | 14 |
| s11v2-ctrl30k | 15 |
| s11v2-fit30k（原地抓取恢复 DAgger） | 18 |

- 首次失败几乎都在**第一次抓取**（`no_clamp`）。已经查明的原因有两个：
  - roll 多模态被 L1 平均：把 roll 作为条件加进 state 后已修复。
  - 抓取位置精度不够：靠近砖块时关节 0–2 偏差中位数约 0.08 rad，闭环下比开环大约翻倍。
- S11 v1 DAgger 没有带来提升：接管发生在片段开头，而且恢复方式是整段重置，结果等于又加了一批普通教师示范。v2 改成原地恢复，18 对 15/60，差异不显著。

### 2.2 只做抓取的 ACT："反演示范"（2026-11-25）

代码在分支 `claude/reverse-act-demos-dbc45c`（**未合入 origin/main**），包括 `scripts/vla/reverse_grasp_demos.py`、`agent/act_grasp.py`、`scripts/vla/eval_act_grasp.py`。数据与结果在 `C:/scratch/reverse-act/`。

- **反演示范的生成方法**：
  1. 在真值上规划抓取候选，模拟验证能夹紧并抬起。
  2. 从抓取悬停位姿出发，**反向**规划一条无碰撞的 min-jerk 路径，终点是随机的收拢或 ready 姿态（start = mix，含靠近砖块的起点）。
  3. 从该起点**正向**执行并录制，执行时带 latency 2 和 0.5° backlash 两种非理想性。
  4. roll 取 canonical：在对称解里选最接近当前腕部 roll 的那个。
- **数据规模**：`gen-train` 1000 例中 985 例成功，`gen-val` 100/100。训练样本 14.7 万条（grasp 102,542，lift 44,325）。
- **训练（train-01）**：从 `E:/scratch/s11-long-03/best` 热启动，20k 步，lr 1e-5，val action MAE 从 0.030 降到 0.0187 rad，S9 结束头门槛未通过。
- **闭环抓取评测**：drift，60 例，种子 3001201–3001260，`eval/summary.json`，下表为举起数：

| 臂 | 举起 |
|---|---|
| 脚本（close 1.3） | 27/60 |
| ACT step 10k + guard | 27/60 |
| 脚本 + ring | 39/60 |
| ACT step 10k + guard + ring | 31/60 |
| 脚本 + vote 定位 + ring | 50/60 |

- 结论：ACT 能追平同感知条件下的脚本，但没有超过。**step 20k 和"ACT + vote"都还没做过闭环评测。**

### 2.3 重标定后的脚本基线（当前对照）

来源：`C:/scratch/reverse-act/drift-alarm-revision/REPORT.md`。纯形状 vote，descend-close 1.3，每批 60 例：

| 种子 | recal 举起 | drift（开告警）举起 |
|---|---|---|
| 3001261–3001320 | 58 | 58 |
| 3001321–3001380 | 58 | 55 |
| 3001381–3001440 | 58 | 58 |

**脚本抓取现在约 95%。** ACT 要证明价值，标准布局上至少追平，增益则应来自脚本开环处理不了的情况。

### 2.4 可用的 agent 回合数据

对两个数据根目录做了全量扫描（`episode.json`）：共 9,215 回合，其中 SUCCESS 且 `student_eligible` 的有 **7,504** 条（drift 3,106 / fixed 2,334 / recal 2,064），全部是单分支、无 rewind。

- 每个回合包含：
  - `branch-0/actions.npz`：state、action、gripper_cmd、phase、segment、is_blind、is_takeover、supervise_action、接触力等，30 fps。
  - `events.jsonl`：片段起止、感知、检查点等事件。
  - `replay/scene.json`：布局、相机 fovy、光照、杂物。
  - `replay/motion.npz`：每帧 30 个几何体的位姿。
  - 若干关键帧 PNG。
- **没有视频。** 重渲染工具已经有了：`agent/deferred_video.py`（在 `origin/claude/project-thread-cbl5wo` 等分支上），只接受 SUCCESS 且 eligible 的回合，按帧回放关节和自由体位姿，渲染 wrist、top_rgb、top_depth（带确定性 D415 噪声），并校验几何对齐误差 ≤ 5 mm。
- 抽样 400 回合：361 条有 1 次抓取，13 条有 2 次（原地重试），26 条没有抓取（早期失败）。抓取前一段 382 次是 `return_ready`，5 次是 `prepare`。
- 窗口规模估计：约 7.5k 条 × 约 130 帧，合计约 100 万帧，约为反演数据的 7 倍。
- **同一布局会出现在多种条件和多次重跑中**，独立布局数明显少于 7.5k，尚未统计。

---

## 3. 设计

### 3.1 职责划分

ACT 只负责 **pick**（原 `grasp` + `lift` 合并，约 130 帧）：从 ready 姿态出发，下降、对准、夹紧、抬起。

以下仍由控制器负责：定位、vote、腕环、漂移告警与重标定、roll 选择、夹持校验、失败恢复。理由：

1. 感知加重标定已经做到约 95%，没有必要让 ACT 从图像重新学一遍全局定位。
2. ACT 的价值在闭环：脚本 89 帧开环下压，看不到接触，也无法应对砖块在下压过程中被推动。
3. 运行方式沿用 `agent/act_grasp.py` 的 `HybridTwin`：其余技能交给专家，只把 pick 交给学生。

### 3.2 输入

| 输入 | 现状（contract v1） | 提议 |
|---|---|---|
| 图像 | top_rgb_v2、top_depth_v2、wrist，当前帧 | 不变（保证能从 train-01 热启动）。wrist 最关键，它不受顶视漂移影响 |
| state | 38 维（布局见架构图；`vla/contract.py`，`STATE_DIM = 38`） | 增至 44 维：`[38:44]` = 抓取目标 x, y, z（基座坐标系）、sin yaw、cos yaw、腕环接受位 |
| 语言 | 不进 ACT | 不变 |

- 抓取目标来自控制器在 vote、腕环和（必要时）重标定之后的砖块估计，也就是脚本规划实际使用的那个值。
- **目标加噪**：训练时对目标的 xy 加 2–5 mm、yaw 加几度扰动，标签保持不变。目的是让模型把目标当先验，用 wrist 图像修正，而不是照抄脚本；不做这一步，模型上限就是脚本。
- **备选方案**：直接给规划好的 pre-grasp `target_q`（6 维），省掉 IK 学习，但更依赖规划。默认用笛卡尔目标，`target_q` 作为消融项。

### 3.3 输出

- 动作块：H 步 × 6 维绝对关节目标（rad），第 6 维为夹爪。
- **H 从 100 改为 50**，执行时每 25 帧重新预测，或者用 temporal ensembling。S10 的结论是 H=100 时整段下压都是开环的，而 replan 10 会因为起步慢于教师而停滞，replan 50 效果最好。H=50 配 replan 25 是两者之间的折中，需要消融验证。
- End-Step Head：pick 的结束可以由控制器的夹持检查加抬升高度来判断。结束头保留，但只作辅助，不作为结束条件。

### 3.4 数据

1. **agent 抓取窗口**：从 7,504 条成功回合中，按 `events.jsonl` 的 `segment_kind ∈ {grasp, lift}` 截取第一次成功的 pick（之后没有 `BRICK_LOST` / `no_clamp`），只渲染窗口内的帧。
   - 标签就是录制的 action。
   - 需要从事件或检查点中恢复抓取目标（脚本规划用的砖块估计）。**这一点需要在 P0 确认数据里是否有记录**，如果没有，需要从 `brick_localised` / `ring_localised` 事件里重建。
2. **反演示范**：985 + 100 条，提供起点多样性（靠近砖块的起点）。
3. **roll 不一致**：agent 用的是规划器按间隙评分选出的 roll，反演示范用的是 canonical roll（986 例中有 854 例两者相同）。两边都把**实际执行的 roll** 写进 state `[36:38]`。
4. **划分**：按 `layout_id` 划分 train/val，避免同一布局在不同条件或重跑中泄漏。闭环评测使用新种子。
5. **条件**：三种条件都用。旧的 drift 回合（D 盘，开告警之前）仍然可用于训练，因为成功窗口的标签与真值一致。验证和评测只用开了告警的数据。
6. **第一版只用成功窗口**。失败抓取的标签是"按错误感知执行的脚本"，不能直接用；如果要用，见 P4 的重打标签。

### 3.5 训练

- **BC**：损失 = masked L1 + 10·KL + 0.1·CE(end)。掩码、填充、盲帧规则沿用 `vla/dataset.py` 现有实现。
- **初始化**：从 `C:/scratch/reverse-act/train-01/best` 加载（或最后一个 checkpoint）。state 投影层因为维度从 38 变为 44，需要重新初始化。用 `--normalizer-from` 保持动作归一化一致。新增 state 维度的统计量从新数据计算。
- **三组等步数对照**：A 只用反演数据；B 只用 agent 窗口；C 两者混合。步数按 P1 的样本量定，至少 3 个 epoch，并记录 val 曲线是否已经收敛。
- **DAgger（条件触发）**：如果 BC 在 P3 中任一条件低于 55/60，而且失败集中在"靠近砖块时偏离"，就跑 1–2 轮。
  - **标注器**：反演规划器从学生实际访问到的状态出发，按真值目标重新规划出 pick 轨迹，作为该帧的标签。这是经典 DAgger 的逐帧重标注，不是 S11 的人工接管式 HG-DAgger。
  - 每轮 60 个训练布局。
  - 对照组：从同一 checkpoint 只多训相同步数，沿用 S11 做法。
  - 停止规则：连续两轮改善小于 2 个百分点就停。

---

## 4. 分阶段计划与门槛

| 阶段 | 内容 | 产物 | 门槛 / 决策 |
|---|---|---|---|
| **P0 清单与验证**（约半天，CPU） | ① 扫描全部回合，建抓取窗口表：条件、layout_id、drift_alarm、是否抓起、roll、起始 q、窗口帧范围、抓取目标是否可恢复 ② 每种条件抽 20 条重渲染，与存下的关键帧 PNG 做像素比对，drift 条件重点检查 ③ 统计独立布局数 | `grasp_windows.parquet`、重渲染比对报告 | 重渲染与关键帧 PSNR/像素差在预定阈值内（尤其 drift 的顶视相机位姿）；抓取目标可恢复率 ≥ 95%。不通过就停下来修 |
| **P1 导出** | 只渲染窗口帧（含窗口前若干帧作为历史），导出 LeRobot 分片，contract 扩为 44 维 state | 训练/验证数据集 + manifest | 回读校验（条数、帧数、解码抽样），和现有 pilot 导出的检查一致 |
| **P2 训练** | A/B/C 三组，H=50；另做一组 H=100 作对照 | checkpoint、val 曲线 | 离线：pick 段 val MAE、目标加噪下的 MAE、夹爪闭合时刻误差 |
| **P3 闭环评测** | `eval_act_grasp.py`，drift / recal / fixed 各 60 个新种子；脚本臂 = vote + ring + 告警，close 1.3；另加一组 S5 扰动（抓取前或下压中移动砖块） | 举起数、首次失败、碰撞、每例耗时 | **标准布局：每种条件 ACT ≥ 55/60，且碰撞不多于脚本；扰动组：ACT 显著高于脚本**。只满足前者 = 追平；两者都满足 = 值得接进整回合 |
| **P4 按需** | DAgger（3.5）；或对失败抓取做反演重打标签 | — | 见 3.5 |
| **P5 整回合** | HybridTwin 跑完整分拣，对比 agent 基线 | 分拣成功率 | 不低于 agent 基线减 2 个百分点 |

统计说明：60 例中每例约 1.67 个百分点；55/60 与 58/60 的差异不显著，需要逐布局配对比较，并给出 95% 区间。

---

## 5. 主要风险

1. **被脚本封顶**：BC 模仿的是开环脚本。缓解措施：目标加噪、反演示范的起点多样性、DAgger 逐帧重标注。
2. **选择偏差**：只用成功窗口会偏向容易的布局。不过脚本现在约 95% 成功，偏差有限。
3. **协变量偏移**：agent 窗口的起点都是 ready 姿态。缓解措施：混入靠近砖块的起点，并用短 chunk 加重新预测。
4. **重渲染保真度**：drift 下的真实相机位姿能否被 `deferred_video.py` 正确还原，目前未验证（它从 `task.json` 的 case 重建场景）。
5. **抓取目标可能没有记录**：如果 actions.npz 和事件里都没有脚本实际使用的目标，需要重建，可能有误差。
6. **代码分散在未合并的分支上**：反演示范、act_grasp、deferred_video、漂移告警各在不同分支。开工前需要先确定在哪个分支上工作并合并依赖（建议从包含全部内容的最新分支开一个工作树）。
7. **算力**：每帧渲染 3 路 512×512。约 100 万帧需要先实测吞吐再排期。

---

## 6. 请审核者重点回答的问题

1. ACT 接收控制器给的抓取目标，会不会削弱"策略学习"的研究价值？还是说这是正确的职责划分？笛卡尔目标和 `target_q` 选哪个？
2. 目标加噪（2–5 mm）的幅度是否合适？是否应该按实际感知误差分布（重标定后 XY 误差中位数约 0.4–0.6 mm）来采样，再加上长尾？
3. 用 H=50 + replan 25 替换 H=100，是否会重现 S10 中 replan 10 的"起步慢、拖后、停滞"问题？是否应该改用 temporal ensembling？
4. 用反演规划器做逐帧 DAgger 标注，是否存在标签与时间相位不一致的问题（min-jerk 轨迹的时长取决于起点）？是否需要在 state 里加入"剩余时间"或去掉片段帧数？
5. P3 的门槛（标准 ≥55/60 且扰动组显著更好）是否足以说明值得接入？扰动组应该设多少例？
6. 只用成功窗口、按 layout 划分、旧 drift 数据可用于训练：这三点有没有漏掉的泄漏或偏差？
7. 还有什么更便宜的实验，可以在 P1 之前就否掉这个方向？例如先用现有 train-01 跑一次"ACT + vote + 告警"闭环。

---

## 7. 附：关键路径索引

| 内容 | 路径 |
|---|---|
| ACT 模型封装 | `src/digital_twin_armigo/vla/models.py`（`ACTWithEndHead`、`EndStepHead`） |
| state 契约 | `src/digital_twin_armigo/vla/contract.py` |
| 数据集与掩码 | `src/digital_twin_armigo/vla/dataset.py` |
| 训练入口 | `scripts/vla/train.py`（`--normalizer-from` 在 reverse-act 分支） |
| 闭环抓取评测 | `scripts/vla/eval_act_grasp.py`、`src/digital_twin_armigo/agent/act_grasp.py` |
| 反演示范 | `scripts/vla/reverse_grasp_demos.py` |
| DAgger | `src/digital_twin_armigo/vla/dagger.py`、`scripts/vla/run_dagger_iter.py` |
| 重渲染 | `src/digital_twin_armigo/agent/deferred_video.py` |
| 原理指南 | `docs/vla/VLA_ACT_DAGGER_GUIDE.md`、`docs/vla/STUDENT_INPUTS.md` |
| 反演 ACT 结果 | `C:/scratch/reverse-act/{train-01,eval,gen-train,gen-val}` |
| 漂移告警验收 | `C:/scratch/reverse-act/drift-alarm-revision/REPORT.md` |
| 全流程 ACT 结果 | `E:/scratch/{s9-*,s10-*,s11-*,s11v2-*}` |

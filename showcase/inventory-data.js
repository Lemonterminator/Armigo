window.ARMIGO_SHOWCASE_DATA = {
  meta: {
    project: "Armigo Digital Twin",
    branch: "main",
    commit: "b42abdc",
    defaultLang: "zh",
    defaultTheme: "dark"
  },

  heroKpis: [
    {
      value: "2.30 mm",
      label: "跨引擎 TCP 轨迹 RMSE",
      detail: "597 帧同控轨迹回放（Isaac Lab 联合环境内 MuJoCo 3.12.0 vs OvPhysX），最终 XY 矢差仅 3.20 mm",
      source: "results/verification-physics-v2/AUDIT_REPORT.md"
    },
    {
      value: "6.70×",
      label: "MuJoCo 仿真重构提速",
      detail: "3 回合仿真墙钟 25.53 s → 3.81 s（双进程 3.21 s），渲染同步提速 2.94×；测于 Isaac Lab 联合环境（MuJoCo 3.12.0）",
      source: "results/verification-2026-11-17/REPORT.md"
    },
    {
      value: "540 / 540",
      label: "R6 碗 + 夹爪卡滞回归",
      detail: "矩阵与留出组合全通过；120/120 随机布局通关，660 回合 0 误报 / 0 漏报",
      source: "docs/GRIPPER_BLOCKED_STATE.md"
    },
    {
      value: "92.75%",
      label: "SmolVLA 分拣闭环成功率",
      detail: "冻结 P1 策略 + 噪声空间 RL（DSRL）：confirm400 三个噪声种子 1113/1200，P1 为 986/1200（82.2%），+10.6 pp [8.25, 13.1]",
      source: "docs/vla/SMOLVLA_SORT_DSRL_RESULT_2026-12-06.md"
    }
  ],

  overviewSteps: [
    {
      num: "01",
      title: "资产建模与双引擎对齐",
      subtitle: "Blender · MJCF · OpenUSD · R6 凸分解",
      summary:
        "沉淀 LEGO 2x2/2x3/2x4 与 20 cm 分拣碗的 Blender 程序化场景、SO-101 MJCF/STL 运动学链及带 wrist_cam 与 PhysX 凸分解的 OpenUSD 层；通过 R6 方盒底+336 凸楔形壁解决 MuJoCo 薄壳穿透与接缝水平法线缺陷。",
      tags: ["Blender", "OpenUSD", "MJCF", "R6 凸分解"]
    },
    {
      num: "02",
      title: "物理审计与感知防泄露",
      subtitle: "v2-audited · 240 Hz 子步 · D415 相机平面 · GripperMonitor",
      summary:
        "以 TDD 反例驱动重构评估器，分离跟踪滞后与实测力矩饱和，引入 8 子步碰撞聚合与相机坐标系 D415 退化模型；构建四状态夹爪卡滞监控与严格脱敏门禁，确保规划器不触碰仿真真值。",
      tags: ["v2-audited", "240 Hz 子步", "D415 退化", "防泄露"]
    },
    {
      num: "03",
      title: "六面巡检与 VLA 蒸馏闭环",
      subtitle: "LangGraph · PatchCore · 16-Env RTX · LeRobot v3",
      summary:
        "结合腕部/顶视手眼标定与 PatchCore 表面异常检测，由 LangGraph + Qwen/规则策略编排六面巡检与断点回溯；以脚本教师示范蒸馏 ACT 抓取与 SmolVLA 分拣学生，再用 GRPO 与噪声空间 RL（DSRL）补齐闭环差距：分拣 82.2% → 92.75%。",
      tags: ["LangGraph", "PatchCore", "Isaac 16-Env", "LeRobot v3"]
    }
  ],

  repoStats: [
    {
      label: "3D 与渲染资产",
      value: "59",
      detail: "assets/ 下含 Blender 源工程、OBJ/STL 网格、MJCF 与 OpenUSD/PhysX 道具"
    },
    {
      label: "核心源码文件",
      value: "85",
      detail: "src/digital_twin_armigo/ 含 83 个 Python 模块及 agent/catalog 两套原生看板"
    },
    {
      label: "工程与实验文档",
      value: "21",
      detail: "docs/ 含 13 篇设计/审计/VLA 报告与 8 张可切换 SVG 架构图"
    },
    {
      label: "实验结果与媒体",
      value: "333",
      detail: "results/ 涵盖物理审计、Isaac Stage 1-3、失败回放、手眼标定与异常检测"
    },
    {
      label: "标定配置与套件",
      value: "24",
      detail: "config/ 含 SHA-256 锁定物理规范、相机标定矩阵及 train/val/test 切分"
    },
    {
      label: "脚本 / 测试 / 图谱",
      value: "125",
      detail: "61 自动化脚本 + 61 单元测试文件 + 3 份 Graphify 图谱产物（2,911 节点）"
    }
  ],

  inventoryCategories: [
    { id: "all", label: "全部" },
    { id: "assets", label: "3D 与渲染资产" },
    { id: "code", label: "核心源码模块" },
    { id: "docs", label: "架构与工程文档" },
    { id: "results", label: "实验报告与媒体" },
    { id: "config", label: "标定配置与图谱" }
  ],

  inventoryItems: [
    // assets (7)
    {
      id: "asset-lego-blender",
      category: "assets",
      subcategory: "Blender 程序化资产",
      title: "LEGO 积木程序化渲染场景",
      path: "assets/blender/lego_bricks/preview.png",
      summary: "基于 2x2 / 2x3 / 2x4 STL 模型的随机着色展示场景（含 lego_random_color.py 与 .blend 工程）。",
      metric: "3 种砖型 · 1.65 MB 预览",
      tags: ["Blender", "STL", "Duplo"],
      previewType: "image",
      previewSrc: "assets/blender/lego_bricks/preview.png"
    },
    {
      id: "asset-plate-blender",
      category: "assets",
      subcategory: "Blender 程序化资产",
      title: "200 mm 分拣碗旋转成型模型",
      path: "assets/blender/plate_bowl/preview_plates.png",
      summary: "20 cm 塑料分拣盘/碗几何建模与材质展示，作为 R6 凸分解壁剖面与粉/绿双碗的几何基准。",
      metric: "200 mm 直径 · 336 凸楔形基准",
      tags: ["Blender", "OBJ", "分拣碗"],
      previewType: "image",
      previewSrc: "assets/blender/plate_bowl/preview_plates.png"
    },
    {
      id: "asset-sim-keyframes",
      category: "assets",
      subcategory: "Blender 仿真动画",
      title: "分拣工位升级仿真关键帧",
      path: "assets/blender/sim_scene/frame_0000.png",
      summary: "sorting_cell_sim_0000_upgraded.blend 渲染出的第 0 帧工位视图，与 MuJoCo 验证帧逐位比对。",
      metric: "4 关键帧 · 0000–0380",
      tags: ["Blender", "关键帧", "对齐基准"],
      previewType: "image",
      previewSrc: "assets/blender/sim_scene/frame_0000.png"
    },
    {
      id: "asset-mujoco-check",
      category: "assets",
      subcategory: "MuJoCo 场景校准",
      title: "MuJoCo 分拣工位渲染校验帧",
      path: "assets/blender/sim_scene/mujoco_cell_check.png",
      summary: "MuJoCo 工位渲染核验图，用于直观校验相机视角、积木摆放与粉/绿分拣碗对齐一致性。",
      metric: "MuJoCo 4.0.1 · 几何对齐",
      tags: ["MuJoCo", "视角核验"],
      previewType: "image",
      previewSrc: "assets/blender/sim_scene/mujoco_cell_check.png"
    },
    {
      id: "asset-so101-mjcf",
      category: "assets",
      subcategory: "机器人 MJCF",
      title: "SO-101 MJCF 运动学与连杆网格",
      path: "assets/so101_mjcf/so101.xml",
      summary: "包含 6 自由度 SO-101 机械臂 XML 描述（so101.xml）及 19 个精密连杆 STL 网格资产。",
      metric: "6-DoF · 19 Link STL",
      tags: ["MJCF", "SO-101", "STL"],
      previewType: "none",
      previewSrc: ""
    },
    {
      id: "asset-so101-usd",
      category: "assets",
      subcategory: "OpenUSD / PhysX",
      title: "SO-101 OpenUSD 与 PhysX 覆盖层",
      path: "assets/so101_usd/so101_physx.usda",
      summary: "面向 Isaac Sim 6.2 的 OpenUSD 层，挂载腕部相机 wrist_cam 与夹爪凸分解碰撞器。",
      metric: "8 USD 文件 · PhysX Ready",
      tags: ["OpenUSD", "PhysX", "wrist_cam"],
      previewType: "none",
      previewSrc: ""
    },
    {
      id: "asset-props-usd",
      category: "assets",
      subcategory: "OpenUSD 刚体道具",
      title: "可分拣积木与分拣碗 USD 资产库",
      path: "assets/props/duplo_2x2_defective.usda",
      summary: "含 green_plate、pink_plate、clutter_brick 及 2x2/2x3/2x4 正常/缺陷积木共 9 个刚体 USD。",
      metric: "9 个刚体 Prop · 含缺陷纹理",
      tags: ["USD", "Props", "缺陷样本"],
      previewType: "none",
      previewSrc: ""
    },

    // code (8)
    {
      id: "code-physics-metrics",
      category: "code",
      subcategory: "共享物理与审计",
      title: "严格配置加载与 v2-audited 评估器",
      path: "src/digital_twin_armigo/metrics.py",
      summary: "physics.py 默认严禁缺省回退并记录 SHA-256；metrics.py 实现 8 角点碗包络、子步峰值与滑移拆解。",
      metric: "55 单元测试通过",
      tags: ["physics.py", "metrics.py", "Fail-Closed"],
      previewType: "none",
      previewSrc: ""
    },
    {
      id: "code-sensor-inspection",
      category: "code",
      subcategory: "退化建模与防泄露",
      title: "D415 相机平面退化与反泄露守卫",
      path: "src/digital_twin_armigo/inspection.py",
      summary: "sensor_noise.py 在相机光轴深度执行 z² 噪声与边缘剔除；inspection.py 剥离缺陷标签并校验视野遮挡。",
      metric: "1.89% 无效像素率",
      tags: ["sensor_noise.py", "inspection.py", "Anti-Leakage"],
      previewType: "none",
      previewSrc: ""
    },
    {
      id: "code-mujoco-cell",
      category: "code",
      subcategory: "MuJoCo 仿真子包",
      title: "mujoco_cell 模块化仿真底座（23 文件）",
      path: "src/digital_twin_armigo/mujoco_cell/physics_expert.py",
      summary: "拆分原 1,600 行单脚本为场景、布局、IK、物理专家、手眼标定、夹爪状态机及可恢复会话管理。",
      metric: "23 文件 · 6.70× 仿真加速",
      tags: ["mujoco_cell", "IK", "R6", "Hand-Eye"],
      previewType: "none",
      previewSrc: ""
    },
    {
      id: "code-agent-langgraph",
      category: "code",
      subcategory: "智能体与 MCP",
      title: "Armigo 六面巡检智能体与回放看板",
      path: "src/digital_twin_armigo/agent/twin_dashboard.html",
      summary: "基于 LangGraph + MCP 工具链实现断点回溯、逐次减半策略搜索与 vLLM 结构化决策，自带暗色回放看板。",
      metric: "22 文件 · 16/16 bench16",
      tags: ["LangGraph", "MCP", "vLLM", "Dashboard"],
      previewType: "link",
      previewSrc: "src/digital_twin_armigo/agent/twin_dashboard.html"
    },
    {
      id: "code-vla-pipeline",
      category: "code",
      subcategory: "VLA 蒸馏子包",
      title: "VLA 数据契约、模型与 DAgger 管线",
      path: "src/digital_twin_armigo/vla/dagger.py",
      summary: "包含动作/状态弧度契约（contract.py）、LeRobot 数据加载、策略服务与 HG-DAgger 接管模块。",
      metric: "8 模块 · LeRobot v3",
      tags: ["VLA", "DAgger", "PyTorch"],
      previewType: "svg",
      previewSrc: "docs/vla/vla_architecture.svg"
    },
    {
      id: "code-catalog-web",
      category: "code",
      subcategory: "本地实验台账",
      title: "armigo-data SQLite 实验索引与 Web UI",
      path: "src/digital_twin_armigo/catalog/index.html",
      summary: "提供不可变溯源索引、质量规则重评、布局切分、遥测 Canvas 折线图及多格式显式导出。",
      metric: "10 模块 · 本地端口 8765",
      tags: ["SQLite", "Catalog", "RTX Export"],
      previewType: "link",
      previewSrc: "src/digital_twin_armigo/catalog/index.html"
    },
    {
      id: "code-runtime-ledger",
      category: "code",
      subcategory: "可恢复运行时",
      title: "全状态快照与幂等操作账本",
      path: "src/digital_twin_armigo/runtime/service.py",
      summary: "提供 MuJoCo 全向量快照、带幂等键与隔离令牌的只追加账本，支持崩溃后确定性续跑。",
      metric: "8 模块 · 幂等恢复",
      tags: ["Snapshot", "Ledger", "Fault Tolerance"],
      previewType: "none",
      previewSrc: ""
    },
    {
      id: "code-isaac-stages",
      category: "code",
      subcategory: "Isaac Lab 管线",
      title: "Isaac Sim Stage 1–3 与跨引擎基准脚本",
      path: "scripts/isaac/stage2_expert.py",
      summary: "涵盖资产准备、单环境相机重投影验证、纯摩擦闭环抓放（240 Hz）及 16 环境 RTX 并行采样。",
      metric: "Stage 1–3 + bench_cross_engine",
      tags: ["Isaac Lab 3.0", "PhysX", "RTX"],
      previewType: "image",
      previewSrc: "results/stage2/stage2_keyframes.png"
    },

    // docs (6)
    {
      id: "doc-agent-arch",
      category: "docs",
      subcategory: "智能体架构",
      title: "Armigo 六面巡检智能体设计文档",
      path: "docs/ARMIGO_AGENT.md",
      summary: "详述 MCP 工具集、LangGraph SqliteSaver 断点时间旅行、vLLM 约束解码与逐次减半策略搜索。",
      metric: "54 候选策略 · 198 tok 上下文",
      tags: ["MCP", "LangGraph", "Time Travel"],
      previewType: "svg",
      previewSrc: "docs/agent_architecture.svg"
    },
    {
      id: "doc-bowl-collision",
      category: "docs",
      subcategory: "3D 物理建模",
      title: "MuJoCo 碗碰撞体凸分解实验记录",
      path: "docs/BOWL_COLLISION.md",
      summary: "对比 R0–R9 九种几何方案，记录 R6（单方盒底 + 336 凸楔形壁）通过 G0–G5 闸门的完整证据。",
      metric: "G0–G5 全过 · 壁偏 0.179 mm",
      tags: ["Hertel-Mehlhorn", "CCD", "G0-G5"],
      previewType: "none",
      previewSrc: ""
    },
    {
      id: "doc-gripper-blocked",
      category: "docs",
      subcategory: "状态机与恢复",
      title: "夹爪 BLOCKED 状态机与预收窄策略",
      path: "docs/GRIPPER_BLOCKED_STATE.md",
      summary: "仅用 4 个真机可读信号实现 FREE/MOVING/CLAMPED/BLOCKED 判定，遇卡停压退回并动态收窄开合度。",
      metric: "660 回合 0 FP / 0 FN",
      tags: ["GripperMonitor", "open_ladder", "540/540"],
      previewType: "none",
      previewSrc: ""
    },
    {
      id: "doc-vla-plan",
      category: "docs",
      subcategory: "VLA 蒸馏规划",
      title: "VLA 蒸馏计划（Rev 2）与 ACT/DAgger 指南",
      path: "docs/VLA_DISTILLATION_PLAN.md",
      summary: "定义学生可观测量边界、分段掩码、弧度动作空间、对称对齐打分器及 2x2 消融实验设计。",
      metric: "7 张流程图 · 300/60/100 划分",
      tags: ["VLA", "ACT", "SmolVLA", "DAgger"],
      previewType: "svg",
      previewSrc: "docs/vla/vla_segment_execution.svg"
    },
    {
      id: "doc-pilot-report",
      category: "docs",
      subcategory: "Pilot 数据报告",
      title: "Pilot 采集实验报告（train 300 / val 60）",
      path: "docs/vla/PILOT_COLLECTION_REPORT.md",
      summary: "完成并行 rollout 与分片 LeRobot 导出，train 通过 248/300（316,715 帧），val 通过 52/60（69,380 帧）。",
      metric: "248 + 52 条 · 22.1 GB",
      tags: ["Pilot", "LeRobot", "S4/S6 Gate"],
      previewType: "none",
      previewSrc: ""
    },
    {
      id: "doc-recovery-catalog",
      category: "docs",
      subcategory: "系统运维文档",
      title: "可恢复执行、重定位与本地台账文档",
      path: "docs/RECOVERY.md",
      summary: "覆盖崩溃恢复协议（RECOVERY.md）、台面重定位扫描（INSPECTION_AND_RELOCATION.md）及台账溯源（CATALOG.md）。",
      metric: "3 篇系统级契约文档",
      tags: ["Recovery", "Catalog", "Relocation"],
      previewType: "none",
      previewSrc: ""
    },

    // results (8)
    {
      id: "res-audit-report",
      category: "results",
      subcategory: "物理审计报告",
      title: "Phase 1 跨引擎物理审计报告（v2-audited）",
      path: "results/verification-physics-v2/AUDIT_REPORT.md",
      summary: "在 RTX 5090 / 240 Hz 下对照 MuJoCo 与 Isaac Sim，覆盖 11 项代码修复、4 项动力学实验与 9 条件敏感性矩阵。",
      metric: "TCP RMSE 2.30 mm · 8/9 Isaac",
      tags: ["Audit", "Cross-Engine", "RTX 5090"],
      previewType: "image",
      previewSrc: "results/verification-physics-v2/stage2_d415_v2/stage2_keyframes.png"
    },
    {
      id: "res-stage2-video",
      category: "results",
      subcategory: "Isaac Stage 2 视频",
      title: "Isaac 纯摩擦抓取 4 视角物理回放",
      path: "results/stage2/stage2_pure_physics_4view.mp4",
      summary: "无固定关节辅助（no_fixed_joint）下的闭环抓放与展示过程，595 帧成功入碗，双指爪法向力约 47.4 N。",
      metric: "595 帧 · SUCCESS · 4.89 cm 入碗",
      tags: ["Stage 2", "Pure Friction", "4-View"],
      previewType: "video",
      previewSrc: "results/stage2/stage2_pure_physics_4view.mp4"
    },
    {
      id: "res-stage3-mosaic",
      category: "results",
      subcategory: "Isaac Stage 3 并行",
      title: "16 环境 GPU 并行 RTX 渲染全景",
      path: "results/stage3/stage3_mosaic_16envs.png",
      summary: "ManagerBasedEnv 16 环境同步执行随机颜色与位姿扰动，实测吞吐 672.6 env-steps/s。",
      metric: "16 Envs · 672.6 steps/s",
      tags: ["Stage 3", "Replicator", "RTX"],
      previewType: "image",
      previewSrc: "results/stage3/stage3_mosaic_16envs.png"
    },
    {
      id: "res-stage1-crops",
      category: "results",
      subcategory: "Isaac Stage 1 对齐",
      title: "Isaac 顶视 RGB 与 D415 深度裁剪验证",
      path: "results/stage1/isaac_top_rgb_crop.png",
      summary: "单环境静置工位相机重投影验证，焦距误差 0.000061 px，抓取重投影误差 0.000085 px。",
      metric: "重投影误差 < 0.0001 px",
      tags: ["Stage 1", "Camera", "Depth"],
      previewType: "image",
      previewSrc: "results/stage1/isaac_top_rgb_crop.png"
    },
    {
      id: "res-failure-idx32",
      category: "results",
      subcategory: "失败案例档案",
      title: "典型失败回放：夹爪干涉卡滞（idx32）",
      path: "results/failure-export/failure/layouts_seed1000_idx32.mp4",
      summary: "R6 Stage 1 唯一随机布局失败（-4.2 mm 间隙，23.1 N 环境碰撞），直接催生 GripperMonitor Stage 2/3 修复。",
      metric: "540 帧 · 23.1 N → Stage 3 修复为 0 N",
      tags: ["Failure Export", "idx32", "MuJoCo"],
      previewType: "video",
      previewSrc: "results/failure-export/failure/layouts_seed1000_idx32.mp4"
    },
    {
      id: "res-scan-zone",
      category: "results",
      subcategory: "运动学可达域",
      title: "桌面巡检扫描可达域决策热图",
      path: "results/scan-zone/decision_map.png",
      summary: "扫掠半径 0.08–0.46 m 与方位角 ±90°，标定原地垂直扫描、重定位扫描与可抓区边界。",
      metric: "全向 ≥800 px 覆盖门槛",
      tags: ["Scan Zone", "IK", "Reachability"],
      previewType: "image",
      previewSrc: "results/scan-zone/decision_map.png"
    },
    {
      id: "res-handeye",
      category: "results",
      subcategory: "手眼标定验证",
      title: "顶视相机手眼标定 40 姿态采样图",
      path: "results/handeye-sim/poses40/images/poses-seed900001.jpg",
      summary: "20 种子 Park-Martin + LM 重投影优化，在 0.5°/1.0° 关节偏置下用 offsets 求解器将工作区误差压至 1.1 mm。",
      metric: "20 种子全解 · 工作区均值 0.7–1.1 mm",
      tags: ["Hand-Eye", "AX=XB", "ArUco"],
      previewType: "image",
      previewSrc: "results/handeye-sim/poses40/images/poses-seed900001.jpg"
    },
    {
      id: "res-anomaly-bench",
      category: "results",
      subcategory: "异常检测与 Agent",
      title: "Anomalib PatchCore 与 Agent 改造报告",
      path: "results/anomaly/REPORT.md",
      summary: "对比 PaDiM 与 PatchCore 在 5,070 张模拟裁剪上的表现（wrist_cam AUROC 0.828，cross 达 1.000）；Agent bench16 达 14/16（规则/LLM）。",
      metric: "PatchCore AUROC 0.828 · cross 1.000",
      tags: ["PatchCore", "Agent Bench", "LoRA"],
      previewType: "none",
      previewSrc: ""
    },

    // config (4)
    {
      id: "cfg-physics-params",
      category: "config",
      subcategory: "物理规范锁定",
      title: "统一版本化物理参数规范（v1-nominal）",
      path: "config/sim/physics_params.json",
      summary: "定义 240 Hz 步长、摩擦与质量名义参数及 D415 退化常量，附带 SHA-256 校验防静默回退。",
      metric: "v1-nominal-assumed · SHA-256 校验",
      tags: ["physics_params", "SHA-256", "240 Hz"],
      previewType: "none",
      previewSrc: ""
    },
    {
      id: "cfg-camera-calib",
      category: "config",
      subcategory: "相机与抓取先验",
      title: "顶视相机关节标定与抓取先验配置",
      path: "config/sim/top_camera_joint.json",
      summary: "包含 top_camera_joint.json、grasp_points.json 与 35 帧真实布局先验 prior_grasp.json。",
      metric: "8 份 sim 配置 JSON",
      tags: ["Calibration", "Prior", "Sim Config"],
      previewType: "none",
      previewSrc: ""
    },
    {
      id: "cfg-vla-suites",
      category: "config",
      subcategory: "实验套件划分",
      title: "VLA 不重叠数据集与密封测试集",
      path: "config/vla/SUITES.md",
      summary: "严格隔离 train（300）、val（60）与 sealed test（100），并与 83 个 agent_bench 种子完全互斥。",
      metric: "300 / 60 / 100 互斥种子",
      tags: ["Suites", "Sealed Test", "VLA"],
      previewType: "none",
      previewSrc: ""
    },
    {
      id: "cfg-graphify",
      category: "config",
      subcategory: "代码知识图谱",
      title: "Graphify 全仓结构知识图谱（交互式）",
      path: "graphify-out/graph.html",
      summary: "覆盖 172 文件的语义与结构提取，揭示 2,911 个节点、7,209 条边与 154 个功能社区的依赖拓扑。",
      metric: "2,911 节点 · 7,209 边 · 154 社区",
      tags: ["Graphify", "知识图谱", "HTML"],
      previewType: "link",
      previewSrc: "graphify-out/graph.html"
    }
  ],

  sensitivityMatrix: [
    {
      id: "baseline_2x2",
      condition: "baseline_2x2",
      params: "search · 2x2 积木 · 偏航 20°",
      mujocoResult: "4/30 (13.3%, CI [5.3%, 29.7%]) · settle_timeout:13, show_drop:9, place_miss:9",
      isaacResult: "SUCCESS · dist 25.8 mm · 法向峰值 11.68 N · 误碰 0",
      status: "pass",
      note: "开环 MuJoCo 受碗底残余角速度与抖动影响成功率较低；闭环 Isaac 单种子平稳入碗。"
    },
    {
      id: "brick_2x3",
      condition: "brick_2x3",
      params: "search · 2x3 积木 · 偏航 35°",
      mujocoResult: "7/30 (23.3%, CI [11.8%, 40.9%]) · settle_timeout:10, show_drop:8, place_miss:8",
      isaacResult: "SUCCESS · dist 30.6 mm · 法向峰值 11.38 N · 误碰 0",
      status: "pass",
      note: "中长砖型在闭环抓取与展示姿态下保持稳定，Isaac 切向峰值 3.28 N。"
    },
    {
      id: "brick_2x4",
      condition: "brick_2x4",
      params: "search · 2x4 积木 · 偏航 -25°",
      mujocoResult: "5/30 (16.7%, CI [7.3%, 33.6%]) · settle_timeout:19, grasp_slip:5, show_drop:3",
      isaacResult: "SUCCESS · dist 17.0 mm · 法向峰值 11.71 N · 误碰 0",
      status: "pass",
      note: "8 角点几何包络判定严格拦截 2x4 端角探出碗沿的假入碗问题。"
    },
    {
      id: "dynamic_clutter",
      condition: "dynamic_clutter",
      params: "search · 每碗 3 枚杂物积木干扰",
      mujocoResult: "11/30 (36.7%, CI [21.9%, 54.5%]) · place_miss:13, show_drop:9, grasp_slip:5",
      isaacResult: "SUCCESS · dist 26.5 mm · 法向峰值 17.87 N · 误碰 0",
      status: "pass",
      note: "杂物存在时 Isaac 切向力峰升至 11.27 N，但仍由闭环规划完成零误碰分拣。"
    },
    {
      id: "low_friction",
      condition: "low_friction",
      params: "search · 0.65× 低摩擦系数扰动",
      mujocoResult: "1/30 (3.3%, CI [0.6%, 16.7%]) · settle_timeout:21, grasp_slip:7, place_miss:5",
      isaacResult: "SUCCESS · dist 26.5 mm · 法向峰值 11.67 N · 误碰 0",
      status: "pass",
      note: "低摩擦大幅放大开环滑移与碗内停稳超时，凸显闭环夹持力控制的必要性。"
    },
    {
      id: "high_mass",
      condition: "high_mass",
      params: "search · 1.60× 高质量负载扰动",
      mujocoResult: "8/30 (26.7%, CI [14.2%, 44.4%]) · settle_timeout:12, place_miss:8, show_drop:7",
      isaacResult: "SUCCESS · dist 32.2 mm · 法向峰值 12.34 N · 误碰 0",
      status: "pass",
      note: "单因素增重至 1.60× 时 Isaac 闭环夹持仍可克服重力顺利放置。"
    },
    {
      id: "latency_backlash",
      condition: "latency_backlash",
      params: "search · 2 帧延迟 + 0.5° 舵机背隙",
      mujocoResult: "6/30 (20.0%, CI [9.5%, 37.3%]) · settle_timeout:19, grasp_slip:6, place_miss:2",
      isaacResult: "SUCCESS · dist 25.9 mm · 法向峰值 11.32 N · 误碰 0",
      status: "pass",
      note: "2 帧控制滞后与 0.5° 齿轮背隙下，Isaac 闭环轨迹仍未出现非预期桌面碰撞。"
    },
    {
      id: "combined_friction_mass",
      condition: "combined_friction_mass",
      params: "held_out · 2x3 · 1.40× 质量 · 0.70× 摩擦",
      mujocoResult: "4/30 (13.3%, CI [5.3%, 29.7%]) · settle_timeout:20, grasp_slip:7, pick_miss:3",
      isaacResult: "FAILURE [\"grasp_slip\"] · dist 25.1 mm · 法向 66.95 N / 切向 23.81 N",
      status: "fail",
      note: "留出组合扰动暴露真实反例：高重低摩擦叠加触发 66.95 N 冲击并发生抓取滑移。"
    },
    {
      id: "combined_all_nominal_stress",
      condition: "combined_all_nominal_stress",
      params: "held_out · 全名义应力综合扰动",
      mujocoResult: "8/30 (26.7%, CI [14.2%, 44.4%]) · settle_timeout:19, grasp_slip:5, show_drop:3",
      isaacResult: "SUCCESS · dist 7.6 mm · 法向峰值 13.06 N · 误碰 0",
      status: "pass",
      note: "综合名义应力下 Isaac 最终落点距碗心仅 7.6 mm，表现优于纯低摩擦增重组合。"
    }
  ],

  barCharts: [
    {
      id: "prompt-tokens",
      title: "Agent 决策上下文体积",
      subtitle: "同场景决策 context 脱敏与结构化压缩（results/agent-bench/REPORT.md）",
      unit: "tokens",
      improvement: "−87.9%（8.3× 精简）",
      bars: [
        { label: "改造前全量场景", value: 1643, display: "1,643 tok", highlight: false },
        { label: "改造后紧凑上下文", value: 198, display: "198 tok", highlight: true }
      ]
    },
    {
      id: "llm-latency",
      title: "LLM 单次决策中位延迟",
      subtitle: "Qwen3.8-27B-NVFP4 vLLM 结构化解码与并发前缀缓存",
      unit: "s",
      improvement: "2.87× 延迟降低",
      bars: [
        { label: "改造前基线", value: 2.70, display: "~2.70 s", highlight: false },
        { label: "改造后 4-worker", value: 1.23, display: "1.23 s", highlight: false },
        { label: "改造后 1-worker", value: 0.94, display: "0.94 s", highlight: true }
      ]
    },
    {
      id: "sim-speedup",
      title: "MuJoCo 3 回合仿真墙钟耗时",
      subtitle: "枚举整型缓存 + 子步批处理 + IK 数据复用（verification-2026-11-17）",
      unit: "s",
      improvement: "6.70× 单核 / 7.96× 双核",
      bars: [
        { label: "重构前基线", value: 25.527, display: "25.53 s", highlight: false },
        { label: "重构后 1-worker", value: 3.809, display: "3.81 s", highlight: true },
        { label: "重构后 2-worker", value: 3.206, display: "3.21 s", highlight: true }
      ]
    }
  ],

  replayClips: [
    {
      id: "stage2-4view",
      group: "success",
      label: "Isaac Stage 2 · 4 视角纯摩擦抓放",
      badge: "SUCCESS · 595 帧",
      badgeTone: "ok",
      src: "results/stage2/stage2_pure_physics_4view.mp4",
      poster: "results/stage2/stage2_keyframes.png",
      summary:
        "无固定关节辅助（pure_friction_contact_sensor_no_fixed_joint），闭合与抬升阶段双指爪法向接触力稳定在 47.3–47.5 N，最终落入粉色碗中心距 4.89 cm。",
      metrics: [
        { k: "物理模式", v: "纯摩擦接触（无辅助焊点）" },
        { k: "回合长度", v: "595 frames" },
        { k: "最大抬升高度", v: "0.259 m" },
        { k: "闭合/抬升爪力", v: "47.52 N / 47.38 N" },
        { k: "距粉碗中心", v: "0.0489 m" }
      ],
      sourceDoc: "results/stage2/stage2_metrics.json"
    },
    {
      id: "lerobot-front",
      group: "views",
      label: "LeRobot 视角 · Front 全局监控",
      badge: "observation.images.front",
      badgeTone: "ok",
      src: "results/stage2/lerobot/videos/observation.images.front/chunk-000/file-000.mp4",
      poster: "results/stage2/stage2_keyframes.png",
      summary: "导出至 LeRobot v3 数据集的前视固定相机流，完整记录从备位、抓取、展示到入碗的全程运动学姿态。",
      metrics: [
        { k: "通道键名", v: "observation.images.front" },
        { k: "导出帧率", v: "30 fps" },
        { k: "所属阶段", v: "Isaac Stage 2 Demo" }
      ],
      sourceDoc: "results/stage2/lerobot/meta/info.json"
    },
    {
      id: "lerobot-wrist",
      group: "views",
      label: "LeRobot 视角 · Wrist 腕部特写",
      badge: "observation.images.wrist",
      badgeTone: "ok",
      src: "results/stage2/lerobot/videos/observation.images.wrist/chunk-000/file-000.mp4",
      poster: "results/stage2/stage2_keyframes.png",
      summary: "挂载于腕部连杆的近距相机流（480×640），用于精细抓取对准与后续高分辨率表面缺陷判别。",
      metrics: [
        { k: "通道键名", v: "observation.images.wrist" },
        { k: "主用途", v: "抓前对准 & 侧顶面异常检测" },
        { k: "传感器位置", v: "so101_physx.usda wrist_cam" }
      ],
      sourceDoc: "assets/so101_usd/so101_physx.usda"
    },
    {
      id: "lerobot-top-rgb",
      group: "views",
      label: "LeRobot 视角 · Top RGB v2",
      badge: "observation.images.top_rgb_v2",
      badgeTone: "ok",
      src: "results/stage2/lerobot/videos/observation.images.top_rgb_v2/chunk-000/file-000.mp4",
      poster: "results/stage2/stage2_keyframes.png",
      summary: "顶置固定 RGB 相机流，供全局积木定位、分拣碗色度识别及手眼标定 ArUco 检测使用。",
      metrics: [
        { k: "通道键名", v: "observation.images.top_rgb_v2" },
        { k: "标定方法", v: "Park-Martin + LM 重投影" },
        { k: "重投影焦距误差", v: "0.000061 px" }
      ],
      sourceDoc: "results/verification-2026-11-17/REPORT.md"
    },
    {
      id: "lerobot-top-depth",
      group: "views",
      label: "LeRobot 视角 · Top Depth v2 (D415)",
      badge: "observation.images.top_depth_v2",
      badgeTone: "ok",
      src: "results/stage2/lerobot/videos/observation.images.top_depth_v2/chunk-000/file-000.mp4",
      poster: "results/stage2/stage2_keyframes.png",
      summary: "基于真实相机光轴深度实现的 D415 退化深度流，包含边缘飞点裁剪与 z² 深度噪声。",
      metrics: [
        { k: "通道键名", v: "observation.images.top_depth_v2" },
        { k: "退化模型", v: "d415-nominal-v2 (光轴坐标系)" },
        { k: "无效像素率", v: "1.89%（旧近似 2.64%）" }
      ],
      sourceDoc: "results/verification-physics-v2/AUDIT_REPORT.md"
    },
    {
      id: "fail-idx32",
      group: "failure",
      label: "失败档案 · 夹爪干涉卡滞 (idx32)",
      badge: "FAILURE · pick_miss",
      badgeTone: "bad",
      src: "results/failure-export/failure/layouts_seed1000_idx32.mp4",
      poster: "",
      summary: "所选抓取姿态存在 -4.2 mm 几何间隙，夹爪以 23.1 N 顶死杂物/碗壁并触发 no_clamp；该反例推动了 GripperMonitor 状态机与预收窄策略落地（修复后 0.0 N 通关）。",
      metrics: [
        { k: "失败判定", v: "pick_miss (aborted: no_clamp)" },
        { k: "夹爪-环境峰值力", v: "23.1 N（修复后 0.0 N）" },
        { k: "回合帧数", v: "540 frames · 重试 2 次" }
      ],
      sourceDoc: "results/failure-export/INDEX.md"
    },
    {
      id: "fail-low-friction",
      group: "failure",
      label: "失败档案 · 低摩擦松爪弹飞 (seed111)",
      badge: "FAILURE · bounce_out",
      badgeTone: "bad",
      src: "results/failure-export/failure/low_friction_seed111.mp4",
      poster: "",
      summary: "抓取与搬运阶段正常，但在碗内松爪瞬间因积木偏离爪心约 4 mm 被挤出，释放峰值速度达 5.00 m/s（超 1.2 m/s 门槛）。",
      metrics: [
        { k: "失败判定", v: "bounce_out" },
        { k: "释放峰值速度", v: "5.00 m/s（门槛 ≤1.2 m/s）" },
        { k: "环境碰撞力", v: "0.0 N · 665 帧" }
      ],
      sourceDoc: "results/failure-export/INDEX.md"
    },
    {
      id: "fail-high-mass",
      group: "failure",
      label: "失败档案 · 高质量偏心弹跳 (seed29)",
      badge: "FAILURE · bounce_out",
      badgeTone: "bad",
      src: "results/failure-export/failure/high_mass_seed29.mp4",
      poster: "",
      summary: "1.60× 高质量矩阵下的典型弹飞失败：夹持偏心导致开爪后释放速度达 2.66 m/s 并越出碗沿。",
      metrics: [
        { k: "失败判定", v: "bounce_out" },
        { k: "释放峰值速度", v: "2.66 m/s" },
        { k: "环境碰撞力", v: "0.0 N · 662 帧" }
      ],
      sourceDoc: "results/failure-export/INDEX.md"
    }
  ],

  architectureDiagrams: [
    {
      id: "agent-arch",
      label: "Armigo 六面巡检智能体总架构",
      src: "docs/agent_architecture.svg",
      description: "展示 MCP 工具接口、LangGraph 状态图、物理引擎隔离层、异常检测服务及断点时间旅行机制。"
    },
    {
      id: "vla-arch",
      label: "VLA 蒸馏总体架构",
      src: "docs/vla/vla_architecture.svg",
      description: "从 realistic 六面巡检教师、分段状态机录制到学生策略推理服务的端到端闭环架构。"
    },
    {
      id: "vla-obs",
      label: "多模态观测与弧度空间",
      src: "docs/vla/vla_observations.svg",
      description: "统一 front / wrist / top_rgb_v2 / top_depth_v2 图像输入与 SO-101 6-DoF 弧度动作/状态定义。"
    },
    {
      id: "vla-seg",
      label: "分段执行与边界掩码",
      src: "docs/vla/vla_segment_execution.svg",
      description: "按技能边界切分动作块（action chunks），结合 end-head 预测实现分段结束与视觉采图触发。"
    },
    {
      id: "vla-decision",
      label: "任务决策与防泄露流",
      src: "docs/vla/vla_task_decision.svg",
      description: "基于脱敏后的视角置信度与 6 面覆盖状态，驱动早停判缺陷、继续巡检或安全置为 UNKNOWN。"
    },
    {
      id: "vla-imitation",
      label: "模仿学习与对称打分",
      src: "docs/vla/vla_imitation_training.svg",
      description: "Pilot LeRobot v3 数据导出、S6 对称对齐裁剪校验及离线验证集筛选流程。"
    },
    {
      id: "vla-models",
      label: "策略模型骨干（ACT / SmolVLA）",
      src: "docs/vla/vla_policy_models.svg",
      description: "对比同算力预算下的 ACT 动作分块与 SmolVLA 视觉语言动作模型微调路径。"
    },
    {
      id: "vla-takeover",
      label: "HG-DAgger 专家接管循环",
      src: "docs/vla/vla_expert_takeover.svg",
      description: "针对闭环分布偏移（covariate shift）的专家实时纠正与纠偏帧重采集流程。"
    }
  ],

  comparisonPairs: [
    {
      id: "blender-vs-mujoco",
      label: "Blender 升级场景 vs MuJoCo 工位渲染",
      leftLabel: "Blender 关键帧 (frame_0000)",
      rightLabel: "MuJoCo 校验帧 (mujoco_cell_check)",
      leftSrc: "assets/blender/sim_scene/frame_0000.png",
      rightSrc: "assets/blender/sim_scene/mujoco_cell_check.png",
      caption: "对比 Blender 程序化分拣场景渲染与 MuJoCo 实时物理渲染，核验积木比例、双碗布局及顶视机位一致。"
    },
    {
      id: "isaac-rgb-vs-depth",
      label: "Isaac 顶视 RGB vs D415 裁剪深度",
      leftLabel: "Isaac Top RGB Crop",
      rightLabel: "Isaac Top Depth Crop",
      leftSrc: "results/stage1/isaac_top_rgb_crop.png",
      rightSrc: "results/stage1/isaac_top_depth_crop.png",
      caption: "Isaac Stage 1 同一相机内参下的顶视 RGB 与相机坐标系 D415 深度输出对齐检查。"
    }
  ],

  galleryRenders: [
    {
      title: "Blender LEGO 积木资产族",
      caption: "2x2 / 2x3 / 2x4 程序化随机配色渲染（assets/blender/lego_bricks）",
      src: "assets/blender/lego_bricks/preview.png"
    },
    {
      title: "200 mm 塑料分拣盘资产",
      caption: "旋转曲面几何基准，用于粉/绿分拣碗与 R6 剖面凸分解（assets/blender/plate_bowl）",
      src: "assets/blender/plate_bowl/preview_plates.png"
    },
    {
      title: "Isaac Stage 3 · 16 环境 RTX 并行",
      caption: "672.6 env-steps/s，Replicator 随机颜色与位姿域随机化全景",
      src: "results/stage3/stage3_mosaic_16envs.png"
    },
    {
      title: "Isaac Stage 3 · 4 环境腕部视角",
      caption: "多环境并行采集中的腕部相机特写同步拼接（inter-env pixel std = 4.254）",
      src: "results/stage3/stage3_wrist_4envs.png"
    }
  ],

  vlaAndAnomalyHighlights: {
    patchcoreMetrics: [
      { label: "wrist_cam AUROC", value: "0.828", detail: "PatchCore 在 5,070 裁剪测试集表现显著优于顶视 (0.629)" },
      { label: "cross 缺陷 AUROC", value: "1.000", detail: "wrist_cam 对十字涂画缺陷实现 100% 排序可分性 (n=102)" },
      { label: "Agent bench16 排序", value: "14 / 16", detail: "接入监督 LoRA 融合头后，规则与 LLM 均稳定通过 14/16（另 2 例为正常砖误报）" }
    ],
    handeyeMetrics: [
      { label: "无偏置工作区误差", value: "0.7 mm", detail: "40 姿态固定求解器均值（扩展 2× 姿态幅宽可降至 0.5 mm）" },
      { label: "偏置补偿精度", value: "0.03°", detail: "offsets 求解器在 40 宽幅姿态下将关节零偏误差压至 0.03° 并完全消除 1.0° 偏置影响" },
      { label: "射线-桌面定位", value: "0.9–1.5 mm", detail: "利用已知桌面高度做射线求交，优于单标志物 PnP (5.3–6.5 mm)" }
    ],
    pilotStats: [
      { label: "Train 导出规模", value: "248 / 300", detail: "专家成功率 96.7%（门槛 ≥95%），S6 门控通过 248 条 / 316,715 帧 / 18 GB" },
      { label: "Val 导出规模", value: "52 / 60", detail: "专家成功率 95.0%，S6 门控通过 52 条 / 69,380 帧 / 4.1 GB" },
      { label: "并行导出加速", value: "~45%", detail: "2–3 路 LeRobot 分片并发 + overlap 模式显著缩短每批 mkv 转码瓶颈" }
    ],
    decisionMapSrc: "results/scan-zone/decision_map.png",
    handeyeImgSrc: "results/handeye-sim/poses40/images/poses-seed900001.jpg",
    stage2D415KeyframesSrc: "results/verification-physics-v2/stage2_d415_v2/stage2_keyframes.png"
  },

  bowlAndGripperFacts: {
    bowlStats: [
      { label: "采纳方案", value: "R6", detail: "140×140×2.5 mm 单方盒底（0 接缝）+ 48×7=336 凸楔形碗壁" },
      { label: "轮廓贴合误差", value: "0.179 mm", detail: "2D Hertel-Mehlhorn 剖面凸分解对比 plate_200mm.obj 偏差" },
      { label: "碰撞闸门验证", value: "G0–G5 PASS", detail: "800 次静态浸泡 0 违规，48 次对缝 0.5 m/s 撞壁 0 飞出" }
    ],
    gripperStates: [
      { code: "FREE", name: "空闲", desc: "指令误差与关节速度均低于阈值，无积木夹持力。" },
      { code: "MOVING", name: "运动中", desc: "|cmd - meas| > 0.05 rad 或 |vel| ≥ 0.05 rad/s，正常跟踪爬坡。" },
      { code: "CLAMPED", name: "已夹紧", desc: "双指爪对积木最小法向力 ≥ 1.5 N，最高优先级确认有效抓取。" },
      { code: "BLOCKED", name: "被卡滞", desc: "连续 4 帧高力矩输出 (effort ≥ 0.70)、近零速度、无积木力且位置滞后，触发停压退回。" }
    ],
    gripperStats: [
      { label: "检测器审计", value: "0 / 660 FP", detail: "660 回合 0 误报、0 抓取漏报，3/3 真值事件中位检出延迟 6.0 帧" },
      { label: "全量回归结果", value: "660 / 660", detail: "540/540 矩阵留出 + 120/120 随机布局全通过（idx32 降为 0.0 N）" },
      { label: "未卡滞逐位一致", value: "657 / 657", detail: "仅对 3 个干涉布局启用窄开合档位 (0.70/0.40)，其余回合哈希完全不变" }
    ]
  },

  commands: [
    {
      id: "cmd-tests",
      label: "运行零硬件单元测试与代码检查",
      cmd: "uv run --no-sync pytest -v && uv run --no-sync ruff check src tests scripts/bench_cross_engine.py scripts/isaac/stage2_expert.py",
      note: "无需安装 MuJoCo 或 Isaac Sim，覆盖物理审计、反泄露与共享模块校验。"
    },
    {
      id: "cmd-mujoco",
      label: "运行 MuJoCo 仿真与多视角渲染",
      cmd: "armigo-sim simulate --camera config/sim/top_camera_joint.json --prior config/sim/prior_grasp.json --out results/my_sim --episodes 3 --seed 0",
      note: "需先执行 python -m pip install -e \".[mujoco,calibration]\"。"
    },
    {
      id: "cmd-isaac",
      label: "执行 Isaac Stage 2 与跨引擎敏感性矩阵",
      cmd: "E:\\il\\v\\Scripts\\python.exe scripts\\isaac\\stage2_expert.py && E:\\il\\v\\Scripts\\python.exe scripts\\bench_cross_engine.py --include-matrix",
      note: "在已配置 RTX / Isaac Lab 3.0 的隔离环境 E:\\il\\v 中运行（需设置 OMNI_KIT_ACCEPT_EULA=yes）。"
    },
    {
      id: "cmd-catalog",
      label: "启动本地实验台账与 RTX 导出服务",
      cmd: ".\\.venv\\Scripts\\armigo-data.exe serve --port 8765",
      note: "打开 http://127.0.0.1:8765 浏览 SQLite 索引、质量门禁与按需导出任务。"
    }
  ],

  physicsSim: {
    platforms: [
      {
        id: "mujoco",
        name: "MuJoCo 4.0.1",
        badge: "高速确定性验证底座",
        role: "CPU 逐位复现 · 660 回合回归 · 策略快速迭代",
        summary:
          "以 MJCF 描述 SO-101 6-DoF 运动学与 R6 凹碗分离碰撞体（140×140×2.5 mm 方盒底 + 336 凸楔壁），在 240 Hz 物理步长下实现同机位逐位可复现，用于大规模矩阵扫描、GripperMonitor 状态机与六面巡检闭环。",
        versionNote:
          "版本说明：仓库依赖锁定 MuJoCo 4.0.1，R6 碗碰撞、夹爪卡滞与 660 回合回归均在此版本完成；跨引擎轨迹审计（2.30 mm RMSE）与 6.70× 提速测量运行在 Isaac Lab 3.0 联合解释器中，该环境自带 MuJoCo 3.12.0。",
        metrics: [
          { k: "物理/控制步频", v: "240 Hz / 30 Hz (8–16 子步)" },
          { k: "重构仿真加速", v: "6.70× (25.53 s → 3.81 s)" },
          { k: "R6 全量回归", v: "540/540 矩阵 + 120/120 布局" },
          { k: "单回合墙钟", v: "0.877 s（3 回合基线 1.19×）" }
        ],
        strengths: [
          "软约束凸优化求解器静置残差极低（<= 9.5e-5 m/s），660 回合回归无需昂贵 GPU",
          "全向量快照与只追加幂等账本支持崩溃恢复与 LangGraph 断点时间旅行",
          "与 Isaac 共享 camera / joints / depth / physics_params.json（SHA-256 严格校验）"
        ]
      },
      {
        id: "isaac",
        name: "Isaac Sim 6.2 / Isaac Lab 3.0",
        badge: "PhysX 物理与 RTX 并行渲染",
        role: "高保真刚体接触 · 多环境并行采集 · 跨引擎对照",
        summary:
          "基于 OpenUSD 分层资产（so101_physx.usda + convexDecomposition 道具）与 PhysX TGS/PGS 刚体管线，在 RTX 5090 上验证纯摩擦闭环抓放（no_fixed_joint）与 16 环境并行 RTX 域随机化渲染。",
        metrics: [
          { k: "Stage 1 焦距/重投影误差", v: "0.000061 px / 0.000085 px" },
          { k: "Stage 2 纯摩擦抓放", v: "595 帧 SUCCESS · 47.4 N 爪力" },
          { k: "Stage 3 并行吞吐", v: "16 Envs · 672.6 env-steps/s" },
          { k: "敏感性矩阵通关", v: "8 / 9 条件（暴露组合滑移反例）" }
        ],
        strengths: [
          "UsdPhysics.MeshCollisionAPI 原生支持非凸网格凸分解（convexDecomposition）与刚体碰撞",
          "Kinematic Table RigidObjectCfg 配合 240 Hz 子步聚合消除 GPU 接触过滤盲区",
          "Replicator 颜色/位姿随机化 + 相机坐标系 D415 退化（1.89% 无效像素率）"
        ]
      }
    ],

    comparisonRows: [
      {
        dim: "非凸网格碰撞原生支持",
        mujoco: "<geom type=\"mesh\"> 默认取单个凸包；内置 sdf 对 2.2 mm 薄壳穿透且慢 2.43×，需离线拆为解析 box + 336 凸楔形网格（R6）。",
        isaac: "原生通过 UsdPhysics.MeshCollisionAPI 配合 approximation=\"convexDecomposition\" 直接加载网格凸分解。"
      },
      {
        dim: "接触与静置稳定性",
        mujoco: "软约束凸优化求解器，R6 无接缝平底 + condim=\"4\" 静置残差 <= 9.5e-5 m/s；切分接缝或薄壳退化会诱发水平假法线。",
        isaac: "PhysX TGS/PGS 刚体管线与 GPU/CPU 碰撞近似（受凸包膨胀与接触偏移影响，薄壁容器仍需校验凸分解精度）。"
      },
      {
        dim: "摩擦与材质语义",
        mujoco: "geom_friction（滑/旋/滚三元组）与 condim 直接挂在 MJCF geom 上，求解器按内置规则组合。",
        isaac: "通过 UsdPhysics.MaterialAPI + PhysxMaterialAPI 显式声明（如 prepare_assets.py 设置 frictionCombineMode=\"max\"）。"
      },
      {
        dim: "关节驱动与观测语义",
        mujoco: "<position>/<motor> 执行器确定性强、CPU 步进快且同机位逐位可复现，适合 660 回合快速回归。",
        isaac: "UsdPhysics.DriveAPI(\"angular\")（stiffness/damping）贴近真实伺服阻抗，支持 RTX 逼真渲染与多视角录像。"
      },
      {
        dim: "本项目中的协作定位",
        mujoco: "高速确定性物理验证底座、660 回合基线回归与 GripperMonitor / 智能体策略迭代。",
        isaac: "高保真 OpenUSD 资产管线、240 Hz 跨引擎动力学对照与 16 环境 RTX 并行数据生成。"
      }
    ],

    bowlStory: {
      lead:
        "20 cm 薄壁塑料分拣碗（plate_200mm.obj，壁厚约 2.2 mm）是凹三维容器：在物理引擎中若碰撞体失真，积木要么被“隐形盖子”挡在碗外，要么在碗底缝隙受水平假法线踢飞。",
      problemTitle: "单凸包陷阱与内置 SDF 穿透",
      problemPoints: [
        "MuJoCo 直接加载 <geom type=\"mesh\"> 会自动取单个凸包，将凹碗封成“实心盖子”，积木根本无法落入碗腔",
        "通用 3D 分解 CoACD (R1) 会把平底心与曲壁并入同一凸包，底面被抬高至 5.19 mm、壁偏差达 7.38 mm",
        "MuJoCo 内置 SDF (R5) 在 2.2 mm 薄壳体素采样中丢失表面（missing_area=2.59%，z=6 mm 射线 72/72 全漏），实测触发 settle_timeout 且耗时 2.43×"
      ],
      r0Title: "早期 R0：圆柱底 + 64 斜插盒",
      r0Points: [
        "用大半径圆柱（R=100 mm）拼 64 个倾斜盒（euler=\"0 -0.35 a\"）围出碗壁，表面看似接近圆盘",
        "多轴欧拉角绕圆周旋转引入滚动耦合，在 ±π/2 处形成 3.0 mm 豁口（wall_miss=3）与 6.04 mm 外凸",
        "MuJoCo 4.0.1 box-vs-cylinder 存在深穿透退化（pose_f552_s2 最差距离 -159.90 mm、bad_normals=6），把放砖微扰放大成弹飞"
      ],
      r6Title: "采纳 R6：解析方盒底 + 336 凸楔壁",
      r6Points: [
        "碗底改用单块 140×140×2.5 mm 解析方盒（condim=\"4\"，顶面 0.003 m），在 r <= 62 mm 真实平底区内 0 条接缝",
        "碗壁对 plate_200mm.obj 外侧剖面（r >= 62 mm）做 2D Hertel–Mehlhorn 凸分解为 7 个凸多边形，旋转 48 份生成 336 个凸楔壁",
        "与 Isaac Sim / PhysX 原生 USD convexDecomposition 对照校验，在双引擎上均消除凹碗碰撞假阳性"
      ],
      gateHighlights: [
        { k: "G0–G5 全闸门", v: "全部 PASS" },
        { k: "内壁径向偏差", v: "0.179 mm" },
        { k: "静态浸泡 / 对缝撞壁", v: "800 次 / 48 次 0 违规" },
        { k: "采纳后基线回归", v: "540/540 矩阵 · 119/120 布局" }
      ],
      closeups: [
        {
          id: "hull",
          tag: "问题原型",
          title: "MuJoCo 直接加载 OBJ：退化为实心单凸包",
          badgeTone: "bad",
          src: "showcase/media/bowl_mujoco_hull.png",
          caption: "开启 mjVIS_CONVEXHULL 后可见整个凹碗被包成封闭凸盖，积木只能停在碗口虚拟平面之上。"
        },
        {
          id: "r0",
          tag: "早期近似 R0",
          title: "MuJoCo 圆柱底 + 64 斜插盒（柱状围栏模拟）",
          badgeTone: "warn",
          src: "showcase/media/bowl_mujoco_r0.png",
          caption: "64 块倾斜盒因 euler=\"0 -0.35 a\" 在 ±π/2 形成豁口与外凸，且圆柱底在特定交界姿态出现水平假法线。"
        },
        {
          id: "r6",
          tag: "采纳方案 R6",
          title: "MuJoCo 单方盒底 + 336 凸楔壁（0.179 mm）",
          badgeTone: "ok",
          src: "showcase/media/bowl_mujoco_r6.png",
          caption: "140×140×2.5 mm 琥珀色无接缝方盒底配合 48×7=336 个翠绿凸楔壁，G0–G5 全闸门通过且墙钟仅基线 1.19×。"
        },
        {
          id: "isaac",
          tag: "Isaac 原生方案",
          title: "Isaac Sim / PhysX USD convexDecomposition",
          badgeTone: "info",
          src: "showcase/media/bowl_isaac_mesh.png",
          caption: "Isaac Sim 通过 UsdPhysics.MeshCollisionAPI 直接加载 plate_200mm.obj 的 PhysX 凸分解网格。"
        }
      ]
    },

    renderMatrix: {
      caption:
        "同一工位基准（ep2_prior 绿/粉分拣碗、ep2_grasp 偏航 20° 橙色 2×2 积木、frame_3217 SO-101 关节姿态与完全对齐的 3/4 机位），在 MuJoCo 4.0.1 与 Isaac Sim 6.2 下的 2×2 视觉与碰撞网格实测渲染。",
      cells: [
        {
          id: "mj-vis",
          engine: "MuJoCo 4.0.1",
          mode: "Visual",
          title: "MuJoCo 4.0.1 · 视觉渲染",
          src: "showcase/media/sim_mujoco_visual.png",
          note: "显示 group 0–2 视觉网格（plate_200mm.obj 与 duplo_2x2.obj），隐藏碰撞层。"
        },
        {
          id: "mj-mesh",
          engine: "MuJoCo 4.0.1",
          mode: "Collision Mesh",
          title: "MuJoCo 4.0.1 · 碰撞网格 (R6 + 盒/凸包)",
          src: "showcase/media/sim_mujoco_mesh.png",
          note: "仅展示 group 3–4 物理碰撞几何：琥珀色碗底方盒、336 凸楔壁与机械臂/夹爪碰撞包络。"
        },
        {
          id: "is-vis",
          engine: "Isaac Sim 6.2",
          mode: "Visual",
          title: "Isaac Sim 6.2 · RTX 视觉渲染",
          src: "showcase/media/sim_isaac_visual.png",
          note: "基于 CellSceneCfg 与 RTX 光照管线渲染的同机位视觉输出。"
        },
        {
          id: "is-mesh",
          engine: "Isaac Sim 6.2",
          mode: "Collision Mesh",
          title: "Isaac Sim 6.2 · PhysX 碰撞网格",
          src: "showcase/media/sim_isaac_mesh.png",
          note: "激活 UsdPhysics.CollisionAPI / convexDecomposition 的 PhysX 碰撞网格与线框轮廓。"
        }
      ],
      sliderPairs: [
        {
          id: "mj-vis-mesh",
          label: "MuJoCo: Visual ↔ Mesh",
          leftLabel: "MuJoCo Visual",
          rightLabel: "MuJoCo Collision Mesh",
          leftSrc: "showcase/media/sim_mujoco_visual.png",
          rightSrc: "showcase/media/sim_mujoco_mesh.png",
          caption: "同机位验证 MuJoCo 视觉外观与 R6 物理碰撞网格（140 mm 方盒底 + 336 楔壁 + 机械臂碰撞体）的严密贴合。"
        },
        {
          id: "is-vis-mesh",
          label: "Isaac: Visual ↔ Mesh",
          leftLabel: "Isaac Visual",
          rightLabel: "Isaac PhysX Mesh",
          leftSrc: "showcase/media/sim_isaac_visual.png",
          rightSrc: "showcase/media/sim_isaac_mesh.png",
          caption: "同机位对照 Isaac Sim RTX 渲染与底层 PhysX CollisionAPI 凸分解碰撞拓扑。"
        },
        {
          id: "vis-mj-is",
          label: "Visual: MuJoCo ↔ Isaac",
          leftLabel: "MuJoCo Visual",
          rightLabel: "Isaac RTX Visual",
          leftSrc: "showcase/media/sim_mujoco_visual.png",
          rightSrc: "showcase/media/sim_isaac_visual.png",
          caption: "检验双引擎在同一相机参数（f=18 mm）与 frame_3217 关节状态下的几何投影一致性。"
        },
        {
          id: "mesh-mj-is",
          label: "Mesh: MuJoCo ↔ Isaac",
          leftLabel: "MuJoCo Collision Mesh",
          rightLabel: "Isaac PhysX Mesh",
          leftSrc: "showcase/media/sim_mujoco_mesh.png",
          rightSrc: "showcase/media/sim_isaac_mesh.png",
          caption: "直观看穿两种非凸碰撞工程路线：MuJoCo 解析方盒+凸楔壁 vs Isaac PhysX USD 凸分解。"
        }
      ]
    },

    featuredAssets: [
      {
        id: "feat-lego",
        category: "Blender 资产",
        title: "LEGO Duplo 程序化积木族",
        path: "assets/blender/lego_bricks/preview.png",
        metric: "2×2 / 2×3 / 2×4 STL",
        summary: "基于开源尺寸基准的程序化随机着色工程，支撑后续视觉域随机化与缺陷纹理映射。",
        src: "assets/blender/lego_bricks/preview.png",
        linkHash: "inventory.html#inventory"
      },
      {
        id: "feat-plate",
        category: "容器几何基准",
        title: "200 mm 塑料分拣碗模型",
        path: "assets/blender/plate_bowl/preview_plates.png",
        metric: "R=100 mm · R6 剖面来源",
        summary: "旋转曲面生成的粉/绿双分拣碗几何基准，直接导出为 plate_200mm.obj 供两引擎共享。",
        src: "assets/blender/plate_bowl/preview_plates.png",
        linkHash: "inventory.html#inventory"
      },
      {
        id: "feat-blender-sim",
        category: "工位动画基准",
        title: "Blender 升级分拣工位关键帧",
        path: "assets/blender/sim_scene/frame_0000.png",
        metric: "frame_0000–0380",
        summary: "带时间轴动作与标准照明的分拣工位场景，用于辅助核对初始位姿与视觉构图。",
        src: "assets/blender/sim_scene/frame_0000.png",
        linkHash: "inventory.html#inventory"
      },
      {
        id: "feat-mj-check",
        category: "MuJoCo 对齐帧",
        title: "MuJoCo 工位视角核验图",
        path: "assets/blender/sim_scene/mujoco_cell_check.png",
        metric: "MuJoCo 4.0.1 核验",
        summary: "MuJoCo 渲染出的工位参考帧，用于验证双碗坐标、积木朝向与真实相机先验一致。",
        src: "assets/blender/sim_scene/mujoco_cell_check.png",
        linkHash: "inventory.html#inventory"
      },
      {
        id: "feat-isaac-front",
        category: "Isaac Stage 1",
        title: "Isaac Sim 单环境前视校准图",
        path: "results/stage1/isaac_front_rgb.png",
        metric: "重投影误差 < 0.0001 px",
        summary: "Stage 1 静态单元验证输出，确认 OpenUSD 机械臂关节零位与双相机内参完全对齐。",
        src: "results/stage1/isaac_front_rgb.png",
        linkHash: "inventory.html#inventory"
      },
      {
        id: "feat-stage3-mosaic",
        category: "Isaac Stage 3",
        title: "16 环境 RTX 并行采样全景",
        path: "results/stage3/stage3_mosaic_16envs.png",
        metric: "672.6 env-steps/s",
        summary: "16 个并行 ManagerBasedEnv 同步运行 Replicator 颜色与姿态扰动，验证大规模合成数据吞吐。",
        src: "results/stage3/stage3_mosaic_16envs.png",
        linkHash: "inventory.html#inventory"
      }
    ]
  },

  defectDetect: {
    definition: {
      lead:
        "在 MuJoCo 场景生成器（scene.py）中，为 2×2 / 2×3 / 2×4 Duplo 积木的程序化六面随机生成形态、位置、偏斜与墨色各异的 cross_var 黑色手绘叉缺陷，并通过 PROBE_GROUP=5 与视觉通道严格隔离，杜绝正常样本的真值泄露。",
      rules: [
        {
          k: "随机六面分布",
          v: "Face 0–5 全覆盖",
          detail: "均等覆盖 (+x, -x, +y, -y, top, bottom) 六个表面，将最具挑战的侧面与隐藏底面纳入闭环检测基准。"
        },
        {
          k: "形态随机化参数",
          v: "θ ∈ [0, π) · ±25° 歪斜",
          detail: "两道笔画在面内随机偏心交点相交，夹角 90°±25°、线宽 0.7–1.6 mm（≤0.15·half.min），两侧臂长非对称随机采样。"
        },
        {
          k: "面积与边界约束",
          v: "≥25% 面面积 · ≤95% 边界",
          detail: "所有角点限制在面内 95% 安全边界内，笔画总包围盒须覆盖至少 25% 表面面积；极端情况确定性回退为面内双对角线。"
        },
        {
          k: "防泄露隔离组",
          v: "PROBE_GROUP = 5",
          detail: "正常积木仍附着隐藏缺陷探针以计算可见像素（defect_px），但在 RGB 渲染与规划器视野中彻底隐藏 group=5，经单元对比验证像素零差异。"
        }
      ],
      samples: [
        {
          id: "normal",
          tag: "正常对照",
          badgeTone: "ok",
          title: "正常无缺陷积木 (Group 5 隔离)",
          src: "showcase/media/brick_normal_clean.png",
          caption: "defective=False 时关闭渲染组 group=5，RGB 图像仅呈现干净橘色 Duplo 颗粒表面。"
        },
        {
          id: "top",
          tag: "顶面随机黑叉",
          badgeTone: "bad",
          title: "顶面 Face 4 随机黑叉 (cross_var)",
          src: "showcase/media/brick_defect_top.png",
          caption: "defect_face=4 在顶面凸柱间生成偏心歪斜黑叉，供顶视预扫描与腕部环扫直接观测。"
        },
        {
          id: "side",
          tag: "侧面随机黑叉",
          badgeTone: "bad",
          title: "侧面 Face 0/2 随机黑叉 (cross_var)",
          src: "showcase/media/brick_defect_side.png",
          caption: "defect_face=0/2 垂直侧面缺陷，俯视顶相机极难看清，必须依赖腕部环扫或近距特写检出。"
        },
        {
          id: "bottom",
          tag: "底面随机黑叉",
          badgeTone: "bad",
          title: "底面 Face 5 随机黑叉 (cross_var)",
          src: "showcase/media/brick_defect_bottom.png",
          caption: "defect_face=5 藏于中空底面，桌面环扫完全不可见，必须抓起后向外部/侧面相机主动呈现。"
        }
      ],
      montage: {
        title: "8 种随机 seed / 尺寸 / 面朝向的 cross_var 黑叉多样性对照",
        src: "showcase/media/defect_cross_var_grid.png",
        caption: "跨越 2×2、2×3、2×4 积木、多种颜色与 0/1/2/4/5 朝向的随机 seed 对照网格，展示交点偏移、非对称臂长与倾斜角变化。"
      }
    },

    model: {
      lead:
        "无监督异常检测（PaDiM / PatchCore）在多姿态、手爪遮挡、顶视低像素裁剪上召回率骤降；为此我们构建基于 wide_resnet50_2 + LoRA (r=8) 的双监督头网络 CrossNet，并将单帧推理与砖块级多视角 Max 融合接入闭环策略。",
      anomalibTitle: "无监督基线局限（PaDiM / PatchCore）",
      anomalibPoints: [
        "顶视裁剪仅约 1,000–2,000 px 且朝向任意，导致按位置建模的 PaDiM/top AUROC 跌至 0.500（近随机），PatchCore/top 仅 0.629（cross_var v2 召回仅 9.6%）",
        "即使腕部近距视角下 PatchCore AUROC 达到 0.815–0.828，小缺陷（25–150 px）召回率仍低，v2 cross_var 单帧总召回仅 42.4%",
        "缺少缺陷空间定位监督，n=24 闭环物理测试中 PatchCore 策略仅取得 15/24（62.5%）正确标注与 14/24 物理成功"
      ],
      crossnetTitle: "监督方案突破（CrossNet + LoRA r=8 双头）",
      crossnetPoints: [
        "复用 ImageNet 预训练 wide_resnet50_2（layer2+layer3），冻结基础卷积与 BatchNorm 统计量，对全部卷积注入可训练 LoRAConv2d（r=8, α=16, scale=2.0）",
        "将 f2 与双线性上采样的 f3 拼接（1,536 通道）降维融合为共享步幅 8 特征图 z [B, 256, H/8, W/8]，并行分叉驱动图像分类头与 Patch 分割头",
        "384 px 输入下 seg 头单帧召回率飙升至 90.4%（60–150 px 分箱达 99%），砖块级 Max 融合检出 304/304 缺陷砖，n=24 闭环达 24/24（100%）"
      ],
      twoHeads: [
        {
          id: "cls",
          badge: "Head 1 · 图像级判别",
          name: "图像分类头 (cls)",
          arch: "Global MaxPool ⊕ Global MeanPool → [B, 512] → Linear(512 → 2)",
          loss: "2-way Cross-Entropy Loss",
          scoreRule: "score = logit[1] − logit[0]",
          why: "同时捕捉局部最显著激活与整图全局上下文，在 4,246 裁剪测试集上实现 0.960 AUROC 与 89.7% Recall（384 px，FPR 2.2%）。"
        },
        {
          id: "seg",
          badge: "Head 2 · 空间精定位",
          name: "Patch 分割头 (seg)",
          arch: "1×1 Conv(256 → 1) → [B, 1, H/8, W/8] 空间热力图",
          loss: "BCE(pos_weight=8) + Dice Loss（8×8 池化 masks/ 监督）",
          scoreRule: "score = max(seg)",
          why: "利用渲染级像素掩码直接监督 stride-8 网格，专攻小尺寸缺陷：将 60–150 px 中小缺陷召回从 91% 推高至 99%，384 px 整体 Recall 达 90.4%（FPR 2.0%）。"
        }
      ],
      archSvg: {
        src: "showcase/media/crossnet_architecture.svg",
        title: "CrossNet 架构：wide_resnet50_2 + LoRA (r=8) + 双监督头",
        caption: "严格对应 scripts/anomaly/train_sup.py：冻结主干权重与 BN 统计量，LoRA 适配层与双头联合优化 Loss = CE + λ·(BCE + Dice)。"
      },
      compareCharts: [
        {
          id: "defect-recall-compare",
          title: "单帧缺陷召回率对比（Recall @ 正常 0.99 分位阈值）",
          subtitle: "cross_var 测试集对比：PatchCore v2 (n=293/578) vs CrossNet LoRA (4,246 裁剪)",
          unit: "%",
          improvement: "9.6% → 90.4% (+80.8 pt)",
          bars: [
            { label: "PatchCore / top (v2)", value: 9.6, display: "9.6%", highlight: false },
            { label: "PatchCore / wrist (v2)", value: 42.4, display: "42.4%", highlight: false },
            { label: "CrossNet LoRA 256 (cls)", value: 87.1, display: "87.1%", highlight: true },
            { label: "CrossNet LoRA 384 (seg)", value: 90.4, display: "90.4%", highlight: true }
          ]
        },
        {
          id: "closed-loop-label-acc",
          title: "n=24 闭环物理测试标注正确率",
          subtitle: "seed 23 MuJoCo 启发式巡检规划器端到端对比（results/anomaly/REPORT.md）",
          unit: "%",
          improvement: "15/24 → 24/24 (100%)",
          bars: [
            { label: "PatchCore 启发式 (15/24)", value: 62.5, display: "62.5%", highlight: false },
            { label: "CrossNet LoRA (24/24)", value: 100.0, display: "100.0%", highlight: true }
          ]
        }
      ],
      benchmarkRows: [
        {
          model: "PaDiM (v1)",
          scope: "top 俯视裁剪",
          auroc: "0.500",
          recall: "6.1%",
          fpr: "4.5%",
          note: "俯视像素少且朝向未对齐，按空间建模失效（近随机）"
        },
        {
          model: "PatchCore (v1)",
          scope: "wrist_cam 腕部裁剪",
          auroc: "0.828",
          recall: "45.5%",
          fpr: "5.2%",
          note: "5 类缺陷测试（cross 单类达 1.000，chip/scuff 显著偏弱）"
        },
        {
          model: "PatchCore (v2 cross_var)",
          scope: "top / wrist_cam",
          auroc: "0.696 / 0.815",
          recall: "9.6% / 42.4%",
          fpr: "0.8% / 1.6%",
          note: "0.99 正常分位阈值下 top 漏检严重，激发近距环扫与监督训练"
        },
        {
          model: "CrossNet LoRA baseline",
          scope: "256 px · cls / seg",
          auroc: "0.952 / 0.952",
          recall: "87.1% / 86.6%",
          fpr: "1.7% / 1.5%",
          note: "4,246 裁剪测试，150+ px 大缺陷 Recall 达 100%"
        },
        {
          model: "CrossNet LoRA r384",
          scope: "384 px · cls / seg",
          auroc: "0.960 / 0.954",
          recall: "89.7% / 90.4%",
          fpr: "2.2% / 2.0%",
          note: "60–150 px 缺陷召回率从 92% 跃升至 99%（FPR ~2%）"
        },
        {
          model: "v6 砖块级 Max 融合",
          scope: "304 缺陷 + 84 正常砖",
          auroc: "0.994–0.998 (Isaac)",
          recall: "100% (304/304)",
          fpr: "~2–8%",
          note: "Wilson 95% 下界 0.9875；n=24 闭环标注 24/24、物理成功 23/24"
        }
      ]
    },

    motion: {
      lead:
        "这里的环扫轨道、重定位搬运与底面举升均由确定性运动学脚本（Hard-coded Privileged Script）精确编写与严格校验——一方面作为全流程可控可复现的工程基线（Deterministic Baseline），另一方面作为产生特权示范轨迹、供下游 VLA 视觉-语言-动作策略蒸馏的教师信号（Privileged Teacher）。",
      stages: [
        {
          num: "01",
          tag: "脚本基线 · Relocation 先拿近",
          title: "远距先拿近（0.26–0.36 m → 垂直环扫区）",
          summary:
            "当积木落在垂直环扫半径之外（0.26–0.36 m，共 30 个采样点）时，确定性 RelocateExpert 脚本以 ≥3 cm 恒定高度 + 每 1 cm 直线笛卡尔轨迹将其稳定搬运至垂直区边界内侧（margin 4 cm），将关节空间甩腕丢砖率由 12/40 降至 5/40。",
          metrics: [
            { k: "0.30–0.34 m 成功率", v: "22 / 22 (100%)" },
            { k: "建议抓取上限", v: "0.36 m" }
          ]
        },
        {
          num: "02",
          tag: "特权教师规则 · Orbit Scan 环扫五面",
          title: "垂直夹爪直接 / 偏心环扫（顶面 + 4 侧面）",
          summary:
            "基于真实测量 wrist_cam 偏心与下倾约束构建硬编码环扫轨迹：正方形 2×2 积木保持夹爪轴对准中心直接旋转 wrist_roll；长方形 2×4 积木则按 ring_point 椭圆反推 jaw_axis_xy 偏心轨迹，稳定产出每面 ≥800 px 的特权教师示范视角。",
          metrics: [
            { k: "相机偏置 / 下倾", v: "57 mm / 57°" },
            { k: "原地垂直覆盖点", v: "56 点 (0.08–0.26 m)" }
          ]
        },
        {
          num: "03",
          tag: "特权教师规则 · Bottom Check 查底面",
          title: "举起面向外部 / 侧面相机查底面（Face 5）",
          summary:
            "五面环扫完毕后由脚本基线再次抓取并抬升积木，通过 plan_bottom_view 采样全局关节姿态，寻找令 Face 5 底面在外部 45° 相机（1.2× 臂展 = 0.567 m）投影像素最大且积木 ≥50% 可见的安全展示位姿。",
          metrics: [
            { k: "1.2× 机位底面像素", v: "~7,650 px (中位)" },
            { k: "全流程完成率", v: "85% (n=40)" }
          ]
        }
      ],
      orbitSim: {
        mountMm: 57,
        standoffMm: 35,
        modes: [
          {
            id: "direct",
            label: "2×2 直接同心旋转",
            halfUMm: 15.9,
            halfVMm: 15.9,
            standoffMm: 41.1,
            note: "正方形 2×2 半宽 15.9 mm + 视距 41.1 mm = 57.0 mm，恰好等于 wrist_cam 物理偏心距 mount_m，因此夹爪旋转轴退化为原点 (0, 0) 纯原地自转。"
          },
          {
            id: "eccentric",
            label: "2×4 偏心椭圆旋转",
            halfUMm: 31.8,
            halfVMm: 15.9,
            standoffMm: 32.0,
            note: "长方形 2×4 半长 31.8 mm × 半宽 15.9 mm，为保持相机沿长短边均维持 32.0 mm 等距环形包络，夹爪垂直轴 jaw_axis_xy 必须沿内侧偏心闭合曲线随动补偿。"
          }
        ]
      },
      visuals: [
        {
          id: "direct",
          type: "video",
          tag: "3D 动画 · 直接旋转 2×2",
          badgeTone: "info",
          title: "垂直夹爪同心环扫（3D 机械臂 + 实时腕视画中画）",
          src: "showcase/media/motion_orbit_direct.mp4",
          poster: "showcase/media/motion_orbit_direct.png",
          paperStage: false,
          caption: "确定性脚本驱动 SO-101 绕积木中心连续旋转 360°，右上角实时同步腕部相机对顶面与四侧的巡检视角。"
        },
        {
          id: "eccentric",
          type: "video",
          tag: "3D 动画 · 偏心旋转 2×4",
          badgeTone: "warn",
          title: "偏心椭圆环扫（内环轴轨迹 + 外环相机椭圆 + 实时 XY 小图）",
          src: "showcase/media/motion_orbit_eccentric.mp4",
          poster: "showcase/media/motion_orbit_eccentric.png",
          paperStage: false,
          caption: "实时演示内侧琥珀色夹爪旋转轴 8 字偏心补偿曲线、外侧青色椭圆相机包络及 65.4 mm 径向连杆随动。"
        },
        {
          id: "bottom",
          type: "video",
          tag: "3D 动画 · 底面复检 Face 5",
          badgeTone: "ok",
          title: "举起面向外置 45° 相机检视底面（平滑起吊 + 实时画中画）",
          src: "showcase/media/motion_bottom_check.mp4",
          poster: "showcase/media/motion_bottom_check.png",
          paperStage: false,
          caption: "SO-101 平滑起吊积木面向 1.2× 臂展（0.567 m）外置 45° 相机停顿复检，右下角同步展示 Face 5 底面黑叉画中画。"
        },
        {
          id: "zone",
          type: "image",
          tag: "可达性地图 · 260 采样点 + 双碗边界",
          badgeTone: "info",
          title: "预扫描可达性分区（含绿/粉分拣碗虚线轮廓）",
          src: "showcase/media/decision_map_bowls.png",
          paperStage: true,
          caption: "在工作区决策地图（56 就地垂直、32 倾斜、30 需搬运、54 不可达、88 碗内避让）上叠加绿色与粉色虚线圆圈标注双分拣碗实际占地轮廓。"
        }
      ],
      relocationStats: [
        {
          k: "可达区分布 (260 点)",
          v: "56 / 32 / 30 / 54 / 88",
          detail: "就地垂直 56 · 倾斜扫掠 32 · 先搬运 30 · 不可达 54 · 碗内区域 88"
        },
        {
          k: "安全搬运分段验证",
          v: "22 / 22 (0.30–0.34 m)",
          detail: "0.34–0.36 m 成功 8/9，超过 0.36 m 降至 3/9，确立 0.36 m 实用边界"
        },
        {
          k: "直线笛卡尔搬运修复",
          v: "12/40 → 5/40 掉落",
          detail: "恒定 ≥3 cm 抬高 + 每 1 cm IK 约束，消除关节插值大角度甩腕丢砖"
        },
        {
          k: "1.2× 外部相机底面覆盖",
          v: "~7,650 px (85%)",
          detail: "0.567 m / 45° 俯角提供 1.35× 机位（3,726 px）两倍的底面清晰像素"
        }
      ]
    }
  },

  paradigmTiers: {
    eyebrow: "信息权限演化阶梯 · 三阶段对照",
    title: "从特权脚本教师到纯视觉策略：逐级剥离特权信息",
    lead:
      "整条数据合成与策略蒸馏链路严格划分三层信息访问权限：前段借助物理引擎特权状态保证 100% 可靠示范合成，后段逐步过渡至仅依赖传感器原像的实机可部署策略。",
    columns: ["所处阶段", "可见物理信息范围", "严格隔离 / 屏蔽的信息", "核心工程定位"],
    rows: [
      {
        tier: "阶段 1 · 脚本教师",
        badgeTone: "info",
        scope:
          "全关节角度与速度、末端空间位姿、积木几何中心与运动状态、双爪及环境碰撞接触力、电机负载比、双碗中心及杂物避障坐标。",
        hidden:
          "积木是否有缺陷、缺陷所属表面、缺陷像素位置、以及“应放入哪只碗”的预设答案。",
        role:
          "作为确定性物理基线与零泄露特权教师，合成大规模物理可验证的成功示范轨迹。"
      },
      {
        tier: "阶段 2 · 智能体规划器",
        badgeTone: "warn",
        scope:
          "机械臂本体状态、双目深度图、腕部相机原像与局部质检概率图，通过工具接口按需调用视觉检测、环扫重定位与伺服抓取原语。",
        hidden:
          "仿真引擎内部所有物体的隐藏三维真值坐标、碰撞网格元数据与人工硬编码真值标签。",
        role:
          "取代固定脚本分支决策，面对异常位置、遮挡与未知朝向进行自主推理、补扫与容错规划。"
      },
      {
        tier: "阶段 3 · 视觉运动策略（VLA）",
        badgeTone: "ok",
        scope:
          "纯真实硬件同构观测：多视角相机色彩流（全局深度图与腕部画面）、各关节当前角位置与历史动作分块队列。",
        hidden:
          "一切仿真特权三维几何坐标、物体精确位姿真值、环境接触力传感器真值及人工脚本规则。",
        role:
          "从并行仿真合成的教师示范轨迹中蒸馏端到端视觉运动策略（ACT 抓取、SmolVLA 分拣），再以闭环 RL 修正：SmolVLA 分拣 confirm400 达 92.75%。"
      }
    ]
  },

  stage1Teacher: {
    lead:
      "在进入纯视觉智能体与视觉-语言-动作策略蒸馏之前，阶段 1 脚本教师（30 Hz 闭环控制调度 / 240 Hz 物理引擎连续积分）负责验证“物理可分拣性”：它只读特权三维物理几何与力学接触信号（严格隔离缺陷真值），通过确定性闭环抓取、翻面展示、夹爪卡滞自恢复与零泄露门禁，沉淀出可审计的基线与高质量教师示范轨迹。",
    privilegedInputs: [
      {
        key: "弧度 / 空间坐标",
        title: "各关节角度与末端三维位姿",
        detail: "读取六轴关节角（弧度）与末端夹爪中心三维坐标，驱动 0.8 毫米抓取精细伺服与 3.0 毫米放置前对准。"
      },
      {
        key: "6D 位姿 / 线角速度",
        title: "积木空间位姿与运动速度",
        detail: "用于规划沿积木短轴的抓取朝向、校验连续 4 帧稳停夹紧（< 0.005 米/秒）及释放后碗内静置判定。"
      },
      {
        key: "牛顿 / 负载百分比",
        title: "双爪法向夹持力与电机负载比",
        detail: "依据双爪 ≥ 1.5 牛顿确认有效夹持，并实时驱动卡滞判定（连续 4 帧受阻）与脱手掉落监测（< 0.02 牛顿持续 10 帧）。"
      },
      {
        key: "二维中心坐标",
        title: "绿色合格盘与粉色缺陷盘中心",
        detail: "作为空间放置目的地（仅当视觉检测模块明确给出正常或缺陷结论后，才映射选择对应分拣盘）。"
      },
      {
        key: "杂物空间分布",
        title: "盘内杂物积木三维位置",
        detail: "用于在 6×24 盘内极坐标网格中避开已有杂物，搜寻最安全释放落点（保持 ≥ 30 毫米安全净空）。"
      },
      {
        key: "包络净空余量",
        title: "机械臂与容器碰撞体几何净空",
        detail: "计算抓爪闭合扫掠与盘壁、杂物的最小间隙（≥ 2.0 毫米），并在开局前预筛剔除全角度均碰撞卡死的死锁布局。"
      }
    ],
    blockedSecrets: {
      title: "零泄露硬隔离边界（严禁窥探缺陷真值）",
      summary:
        "脚本教师与下游决策模块严禁读取任何缺陷真值或预设答案；输入脱敏器会自动剥离异常提示并将带有缺陷标记的几何资产名中和为标准积木尺寸，一旦越权读取真值即抛错中断规划。",
      keys: [
        "是否有缺陷",
        "缺陷所在面编号",
        "缺陷可见像素面积",
        "隐藏缺陷几何体",
        "缺陷面法线方向",
        "预设目标分拣盘",
        "期望投放盘位",
        "仿真真值标签"
      ],
      regexGuards: [
        "含缺陷后缀的资产文件名",
        "带缺陷编号的内部标识",
        "隐藏视觉探针几何组标记",
        "直接指明放入粉盘或绿盘的答案文本"
      ],
      failClosedRule:
        "全链路自动审计守卫会在每次规划前递归校验输入字典与文本提示；同时仅向补拍策略暴露帧号、腕部俯仰/滚转角、判别状态与已覆盖面序号，刻意隐藏具体失败或未知原因词，杜绝信息侧漏。"
    },
    dag: {
      src: "showcase/media/stage1_teacher_dag.svg?v=r8",
      title: "阶段 1 闭环执行有向无环图（全物理语义）",
      caption:
        "主干涵盖 01 静止预备 → 02 预扫描（可选）→ 03 抓取规划与对位 → 04 闭合与夹紧 → 05 垂直起吊 → 06 举升翻面展示 → 07 越障放置与归位，并内置卡滞自恢复、夹紧超时重试、未判别补视角追拍与全程脱手看门狗。",
      callouts: [
        {
          tag: "03 · 精准对位",
          title: "短轴偏好筛选 + 0.8 毫米精细伺服",
          detail: "在 721 档腕部旋转角中筛选对齐积木短轴的候选姿态，结合容器与杂物净空打分；终段闭环微调至 ≤ 0.8 毫米位置误差后再合爪。"
        },
        {
          tag: "04 · 自恢复回路",
          title: "夹爪卡滞停压退回与收窄重规划",
          detail: "当夹爪被周围杂物或碗壁顶住时立即回退 0.10 弧度并抬升至悬停高度，沿预备开口阶梯（0.85 → 0.40 弧度）逐档收窄重规划（最多 2 次）。"
        },
        {
          tag: "06 · 视觉分流",
          title: "合格 / 缺陷分流与未判别追拍",
          detail: "检出缺陷即放入粉色缺陷盘；6 面清晰覆盖无异常则放入绿色合格盘；若仍不确定则追加展示角，预算耗尽时安全退出并回位。"
        },
        {
          tag: "05–07 · 脱手守护",
          title: "携带全程双爪接触力看门狗",
          detail: "起吊后的搬运、展示与放置全程实时监测双爪法向接触力，任意连续 10 帧低于 0.02 牛顿即判定积木脱手掉落，立即安全中止并回位。"
        }
      ]
    },
    phaseTimeline: {
      title: "单回合 7 阶段真实时序耗时分解（900 帧恢复闭环实测）",
      lead:
        "以 30 Hz 闭环控制实测的典型 900 帧成功回合（高拥挤障碍场景自恢复后）为例，悬停或点击各阶段可查看帧区间与物理耗时——可见真正触砖夹紧仅占 4.0%（标准 663 帧基线亦仅占 6.0% / 40 帧），而多面质检展示、中转过渡与避障精放合计占据 81.4%。",
      totalFrames: 900,
      hz: 30,
      phases: [
        {
          id: "rest",
          name: "静止预备",
          startFrame: 0,
          endFrame: 8,
          frames: 9,
          seconds: 0.30,
          pct: 1.0,
          colorTone: "slate",
          summary: "机械臂在初始安全姿态静止稳定 0.3 秒，等待物理引擎完成零初速沉降与初始接触归零。"
        },
        {
          id: "approach",
          name: "接近悬停",
          startFrame: 9,
          endFrame: 77,
          frames: 69,
          seconds: 2.30,
          pct: 7.7,
          colorTone: "cyan",
          summary: "平滑抬臂展开，携带预收窄后的夹爪开口俯冲悬停至目标积木上方安全净空高度。"
        },
        {
          id: "grasp",
          name: "伺服夹紧",
          startFrame: 78,
          endFrame: 113,
          frames: 36,
          seconds: 1.20,
          pct: 4.0,
          colorTone: "amber",
          summary: "完成最后 0.8 毫米末段视觉-几何伺服对准、下行闭合双爪并连续 4 帧实证双爪法向夹持力 ≥ 1.5 牛（全回合最短的核心接触阶段）。"
        },
        {
          id: "show",
          name: "举升翻面展示",
          startFrame: 114,
          endFrame: 371,
          frames: 258,
          seconds: 8.60,
          pct: 28.7,
          colorTone: "ok",
          summary: "垂直起吊 6 厘米后多角度仰俯并绕腕轴平稳旋转展示，依次扫查顶面、四侧面与底面第 5 面直至视觉判定完全清晰（含起吊与悬停稳态）。"
        },
        {
          id: "handoff",
          name: "中转过渡",
          startFrame: 372,
          endFrame: 566,
          frames: 195,
          seconds: 6.50,
          pct: 21.7,
          colorTone: "indigo",
          summary: "沿低角速度安全走廊从质检姿态过渡回上方交接位姿，全程受脱手掉落看门狗保护，确保高速旋转切换不甩落积木。"
        },
        {
          id: "place",
          name: "越障放置",
          startFrame: 567,
          endFrame: 845,
          frames: 279,
          seconds: 9.30,
          pct: 31.0,
          colorTone: "rose",
          summary: "抬升至 12 厘米越过分拣盘高坡边缘，精准下探释放并在腕爪周围杂物环伺下轻缓松开张爪、确认积木稳态落碗后垂直撤离，是全流程耗时最重的一环。"
        },
        {
          id: "return",
          name: "安全回位",
          startFrame: 846,
          endFrame: 899,
          frames: 54,
          seconds: 1.80,
          pct: 6.0,
          colorTone: "grey",
          summary: "清空双腕碰撞包络后平顺折返初始待命角，结束本回合示教轨迹记录。"
        }
      ]
    },
    recoveryComparison: {
      title: "同一极端拥挤障碍场景：夹爪卡滞失效 vs 开口预收窄自恢复",
      lead:
        "选取极具代表性的随机杂物干扰样例（样例 #32）：左右严格对比同一物理场景、同一套目标碗布局下，是否启用本体卡滞检测与分级预收窄开口机制的真实物理结果差异。",
      cards: [
        {
          id: "before",
          badge: "改造前 · 宽开口卡阻失效",
          badgeTone: "bad",
          title: "默认 0.85 弧度大开口下行撞击容器侧壁",
          src: "results/failure-export/failure/layouts_seed1000_idx32.mp4",
          stats: [
            { k: "夹爪与环境峰值撞击力", v: "17.0 牛" },
            { k: "预备开口 / 真实首卡帧", v: "0.85 弧度 · 第 101 帧" },
            { k: "本体信号检出延迟 / 结果", v: "第 107 帧检出 · 抓空失败" }
          ],
          summary:
            "积木紧邻容器高壁，采用默认宽开口在下行阶段卡死外侧障碍物，引发 17.0 牛环境接触挤压且 6 帧后即被本体信号（角差/零速/满负载）准确锁定，最终爪齿错位无法夹住积木。"
        },
        {
          id: "after",
          badge: "改造后 · 自适应收窄恢复",
          badgeTone: "ok",
          title: "预收窄 0.40 弧度窄开口零碰撞顺利入碗",
          src: "showcase/media/stage1_idx32_recovered.mp4",
          poster: "showcase/media/stage1_idx32_recovered.png",
          stats: [
            { k: "夹爪与环境峰值撞击力", v: "0.0 牛（零碰撞）" },
            { k: "自适应预备开口档位", v: "0.40 弧度" },
            { k: "闭环轨迹 / 最终判定", v: "900 帧完成 · 精准入碗" }
          ],
          summary:
            "几何净空预检主动将开口按阶梯收窄至 0.40 弧度（仍大于积木外宽 + 伺服裕度），彻底避开周边障碍物，以 0.0 牛环境接触力完整走完抓起、六面质检、越障入绿碗与安全回位全闭环。"
        }
      ]
    },
    gripperRecovery: {
      title: "基于 4 项本体物理信号的夹爪卡滞自恢复机制",
      summary:
        "仅依赖真机同样可测的 4 个局部物理量（不偷看全局接触表），按“已夹紧 → 被卡滞 → 运动中 → 空闲”优先级实时判别状态，并通过预备开口阶梯动态收窄化解环境干涉。",
      signals: [
        "目标与实测关节角差 > 0.05 弧度",
        "夹爪关节瞬时角速度 < 0.05 弧度/秒",
        "电机输出力矩负载比 ≥ 70%（连续 4 帧）",
        "双爪对积木法向力：< 0.5 牛判卡阻 / ≥ 1.5 牛判夹紧"
      ],
      openLadder:
        "0.85 → 0.70 → 0.55 → 0.40 弧度（仅在默认间隙 < 2 毫米或触发卡滞后按需逐档收窄）",
      highlights: [
        { k: "全量误报率", v: "0 / 660 误报", detail: "6,450 帧非夹紧正常帧零误触发，抓取期漏报 0 / 660" },
        { k: "真值卡滞检出", v: "3 / 3 · 中位 6.0 帧", detail: "精准捕获 17.0 牛、12.5 牛与 4.2 牛三起真实环境顶死堵转" }
      ]
    },
    regressionStats: [
      {
        value: "540 / 540",
        label: "矩阵 + 留出条件回归",
        detail: "采用新型凹碗碰撞体与第三阶段卡滞恢复后，9 类物理扰动组合 100% 通关"
      },
      {
        value: "120 / 120",
        label: "随机布局通关率",
        detail: "两批 120 个随机布局全部成功（原 23.1 牛顶死案例经预收窄降至 0.0 牛通过）"
      },
      {
        value: "0 / 660",
        label: "误报与抓取漏报",
        detail: "全量 660 回合审计保持零误报与零抓取漏报"
      },
      {
        value: "657 / 657",
        label: "未卡滞回合逐位一致",
        detail: "除 3 个干涉布局启用窄开合档位外，其余 657 回合遥测校验哈希完全不变"
      }
    ],
    bridgeNote:
      "阶段 1 闭环脚本教师在特权三维物理状态下验证了高成功率与可审计性；下一步（智能体编排与策略蒸馏）将撤掉全部三维真值坐标，仅凭外部深度相机与腕部相机画面复现同等分拣能力。"
  },

  stage2Agent: {
    lead:
      "阶段 2 智能体规划器彻底撤掉硬编码流程与隐藏三维坐标，由 MCP 标准化工具协议暴露纯视觉感知与技能原语，借助本地 Qwen3.8-27B vLLM 受限解码做出视点与恢复决策，并由 LangGraph 显式状态机管理 SQLite 持久化断点与时间旅行回滚。",
    pillars: [
      {
        title: "MCP 工具调用（双粒度标准化与进程隔离）",
        badge: "标准协议",
        badgeTone: "info",
        summary: "将数字孪生能力封装为标准工具服务，同时支持作业级并发调度与单步级闭环感知控制，在写实模式下严禁三维真值越界。",
        highlights: [
          "作业级接口统筹启动回合、进度订阅、策略搜索与崩溃续跑；单步级接口开放读相机、腕部环扫、举升查底与分拣投放原语",
          "支持写实（纯图像与本体读数）与全知双配置切换，所有出站上下文与图像观测均经防泄露强过滤",
          "多进程并发时，仅由父进程驻留单路 LoRA 视觉检测服务（约 590 MiB 显存）并通过队列服务全员，避免与大模型争抢显存"
        ],
        stats: [
          { k: "16 局工具通关率", v: "16 / 16 (写实与全知)" },
          { k: "单回合中位调用", v: "4 次工具动作" },
          { k: "视觉检测常驻显存", v: "约 590 MiB (队列共享)" }
        ]
      },
      {
        title: "本地 vLLM（结构化枚举约束与高并发加速）",
        badge: "本地 27B 推理",
        badgeTone: "warn",
        summary: "在本地端口部署 Qwen3.8-27B 量化推理服务，通过上下文语义压缩、JSON Schema 枚举解码与连续批处理实现亚秒级稳定择优。",
        highlights: [
          "首轮决策上下文由全量场景转储的 1,643 词元压缩至 198 词元（−88%），结合超限预检与一次校验自修复",
          "JSON Schema 强制模型仅从当前合法候选动作枚举中选择，彻底杜绝幻觉参数与非法技能指令",
          "开启前缀缓存与 4 并发连续批处理后吞吐提升 3×（1.16 请求/秒），若遇超时或异常则零阻塞切换首项确定性默认策略"
        ],
        stats: [
          { k: "首步上下文长度", v: "198 词元 (降 88%)" },
          { k: "单次决策中位耗时", v: "0.94 秒 (降 65%)" },
          { k: "4 并发吞吐加速", v: "1.16 请求/秒 (3×)" }
        ]
      },
      {
        title: "LangGraph 显式状态机（时间旅行与断点续跑）",
        badge: "状态图断点",
        badgeTone: "ok",
        summary: "将每次规划与执行节点编译为可持久化状态图，依托 SQLite 保存物理积分状态与历史分支，实现精准故障前时间旅行回滚。",
        highlights: [
          "遇夹爪卡滞或力矩饱和时自动归因定位卡阻起点，回退至故障发生前的上一安全快照，避免回退到故障后节点连环复卡",
          "回溯后自动叠加有界保守恢复变体（降速扫查、缓步移动或抬高越障，互不叠加）并开启独立新分支保留审计轴",
          "支持 54 组候选策略的连续减半搜索（8 进程 352 局），并可将中断作业从最新持久断点秒级恢复"
        ],
        stats: [
          { k: "连续减半策略搜索", v: "54 策略 / 352 局 (8 进程)" },
          { k: "16 局基准分拣提升", v: "12/16 → 14/16 (+2 恢复)" },
          { k: "4 局验证 / 模型采纳", v: "4/4 全过 · 22/22 零回退" }
        ]
      }
    ],
    arch: {
      src: "showcase/media/stage2_agent_outer.svg?v=r11",
      rawHref: "showcase/media/stage2_agent_outer.svg?v=r11",
      alt: "阶段 2 智能体外层系统架构图",
      title: "阶段 2 外层架构：MCP 工具网关 × 多进程调度 × 策略搜索",
      caption:
        "宏观展示外部客户端如何经由 MCP 双粒度工具协议调度异步任务、并发工作池与策略搜索，并将单局 LangGraph 状态机与本地 vLLM 封装为可复用内核。",
      layers: [
        {
          id: "outer",
          label: "外层",
          badge: "外层架构 · MCP 协议与任务编排",
          title: "阶段 2 外层架构：MCP 工具网关 × 多进程调度 × 策略搜索",
          caption:
            "宏观展示外部客户端如何经由 MCP 双粒度工具协议调度异步任务、并发工作池与策略搜索，并将单局 LangGraph 状态机与本地 vLLM 封装为可复用内核。",
          src: "showcase/media/stage2_agent_outer.svg?v=r11",
          rawHref: "showcase/media/stage2_agent_outer.svg?v=r11",
          alt: "阶段 2 智能体外层系统架构图",
          lightboxTitle: "阶段 2 外层架构：MCP 工具网关与任务编排",
          lightboxSummary:
            "外层负责 MCP 协议暴露、SQLite 异步作业调度、单路检测进程共享与策略自动搜索；内层单局状态机作为核心模块被打包调用。"
        },
        {
          id: "inner",
          label: "内层",
          badge: "内层架构 · LangGraph 状态机与 vLLM 闭环",
          title: "阶段 2 内层架构：LangGraph 显式状态机 × 时间旅行回溯 × 本地 vLLM",
          caption:
            "展开单局执行内核：展示从初始化快照、198 词元受限决策、物理技能执行、视觉质检到力矩异常归因与时间旅行分叉恢复的完整闭环。",
          src: "showcase/media/stage2_agent_inner.svg?v=r11",
          rawHref: "showcase/media/stage2_agent_inner.svg?v=r11",
          alt: "阶段 2 智能体内层状态机架构图",
          lightboxTitle: "阶段 2 内层架构：LangGraph 显式状态机与本地 vLLM",
          lightboxSummary:
            "单局内部以显式状态机驱动观察、决策与执行，在本地 vLLM 枚举约束与零泄露硬守卫下完成异常回溯与分拣归档。"
        }
      ],
      callouts: [
        {
          tag: "防泄露纯视觉隔离",
          title: "出站强审计 + 写实传感器闭环",
          summary: "所有工具返回值与决策上下文均在服务端强制过滤缺陷标签，规划器仅依据手眼标定深度、腕部裁剪和本体力信号自主推理。"
        },
        {
          tag: "时间旅行精准归因",
          title: "故障前安全快照 + 有界保守变体",
          summary: "按力矩饱和阈值反查首次卡阻时刻并回溯至其之前的安全快照，叠加单次降速或抬高越障变体，使 16 局基准额外挽回 2 局成功。"
        },
        {
          tag: "多进程并发共享",
          title: "单检测进程队列 × vLLM 前缀缓存",
          summary: "父进程托管 590 MiB 视觉检测队列供 4–8 个仿真进程共用，叠加 vLLM 连续批处理使 16 局大模型驱动吞吐达 12.15 局/分（规则路径 16.39 局/分）。"
        }
      ]
    },
    mcpTools: {
      layers: [
        {
          id: "omniscient",
          label: "全知模式",
          badge: "全知模式 · 11 项通用工具 + 1 项场景真值工具",
          title: "MCP 工具与功能全景：全知模式（仿真真值辅助基线）",
          caption:
            "面向闭环上限验证：除 11 项通用会话、感知与机械臂动作工具外，额外开放场景几何与接触力读取，但仍严格封锁缺陷真值。",
          src: "showcase/media/stage2_mcp_omniscient.svg?v=r13",
          rawHref: "showcase/media/stage2_mcp_omniscient.svg?v=r13",
          alt: "全知模式 MCP 可用工具与功能全景图",
          lightboxTitle: "MCP 可用工具与功能全景：全知模式",
          lightboxSummary: "展示全知模式下四大类共 12 项 MCP 工具及其功能边界，支持物理回溯恢复，16/16 全通。"
        },
        {
          id: "realistic",
          label: "真实感知模式",
          badge: "真实感知模式 · 11 项通用工具 + 3 项视觉定位工具",
          title: "MCP 工具与功能全景：真实感知模式（零物理真值泄露）",
          caption:
            "完全对齐实机传感器条件：屏蔽一切物理仿真真值读取，改由手眼标定、带噪深度图积木定位、分拣盘视觉识别与在位恢复完成 16/16 分拣闭环。",
          src: "showcase/media/stage2_mcp_realistic.svg?v=r13",
          rawHref: "showcase/media/stage2_mcp_realistic.svg?v=r13",
          alt: "真实感知模式 MCP 可用工具与功能全景图",
          lightboxTitle: "MCP 可用工具与功能全景：真实感知模式",
          lightboxSummary: "展示真实感知模式下四大类共 14 项 MCP 工具及其双重出站防泄露边界，零物理真值泄露且 16/16 全通。"
        }
      ]
    },
    handeyeCalib: {
      title: "眼在手外（Eye-to-Hand）二维码手眼标定实景动画",
      caption: "即便外置相机硬件未预先校准外参，也可以直接调用该 MCP 标定工具：机械臂夹持 2×2 方形标定板遍历 40 组空间姿态，顶部相机实时检测角点并通过初解与非线性精修现场求解外参；动画结尾展示本次实测收敛的 4×4 外参矩阵。",
      videoSrc: "showcase/media/stage2_handeye_calib.mp4?v=r14",
      posterSrc: "showcase/media/stage2_handeye_calib.png?v=r14",
      videoAlt: "机械臂夹持 2×2 二维码标定板执行眼在手外相机外参标定 3D 动画",
      lightboxTitle: "眼在手外二维码标定动画与相机校准外参",
      lightboxSummary: "40 组随机姿态采样 + 实时顶视标定板角点检出 + 结尾展示实测收敛的 4×4 相机外参矩阵（位置误差 0.63 mm，旋转误差 0.12°）。",
      matrixLabel: "4×4 齐次变换矩阵（基座 ← 相机）",
      matrixSub: "前 3 列为旋转矩阵 R，末列为平移向量 t（米）",
      matrixRows: [
        ["-0.3059", "0.8537", "-0.4215", "0.6320"],
        ["0.9521", "0.2755", "-0.1328", "0.1790"],
        ["0.0028", "-0.4419", "-0.8970", "0.5127"],
        ["0.0000", "0.0000", "0.0000", "1.0000"]
      ],
      metrics: [
        { label: "相机空间平移 (X, Y, Z)", value: "632.0 / 179.0 / 512.7 mm", detail: "相对机械臂基座坐标系" },
        { label: "相机姿态角 (横滚/俯仰/偏航)", value: "-153.8° / -0.2° / 107.8°", detail: "与实机俯拍外置机位一致" },
        { label: "重投影均方根误差", value: "1.16 像素", detail: "40 组姿态 · 非线性精修 5 步收敛" },
        { label: "对照真值标定精度", value: "0.63 mm · 0.12°", detail: "含 0.1° 关节噪声与 0.5° 零点偏置" }
      ],
      note: "标定全程仅使用顶视图像、关节编码器读数与已知标定板尺寸，不读取任何仿真真值；求解出的外参直接用于后续深度图积木定位与分拣盘视觉识别。"
    },
    charts: [
      {
        id: "stage2-prompt-tokens",
        title: "提示词上下文规模对比（词元）",
        subtitle: "剔除冗余场景转储，仅保留覆盖面、得分、预算与候选动作摘要",
        unit: "词元",
        improvement: "首步 −88% (8.3× 精简)",
        bars: [
          { label: "优化前全量场景转储", value: 1643, display: "1,643 词元", highlight: false },
          { label: "优化后多轮决策中位", value: 371, display: "371 词元", highlight: true },
          { label: "优化后首步紧凑上下文", value: 198, display: "198 词元 (-88%)", highlight: true }
        ]
      },
      {
        id: "stage2-vllm-latency",
        title: "本地 vLLM 请求中位耗时对比（秒）",
        subtitle: "前缀缓存 + 4 并发连续批处理显著消除并发排队延迟（Qwen3.8-27B）",
        unit: "秒",
        improvement: "4 并发 P50 提速 3.4×",
        bars: [
          { label: "优化前 4 并发排队 P50", value: 10.96, display: "10.96 秒", highlight: false },
          { label: "优化后 4 并发批处理 P50", value: 3.20, display: "3.20 秒 (3.4×)", highlight: true },
          { label: "优化前单并发决策中位", value: 2.70, display: "2.70 秒", highlight: false },
          { label: "优化后单并发决策中位", value: 0.94, display: "0.94 秒 (-65%)", highlight: true }
        ]
      }
    ],
    kpis: [
      {
        value: "198 词元",
        label: "首步紧凑决策上下文",
        detail: "相比旧版 1,643 词元缩减 87.9%，多轮运行中位仅 371 词元"
      },
      {
        value: "0.94 秒 · 22/22",
        label: "单并发中位延迟与采纳",
        detail: "22 次大模型决策 100% 通过 JSON Schema 校验采纳，0 次回退"
      },
      {
        value: "16 / 16 · 4 次",
        label: "单步工具全通关与中位调用",
        detail: "写实与全知配置均达 16/16，中位仅需 4 次 MCP 工具动作完成一局"
      },
      {
        value: "12.15 → 16.39 局/分",
        label: "多进程闭环吞吐能力",
        detail: "大模型 4 并发达 12.15 局/分，规则路径 8 进程达 16.39 局/分"
      }
    ],
    bridgeNote:
      "阶段 2 验证了脱离特权三维坐标后的自主推理与容错能力，但多步工具调用与大模型决策仍有秒级推理开销；阶段 3 将把经过质检与回溯筛选的成功轨迹并行蒸馏为端到端 VLA 视觉运动策略，实现 30 Hz 低延迟实时控制。"
  }
};

/* Bilingual structured data for the Stage 2 Inner LangGraph State Machine Diagram.
 * Original static artwork retained at showcase/media/stage2_agent_inner{,_en}.svg.
 */
window.ARMIGO_DIAGRAMS = window.ARMIGO_DIAGRAMS || {};

window.ARMIGO_DIAGRAMS["agent-inner"] = {
  id: "agent-inner",
  viewBox: "0 0 1240 396",
  title: {
    en: "Inner layer: LangGraph state machine, rewind and local vLLM loop",
    zh: "内层架构：LangGraph 显式状态机、时间旅行回溯与本地 vLLM 闭环",
  },
  takeaway: {
    en: "An explicit state machine runs observe, decide, act. Choices are constrained by JSON Schema, defect truth is blocked, and faults rewind cleanly from SQLite checkpoints.",
    zh: "显式状态机驱动“观察—决策—执行”闭环，在本地 vLLM 枚举约束与零泄露硬守卫下完成异常回溯与分拣归档。",
  },
  legend: [
    { tone: "cyan", label: { en: "Control / vision / checkpoints", zh: "控制 / 视觉 / 检查点" } },
    { tone: "amber", label: { en: "Skill / rewind / local vLLM", zh: "物理技能 / 回溯 / vLLM" } },
    { tone: "bad", label: { en: "Attribution / leak guard", zh: "故障归因 / 硬守卫" } },
    { tone: "ok", label: { en: "Sort & audit / throughput", zh: "分拣审计 / 性能吞吐" } },
  ],
  groups: [
    {
      x: 884, y: 32, w: 336, h: 340,
      tone: "amber",
      label: {
        en: "LOCAL vLLM · QWEN3.8-27B · PORT 8038",
        zh: "本地 vLLM · QWEN3.8-27B · 端口 8038",
      },
    },
  ],
  nodes: [
    /* Left Row 1: 5-step LangGraph Spine */
    {
      id: "inner-01",
      x: 20, y: 32, w: 148, h: 68,
      tone: "muted",
      badge: { en: "01", zh: "01" },
      category: { en: "LANGGRAPH · 01", zh: "状态机 · 01" },
      title: { en: "Start & snapshot", zh: "初始化与快照" },
      sub: { en: "Arm ready / calibrated · brick on table", zh: "机械臂就绪 / 标定入位 · 积木放桌" },
      lead: {
        en: "Prepares the arm and workspace, then writes the first safe physics checkpoint before any action.",
        zh: "完成机械臂就绪或标定入位，确认积木放桌且夹爪张开后，保存首个物理安全检查点。",
      },
      details: {
        en: [
          "Arm ready / calibrated; brick on table with gripper open",
          "Publishes the initial safe physics checkpoint for rollback",
        ],
        zh: [
          "机械臂就绪 / 标定入位，积木放桌 + 夹爪张开",
          "发布首个物理安全检查点供后续回溯",
        ],
      },
    },
    {
      id: "inner-02",
      x: 188, y: 32, w: 148, h: 68,
      tone: "cyan",
      badge: { en: "02", zh: "02" },
      category: { en: "LANGGRAPH · 02", zh: "状态机 · 02" },
      title: { en: "Choose action", zh: "决策下一动作" },
      sub: { en: "198-token summary → local vLLM", zh: "脱敏紧凑摘要 → 请求本地 vLLM" },
      lead: {
        en: "Packs a compact, leak-free summary of seen faces and scores, then asks the local vLLM engine to pick an allowed skill.",
        zh: "打包脱敏紧凑状态摘要，请求本地 vLLM 引擎从合法动作白名单中择优。",
      },
      details: {
        en: [
          "Packs only faces seen, score margins, budget, and faults",
          "Re-entered automatically from 04 when more views are needed or from rewind after a fault",
        ],
        zh: [
          "仅打包已查面、得分余量、预算与故障信息",
          "需要补视角（04）或异常回溯重跑时自动回到本步",
        ],
      },
    },
    {
      id: "inner-03",
      x: 356, y: 32, w: 148, h: 68,
      tone: "amber",
      badge: { en: "03", zh: "03" },
      category: { en: "LANGGRAPH · 03", zh: "状态机 · 03" },
      title: { en: "Run the skill", zh: "执行物理技能" },
      sub: { en: "Wrist orbit or lift for bottom face", zh: "腕部环扫或抓举查底" },
      lead: {
        en: "Executes the selected physical skill, collects raw image crops, and saves a new checkpoint once settled.",
        zh: "执行腕部环扫或抓举查底技能，采集视角原始裁剪图，稳放桌面后发布新检查点。",
      },
      details: {
        en: [
          "Wrist orbit around top/sides or lift to show the bottom",
          "Collects raw detector crops of each inspected view",
          "Saves a new checkpoint once the brick is safely back down",
        ],
        zh: [
          "腕部六面环扫或抓举查底",
          "采集各视角原始图像裁剪",
          "稳放桌面后发布新的安全检查点",
        ],
      },
    },
    {
      id: "inner-04",
      x: 524, y: 32, w: 148, h: 68,
      tone: "cyan",
      badge: { en: "04", zh: "04" },
      category: { en: "LANGGRAPH · 04", zh: "状态机 · 04" },
      title: { en: "LoRA check", zh: "LoRA 视觉检定" },
      sub: { en: "Shared queue · live scores", zh: "共享检测队列实时打分" },
      lead: {
        en: "Scores each view through the single shared LoRA detector process, stopping early as soon as a defect is confirmed.",
        zh: "通过全局共享检测队列实时打分；阳性检出缺陷立即早停，完好须六面齐备。",
      },
      details: {
        en: [
          "Stops early once a defect is found",
          "A clean verdict requires all six faces including the bottom check",
          "Loops back to 02 if additional views are still required",
        ],
        zh: [
          "阳性检出缺陷立即早停",
          "判完好须六面齐备并包含底面复核",
          "尚未看全时循环回到 02 决策下一步",
        ],
      },
    },
    {
      id: "inner-05",
      x: 692, y: 32, w: 150, h: 68,
      tone: "ok",
      tint: true,
      badge: { en: "05", zh: "05" },
      category: { en: "LANGGRAPH · 05", zh: "状态机 · 05" },
      title: { en: "Sort & audit", zh: "分拣与审计" },
      sub: { en: "Defect → pink · clean → green", zh: "缺陷入粉 · 完好入绿" },
      lead: {
        en: "Places the brick based on evidence (or leaves it safely on the table if budget runs out), then runs the independent health audit.",
        zh: "按结论分拣放置（预算耗尽安全留置桌面），并完成终局独立健康裁决与归档。",
      },
      details: {
        en: [
          "Defect to pink bowl; clean to green bowl",
          "If view budget is exhausted, leaves brick safely on the table",
          "Runs independent physical health verdict and archives episode",
        ],
        zh: [
          "缺陷入粉碗 · 完好入绿碗",
          "预算耗尽时安全留置桌面",
          "执行终局独立健康裁决并归档",
        ],
      },
    },

    /* Left Row 2: Rewind & Fault Attribution */
    {
      id: "inner-rewind",
      x: 20, y: 166, w: 396, h: 68,
      tone: "amber",
      badge: { en: "TIME-TRAVEL", zh: "时间旅行回溯" },
      category: { en: "REWIND & RECOVERY", zh: "快照回溯与恢复" },
      title: { en: "Rewind & recovery variants", zh: "快照回溯与有界恢复变体" },
      sub: { en: "Rollback to safe checkpoint · one bounded variant", zh: "回滚至故障前检查点 · 单层保守变体" },
      lead: {
        en: "Rolls back to the safe checkpoint before the fault, opens a new branch with one careful setting change, and returns to 02.",
        zh: "回滚至故障前的安全物理检查点，开启新分叉并叠加单层保守恢复变体后返回 02。",
      },
      details: {
        en: [
          "Adds one careful variant: slower scan / gentle grip / soft place / higher lift",
          "Variants start from initial settings and never stack up",
          "Evidence rolls back with the branch; later actions need fresh pictures",
        ],
        zh: [
          "叠加单层保守变体（降速扫查 / 缓步 / 轻放 / 抬高越障）",
          "各变体基于首轮参数计算且互不叠加，防止参数失控漂移",
          "分支证据随回退同步回滚，后续动作必须重新采图取证",
        ],
      },
    },
    {
      id: "inner-attrib",
      x: 446, y: 166, w: 396, h: 68,
      tone: "bad",
      badge: { en: "FAULT DIAGNOSIS", zh: "故障归因" },
      category: { en: "FAULT ATTRIBUTION", zh: "力矩与卡阻归因" },
      title: { en: "Torque stall & jam attribution", zh: "力矩饱和与卡阻归因" },
      sub: { en: "Force, saturation & position error tracking", zh: "监测接触力、执行器饱和度与位置偏差" },
      lead: {
        en: "Pinpoints when torque spiked and which skill caused it so the system never blindly reruns from a broken state.",
        zh: "回溯定位力矩异常起始时刻并精准归因到对应技能，杜绝在故障后断点盲目重跑。",
      },
      details: {
        en: [
          "Monitors gripper force, actuator saturation, and position error",
          "Records failure code and frame number",
          "Keeps the failed path so both branches remain auditable",
        ],
        zh: [
          "持续监测夹爪接触力、执行器饱和度与位置偏差",
          "记录失败原因码与帧号，杜绝故障后盲目重跑",
          "保留原分支失败轨迹，确保事后双分支审计完整可查",
        ],
      },
    },

    /* Left Row 3: Guard & Checkpoints */
    {
      id: "inner-guard",
      x: 20, y: 304, w: 396, h: 68,
      tone: "bad",
      badge: { en: "HARD GUARD · 198 TOKENS", zh: "硬守卫 · 198 词元" },
      category: { en: "CONTEXT ISOLATION", zh: "上下文硬隔离" },
      title: { en: "Context leak guard", zh: "零泄露上下文硬守卫" },
      sub: { en: "Blocks defect truth, mark geometry & face IDs", zh: "剥离缺陷真值、标记几何与面号" },
      lead: {
        en: "Strips prohibited keys and asset names before any prompt reaches the local LLM.",
        zh: "送入大模型的上下文强制剥离缺陷真值，违规键名与异常命名在出站前立即拦截。",
      },
      details: {
        en: [
          "Defect truth, mark geometry, and face numbers never reach the LLM",
          "Bad key names and asset names are blocked before sending",
          "Only faces seen, score margins, and budget remain (198 tokens)",
        ],
        zh: [
          "违规键名与异常资产命名在出站前立即拦截阻断",
          "仅保留已查面、各视角得分余量与预算摘要（198 词元）",
        ],
      },
      metrics: { en: ["198 tokens"], zh: ["198 词元"] },
    },
    {
      id: "inner-ckpt",
      x: 446, y: 304, w: 396, h: 68,
      tone: "cyan",
      badge: { en: "SQLITE STATE", zh: "SQLITE 断点" },
      category: { en: "CHECKPOINTS & RESUME", zh: "断点与续跑" },
      title: { en: "Checkpoints & resume", zh: "安全检查点与中断续跑" },
      sub: { en: "Physics state, filters, valid views & frame index", zh: "保存物理状态、指令滤波器、视角与帧序号" },
      lead: {
        en: "Persists full simulator state for in-episode time travel and crash recovery, while excluding rewound runs from VLA training exports.",
        zh: "支持同局时间旅行分叉回溯与进程崩溃后秒级续跑；经回溯或续跑的回合不导出至训练集。",
      },
      details: {
        en: [
          "Saves physics integration state, command filters, valid views, and frame number",
          "Enables in-episode rewind and post-crash resume from the last checkpoint",
          "Rewound or resumed episodes are never exported as Stage 3 training data",
        ],
        zh: [
          "保存物理积分状态、指令滤波器、有效视角引用与帧序号",
          "同局支持时间旅行分叉回溯；崩溃后从最近检查点秒级续跑",
          "注：经回溯分叉或中断续跑的回合不导出至阶段 3 学生训练集",
        ],
      },
    },

    /* Right Column: Local vLLM modules */
    {
      id: "vllm-ctx",
      x: 900, y: 66, w: 304, h: 62,
      tone: "cyan",
      badge: { en: "−88% TOKENS", zh: "压缩 88%" },
      category: { en: "vLLM · CONTEXT", zh: "vLLM · 上下文压缩" },
      title: { en: "Minimal context", zh: "极简语义上下文" },
      sub: { en: "First input 1,643 → 198 tokens (−88%)", zh: "首步输入 1,643 → 198 词元（−88%）" },
      lead: {
        en: "Trims verbose history down to faces seen, score margins, remaining budget, and active fault status.",
        zh: "仅传已查/未查面、各视角得分与余量、预算与故障信息，大幅降低推理延迟。",
      },
      metrics: { en: ["1,643 → 198 tokens", "−88%"], zh: ["1,643 → 198 词元", "−88%"] },
    },
    {
      id: "vllm-schema",
      x: 900, y: 140, w: 304, h: 62,
      tone: "muted",
      badge: { en: "ENUM CONSTRAINED", zh: "枚举约束" },
      category: { en: "vLLM · CONSTRAINTS", zh: "vLLM · 结构约束" },
      title: { en: "JSON Schema choices", zh: "JSON Schema 约束" },
      sub: { en: "Only allowed skills · repairs bad format once", zh: "强制合法候选技能 · 报错 1 次自修复" },
      lead: {
        en: "Prevents hallucinated skill names or out-of-range parameters by decoding strictly against a JSON Schema enum.",
        zh: "强制输出合法候选技能，杜绝幻觉动作或越界参数；超长自动裁剪旧视图。",
      },
      details: {
        en: [
          "Only allowed skills; no made-up actions or values",
          "Trims old views automatically and repairs a bad format once",
        ],
        zh: [
          "杜绝幻觉动作或越界参数",
          "超长自动裁剪旧视图 · 格式报错 1 次自修复",
        ],
      },
    },
    {
      id: "vllm-batch",
      x: 900, y: 214, w: 304, h: 62,
      tone: "ok",
      badge: { en: "3× THROUGHPUT", zh: "吞吐 3×" },
      category: { en: "vLLM · BATCHING", zh: "vLLM · 并发缓存" },
      title: { en: "Prefix cache · 4× parallel", zh: "前缀缓存 + 4 路并发" },
      sub: { en: "P50 time 10.96 s → 3.20 s (4 in parallel)", zh: "P50 耗时 10.96 秒 → 3.20 秒（4 并发）" },
      lead: {
        en: "Reuses the shared system prompt across workers and schedules requests with continuous batching.",
        zh: "共享系统提示词与连续批处理调度，4 路并发吞吐提升 3 倍。",
      },
      metrics: { en: ["10.96 s → 3.20 s", "3× throughput"], zh: ["10.96 s → 3.20 s", "吞吐提升 3×"] },
    },
    {
      id: "vllm-fallback",
      x: 900, y: 288, w: 304, h: 62,
      tone: "ok",
      badge: { en: "22/22 · 0 FALLBACK", zh: "22/22 · 0 回退" },
      category: { en: "vLLM · RELIABILITY", zh: "vLLM · 兜底策略" },
      title: { en: "Fixed fallback", zh: "确定性零阻塞兜底" },
      sub: { en: "Timeout/invalid output → default policy", zh: "超时或格式非法自动回退默认策略" },
      lead: {
        en: "If the LLM ever times out or emits invalid JSON, the engine falls back immediately to the first deterministic rule.",
        zh: "超时或格式非法自动回退至默认首项确定性策略，确保长跑任务零阻塞。",
      },
      metrics: { en: ["22/22 accepted", "0 fallbacks"], zh: ["22/22 采纳", "0 次回退"] },
    },
  ],
  edges: [
    /* Spine */
    { from: "inner-01", to: "inner-02", tone: "muted", d: "M 168 66 L 186 66" },
    { from: "inner-02", to: "inner-03", tone: "muted", d: "M 336 66 L 354 66" },
    { from: "inner-03", to: "inner-04", tone: "muted", d: "M 504 66 L 522 66" },
    { from: "inner-04", to: "inner-05", tone: "muted", d: "M 672 66 L 690 66" },
    { from: "inner-04", to: "inner-02", tone: "cyan", dashed: true, d: "M 598 32 L 598 14 L 262 14 L 262 30" },

    /* Fault Attribution -> Rewind -> 02 */
    { from: "inner-03", to: "inner-attrib", tone: "bad", d: "M 430 100 L 430 136 L 644 136 L 644 164" },
    { from: "inner-attrib", to: "inner-rewind", tone: "amber", d: "M 446 200 L 418 200" },
    { from: "inner-rewind", to: "inner-02", tone: "amber", d: "M 240 166 L 240 102" },

    /* SQLite Checkpoints -> Rewind */
    { from: "inner-ckpt", to: "inner-rewind", tone: "cyan", dashed: true, d: "M 540 304 L 540 280 L 210 280 L 210 236" },

    /* Bidirectional links to vLLM column */
    {
      nodes: ["inner-02", "vllm-ctx", "vllm-schema", "vllm-batch", "vllm-fallback"],
      tone: "cyan",
      dashed: true,
      arrowStart: true,
      d: "M 284 100 L 284 118 L 862 118 L 862 97 L 882 97",
    },
    {
      nodes: ["inner-rewind", "vllm-ctx", "vllm-schema", "vllm-batch", "vllm-fallback"],
      tone: "amber",
      dashed: true,
      arrowStart: true,
      d: "M 360 234 L 360 256 L 862 256 L 862 245 L 882 245",
    },
  ],
};

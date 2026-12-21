/* Bilingual structured data for the Stage 2 Outer Architecture Diagram.
 * Original static artwork retained at showcase/media/stage2_agent_outer{,_en}.svg.
 */
window.ARMIGO_DIAGRAMS = window.ARMIGO_DIAGRAMS || {};

window.ARMIGO_DIAGRAMS["agent-outer"] = {
  id: "agent-outer",
  viewBox: "0 0 1240 420",
  title: {
    en: "Outer layer: MCP gateway, job scheduling and worker processes",
    zh: "外层架构：MCP 工具网关、任务编排与多进程服务",
  },
  takeaway: {
    en: "MCP separates callers from physics, SQLite makes jobs safe to repeat and resume, and one shared detector queue serves all parallel workers alongside policy search.",
    zh: "外层系统通过 MCP 双粒度工具解耦调用方与物理引擎，SQLite 保障幂等与断点恢复，单路检测队列与并发策略搜索护航高效产数。",
  },
  legend: [
    { tone: "cyan", label: { en: "Gateway / queue / storage", zh: "网关 / 队列 / 存储" } },
    { tone: "amber", label: { en: "Rewind / local vLLM", zh: "回溯 / 本地 vLLM" } },
    { tone: "ok", label: { en: "Shared detector / policy search", zh: "共享检测 / 策略搜索" } },
  ],
  groups: [
    {
      x: 378, y: 18, w: 842, h: 90,
      tone: "cyan",
      label: {
        en: "MCP TOOL GATEWAY · TRUTH FILTERED",
        zh: "MCP 标准化工具网关 · 全链路防泄露",
      },
    },
    {
      x: 378, y: 148, w: 484, h: 162,
      tone: "amber",
      dashed: true,
      label: {
        en: "EPISODE CORE · LANGGRAPH × LOCAL vLLM",
        zh: "单局智能体核心 · LANGGRAPH × 本地 vLLM",
      },
    },
  ],
  nodes: [
    /* Row 1: Callers & MCP Gateway */
    {
      id: "clients",
      x: 20, y: 18, w: 320, h: 90,
      tone: "muted",
      badge: { en: "CALLERS", zh: "外部调用" },
      category: { en: "CALLERS & MONITOR", zh: "调用端与监控" },
      title: { en: "Clients & live monitor", zh: "外部调用端与实时监控" },
      sub: { en: "LLM clients · script baseline · live dashboard", zh: "大模型客户端 · 脚本基线 · 实时回放看板" },
      lead: {
        en: "External callers connect over streamable HTTP or stdio to submit jobs and inspect live progress.",
        zh: "外部调用端支持流式 HTTP 与标准输入输出双通道接入，实时跟踪作业与图像。",
      },
      details: {
        en: [
          "Supports LLM clients, script baselines, and the live replay dashboard",
          "Transports: streamable HTTP and stdio",
          "Submits jobs by request ID and subscribes to status updates and raw pictures",
        ],
        zh: [
          "支持大模型客户端、脚本基线与实时回放看板",
          "双通道接入：流式 HTTP 与标准输入输出",
          "按请求号提交作业，实时订阅状态通知与原始图像",
        ],
      },
    },
    {
      id: "mcp-episode",
      x: 394, y: 46, w: 396, h: 50,
      tone: "cyan",
      badge: { en: "8 TOOLS", zh: "8 工具" },
      category: { en: "MCP · WHOLE-EPISODE", zh: "MCP · 整局调度" },
      title: { en: "Whole-episode mode", zh: "整局调度模式" },
      sub: { en: "8 high-level job & search tools", zh: "8 项高层作业与搜索工具" },
      lead: {
        en: "Runs complete episodes or policy searches asynchronously behind the SQLite job queue.",
        zh: "通过异步任务队列提交整局运行或策略搜索任务，解耦长耗时仿真执行。",
      },
      details: {
        en: [
          "List scenes · run · search · status · wait",
          "Cancel · resume · fetch raw decision pictures",
        ],
        zh: [
          "列场景 · 启单局 · 策略搜索 · 查状态 · 等进度",
          "取消任务 · 断点续跑 · 获取原始决策图像",
        ],
      },
      metrics: { en: ["8 tools"], zh: ["8 项工具"] },
    },
    {
      id: "mcp-step",
      x: 806, y: 46, w: 398, h: 50,
      tone: "cyan",
      badge: { en: "11 SHARED + SENSING", zh: "11 通用 + 感知" },
      category: { en: "MCP · STEP MODE", zh: "MCP · 分步操控" },
      title: { en: "Step mode", zh: "分步操控模式" },
      sub: { en: "11 shared tools + realistic or full-state sensing", zh: "11 项通用工具 + 写实/全知感知专属" },
      lead: {
        en: "Exposes step-by-step robot skills with strict outbound auditing so defect truth never leaks.",
        zh: "提供逐步操控技能接口，支持写实/全知双模式切换并全链路强审计防真值泄露。",
      },
      details: {
        en: [
          "Snapshot · state · wrist orbit · show bottom · recover · sort",
          "Switches between realistic mode (14 tools) and full-state mode (12 tools)",
          "Every response is audited to prevent defect-truth leakage",
        ],
        zh: [
          "实时抓拍 · 本体状态 · 腕扫 · 举底 · 恢复 · 分拣",
          "支持真实感知模式（14 项）与全知模式（12 项）切换",
          "出站强审计严防真值泄露",
        ],
      },
    },

    /* Row 2: Queue / Detector · Core · Policy Search */
    {
      id: "job-queue",
      x: 20, y: 148, w: 320, h: 74,
      tone: "cyan",
      badge: { en: "QUEUE · 4–8 WORKERS", zh: "异步队列 · 4–8 并发" },
      category: { en: "WORKER POOL", zh: "异步工作池" },
      title: { en: "Job queue & worker pool", zh: "异步任务队列与工作池" },
      sub: { en: "SQLite idempotent table · 4–8 parallel workers", zh: "SQLite 幂等作业表 · 4–8 路并行" },
      lead: {
        en: "Schedules parallel episode workers safely across restarts without duplicating jobs.",
        zh: "通过持久化作业表与多进程并发调度跑局，服务重启后可安全续跑未竟任务。",
      },
      details: {
        en: [
          "SQLite job table: the same request ID runs once (idempotent)",
          "Runs 4–8 worker processes in parallel",
          "Unfinished jobs are marked resumable automatically on restart",
        ],
        zh: [
          "SQLite 持久化作业表，相同请求号幂等去重",
          "多工作进程并发跑局（支持 4–8 路并行）",
          "服务重启自动将未竟任务标记为可恢复中断态",
        ],
      },
      metrics: { en: ["4–8 workers"], zh: ["4–8 路并行"] },
    },
    {
      id: "lora-proc",
      x: 20, y: 236, w: 320, h: 74,
      tone: "ok",
      badge: { en: "SHARED · ~590 MiB", zh: "全局共享 · 约 590 MiB" },
      category: { en: "SHARED DETECTOR", zh: "全局共享检测器" },
      title: { en: "Shared LoRA detector", zh: "共享 LoRA 视觉检测进程" },
      sub: { en: "Single parent process · ~590 MiB VRAM", zh: "驻留父进程 · 显存仅占约 590 MiB" },
      lead: {
        en: "One persistent detector process serves every parallel worker via a request queue.",
        zh: "全局仅加载一份 LoRA 视觉检测器，通过请求队列统一服务所有并发工作进程。",
      },
      details: {
        en: [
          "Lives in the parent process (~590 MiB VRAM total)",
          "Serves all workers through a serialized queue",
          "Avoids repeated model loading and VRAM contention with the local LLM",
        ],
        zh: [
          "驻留父进程，显存仅占约 590 MiB",
          "通过请求队列统一服务所有工作进程",
          "避免多进程重复加载与大模型争抢显存",
        ],
      },
      metrics: { en: ["~590 MiB VRAM"], zh: ["约 590 MiB 显存"] },
    },

    /* Inside Episode Core group */
    {
      id: "core-decide",
      x: 394, y: 186, w: 136, h: 64,
      tone: "cyan",
      badge: { en: "01", zh: "01" },
      category: { en: "EPISODE CORE · 01", zh: "单局核心 · 01" },
      title: { en: "Choose action", zh: "决策下一动作" },
      sub: { en: "Enum-constrained selection", zh: "受限枚举择优" },
      lead: {
        en: "Reads a clean scene summary (scene ID, view/rewind budget, mode) and picks from allowed skills.",
        zh: "基于脱敏场景编号、视角/回退预算与感知模式，从合法动作枚举中择优。",
      },
    },
    {
      id: "core-act",
      x: 552, y: 186, w: 144, h: 64,
      tone: "muted",
      badge: { en: "02", zh: "02" },
      category: { en: "EPISODE CORE · 02", zh: "单局核心 · 02" },
      title: { en: "Act & inspect", zh: "执行技能与质检" },
      sub: { en: "scan / bottom / score", zh: "腕扫 / 举底 / 打分" },
      lead: {
        en: "Executes the selected robot skill and sends cropped views to the shared LoRA detector.",
        zh: "执行腕扫、举底等物理技能，并调用共享 LoRA 检测进程实时打分。",
      },
    },
    {
      id: "core-rewind",
      x: 718, y: 186, w: 128, h: 64,
      tone: "amber",
      badge: { en: "03", zh: "03" },
      category: { en: "EPISODE CORE · 03", zh: "单局核心 · 03" },
      title: { en: "Rewind", zh: "时间旅行回溯" },
      sub: { en: "Rollback before fault", zh: "故障前快照重跑" },
      lead: {
        en: "Restores a safe physics checkpoint before a jam or stall, exporting verdict, health check, and all branches.",
        zh: "在故障前快照回滚重跑，并输出分拣结论、独立物理健康裁决与多分支轨迹档案。",
      },
    },
    {
      id: "core-open-inner",
      x: 394, y: 264, w: 452, h: 34,
      tone: "cyan",
      tint: true,
      action: true,
      switchTab: "inner",
      href: "agent-inner.html",
      category: { en: "DRILL DOWN", zh: "展开详情" },
      title: {
        en: "↗ Switch to inner state machine & vLLM loop",
        zh: "↗ 切换查看「内层」完整状态机与 vLLM 闭环",
      },
      lead: {
        en: "Click to expand the full 5-step LangGraph state machine, fault attribution, rewind rules, and local vLLM engine.",
        zh: "点击直接切换至内层视图，展开单局完整 5 步状态机、故障归因与本地 vLLM 闭环。",
      },
    },

    /* Right: Policy Search & Statistical Gate */
    {
      id: "policy-search",
      x: 900, y: 148, w: 320, h: 74,
      tone: "ok",
      badge: { en: "54 POLICIES · HALVING", zh: "54 策略 · 逐轮减半" },
      category: { en: "POLICY SEARCH", zh: "策略自动搜索" },
      title: { en: "Policy search", zh: "策略自动搜索" },
      sub: { en: "Successive halving over 54 policies on a dev set", zh: "开发集逐轮减半筛选 54 组检测策略" },
      lead: {
        en: "Evaluates combinations of scan order, wrist views, bottom views, and rewind rules while keeping the default baseline in the pool.",
        zh: "在独立开发集逐轮减半筛选 54 组策略，并将默认基线始终保留至末轮同场比拼。",
      },
      details: {
        en: [
          "Dimensions: scan order × wrist views × bottom views × rewind",
          "The default baseline policy stays through the final round",
        ],
        zh: [
          "搜索维度：巡检顺序 × 腕视角 × 底视角 × 回退",
          "默认基线策略始终保留至末轮同场比拼",
        ],
      },
      metrics: { en: ["54 policies"], zh: ["54 组策略"] },
    },
    {
      id: "paired-gate",
      x: 900, y: 236, w: 320, h: 74,
      tone: "ok",
      badge: { en: "SIGN TEST · CI", zh: "配对显著性准入" },
      category: { en: "STATISTICAL GATE", zh: "统计显著性准入" },
      title: { en: "Paired statistical gate", zh: "严格配对统计检验" },
      sub: { en: "Sign test or frame interval on unseen scenes", zh: "新场景配对符号检验或帧数置信区间" },
      lead: {
        en: "A candidate policy replaces the default only after passing a strict paired statistical test on new scenes.",
        zh: "候选策略必须在新场景集通过严格配对显著性检验，否则保留默认基线并记录原因。",
      },
      details: {
        en: [
          "Must pass a paired sign test or frame confidence interval on new scenes",
          "Otherwise the default stays and the reason is logged",
          "The LLM only suggests failure causes; it never edits policies directly",
        ],
        zh: [
          "须在新场景集通过配对符号检验或帧数置信区间",
          "未显著胜出则保留默认基线并归档原因",
          "大模型仅输出参考性失败归因，不越权改策略",
        ],
      },
    },

    /* Row 3: Support Rail */
    {
      id: "vllm-server",
      x: 20, y: 344, w: 588, h: 60,
      tone: "amber",
      badge: { en: "QWEN3.8-27B · 4× PARALLEL", zh: "QWEN3.8-27B · 4 路并发" },
      category: { en: "INFERENCE SERVER", zh: "本地推理服务" },
      title: { en: "Local vLLM server", zh: "本地 vLLM 推理服务" },
      sub: { en: "Prefix cache · 198-token JSON Schema · 0.94 s median", zh: "前缀缓存 · 198 词元受限决策 · 中位 0.94 秒" },
      lead: {
        en: "Serves structured JSON-Schema decisions to every parallel worker with a deterministic fallback on timeout.",
        zh: "面向所有并发工作进程提供 198 词元紧凑上下文下的 JSON Schema 受限决策。",
      },
      details: {
        en: [
          "4-way parallel batching with shared prefix cache (3× throughput)",
          "Deterministic fallback policy on timeout so jobs never hang",
        ],
        zh: [
          "4 路并发吞吐 1.16 请求/秒（提速 3×），开启前缀缓存",
          "超时自动触发确定性兜底策略，杜绝阻塞",
        ],
      },
      metrics: {
        en: ["0.94 s median", "1.16 req/s (4×)", "3× faster"],
        zh: ["中位 0.94 s", "1.16 请求/秒 (4 并发)", "提速 3×"],
      },
    },
    {
      id: "sqlite-archive",
      x: 632, y: 344, w: 588, h: 60,
      tone: "cyan",
      badge: { en: "CHECKPOINTS · LEROBOT", zh: "断点存档 · LEROBOT" },
      category: { en: "PERSISTENCE & EXPORT", zh: "持久化与导出" },
      title: { en: "SQLite archive & export", zh: "SQLite 断点存档与轨迹库" },
      sub: { en: "Checkpoints, multi-branch videos & detector crops", zh: "检查点快照、多分支视频与原始检测裁剪图" },
      lead: {
        en: "Stores every job, checkpoint, video branch, and crop, exporting only clean unbroken episodes for policy training.",
        zh: "持久化作业状态、检查点快照、多分支视频与原始检测裁剪图像，严格筛选导出。",
      },
      details: {
        en: [
          "Keeps job state, checkpoints, videos of all branches, and detector crops",
          "Only unbroken successes without rewind are exported for Stage 3 VLA training",
        ],
        zh: [
          "完整留存作业状态、检查点快照、多分支视频与检测裁剪图",
          "严格过滤仅导出连续无回退的成功回合，供阶段 3 VLA 策略蒸馏训练",
        ],
      },
    },
  ],
  edges: [
    /* Top row */
    { from: "clients", to: "mcp-episode", nodes: ["clients", "mcp-episode", "mcp-step"], tone: "cyan", arrowStart: true, d: "M 340 63 L 376 63" },
    { from: "mcp-episode", to: "job-queue", tone: "cyan", d: "M 540 108 L 540 126 L 180 126 L 180 146" },
    { nodes: ["mcp-step", "core-decide", "core-act", "core-rewind"], tone: "cyan", d: "M 940 108 L 940 132 L 620 132 L 620 146" },
    { nodes: ["mcp-episode", "mcp-step", "policy-search"], tone: "ok", d: "M 1060 108 L 1060 146" },

    /* Middle row */
    { from: "job-queue", to: "lora-proc", tone: "ok", dashed: true, arrowStart: true, d: "M 180 222 L 180 234" },
    { from: "core-decide", to: "core-act", tone: "muted", d: "M 530 218 L 550 218" },
    { from: "core-act", to: "core-rewind", tone: "muted", d: "M 696 218 L 716 218" },
    { nodes: ["job-queue", "lora-proc", "core-decide", "core-act"], tone: "cyan", arrowStart: true, d: "M 340 218 L 376 218" },
    { nodes: ["core-decide", "core-act", "core-rewind", "policy-search", "paired-gate"], tone: "ok", d: "M 862 218 L 898 218" },
    { from: "policy-search", to: "paired-gate", tone: "ok", d: "M 1060 222 L 1060 234" },

    /* Middle -> Bottom */
    { from: "lora-proc", to: "vllm-server", tone: "cyan", d: "M 180 310 L 180 342" },
    { nodes: ["core-decide", "core-act", "core-rewind", "vllm-server"], tone: "amber", d: "M 490 310 L 490 342" },
    { nodes: ["core-decide", "core-act", "core-rewind", "sqlite-archive"], tone: "cyan", d: "M 730 310 L 730 342" },
    { from: "paired-gate", to: "sqlite-archive", tone: "ok", d: "M 1060 310 L 1060 342" },
  ],
};

/* Bilingual structured data for Full-State Mode MCP Tool Inventory (interactive HTML grid).
 * Original static artwork retained at showcase/media/stage2_mcp_omniscient{,_en}.svg.
 */
window.ARMIGO_DIAGRAMS = window.ARMIGO_DIAGRAMS || {};

window.ARMIGO_DIAGRAMS["mcp-omniscient"] = {
  id: "mcp-omniscient",
  type: "grid",
  overviewTone: "amber",
  title: {
    en: "Full-state mode · all 12 MCP tools",
    zh: "全知模式 · 全部 12 项 MCP 工具",
  },
  takeaway: {
    en: "Eleven shared tools plus one scene-truth tool verify completeness and set an upper bound, while defect truth remains strictly locked away until final scoring.",
    zh: "全知模式以 11 项通用工具搭配 1 项场景真值工具验证闭环上限，仍严格封锁缺陷真值防止泄题。",
  },
  banners: [
    {
      id: "o-hdr-mode",
      tone: "amber",
      badge: { en: "FULL-STATE MODE", zh: "全知模式" },
      title: { en: "11 shared + 1 scene-truth tool (12 total)", zh: "11 项通用 + 1 项场景真值（共 12 项）" },
      sub: { en: "16/16 passed · median 4 skill calls", zh: "16/16 全通 · 中位 4 次技能调用" },
      lead: {
        en: "Used to verify tool completeness and establish an upper-bound benchmark before removing ground-truth coordinates.",
        zh: "用于验证 MCP 工具集完备性与建立物理上限基线，作为去真值前的对照。",
      },
      metrics: { en: ["16/16 passed", "Median 4 calls"], zh: ["16/16 全通", "中位 4 次调用"] },
    },
    {
      id: "o-hdr-guard",
      tone: "bad",
      badge: { en: "DEFECT TRUTH ISOLATED", zh: "缺陷真值硬隔离" },
      title: { en: "No peeking at defect answers", zh: "严禁偷看标准答案" },
      sub: { en: "Defect flag, face ID & label hidden until final scoring", zh: "缺陷有无、面号与真实标签全程屏蔽" },
      lead: {
        en: "Even in full-state mode, whether the brick is defective and which face holds the cross stay locked until end-of-episode scoring.",
        zh: "即使在全知模式下，缺陷有无、缺陷面号与真实标签仍全程屏蔽，仅在终局结算时核对。",
      },
    },
  ],
  categories: [
    {
      title: { en: "01 Session and scoring", zh: "01 会话与评测类" },
      count: { en: "3 tools", zh: "3 项" },
      tone: "cyan",
      tools: [
        {
          id: "o-list",
          title: { en: "List scenes", zh: "列出测试场景" },
          category: { en: "01 · SESSION", zh: "01 · 会话" },
          lead: {
            en: "Returns scene IDs without defect truth, task rules, and available tools.",
            zh: "获取隐藏真值的场景编号、任务规则与可用工具清单。",
          },
        },
        {
          id: "o-start",
          title: { en: "Start a session", zh: "开启单局会话" },
          category: { en: "01 · SESSION", zh: "01 · 会话" },
          lead: {
            en: "Initializes the physics environment and moves the arm into its ready pose.",
            zh: "初始化物理仿真环境，驱动机械臂进入就绪姿态。",
          },
        },
        {
          id: "o-finish",
          title: { en: "Finish and score", zh: "结束并评分" },
          category: { en: "01 · SCORING", zh: "01 · 评测" },
          lead: {
            en: "Ends the session and scores sorting accuracy and physical health against the hidden truth.",
            zh: "终止会话，对照隐藏真值结算分拣准确率与物理健康裁决。",
          },
        },
      ],
    },
    {
      title: { en: "03 Motion and recovery", zh: "03 机械臂动作与恢复类" },
      count: { en: "4 tools", zh: "4 项" },
      tone: "ok",
      tools: [
        {
          id: "o-orbit",
          title: { en: "Wrist orbit", zh: "腕部环扫检测" },
          category: { en: "03 · MOTION", zh: "03 · 动作" },
          lead: {
            en: "Circles the wrist camera around the top and four side faces not yet cleared (faces 0–4).",
            zh: "控制腕部相机对未查清的顶面及四个侧面（0–4 号面）执行环扫。",
          },
        },
        {
          id: "o-bottom",
          title: { en: "Show the bottom", zh: "抓取展示底面" },
          category: { en: "03 · MOTION", zh: "03 · 动作" },
          lead: {
            en: "Lifts the brick to the top camera specifically to inspect the bottom face (face 5).",
            zh: "抓取积木并举向顶部外置相机，专门检视底面（5 号面）。",
          },
        },
        {
          id: "o-recover",
          title: { en: "Recover (rewind)", zh: "异常恢复 (回溯)" },
          tag: { en: "REWIND", zh: "回溯" },
          tagTone: "amber",
          tone: "amber",
          category: { en: "03 · REWIND", zh: "03 · 快照回溯" },
          lead: {
            en: "Rolls back to a simulation snapshot before the fault and retries with one careful variant.",
            zh: "基于仿真快照时间旅行回滚至故障前节点，叠加有界保守变体。",
          },
        },
        {
          id: "o-sort",
          title: { en: "Sort by verdict", zh: "按结论分拣放置" },
          category: { en: "03 · MOTION", zh: "03 · 动作" },
          lead: {
            en: "Places defective bricks in pink, clean bricks in green, or leaves the brick safely on the table if budget ends.",
            zh: "有缺陷入粉碗、完好入绿碗、预算耗尽安全留置检测台。",
          },
        },
      ],
    },
    {
      title: { en: "02 State and vision", zh: "02 状态与视觉感知类" },
      count: { en: "4 shared", zh: "4 项通用" },
      tone: "cyan",
      tools: [
        {
          id: "o-progress",
          title: { en: "Session progress", zh: "查看会话进度" },
          category: { en: "02 · STATE", zh: "02 · 状态" },
          lead: {
            en: "Returns per-view defect scores, cleared faces, current verdict, budget, and recovery options.",
            zh: "读取各视角缺陷得分、已排除面、证据结论、预算与恢复选项。",
          },
        },
        {
          id: "o-state",
          title: { en: "Robot state", zh: "读取本体状态" },
          category: { en: "02 · STATE", zh: "02 · 状态" },
          lead: {
            en: "Returns joint angles, gripper opening, commands, motor effort, and gripper pose.",
            zh: "获取各关节角度、夹爪开合度、控制指令、电机力矩与末端位姿。",
          },
        },
        {
          id: "o-pic",
          title: { en: "Take a picture", zh: "实时抓拍画面" },
          category: { en: "02 · VISION", zh: "02 · 视觉" },
          lead: {
            en: "Captures colour images from the top or wrist camera along with depth in millimeters.",
            zh: "抓拍顶部外置或腕部相机彩色图及毫米级深度图。",
          },
        },
        {
          id: "o-lookback",
          title: { en: "Look back", zh: "回看历史检测图" },
          category: { en: "02 · VISION", zh: "02 · 视觉" },
          lead: {
            en: "Fetches the full original picture or the detector crop from any previously scored view.",
            zh: "调取指定已打分视角的原始全图或送入检测器的裁剪图。",
          },
        },
      ],
    },
    {
      title: { en: "04 Full-state mode only", zh: "04 全知模式专属工具类" },
      count: { en: "1 truth tool", zh: "1 项特权" },
      tone: "amber",
      highlight: true,
      tools: [
        {
          id: "o-truth",
          title: { en: "Read the true scene", zh: "读取场景真值状态" },
          tag: { en: "TRUTH", zh: "特权" },
          wide: true,
          tone: "amber",
          category: { en: "04 · DIRECT PHYSICS ACCESS", zh: "04 · 物理特权直读" },
          lead: {
            en: "Directly reads privileged geometry and contact signals from the simulator (still no defect answers).",
            zh: "直接读取仿真器内的精确几何与力学信号（仍不含任何缺陷答案）。",
          },
          details: {
            en: [
              "Exact 3D pose and dimensions of the brick",
              "Exact spatial positions of the green and pink bowls",
              "Live contact force on the gripper",
              "Exact pixel area of each brick face in both cameras",
            ],
            zh: [
              "积木精确三维位姿与外形尺寸",
              "绿/粉分拣盘精确空间坐标",
              "夹爪接触力实时物理读数",
              "各积木面在双相机中的精确像素面积",
            ],
          },
        },
        {
          id: "o-purpose",
          title: { en: "Upper-bound benchmark purpose", zh: "用途定位：验证工具完备性与上限" },
          tag: { en: "PURPOSE", zh: "定位" },
          wide: true,
          dashed: true,
          tone: "amber",
          category: { en: "BENCHMARK ROLE", zh: "基准定位" },
          lead: {
            en: "Confirms that the MCP tool set is complete and sets a clean upper bound before swapping in realistic vision.",
            zh: "用于验证 MCP 工具集完备性与建立物理上限基线；碰撞检测与放置核验可直接参照仿真真值状态。",
          },
        },
      ],
    },
  ],
};

/* Bilingual structured data for Realistic Mode MCP Tool Inventory (interactive HTML grid).
 * Original static artwork retained at showcase/media/stage2_mcp_realistic{,_en}.svg.
 */
window.ARMIGO_DIAGRAMS = window.ARMIGO_DIAGRAMS || {};

window.ARMIGO_DIAGRAMS["mcp-realistic"] = {
  id: "mcp-realistic",
  type: "grid",
  overviewTone: "ok",
  title: {
    en: "Realistic mode · all 14 MCP tools",
    zh: "真实感知模式 · 全部 14 项 MCP 工具",
  },
  takeaway: {
    en: "In realistic mode, 3 vision tools replace direct simulation coordinates. 16/16 episodes pass with a median of 4 skill calls, matching what a real robot can sense.",
    zh: "真实感知模式以 3 项视觉标定与定位工具完全替代仿真真值，16/16 全通，中位 4 次技能调用，直接对齐真实机械臂传感条件。",
  },
  banners: [
    {
      id: "hdr-mode",
      tone: "ok",
      badge: { en: "REALISTIC MODE", zh: "真实感知模式" },
      title: { en: "11 shared + 3 vision tools (14 total)", zh: "11 项通用 + 3 项视觉定位（共 14 项）" },
      sub: { en: "16/16 passed · median 4 skill calls", zh: "16/16 全通 · 中位 4 次技能调用" },
      lead: {
        en: "Replaces simulator coordinates with noisy camera depth and hand-eye calibration to match real-robot sensing.",
        zh: "以带实机级噪声的深度图与手眼标定取代仿真坐标，全面对齐真机感知条件。",
      },
      metrics: { en: ["16/16 passed", "Median 4 calls"], zh: ["16/16 全通", "中位 4 次调用"] },
    },
    {
      id: "hdr-guard",
      tone: "bad",
      badge: { en: "TWO OUTPUT AUDITS", zh: "双重出站审计" },
      title: { en: "No physics or defect truth leaked", zh: "零物理真值与缺陷真值泄露" },
      sub: { en: "Blocks simulation keys & defect labels on every reply", zh: "物理仿真键名 + 缺陷真值双重拦截" },
      lead: {
        en: "Every outbound MCP tool payload is audited for both hidden defect answers and privileged simulation-only fields.",
        zh: "每个 MCP 出站响应都会同时拦截缺陷真值与物理仿真特权键名，确保无法作弊。",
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
          id: "r-list",
          title: { en: "List scenes", zh: "列出测试场景" },
          category: { en: "01 · SESSION", zh: "01 · 会话" },
          lead: {
            en: "Returns scene IDs without defect truth, task rules, and the realistic tool list.",
            zh: "获取隐藏真值的场景编号、任务规则与真实感知工具清单。",
          },
        },
        {
          id: "r-start",
          title: { en: "Start (with calibration)", zh: "开启会话 (含标定)" },
          category: { en: "01 · SESSION", zh: "01 · 会话" },
          lead: {
            en: "Calibrates the camera and locates both bowls visually, then moves the arm to the ready pose.",
            zh: "先完成手眼标定与分拣盘视觉定位，再驱动机械臂进入就绪姿态。",
          },
        },
        {
          id: "r-finish",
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
          id: "r-orbit",
          title: { en: "Wrist orbit", zh: "腕部环扫检测" },
          category: { en: "03 · MOTION", zh: "03 · 动作" },
          lead: {
            en: "Moves the wrist camera around the estimated brick pose to scan the top and side faces.",
            zh: "依据视觉估计的积木位姿驱动腕部相机扫描顶面与四侧面。",
          },
        },
        {
          id: "r-bottom",
          title: { en: "Show the bottom", zh: "抓取展示底面" },
          category: { en: "03 · MOTION", zh: "03 · 动作" },
          lead: {
            en: "Confirms the grip using motor effort, then lifts and shows the brick's bottom face to the top camera.",
            zh: "依据夹爪力矩读数确认抓取接触，举向顶部相机检视底面。",
          },
        },
        {
          id: "r-recover",
          title: { en: "Recover (in place)", zh: "异常恢复 (在位)" },
          tag: { en: "IN-PLACE", zh: "在位" },
          tagTone: "amber",
          tone: "amber",
          category: { en: "03 · RECOVERY", zh: "03 · 在位恢复" },
          lead: {
            en: "No going back in time: recovery starts directly from the current physical state, just like a real robot.",
            zh: "禁止物理时光倒流，仅从当前真实物理状态执行安全恢复。",
          },
        },
        {
          id: "r-sort",
          title: { en: "Sort by verdict", zh: "按结论分拣放置" },
          category: { en: "03 · MOTION", zh: "03 · 动作" },
          lead: {
            en: "Places the brick at the bowl located by vision, then verifies the placement result by camera.",
            zh: "依据视觉定位的盘位投放，并由相机画面完成放置结果复核。",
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
          id: "r-progress",
          title: { en: "Session progress", zh: "查看会话进度" },
          category: { en: "02 · STATE", zh: "02 · 状态" },
          lead: {
            en: "Returns only faces seen in pictures, detector score margins, remaining budget, and in-place recovery options.",
            zh: "仅返回基于视觉证据的已查面、得分余量、预算与在位恢复选项。",
          },
        },
        {
          id: "r-state",
          title: { en: "Robot state", zh: "读取本体状态" },
          category: { en: "02 · STATE", zh: "02 · 状态" },
          lead: {
            en: "Returns joint angles, gripper opening, motor effort (no true contact labels), and gripper pose.",
            zh: "获取关节角度、夹爪开合度、电机力矩（无真值判接触）与末端位姿。",
          },
        },
        {
          id: "r-pic",
          title: { en: "Take a picture (noisy)", zh: "实时抓拍 (实机噪)" },
          category: { en: "02 · VISION", zh: "02 · 视觉" },
          lead: {
            en: "Captures top or wrist colour images paired with millimeter depth and realistic sensor noise.",
            zh: "抓拍顶部/腕部彩色图及带实机级深度噪声的毫米级深度图。",
          },
        },
        {
          id: "r-lookback",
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
      title: { en: "04 Realistic mode only", zh: "04 真实感知专属工具类" },
      count: { en: "3 vision", zh: "3 项替代真值" },
      tone: "ok",
      highlight: true,
      tools: [
        {
          id: "r-calib",
          title: { en: "Camera calibration", zh: "获取相机标定参数" },
          tag: { en: "VISION", zh: "视觉" },
          category: { en: "04 · VISION ONLY", zh: "04 · 真实感知专属" },
          lead: {
            en: "Returns camera intrinsics and the estimated camera pose relative to the robot base.",
            zh: "读取相机内参及手眼标定估算出的相机相对基座空间位姿。",
          },
        },
        {
          id: "r-brick",
          title: { en: "Find the brick", zh: "视觉定位积木" },
          tag: { en: "VISION", zh: "视觉" },
          category: { en: "04 · VISION ONLY", zh: "04 · 真实感知专属" },
          lead: {
            en: "Estimates the brick's 3D position from the latest noisy top-view depth picture.",
            zh: "基于最新一帧顶部带噪深度图实时推算积木三维位置。",
          },
        },
        {
          id: "r-bowls",
          title: { en: "Find the bowls", zh: "视觉定位分拣盘" },
          tag: { en: "VISION", zh: "视觉" },
          wide: true,
          category: { en: "04 · VISION ONLY", zh: "04 · 真实感知专属" },
          lead: {
            en: "Detects the positions of both the green and pink sorting bowls directly from camera images.",
            zh: "从相机画面中实时识别绿色盘与粉色盘的空间坐标。",
          },
        },
        {
          id: "r-blocked",
          title: { en: "Blocked: Read the true scene", zh: "已彻底屏蔽：读取场景真值" },
          tag: { en: "BLOCKED", zh: "禁用" },
          tone: "bad",
          wide: true,
          dashed: true,
          category: { en: "BLOCKED IN REALISTIC MODE", zh: "真实感知模式严禁" },
          lead: {
            en: "Completely disabled in realistic mode to match what a physical arm can observe.",
            zh: "在真实感知模式下彻底封锁，确保与真机传感边界完全一致。",
          },
          details: {
            en: [
              "Blocked: exact 3D brick and bowl coordinates",
              "Blocked: physical contact truth and true per-face pixel areas",
            ],
            zh: [
              "禁读精确三维坐标",
              "禁读物理接触真值与像素面积真值",
            ],
          },
        },
      ],
    },
  ],
};

/* Bilingual structured data for the Stage 1 Closed-Loop Scripted Teacher DAG.
 * Original static artwork retained at showcase/media/stage1_teacher_dag{,_en}.svg.
 */
window.ARMIGO_DIAGRAMS = window.ARMIGO_DIAGRAMS || {};

window.ARMIGO_DIAGRAMS["teacher-dag"] = {
  id: "teacher-dag",
  viewBox: "0 0 1256 344",
  title: {
    en: "Flow of the closed-loop scripted teacher",
    zh: "阶段 1 闭环脚本教师流程图",
  },
  takeaway: {
    en: "The teacher proves a reliable grasp, inspect, and sort loop using true 3D state while strictly isolating defect truth. Next, depth and wrist cameras replace every true coordinate.",
    zh: "脚本教师在全三维物理状态下验证了高可靠的抓取、质检与分拣闭环，并严格隔离缺陷真值；下一步以深度与腕部相机取代所有三维真值坐标。",
  },
  legend: [
    { tone: "cyan", label: { en: "Input / core control", zh: "输入 / 核心规划" } },
    { tone: "amber", label: { en: "Grip & adaptive recovery", zh: "夹紧 / 异常恢复" } },
    { tone: "bad", label: { en: "Isolation / timeout / abort", zh: "硬隔离 / 超时 / 终止" } },
    { tone: "ok", label: { en: "Normal / verified export", zh: "合格 / 验收归档" } },
    { tone: "rose", label: { en: "Defect / drop watchdog", zh: "缺陷 / 脱手看门狗" } },
  ],
  nodes: [
    /* Row 1: Input & Isolation */
    {
      id: "privileged",
      x: 406, y: 18, w: 388, h: 58,
      tone: "cyan",
      badge: { en: "INPUT · READ-ONLY", zh: "特权输入 · 只读" },
      category: { en: "READ-ONLY INPUT", zh: "只读物理输入" },
      title: { en: "True 3D state", zh: "特权三维物理状态" },
      sub: { en: "Joints, poses, contact forces & clearance · 30 Hz → 240 Hz", zh: "关节、位姿、接触力与安全净空 · 30 Hz → 240 Hz" },
      lead: {
        en: "The teacher reads geometry and force signals directly from the simulator, never modifying state.",
        zh: "教师脚本从仿真器只读获取几何与力学信号，不可修改任何物理状态。",
      },
      details: {
        en: [
          "All joint angles and gripper 3D pose",
          "Brick position, orientation, and speed",
          "Normal force on both fingers and motor effort",
          "Bowl centers, clutter positions, and arm-to-container clearance",
        ],
        zh: [
          "全关节角度与末端三维位姿",
          "积木位置、朝向与速度",
          "双爪法向接触力与电机负载力矩比",
          "绿粉双碗中心坐标、杂物位置与安全净空（只读）",
        ],
      },
      metrics: {
        en: ["30 Hz closed-loop control", "240 Hz physics integration"],
        zh: ["30 Hz 闭环控制", "240 Hz 连续接触积分"],
      },
    },
    {
      id: "isolation",
      x: 814, y: 18, w: 406, h: 58,
      tone: "bad",
      badge: { en: "HARD ISOLATION", zh: "零泄露硬隔离" },
      category: { en: "SECURITY BOUNDARY", zh: "防作弊硬边界" },
      title: { en: "Defect truth is off limits", zh: "严禁窥探缺陷真值" },
      sub: { en: "Defect flag, face ID & preset target blocked · audited end to end", zh: "禁用缺陷标记、面号与预设目标碗 · 全链路审计" },
      lead: {
        en: "The teacher must discover defects visually just like downstream learned policies.",
        zh: "与后续视觉策略一致，教师脚本必须靠相机画面自行发现缺陷。",
      },
      details: {
        en: [
          "Blocked fields: defective flag, defect face, defect pixels, preset target bowl, hidden labels",
          "Blocked assets: names containing defect marks, geometry probes, and preset answers",
          "Audited end to end: any unauthorized read raises an error and stops planning immediately",
        ],
        zh: [
          "禁用字段：是否有缺陷、缺陷所在面、缺陷像素区、预设目标碗、隐藏标签",
          "拦截含缺陷标记的资产命名、几何探针组与预设答案提示",
          "全链路自动审计：一旦越权读取真值，立即抛错中断规划",
        ],
      },
    },

    /* Row 2: Main spine 01–07 + sorting branches + sink */
    {
      id: "step-01",
      x: 20, y: 122, w: 110, h: 68,
      tone: "muted",
      badge: { en: "01", zh: "01" },
      category: { en: "MAIN LINE · 01", zh: "主线 · 01" },
      title: { en: "Rest", zh: "静止预备" },
      sub: { en: "Hold 0.3 s", zh: "保持 0.3 s" },
      lead: {
        en: "Settles the arm in its ready pose before any scanning or grasping begins.",
        zh: "在开始扫描或抓取前，让机械臂回到并稳定在就绪姿态。",
      },
      metrics: {
        en: ["Hold: 0.3 s", "Ready pose"],
        zh: ["保持：0.3 秒", "归零就绪姿态"],
      },
    },
    {
      id: "step-02",
      x: 148, y: 122, w: 124, h: 68,
      tone: "muted",
      dashed: true,
      badge: { en: "02 · OPTIONAL", zh: "02 · 可选" },
      category: { en: "MAIN LINE · 02", zh: "主线 · 02" },
      title: { en: "Pre-scan", zh: "预扫描" },
      sub: { en: "Top & 4 sides", zh: "顶面与四侧面" },
      lead: {
        en: "Optional table orbit or close-up pass to inspect the top and four side faces before grasping.",
        zh: "可选的桌面环扫或搬近观察步骤，在抓取前采集顶面与四个侧面的图像。",
      },
      details: {
        en: [
          "Uses wrist orbit around the brick on the table",
          "Defects spotted here are still verified safely before final sorting",
        ],
        zh: [
          "围绕桌面积木执行环扫或靠近观察",
          "采集顶面与四个侧面的初始视角",
        ],
      },
    },
    {
      id: "step-03",
      x: 290, y: 122, w: 142, h: 68,
      tone: "cyan",
      badge: { en: "03", zh: "03" },
      category: { en: "MAIN LINE · 03", zh: "主线 · 03" },
      title: { en: "Plan & align", zh: "规划与对位" },
      sub: { en: "0.8 mm servo", zh: "0.8 mm 伺服" },
      lead: {
        en: "Chooses the grasp angle and opening with the best container clearance, then fine-servos into position.",
        zh: "优选与碗壁净空最大的夹爪偏角和开口档位，再精细伺服对准目标位置。",
      },
      details: {
        en: [
          "Brings end-effector position error under 0.8 mm before closing",
          "Re-entered automatically when jammed-gripper recovery or weak-grip retry triggers",
        ],
        zh: [
          "下爪前将末端位置误差收敛到 0.8 毫米以内",
          "当卡滞自恢复或夹紧超时重试触发时，会重新回到本步重规划",
        ],
      },
      metrics: {
        en: ["Servo error < 0.8 mm"],
        zh: ["对位误差 < 0.8 mm"],
      },
    },
    {
      id: "step-04",
      x: 450, y: 122, w: 142, h: 68,
      tone: "amber",
      badge: { en: "04", zh: "04" },
      category: { en: "MAIN LINE · 04", zh: "主线 · 04" },
      title: { en: "Close & grip", zh: "闭合与夹紧" },
      sub: { en: "≥1.5 N · 4 frames", zh: "≥1.5 N · 4 帧" },
      lead: {
        en: "Closes the gripper and waits for verified, steady force on both fingers before lifting.",
        zh: "闭合夹爪，并等待双指均建立稳定夹持力且积木不再滑动后才允许起吊。",
      },
      details: {
        en: [
          "Both fingers must reach at least 1.5 N normal force",
          "Brick must stay still for 4 consecutive frames before lifting",
          "Monitors for gripper jam (4 body signals) and weak-grip timeout (45 frames)",
        ],
        zh: [
          "两根手指法向接触力均需达到 ≥1.5 牛",
          "积木连续 4 帧静止稳停后才进入起吊阶段",
          "实时监控夹爪卡滞（四项本体信号）与夹紧超时（45 帧）",
        ],
      },
      metrics: {
        en: ["Force ≥ 1.5 N", "Hold: 4 frames", "Timeout: 45 frames"],
        zh: ["夹力 ≥ 1.5 N", "稳停：4 帧", "超时：45 帧"],
      },
    },
    {
      id: "step-05",
      x: 610, y: 122, w: 126, h: 68,
      tone: "muted",
      badge: { en: "05", zh: "05" },
      category: { en: "MAIN LINE · 05", zh: "主线 · 05" },
      title: { en: "Straight lift", zh: "垂直起吊" },
      sub: { en: "6 cm vertical", zh: "抬离 6 cm" },
      lead: {
        en: "Lifts vertically off the table to avoid dragging or tipping the brick.",
        zh: "先垂直抬离桌面 6 厘米，防止在桌面拖拽或刮碰。",
      },
      details: {
        en: [
          "Covered by the full-carry drop watchdog throughout the lift",
        ],
        zh: [
          "全程受携带脱手实时看门狗监控",
        ],
      },
      metrics: {
        en: ["Clearance: 6 cm"],
        zh: ["抬离高度：6 cm"],
      },
    },
    {
      id: "step-06",
      x: 754, y: 122, w: 134, h: 68,
      tone: "cyan",
      badge: { en: "06", zh: "06" },
      category: { en: "MAIN LINE · 06", zh: "主线 · 06" },
      title: { en: "Lift & show", zh: "举升翻面展示" },
      sub: { en: "Expose face 5", zh: "暴露底面第 5 面" },
      lead: {
        en: "Rotates the held brick toward the cameras so the hidden bottom face (face 5) and any unseen angles are inspected.",
        zh: "举升并翻转积木朝向相机，暴露底面（第 5 面）并进行多角度视觉核验。",
      },
      details: {
        en: [
          "If all 6 faces are not yet cleared and no defect is found, branches to Extra views when undecided",
          "Protected by the full-carry drop watchdog",
        ],
        zh: [
          "若六面尚未看全且未检出缺陷，则进入未判别补视角追拍循环",
          "全程受携带脱手实时看门狗监控",
        ],
      },
    },
    {
      id: "branch-normal",
      x: 914, y: 106, w: 132, h: 42,
      tone: "ok",
      category: { en: "SORT · NORMAL", zh: "分拣 · 正常件" },
      title: { en: "Green bowl", zh: "绿色合格盘" },
      sub: { en: "6 faces clean", zh: "六面合格" },
      lead: {
        en: "Only taken after all six faces of the brick have been inspected with no black cross found.",
        zh: "仅在积木全部六个面均已完成检查且未发现黑叉缺陷时，才进入绿色合格盘分支。",
      },
    },
    {
      id: "branch-defective",
      x: 914, y: 162, w: 132, h: 42,
      tone: "rose",
      category: { en: "SORT · DEFECT", zh: "分拣 · 不良品" },
      title: { en: "Pink bowl", zh: "粉色缺陷盘" },
      sub: { en: "Cross found", zh: "检出黑叉" },
      lead: {
        en: "Taken immediately once a black cross defect is detected on any face.",
        zh: "一旦在任意面检出黑叉缺陷，即刻分拣进入粉色缺陷盘分支。",
      },
    },
    {
      id: "step-07",
      x: 1072, y: 106, w: 148, h: 52,
      tone: "ok",
      badge: { en: "07", zh: "07" },
      category: { en: "MAIN LINE · 07", zh: "主线 · 07" },
      title: { en: "Place & home", zh: "放置与归位" },
      sub: { en: "12 cm · 6 frames", zh: "12 cm · 稳停 6 帧" },
      lead: {
        en: "Clears the bowl rim at 12 cm, releases the brick, confirms it settles for 6 frames, then returns home.",
        zh: "在 12 厘米越障高度释放积木，等待稳停 6 帧后安全返回待命姿态。",
      },
      details: {
        en: [
          "Still monitored by the full-carry drop watchdog until release",
        ],
        zh: [
          "释放前仍受携带脱手实时看门狗监控",
        ],
      },
      metrics: {
        en: ["Release: 12 cm", "Settle: 6 frames"],
        zh: ["越障释放：12 cm", "稳停：6 帧"],
      },
    },
    {
      id: "sink",
      x: 1072, y: 168, w: 148, h: 40,
      tone: "ok",
      tint: true,
      category: { en: "ARCHIVE", zh: "验收归档" },
      title: { en: "Verify & export", zh: "验收与导出" },
      sub: { en: "Dual-check archive", zh: "双判据归档" },
      lead: {
        en: "Runs two independent physics/sorting checks and archives the episode as a training demonstration if it passes.",
        zh: "执行双判据物理验收与质检；通过后作为示教数据归档导出。",
      },
    },

    /* Row 3: Recovery & retry loops */
    {
      id: "abort-jam",
      x: 20, y: 264, w: 156, h: 54,
      tone: "bad",
      dashed: true,
      category: { en: "SAFE ABORT", zh: "超限终止" },
      title: { en: "Jam limit stop", zh: "遇卡超限终止" },
      sub: { en: "Safe return home", zh: "无安全开口 · 回位" },
      lead: {
        en: "When no narrower safe gripper opening remains after retries, the script aborts the grasp and returns home safely.",
        zh: "当重规划后已无更窄的安全开口档位可用时，终止本次抓取并安全回位待命。",
      },
    },
    {
      id: "rec-jam",
      x: 204, y: 258, w: 274, h: 66,
      tone: "amber",
      badge: { en: "RECOVERY", zh: "异常恢复" },
      category: { en: "JAM FALLBACK", zh: "夹爪卡滞自恢复" },
      title: { en: "Jammed gripper fallback", zh: "夹爪卡滞自恢复" },
      sub: { en: "4 body signals · narrow opening (≤2×)", zh: "四项本体信号 · 收窄开口重规划 (≤2 次)" },
      lead: {
        en: "Detects when the open gripper catches on a bowl wall using only motor-side signals—no privileged contact labels.",
        zh: "不依赖仿真碰撞答案，仅凭四项电机本体信号实时识别夹爪顶住碗壁的卡滞状态。",
      },
      details: {
        en: [
          "Angle error > 0.05 rad",
          "Gripper speed < 0.05 rad/s",
          "Motor effort ≥ 70%",
          "Force on brick < 0.5 N (for 4 frames)",
          "Action: back off 0.10 rad, lift, and replan with a narrower opening",
          "Opening ladder: 0.85 → 0.70 → 0.55 → 0.40 rad (at most 2 retries)",
        ],
        zh: [
          "角差 > 0.05 弧度",
          "夹爪速度 < 0.05 弧度/秒",
          "电机负载 ≥ 70%",
          "砖力 < 0.5 牛（连续 4 帧）",
          "动作：立即卸载退回 0.10 弧度并抬升，收窄开口重规划",
          "开口阶梯：0.85 → 0.70 → 0.55 → 0.40 弧度（最多 2 次）",
        ],
      },
      metrics: {
        en: ["Back-off: 0.10 rad", "Max retries: 2", "3/3 caught · 0 false alarms"],
        zh: ["卸载退回：0.10 rad", "最多重试：2 次", "3/3 捕获 · 0 误报"],
      },
    },
    {
      id: "rec-weak",
      x: 500, y: 258, w: 194, h: 66,
      tone: "bad",
      badge: { en: "RETRY", zh: "超时重试" },
      category: { en: "GRIP RETRY", zh: "夹紧超时重试" },
      title: { en: "Weak grip retry", zh: "夹紧超时重试" },
      sub: { en: "45-frame timeout · realign (≤2×)", zh: "45 帧未夹紧 · 重对位 (≤2 次)" },
      lead: {
        en: "Prevents lifting a loosely held brick if the firm-grip condition is not met within 45 frames.",
        zh: "若 45 帧内仍未达到稳固夹紧阈值，严禁强行起吊，转入退回重对位重试。",
      },
      details: {
        en: [
          "Opens gripper, backs up to hover, and re-enters Plan & align (03)",
          "At most 2 retries; if still weak, exits safely and returns home without lifting",
        ],
        zh: [
          "松爪退回悬停区，重新回到规划与对位（03）",
          "最多重试 2 次；超时仍未夹紧则放弃起吊并安全回位",
        ],
      },
      metrics: {
        en: ["Timeout: 45 frames", "Max retries: 2"],
        zh: ["超时：45 帧", "最多重试：2 次"],
      },
    },
    {
      id: "rec-views",
      x: 716, y: 258, w: 254, h: 66,
      tone: "amber",
      badge: { en: "RE-SCAN", zh: "补拍追检" },
      category: { en: "ADAPTIVE VIEWS", zh: "未判别补视角追拍" },
      title: { en: "Extra views when undecided", zh: "未判别补视角追拍" },
      sub: { en: "Adaptive angles until 6 faces or defect", zh: "自适应补拍至六面看全或检出缺陷" },
      lead: {
        en: "When some faces remain unseen and no defect has appeared yet, picks new wrist/turn angles adaptively.",
        zh: "当六个面尚未看全且暂时未发现缺陷时，基于已拍到的可见面自适应生成补拍角度。",
      },
      details: {
        en: [
          "Loops back to Lift & show (06) until all 6 faces are cleared or a defect is spotted",
          "If the extra-view budget runs out while still undecided, exits safely and returns home",
        ],
        zh: [
          "循环回到举升翻面展示（06），直到看全六面或检出缺陷",
          "追拍预算耗尽仍不确定时，安全退出并回位",
        ],
      },
    },

    /* Row 4: Pre-check & Watchdog */
    {
      id: "feasibility",
      x: 20, y: 18, w: 366, h: 58,
      tone: "cyan",
      badge: { en: "PRE-CHECK", zh: "基线预筛" },
      category: { en: "REGRESSION BASELINE", zh: "预筛与回归基准" },
      title: { en: "Feasibility check & regression", zh: "几何可行性预筛与回归" },
      sub: { en: "660/660 episodes passed · 0 false alarms", zh: "剔除死锁布局 · 660/660 全通过 · 0 误报" },
      lead: {
        en: "Filters out physically impossible layouts before running the full deterministic regression suite.",
        zh: "先剔除几何死锁的不可行布局，再跑全量确定性回归测试以验证每次改动。",
      },
      details: {
        en: [
          "9 disturbances × 60 episodes = 540/540 passed",
          "Random layouts = 120/120 passed",
        ],
        zh: [
          "9 种扰动 × 60 局 = 540/540 全通过",
          "随机布局 = 120/120 全通过",
        ],
      },
      metrics: {
        en: ["540/540 perturbations", "120/120 random", "0 false alarms"],
        zh: ["540/540 扰动", "120/120 随机", "0 误报"],
      },
    },
    {
      id: "watchdog",
      x: 992, y: 258, w: 228, h: 66,
      tone: "rose",
      dashed: true,
      badge: { en: "WATCHDOG", zh: "实时看门狗" },
      category: { en: "SAFETY MONITOR", zh: "全程脱手监控" },
      title: { en: "Full-carry drop watchdog", zh: "携带全程脱手看门狗" },
      sub: { en: "<0.02 N for 10 frames → stop & return home", zh: "任一爪 <0.02 N 持续 10 帧 → 立即中止并回位" },
      lead: {
        en: "Runs continuously across lift (05), inspect/show (06), transfer, and place (07) to catch mid-air slips immediately.",
        zh: "贯穿起吊（05）→ 举升展示（06）→ 移载 → 放置（07）全阶段，实时捕捉半空脱手事件。",
      },
      details: {
        en: [
          "Trigger: either finger reads under 0.02 N on the brick for 10 consecutive frames",
          "Response: counts as dropped, stops the carry immediately, and returns home safely",
        ],
        zh: [
          "触发条件：任意搬运帧连续 10 帧任一爪对积木接触力低于 0.02 牛",
          "响应动作：判定脱手掉落，立即安全中止并回位",
        ],
      },
      metrics: {
        en: ["Force < 0.02 N", "Duration: 10 frames"],
        zh: ["接触力 < 0.02 N", "持续：10 帧"],
      },
    },
  ],
  edges: [
    /* Top pre-run & privileged input feeds */
    { from: "feasibility", to: "step-01", tone: "cyan", dashed: true, d: "M 75 76 L 75 120" },
    {
      from: "privileged", to: "step-03", tone: "cyan", dashed: true,
      paths: [
        { d: "M 521 76 L 521 98 L 361 98 L 361 120" },
      ],
    },
    {
      from: "privileged", to: "step-04", tone: "cyan", dashed: true,
      paths: [
        { d: "M 521 98 L 521 120" },
      ],
    },

    /* Main spine */
    { from: "step-01", to: "step-02", tone: "muted", d: "M 130 156 L 146 156" },
    { from: "step-02", to: "step-03", tone: "muted", d: "M 272 156 L 288 156" },
    { from: "step-03", to: "step-04", tone: "muted", d: "M 432 156 L 448 156" },
    { from: "step-04", to: "step-05", tone: "muted", d: "M 592 156 L 608 156" },
    { from: "step-05", to: "step-06", tone: "muted", d: "M 736 156 L 752 156" },

    /* Sorting branches */
    { from: "step-06", to: "branch-normal", tone: "ok", d: "M 888 156 L 901 156 L 901 127 L 912 127" },
    { from: "step-06", to: "branch-defective", tone: "rose", d: "M 888 156 L 901 156 L 901 183 L 912 183" },
    { from: "branch-normal", to: "step-07", tone: "ok", d: "M 1046 127 L 1070 127" },
    { from: "branch-defective", to: "step-07", tone: "rose", d: "M 1046 183 L 1059 183 L 1059 142 L 1070 142" },
    { from: "step-07", to: "sink", tone: "ok", d: "M 1146 158 L 1146 166" },

    /* Recovery 1: Jammed gripper */
    { from: "step-04", to: "rec-jam", tone: "amber", d: "M 464 190 L 464 256" },
    { from: "rec-jam", to: "step-03", tone: "amber", d: "M 346 258 L 346 192" },
    { from: "rec-jam", to: "abort-jam", tone: "bad", dashed: true, d: "M 204 291 L 178 291" },

    /* Recovery 2: Weak grip timeout */
    { from: "step-04", to: "rec-weak", tone: "bad", d: "M 554 190 L 554 256" },
    { from: "rec-weak", to: "step-03", tone: "bad", dashed: true, d: "M 518 258 L 518 214 L 396 214 L 396 192" },

    /* Recovery 3: Extra views when undecided */
    { from: "step-06", to: "rec-views", tone: "amber", d: "M 858 190 L 858 256" },
    { from: "rec-views", to: "step-06", tone: "amber", dashed: true, d: "M 818 258 L 818 192" },

    /* Watchdog rail spanning 05, 06, 07 -> watchdog */
    {
      nodes: ["step-05", "step-06", "step-07", "watchdog"],
      tone: "rose",
      dashed: true,
      paths: [
        { d: "M 673 190 L 673 228", arrow: false },
        { d: "M 776 190 L 776 228", arrow: false },
        { d: "M 1220 132 L 1238 132 L 1238 228", arrow: false },
        { d: "M 673 228 L 1238 228", arrow: false },
        { d: "M 1106 228 L 1106 256", arrow: true },
      ],
    },
  ],
};

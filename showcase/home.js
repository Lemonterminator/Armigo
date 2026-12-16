/* ARMIGO Showcase Homepage Controller
 * Lightweight, presenter-controlled interactions (zero video autoplay).
 */
(function () {
  "use strict";

  const ARCH_STAGES = [
    {
      num: "01 / 05",
      privText: "特权边界：读 3D 几何位姿 · 隐藏缺陷标签",
      privClass: "is-amber",
      deltaText: "先用确定性脚本跑通全流程，暴露物理卡滞边界，并批量沉淀通过校验的示范。",
      jumpText: "直达对应证据：第一、二层 ↓",
      jumpHref: "#stage1-teacher",
      returnColor: "#38bdf8",
      returnMarker: "url(#arrow-cyan)",
      returnLabel: "执行结果与接触状态回到仿真",
      nodes: {
        a: { href: "#physics-sim", fill: "#18202c", stroke: "#38bdf8", sw: 1.5, tagColor: "#7dd3fc", tag: "ENV · 底座", title: "物理仿真", sub1: "记录状态、接触与结果", sub2: "固定种子可重放校验" },
        b: { href: "#stage1-teacher", fill: "#221d15", stroke: "#e6a23c", sw: 1.8, tagColor: "#f6c978", tag: "INPUT · 3D 特权", title: "3D 几何位姿", sub1: "直接读取积木与碗位姿", sub2: "缺陷标签保持隐藏" },
        c: { href: "#stage1-teacher", fill: "#17221c", stroke: "#49b36c", sw: 2.2, tagColor: "#7cd69b", tag: "POLICY · 本步主角", title: "3D 全知脚本", sub1: "确定性流程编排与检查", sub2: "前沿 LLM 在开发期参与编写" },
        d: { href: "#physics-sim", fill: "#1b1d21", stroke: "#41454f", sw: 1.4, tagColor: "#94a3b8", tag: "ACT · 底层执行", title: "脚本动作原语", sub1: "抓起、环扫检查与入碗", sub2: "暴露接触与卡滞边界" },
      },
      edges: {
        ab: { color: "#e6a23c", marker: "url(#arrow-amber)", textColor: "#fde68a", label: "3D 状态" },
        bc: { color: "#e6a23c", marker: "url(#arrow-amber)", textColor: "#fde68a", label: "位姿" },
        cd: { color: "#49b36c", marker: "url(#arrow-green)", textColor: "#86efac", label: "动作" },
      },
      lane: {
        kicker: "阶段 01 产出 · 确定性教师示范管线",
        kickerColor: "#7cd69b",
        arrowColor: "#49b36c",
        arrowMarker: "url(#arrow-green)",
        b1: "前沿 LLM 参与编写与调试脚本",
        b2: "跨随机种子运行 · 自动校验通过",
        b3: "沉淀合格示范（供阶段 05 训练）",
        b3Fill: "#17221c",
        b3Stroke: "#49b36c",
        b3Color: "#bbf7d0",
      },
    },
    {
      num: "02 / 05",
      privText: "特权边界：保留 3D 几何接口 · 解耦验证编排",
      privClass: "is-amber",
      deltaText: "把流程分支与异常回退从硬编码脚本交给本地 Qwen + LangGraph，先在无视觉噪声下验证编排。",
      jumpText: "直达对应证据：第三层 ↓",
      jumpHref: "#stage2-agent",
      returnColor: "#38bdf8",
      returnMarker: "url(#arrow-cyan)",
      returnLabel: "工具执行状态回写 LangGraph",
      nodes: {
        a: { href: "#physics-sim", fill: "#18202c", stroke: "#38bdf8", sw: 1.4, tagColor: "#7dd3fc", tag: "ENV · 底座", title: "物理仿真", sub1: "固定种子布局与状态快照", sub2: "支持时间旅行回退" },
        b: { href: "#stage2-agent", fill: "#221d15", stroke: "#e6a23c", sw: 1.5, tagColor: "#f6c978", tag: "INPUT · 3D 特权", title: "3D 状态摘要", sub1: "保留几何位姿与状态查询", sub2: "暂不引入视觉感知误差" },
        c: { href: "#stage2-agent", fill: "#152331", stroke: "#38bdf8", sw: 2.2, tagColor: "#7dd3fc", tag: "POLICY · 本步主角", title: "3D 全知 Agent", sub1: "本地 Qwen 动态选择下一技能", sub2: "LangGraph 记录显式状态图" },
        d: { href: "#stage2-agent", fill: "#1b1d21", stroke: "#38bdf8", sw: 1.5, tagColor: "#94a3b8", tag: "TOOLS · MCP 封装", title: "全知工具集", sub1: "把脚本能力封装成标准技能", sub2: "上层决策与底层轨迹解耦" },
      },
      edges: {
        ab: { color: "#e6a23c", marker: "url(#arrow-amber)", textColor: "#fde68a", label: "3D 状态" },
        bc: { color: "#38bdf8", marker: "url(#arrow-cyan)", textColor: "#bae6fd", label: "状态摘要" },
        cd: { color: "#38bdf8", marker: "url(#arrow-cyan)", textColor: "#bae6fd", label: "技能" },
      },
      lane: {
        kicker: "阶段 02 验证 · 先隔离验证 Agent 编排本身",
        kickerColor: "#7dd3fc",
        arrowColor: "#38bdf8",
        arrowMarker: "url(#arrow-cyan)",
        b1: "把固定脚本拆成可调用技能工具",
        b2: "本地 Qwen 接管选择与回退分支",
        b3: "单步工具基准 16/16 稳定通关",
        b3Fill: "#152331",
        b3Stroke: "#38bdf8",
        b3Color: "#bae6fd",
      },
    },
    {
      num: "03 / 05",
      privText: "特权边界：剥离 3D 缺陷/位姿特权 · 改用腕部视觉证据",
      privClass: "is-cyan",
      deltaText: "输入换为相机图像 + CrossNet 检测器，证据不足时由本地 Qwen 决定再看哪一面。",
      jumpText: "直达对应证据：第三层 · 检测证据 ↓",
      jumpHref: "#defect-detect",
      returnColor: "#38bdf8",
      returnMarker: "url(#arrow-cyan)",
      returnLabel: "新视角图像回到观测环",
      nodes: {
        a: { href: "#physics-sim", fill: "#18202c", stroke: "#38bdf8", sw: 1.4, tagColor: "#7dd3fc", tag: "ENV · 底座", title: "物理仿真", sub1: "渲染腕部与多视角相机图像", sub2: "记录真实分拣结果" },
        b: { href: "#defect-detect", fill: "#152331", stroke: "#38bdf8", sw: 2.2, tagColor: "#7dd3fc", tag: "PERCEIVE · 本步替换", title: "缺陷检测器", sub1: "CrossNet (LoRA 分类 + 热图)", sub2: "把像素变成可量化证据分数" },
        c: { href: "#stage2-agent", fill: "#152331", stroke: "#38bdf8", sw: 2.2, tagColor: "#7dd3fc", tag: "POLICY · 本步主角", title: "感知 Agent", sub1: "依据已看面、分数与预算选技能", sub2: "证据不够时选腕扫或看底面" },
        d: { href: "#wrist-orbit", fill: "#1b1d21", stroke: "#41454f", sw: 1.5, tagColor: "#94a3b8", tag: "TOOLS · 写实工具", title: "观察与分拣技能", sub1: "腕扫 / 举起看底面 / 入碗", sub2: "每次观察都有不同代价" },
      },
      edges: {
        ab: { color: "#38bdf8", marker: "url(#arrow-cyan)", textColor: "#bae6fd", label: "图像" },
        bc: { color: "#38bdf8", marker: "url(#arrow-cyan)", textColor: "#bae6fd", label: "证据" },
        cd: { color: "#38bdf8", marker: "url(#arrow-cyan)", textColor: "#bae6fd", label: "技能" },
      },
      lane: {
        kicker: "阶段 03 升级 · 去掉特权，让视觉证据驱动主动观察",
        kickerColor: "#7dd3fc",
        arrowColor: "#38bdf8",
        arrowMarker: "url(#arrow-cyan)",
        b1: "CrossNet 召回 90.4% · 误报 2.0%",
        b2: "分数给 Qwen 而不是像素直接喂大模型",
        b3: "case-0014 自主分叉并完成分拣",
        b3Fill: "#152331",
        b3Stroke: "#38bdf8",
        b3Color: "#bae6fd",
      },
    },
    {
      num: "04 / 05",
      privText: "Harness Learning · 不训练权重 · 三道闸门全过才合并",
      privClass: "is-amber",
      deltaText: "失败先归因到具体一步，再改工具代码。每轮在没用过的种子上配对验收，回归集零退化才合并：整局成功率 75.7% → 97.9%。",
      jumpText: "直达对应证据：harness 三轮迭代 ↓",
      jumpHref: "#harness",
      returnColor: "#e6a23c",
      returnMarker: "url(#arrow-amber)",
      returnLabel: "三道关门控验证（失败库 · 零回退 · 全新种子）",
      nodes: {
        a: { href: "#physics-sim", fill: "#18202c", stroke: "#e6a23c", sw: 1.5, tagColor: "#f6c978", tag: "ENV · 因果复跑", title: "物理仿真", sub1: "症状 → 机制 → 反事实复跑", sub2: "定位根因而非凭感觉改" },
        b: { href: "#defect-detect", fill: "#1b1d21", stroke: "#41454f", sw: 1.4, tagColor: "#94a3b8", tag: "OBS · 可观测台账", title: "失败前兆与归因", sub1: "记录 tool_call 与漂移/遮挡", sub2: "评估器隔离，不泄露给策略" },
        c: { href: "#stage2-agent", fill: "#1b1d21", stroke: "#64748b", sw: 1.5, tagColor: "#cbd5e1", tag: "FROZEN · 权重冻结", title: "本地 Qwen", sub1: "模型权重保持不动", sub2: "把改进沉淀到外围 Harness" },
        d: { href: "#physics-sim", fill: "#241e14", stroke: "#e6a23c", sw: 2.4, tagColor: "#f6c978", tag: "HARNESS · 本步主角", title: "Harness Learning", sub1: "逐轮修定位、遮挡与漂移重标", sub2: "过三道关才合并，不达标即拒" },
      },
      edges: {
        ab: { color: "#64748b", marker: "url(#arrow-muted)", textColor: "#cbd5e1", label: "失败日志" },
        bc: { color: "#64748b", marker: "url(#arrow-muted)", textColor: "#cbd5e1", label: "因果归因" },
        cd: { color: "#e6a23c", marker: "url(#arrow-amber)", textColor: "#fde68a", label: "门控迭代" },
      },
      lane: {
        kicker: "阶段 04 实测 · 3 轮迭代，每轮用新种子，合并版本回归均为 0",
        kickerColor: "#f6c978",
        arrowColor: "#e6a23c",
        arrowMarker: "url(#arrow-amber)",
        b1: "R1 碗定位：75.7% → 96.5% (0/140)",
        b2: "R2 臂遮挡：94.1% → 97.7% (0/723)",
        b3: "R3 漂移重标：97.4% → 97.9% (0/428)",
        b3Fill: "#241e14",
        b3Stroke: "#e6a23c",
        b3Color: "#fde68a",
      },
    },
    {
      num: "05 / 05",
      privText: "特权边界：纯视觉 + 关节状态 · 零仿真真值实时操控",
      privClass: "is-ok",
      deltaText: "拿走最后一项特权：ACT / SmolVLA 只看相机和关节，从教师示范学起，再用闭环强化学习补差距。ACT 383/400，教师 395/400。",
      jumpText: "直达对应证据：第四层 ↓",
      jumpHref: "#stage3-vla",
      returnColor: "#49b36c",
      returnMarker: "url(#arrow-green)",
      returnLabel: "高频闭环视觉与关节反馈（30 Hz）",
      nodes: {
        a: { href: "#physics-sim", fill: "#18202c", stroke: "#49b36c", sw: 1.5, tagColor: "#7cd69b", tag: "ENV · 闭环验证", title: "物理仿真", sub1: "提供 400 预留布局闭环评测", sub2: "同时承载 RL 闭环修正" },
        b: { href: "#defect-detect", fill: "#1b1d21", stroke: "#38bdf8", sw: 1.4, tagColor: "#7dd3fc", tag: "OBSERVE · 纯观测", title: "相机 + 关节状态", sub1: "缺陷证据供上层选任务", sub2: "多视角画面直喂动作策略" },
        c: { href: "#stage2-agent", fill: "#1b1d21", stroke: "#38bdf8", sw: 1.4, tagColor: "#7dd3fc", tag: "ORCHESTRATE · 高层", title: "本地 Qwen", sub1: "负责看哪里与分拣指令决策", sub2: "不再操心底层连续轨迹" },
        d: { href: "#stage3-vla", fill: "#14261c", stroke: "#49b36c", sw: 2.4, tagColor: "#86efac", tag: "NEURAL · 本步替代", title: "ACT / SmolVLA", sub1: "ACT 接管抓取并稳定抬起", sub2: "SmolVLA+RL 接管按指令分拣" },
      },
      edges: {
        ab: { color: "#38bdf8", marker: "url(#arrow-cyan)", textColor: "#bae6fd", label: "图像" },
        bc: { color: "#38bdf8", marker: "url(#arrow-cyan)", textColor: "#bae6fd", label: "证据" },
        cd: { color: "#49b36c", marker: "url(#arrow-green)", textColor: "#86efac", label: "指令" },
      },
      lane: {
        kicker: "阶段 05 替代 · 用阶段 01 示范 + 闭环 RL 训练实时神经策略",
        kickerColor: "#7cd69b",
        arrowColor: "#49b36c",
        arrowMarker: "url(#arrow-green)",
        b1: "读取阶段 01 合格示范做行为克隆",
        b2: "冻结 SmolVLA · 闭环 RL 修正动作",
        b3: "双指令双成功：82.2% → 92.75%",
        b3Fill: "#14261c",
        b3Stroke: "#49b36c",
        b3Color: "#bbf7d0",
      },
    },
  ];

  const FALLBACK_CROSSNET_PAIRS = [
    {
      id: "side_subtle",
      label_zh: "侧面黑叉（斜角局部）",
      ground_truth: "abnormal",
      u_cls: 2.565,
      u_seg: 1.415,
      peak_prob: 1.0,
      rgb_file: "showcase/media/crossnet_side_subtle_rgb.png",
      heat_file: "showcase/media/crossnet_side_subtle_heat.png",
    },
    {
      id: "side_clear",
      label_zh: "侧面黑叉（近景）",
      ground_truth: "abnormal",
      u_cls: 2.063,
      u_seg: 1.08,
      peak_prob: 1.0,
      rgb_file: "showcase/media/crossnet_side_clear_rgb.png",
      heat_file: "showcase/media/crossnet_side_clear_heat.png",
    },
    {
      id: "top_clear",
      label_zh: "顶面黑叉",
      ground_truth: "abnormal",
      u_cls: 2.202,
      u_seg: 1.429,
      peak_prob: 1.0,
      rgb_file: "showcase/media/crossnet_top_clear_rgb.png",
      heat_file: "showcase/media/crossnet_top_clear_heat.png",
    },
    {
      id: "normal",
      label_zh: "正常积木（无缺陷对照）",
      ground_truth: "normal",
      u_cls: -1.123,
      u_seg: -1.1,
      peak_prob: 0.003,
      rgb_file: "showcase/media/crossnet_normal_rgb.png",
      heat_file: "showcase/media/crossnet_normal_heat.png",
    },
  ];

  /* Runtime text goes through prefs.js so the EN toggle covers it (identity in zh). */
  function T(s) {
    return window.ARMIGO_PREFS ? window.ARMIGO_PREFS.t(s) : s;
  }

  const toastEl = document.getElementById("toast");
  let toastTimer = null;

  function showToast(msg) {
    if (!toastEl) return;
    toastEl.textContent = msg;
    toastEl.hidden = false;
    if (toastTimer) clearTimeout(toastTimer);
    toastTimer = setTimeout(function () {
      toastEl.hidden = true;
    }, 2400);
  }

  /* 1. Scroll-spy for the 3-item top navigation (任务 · 架构 · 合作) */
  function initNavSpy() {
    const links = Array.from(document.querySelectorAll(".home-nav-link[data-nav]"));
    if (!links.length) return;

    const sectionGroups = [
      { key: "task", ids: ["top"] },
      { key: "timeline", ids: ["timeline"] },
      { key: "arch", ids: ["architecture", "physics-sim", "stage1-teacher", "stage2-agent", "defect-detect", "stage3-vla"] },
      { key: "inference", ids: ["inference-opt"] },
      { key: "conclusion", ids: ["conclusion", "falsified"] },
      { key: "collab", ids: ["contact"] },
    ];

    function setActive(key) {
      links.forEach(function (a) {
        a.classList.toggle("is-active", a.getAttribute("data-nav") === key);
      });
    }

    if (!("IntersectionObserver" in window)) return;
    const idToKey = new Map();
    sectionGroups.forEach(function (g) {
      g.ids.forEach(function (id) {
        idToKey.set(id, g.key);
      });
    });

    const io = new IntersectionObserver(
      function (entries) {
        entries.forEach(function (entry) {
          if (entry.isIntersecting) {
            const key = idToKey.get(entry.target.id);
            if (key) setActive(key);
          }
        });
      },
      { rootMargin: "-35% 0px -55% 0px", threshold: 0 }
    );

    idToKey.forEach(function (_key, id) {
      const node = document.getElementById(id);
      if (node) io.observe(node);
    });
  }

  /* 1b. Five-Stage Evolutionary Architecture Switcher */
  function initArchEvolutionTabs() {
    const tabsWrap = document.getElementById("arch-tabs");
    const prevBtn = document.getElementById("arch-prev-btn");
    const nextBtn = document.getElementById("arch-next-btn");
    const counterEl = document.getElementById("arch-step-counter");
    if (!tabsWrap) return;

    const tabs = Array.from(tabsWrap.querySelectorAll(".arch-tab[data-stage]"));
    let current = 0;

    function setText(id, val) {
      const node = document.getElementById(id);
      if (node) node.textContent = T(val);
    }

    function setAttr(id, name, val) {
      const node = document.getElementById(id);
      if (node) node.setAttribute(name, String(val));
    }

    function applyStage(idx) {
      current = Math.max(0, Math.min(ARCH_STAGES.length - 1, idx));
      const st = ARCH_STAGES[current];

      tabs.forEach(function (btn, i) {
        const active = i === current;
        btn.classList.toggle("is-active", active);
        btn.setAttribute("aria-selected", active ? "true" : "false");
        if (active && tabsWrap.scrollWidth > tabsWrap.clientWidth) {
          btn.scrollIntoView({ behavior: "smooth", inline: "center", block: "nearest" });
        }
      });

      if (counterEl) counterEl.textContent = st.num;
      if (prevBtn) prevBtn.disabled = current === 0;
      if (nextBtn) nextBtn.disabled = current === ARCH_STAGES.length - 1;

      setAttr("evo-return-path", "stroke", st.returnColor);
      setAttr("evo-return-path", "marker-end", st.returnMarker);
      setText("evo-return-label", st.returnLabel);

      ["a", "b", "c", "d"].forEach(function (k) {
        const n = st.nodes[k];
        setAttr("evo-link-" + k, "href", n.href);
        setAttr("evo-box-" + k, "fill", n.fill);
        setAttr("evo-box-" + k, "stroke", n.stroke);
        setAttr("evo-box-" + k, "stroke-width", n.sw);
        setAttr("evo-tag-" + k, "fill", n.tagColor);
        setText("evo-tag-" + k, n.tag);
        setText("evo-title-" + k, n.title);
        setText("evo-sub1-" + k, n.sub1);
        setText("evo-sub2-" + k, n.sub2);
      });

      ["ab", "bc", "cd"].forEach(function (k) {
        const e = st.edges[k];
        setAttr("evo-arrow-" + k, "stroke", e.color);
        setAttr("evo-arrow-" + k, "marker-end", e.marker);
        setAttr("evo-edge-" + k, "fill", e.textColor);
        setText("evo-edge-" + k, e.label);
      });

      setAttr("evo-lane-kicker", "fill", st.lane.kickerColor);
      setText("evo-lane-kicker", st.lane.kicker);
      setAttr("evo-b-arr1", "stroke", st.lane.arrowColor);
      setAttr("evo-b-arr1", "marker-end", st.lane.arrowMarker);
      setAttr("evo-b-arr2", "stroke", st.lane.arrowColor);
      setAttr("evo-b-arr2", "marker-end", st.lane.arrowMarker);
      setText("evo-b1-txt", st.lane.b1);
      setText("evo-b2-txt", st.lane.b2);
      setText("evo-b3-txt", st.lane.b3);
      setAttr("evo-b3-box", "fill", st.lane.b3Fill);
      setAttr("evo-b3-box", "stroke", st.lane.b3Stroke);
      setAttr("evo-b3-txt", "fill", st.lane.b3Color);

      const privBadge = document.getElementById("arch-priv-badge");
      if (privBadge) {
        privBadge.className = "state-tag " + st.privClass;
        privBadge.textContent = T(st.privText);
      }
      setText("arch-delta-text", st.deltaText);
      const jump = document.getElementById("arch-jump-link");
      if (jump) {
        jump.textContent = T(st.jumpText);
        jump.setAttribute("href", st.jumpHref);
      }
    }

    tabs.forEach(function (btn) {
      btn.addEventListener("click", function () {
        applyStage(Number(btn.getAttribute("data-stage")) || 0);
      });
    });

    if (prevBtn) {
      prevBtn.addEventListener("click", function () {
        applyStage(current - 1);
      });
    }
    if (nextBtn) {
      nextBtn.addEventListener("click", function () {
        applyStage(current + 1);
      });
    }

    tabsWrap.addEventListener("keydown", function (ev) {
      if (ev.key === "ArrowRight") {
        ev.preventDefault();
        applyStage(current + 1);
        tabs[current].focus();
      } else if (ev.key === "ArrowLeft") {
        ev.preventDefault();
        applyStage(current - 1);
        tabs[current].focus();
      }
    });

    document.addEventListener("armigo:langchange", function () {
      applyStage(current);
    });

    applyStage(0);
  }

  /* 2. Paired Video Sync Button for Layer 1 */
  function initPairedVideoSync() {
    const syncBtn = document.getElementById("paired-sync-btn");
    const vidA = document.getElementById("sim-fail-video");
    const vidB = document.getElementById("sim-pass-video");
    if (!syncBtn || !vidA || !vidB) return;

    function updateLabel() {
      const playing = !vidA.paused || !vidB.paused;
      syncBtn.textContent = T(playing ? "同时暂停" : "同步重播对照");
    }

    syncBtn.addEventListener("click", function () {
      const playing = !vidA.paused || !vidB.paused;
      if (playing) {
        vidA.pause();
        vidB.pause();
      } else {
        vidA.currentTime = 0;
        vidB.currentTime = 0;
        const p1 = vidA.play();
        const p2 = vidB.play();
        if (p1 && typeof p1.catch === "function") p1.catch(function () {});
        if (p2 && typeof p2.catch === "function") p2.catch(function () {});
      }
      updateLabel();
    });

    document.addEventListener("armigo:langchange", updateLabel);

    [vidA, vidB].forEach(function (v) {
      v.addEventListener("play", updateLabel);
      v.addEventListener("pause", updateLabel);
      v.addEventListener("ended", updateLabel);
    });
  }

  /* 3. Layer 4 Interactive CrossNet RGB -> Heatmap Reveal */
  function initCrossnetViewer() {
    const tabsWrap = document.getElementById("crossnet-tabs");
    const rgbImg = document.getElementById("crossnet-rgb-img");
    const heatImg = document.getElementById("crossnet-heat-img");
    const veilBtn = document.getElementById("crossnet-veil");
    const toggleBtn = document.getElementById("crossnet-toggle-btn");
    const scoreWrap = document.getElementById("crossnet-scores");
    if (!tabsWrap || !rgbImg || !heatImg || !veilBtn || !toggleBtn || !scoreWrap) return;

    let pairs = FALLBACK_CROSSNET_PAIRS;
    let activeId = "side_subtle";
    let revealed = false;

    function fmtSigned(n) {
      const val = Number(n);
      return (val >= 0 ? "+" : "") + val.toFixed(2);
    }

    function renderActive() {
      const item =
        pairs.find(function (p) {
          return p.id === activeId;
        }) || pairs[0];
      if (!item) return;

      rgbImg.src = item.rgb_file;
      rgbImg.alt = T("腕部相机原图：") + T(item.label_zh);
      heatImg.src = item.heat_file;
      heatImg.alt = T("CrossNet 缺陷热图：") + T(item.label_zh);

      veilBtn.classList.toggle("is-revealed", revealed);
      veilBtn.setAttribute("aria-hidden", revealed ? "true" : "false");
      toggleBtn.textContent = T(revealed ? "隐藏热图" : "揭示模型关注部位");
      toggleBtn.setAttribute("aria-pressed", revealed ? "true" : "false");

      if (revealed) {
        const verdict = T(item.ground_truth === "abnormal" ? "检出可见缺陷" : "判定正常（无误报）");
        scoreWrap.innerHTML =
          "<span>" + T("分类分数") + " <strong>" +
          fmtSigned(item.u_cls) +
          "</strong></span>" +
          "<span>" + T("热图峰值") + " <strong>" +
          fmtSigned(item.u_seg) +
          "</strong></span>" +
          "<span>" + T("峰值概率") + " <strong>" +
          Number(item.peak_prob).toFixed(3) +
          "</strong></span>" +
          "<span>" + T("判定") + " <strong>" +
          verdict +
          "</strong></span>";
      } else {
        scoreWrap.innerHTML =
          "<span>" + T("先在左图找黑叉，再点击右侧按钮揭示模型关注部位与检测分数。") + "</span>";
      }

      tabsWrap.querySelectorAll(".sample-tab").forEach(function (btn) {
        const isOn = btn.getAttribute("data-sample-id") === item.id;
        btn.classList.toggle("is-active", isOn);
        btn.setAttribute("aria-selected", isOn ? "true" : "false");
      });
    }

    function buildTabs() {
      tabsWrap.innerHTML = "";
      // Put subtle side-cross first so presenter opens with the "find it first" moment
      const ordered = pairs.slice().sort(function (a, b) {
        const order = { side_subtle: 0, side_clear: 1, top_clear: 2, normal: 3 };
        return (order[a.id] ?? 9) - (order[b.id] ?? 9);
      });
      pairs = ordered;

      pairs.forEach(function (item) {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "sample-tab";
        btn.setAttribute("role", "tab");
        btn.setAttribute("data-sample-id", item.id);
        btn.textContent = T(item.label_zh);
        btn.addEventListener("click", function () {
          activeId = item.id;
          revealed = false;
          renderActive();
        });
        tabsWrap.appendChild(btn);
      });
      renderActive();
    }

    veilBtn.addEventListener("click", function () {
      revealed = true;
      renderActive();
    });

    toggleBtn.addEventListener("click", function () {
      revealed = !revealed;
      renderActive();
    });

    buildTabs();
    document.addEventListener("armigo:langchange", buildTabs);

    if (window.fetch) {
      fetch("showcase/media/crossnet_pairs.json")
        .then(function (r) {
          return r.ok ? r.json() : null;
        })
        .then(function (json) {
          if (Array.isArray(json) && json.length) {
            pairs = json;
            buildTabs();
          }
        })
        .catch(function () {
          /* Keep inline fallback */
        });
    }
  }

  /* 4. Copy Email Helper */
  function initCopyContact() {
    const btn = document.getElementById("copy-email-btn");
    if (!btn) return;
    btn.addEventListener("click", function () {
      const email = btn.getAttribute("data-copy-text") || "";
      if (!email) return;
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard
          .writeText(email)
          .then(function () {
            showToast(T("已复制邮箱：") + email);
          })
          .catch(function () {
            showToast(T("邮箱：") + email);
          });
      } else {
        showToast(T("邮箱：") + email);
      }
    });
  }

  /* 5. Detail-page menu: native <details>, plus close on outside click / Escape */
  function initDetailMenu() {
    const menu = document.getElementById("detail-menu");
    if (!menu) return;
    document.addEventListener("click", function (ev) {
      if (menu.open && !menu.contains(ev.target)) menu.open = false;
    });
    document.addEventListener("keydown", function (ev) {
      if (ev.key !== "Escape" || !menu.open) return;
      menu.open = false;
      menu.querySelector("summary").focus();
    });
  }

  document.addEventListener("DOMContentLoaded", function () {
    initNavSpy();
    initDetailMenu();
    initArchEvolutionTabs();
    initPairedVideoSync();
    initCrossnetViewer();
    initCopyContact();
  });
})();

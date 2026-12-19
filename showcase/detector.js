// Interactive sample viewer for the detector section.
(function () {
  "use strict";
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
      veilBtn.hidden = revealed;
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
        btn.setAttribute("aria-pressed", String(isOn));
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
        btn.setAttribute("aria-controls", "crossnet-scores");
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
      toggleBtn.focus({ preventScroll: true });
    });

    toggleBtn.addEventListener("click", function () {
      revealed = !revealed;
      renderActive();
    });

    buildTabs();
    document.addEventListener("armigo:langchange", buildTabs);

    if (window.fetch && location.protocol !== "file:") {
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

  document.addEventListener("DOMContentLoaded", initCrossnetViewer);
})();

/* Armigo Twin — Static Inventory & Showcase Controller
 * Reads window.ARMIGO_SHOWCASE_DATA defensively and wires all interactive widgets.
 */
(function () {
  "use strict";

  const DATA = window.ARMIGO_SHOWCASE_DATA || {};

  function asArray(val) {
    return Array.isArray(val) ? val : [];
  }

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function clear(node) {
    if (!node) return;
    while (node.firstChild) node.removeChild(node.firstChild);
  }

  /* Toast */
  const toastEl = document.getElementById("toast");
  let toastTimer = null;

  function showToast(msg) {
    if (!toastEl) return;
    toastEl.textContent = msg;
    toastEl.hidden = false;
    if (toastTimer) clearTimeout(toastTimer);
    toastTimer = setTimeout(function () {
      toastEl.hidden = true;
    }, 2800);
  }

  /* Placeholder Segmented Toggles (中文/EN, Dark/Light) */
  function initPlaceholderControls() {
    const langGroup = document.querySelector('[data-control="lang"]');
    if (langGroup) {
      const zhBtn = langGroup.querySelector('[data-lang="zh"]');
      langGroup.addEventListener("click", function (ev) {
        const btn = ev.target.closest("button[data-lang]");
        if (!btn) return;
        const lang = btn.getAttribute("data-lang");
        langGroup.querySelectorAll("button").forEach(function (b) {
          const active = b === zhBtn;
          b.classList.toggle("is-active", active);
          b.setAttribute("aria-pressed", active ? "true" : "false");
        });
        if (lang === "en") {
          showToast("EN 英文版占位中 — 当前优先打磨中文版");
        }
      });
    }

    const themeGroup = document.querySelector('[data-control="theme"]');
    if (themeGroup) {
      const darkBtn = themeGroup.querySelector('[data-theme="dark"]');
      themeGroup.addEventListener("click", function (ev) {
        const btn = ev.target.closest("button[data-theme]");
        if (!btn) return;
        const theme = btn.getAttribute("data-theme");
        themeGroup.querySelectorAll("button").forEach(function (b) {
          const active = b === darkBtn;
          b.classList.toggle("is-active", active);
          b.setAttribute("aria-pressed", active ? "true" : "false");
        });
        if (theme === "light") {
          showToast("Light 浅色模式占位中 — 当前优先打磨暗色版");
        }
      });
    }
  }

  /* Sticky Nav Scroll-Spy */
  function initScrollSpy() {
    const pillsWrap = document.querySelector(".pills");
    const links = Array.from(document.querySelectorAll('.pills a[data-nav-target]'));
    if (!pillsWrap || !links.length) return;

    const map = new Map();
    links.forEach(function (link) {
      const id = link.getAttribute("data-nav-target");
      const sec = id ? document.getElementById(id) : null;
      if (sec) map.set(sec, link);
    });

    function setActive(link) {
      links.forEach(function (l) {
        l.classList.toggle("is-active", l === link);
      });
      if (link && pillsWrap.scrollWidth > pillsWrap.clientWidth) {
        const left = link.offsetLeft - (pillsWrap.clientWidth - link.offsetWidth) / 2;
        pillsWrap.scrollTo({ left: Math.max(0, left), behavior: "smooth" });
      }
    }

    if ("IntersectionObserver" in window) {
      const io = new IntersectionObserver(
        function (entries) {
          entries.forEach(function (entry) {
            if (entry.isIntersecting) {
              const targetLink = map.get(entry.target);
              if (targetLink) setActive(targetLink);
            }
          });
        },
        { rootMargin: "-42% 0px -52% 0px", threshold: 0 }
      );
      map.forEach(function (_link, sec) {
        io.observe(sec);
      });
    }
  }

  /* Hero Video Loop & Reduced Motion */
  function initHeroVideo() {
    const video = document.getElementById("hero-video");
    const toggleBtn = document.getElementById("hero-video-toggle");
    if (!video) return;

    const reduceMotion = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    let userPaused = reduceMotion;

    function syncButton() {
      if (!toggleBtn) return;
      toggleBtn.textContent = video.paused ? "播放" : "暂停";
    }

    if (toggleBtn) {
      toggleBtn.addEventListener("click", function () {
        if (video.paused) {
          userPaused = false;
          const p = video.play();
          if (p && typeof p.catch === "function") p.catch(function () {});
        } else {
          userPaused = true;
          video.pause();
        }
        syncButton();
      });
    }

    video.addEventListener("play", syncButton);
    video.addEventListener("pause", syncButton);

    if ("IntersectionObserver" in window) {
      const io = new IntersectionObserver(
        function (entries) {
          entries.forEach(function (entry) {
            if (entry.isIntersecting && !userPaused) {
              const p = video.play();
              if (p && typeof p.catch === "function") p.catch(function () {});
            } else if (!entry.isIntersecting && !video.paused) {
              video.pause();
            }
          });
        },
        { threshold: 0.2 }
      );
      io.observe(video);
    } else if (!reduceMotion) {
      const p = video.play();
      if (p && typeof p.catch === "function") p.catch(function () {});
    }

    syncButton();
  }

  /* Lightbox Modal */
  const lightbox = document.getElementById("lightbox");
  const lightboxTitle = document.getElementById("lightbox-title");
  const lightboxPath = document.getElementById("lightbox-path");
  const lightboxStage = document.getElementById("lightbox-stage");
  const lightboxSummary = document.getElementById("lightbox-summary");
  const lightboxOpenTab = document.getElementById("lightbox-open-tab");
  const lightboxCloseBtn = document.getElementById("lightbox-close");
  let lastFocusEl = null;

  function openLightbox(opts) {
    if (!lightbox || !lightboxStage) return;
    lastFocusEl = document.activeElement;
    lightboxTitle.textContent = opts.title || "资产预览";
    lightboxPath.textContent = opts.path || opts.src || "";
    lightboxSummary.textContent = opts.summary || "";

    if (opts.src) {
      lightboxOpenTab.href = opts.src;
      lightboxOpenTab.hidden = false;
    } else {
      lightboxOpenTab.hidden = true;
    }

    clear(lightboxStage);
    const usePaperStage = Boolean(opts.paperStage || (opts.type === "svg" && !opts.darkStage));
    lightboxStage.classList.toggle("is-svg", usePaperStage);

    if (opts.type === "video" && opts.src) {
      const vid = document.createElement("video");
      vid.src = opts.src;
      if (opts.poster) vid.poster = opts.poster;
      vid.controls = true;
      vid.muted = true;
      vid.loop = true;
      vid.playsInline = true;
      vid.autoplay = true;
      lightboxStage.appendChild(vid);
    } else if (opts.src) {
      const img = document.createElement("img");
      img.src = opts.src;
      img.alt = opts.title || "预览图";
      lightboxStage.appendChild(img);
    } else {
      lightboxStage.appendChild(el("p", "muted-note", "此条目暂无可预览媒体文件。"));
    }

    lightbox.hidden = false;
    document.body.style.overflow = "hidden";
    if (lightboxCloseBtn) lightboxCloseBtn.focus();
  }

  function closeLightbox() {
    if (!lightbox || lightbox.hidden) return;
    const vid = lightboxStage ? lightboxStage.querySelector("video") : null;
    if (vid) vid.pause();
    clear(lightboxStage);
    lightbox.hidden = true;
    document.body.style.overflow = "";
    if (lastFocusEl && typeof lastFocusEl.focus === "function") {
      lastFocusEl.focus();
    }
  }

  function initLightbox() {
    if (!lightbox) return;
    lightbox.addEventListener("click", function (ev) {
      if (ev.target.hasAttribute("data-close-lightbox")) {
        closeLightbox();
      }
    });
    if (lightboxCloseBtn) {
      lightboxCloseBtn.addEventListener("click", closeLightbox);
    }
    document.addEventListener("keydown", function (ev) {
      if (ev.key === "Escape" && !lightbox.hidden) {
        closeLightbox();
      }
    });
  }

  /* Copy Helper */
  function copyText(text, triggerBtn) {
    if (!text) return;
    function done() {
      if (triggerBtn) {
        const prev = triggerBtn.textContent;
        triggerBtn.textContent = "已复制 ✓";
        setTimeout(function () {
          triggerBtn.textContent = prev;
        }, 1600);
      }
      showToast("已复制到剪贴板");
    }

    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text).then(done).catch(fallbackCopy);
    } else {
      fallbackCopy();
    }

    function fallbackCopy() {
      const ta = document.createElement("textarea");
      ta.value = text;
      ta.setAttribute("readonly", "");
      ta.style.position = "fixed";
      ta.style.left = "-9999px";
      document.body.appendChild(ta);
      ta.select();
      try {
        document.execCommand("copy");
        done();
      } catch (_err) {
        showToast("当前环境不支持自动复制，请手动选择文本");
      }
      document.body.removeChild(ta);
    }
  }

  /* Render Hero Meta & KPIs */
  function renderHero() {
    const meta = DATA.meta || {};
    const metaEl = document.getElementById("hero-meta");
    if (metaEl && (meta.branch || meta.commit)) {
      clear(metaEl);
      metaEl.appendChild(el("span", "mono", "branch: " + (meta.branch || "feat/gh-pages-showcase")));
      metaEl.appendChild(el("span", "", "·"));
      metaEl.appendChild(el("span", "mono", "commit: " + (meta.commit || "8a80b59")));
      metaEl.appendChild(el("span", "", "·"));
      metaEl.appendChild(el("span", "", "零外链纯静态实证构建"));
    }

    const kpiWrap = document.getElementById("hero-kpis");
    if (!kpiWrap) return;
    clear(kpiWrap);
    asArray(DATA.heroKpis).forEach(function (kpi) {
      const card = el("article", "kpi-card");
      card.appendChild(el("span", "kpi-val", kpi.value));
      card.appendChild(el("span", "kpi-label", kpi.label));
      card.appendChild(el("span", "kpi-detail", kpi.detail));
      if (kpi.source) card.appendChild(el("span", "kpi-source", kpi.source));
      kpiWrap.appendChild(card);
    });
  }

  /* Render Overview */
  function renderOverview() {
    const stepsWrap = document.getElementById("overview-steps");
    if (stepsWrap) {
      clear(stepsWrap);
      asArray(DATA.overviewSteps).forEach(function (step) {
        const card = el("article", "step-card");
        card.appendChild(el("span", "step-num", step.num));
        card.appendChild(el("h3", "", step.title));
        if (step.subtitle) card.appendChild(el("p", "step-sub", step.subtitle));
        card.appendChild(el("p", "step-summary", step.summary));
        const tags = el("div", "tag-row");
        asArray(step.tags).forEach(function (t) {
          tags.appendChild(el("span", "tag-pill mono", t));
        });
        card.appendChild(tags);
        stepsWrap.appendChild(card);
      });
    }

    const statsWrap = document.getElementById("repo-stats");
    if (statsWrap) {
      clear(statsWrap);
      asArray(DATA.repoStats).forEach(function (st) {
        const tile = el("div", "stat-tile");
        tile.appendChild(el("span", "stat-tile-val", st.value));
        tile.appendChild(el("span", "stat-tile-lbl", st.label));
        if (st.detail) tile.appendChild(el("span", "stat-tile-det", st.detail));
        statsWrap.appendChild(tile);
      });
    }
  }

  /* Render Inventory + Search + Category Filter */
  function initInventory() {
    const catWrap = document.getElementById("inv-categories");
    const grid = document.getElementById("inv-grid");
    const countEl = document.getElementById("inv-count");
    const searchInput = document.getElementById("inv-search");
    if (!catWrap || !grid || !countEl || !searchInput) return;

    const categories = asArray(DATA.inventoryCategories);
    const items = asArray(DATA.inventoryItems);
    let activeCat = "all";
    let query = "";

    function renderCategories() {
      clear(catWrap);
      categories.forEach(function (cat) {
        const count =
          cat.id === "all"
            ? items.length
            : items.filter(function (i) {
                return i.category === cat.id;
              }).length;
        const btn = el("button", "filter-pill" + (cat.id === activeCat ? " is-active" : ""), cat.label + " (" + count + ")");
        btn.type = "button";
        btn.setAttribute("aria-pressed", cat.id === activeCat ? "true" : "false");
        btn.addEventListener("click", function () {
          activeCat = cat.id;
          renderCategories();
          renderGrid();
        });
        catWrap.appendChild(btn);
      });
    }

    function matchesQuery(item, q) {
      if (!q) return true;
      const haystack = [
        item.title,
        item.path,
        item.subcategory,
        item.summary,
        item.metric,
        asArray(item.tags).join(" ")
      ]
        .join(" ")
        .toLowerCase();
      return haystack.indexOf(q) !== -1;
    }

    function renderGrid() {
      const q = query.trim().toLowerCase();
      const filtered = items.filter(function (item) {
        const catOk = activeCat === "all" || item.category === activeCat;
        return catOk && matchesQuery(item, q);
      });

      countEl.textContent = "显示 " + filtered.length + " / " + items.length + " 项";
      clear(grid);

      if (!filtered.length) {
        grid.appendChild(el("div", "empty-box", "未找到匹配的盘点条目，请尝试清除搜索词或切换分类。"));
        return;
      }

      filtered.forEach(function (item) {
        const card = el("article", "inv-card");

        const top = el("div", "inv-card-top");
        top.appendChild(el("span", "inv-subcat", item.subcategory || item.category));
        if (item.metric) top.appendChild(el("span", "inv-metric", item.metric));
        card.appendChild(top);

        if ((item.previewType === "image" || item.previewType === "svg") && item.previewSrc) {
          const thumb = el("div", "inv-thumb" + (item.previewType === "svg" ? " is-svg" : ""));
          const img = document.createElement("img");
          img.src = item.previewSrc;
          img.alt = item.title || "资产缩略图";
          img.loading = "lazy";
          thumb.appendChild(img);
          card.appendChild(thumb);
        }

        card.appendChild(el("h3", "inv-title", item.title));
        card.appendChild(el("p", "inv-path", item.path));
        card.appendChild(el("p", "inv-summary", item.summary));

        const foot = el("div", "inv-card-foot");
        const tagsWrap = el("div", "tag-row");
        asArray(item.tags)
          .slice(0, 3)
          .forEach(function (t) {
            tagsWrap.appendChild(el("span", "tag-pill", t));
          });
        foot.appendChild(tagsWrap);

        if (item.previewType === "link" && item.previewSrc) {
          const linkBtn = el("a", "small-btn", "新标签页打开 ↗");
          linkBtn.href = item.previewSrc;
          linkBtn.target = "_blank";
          linkBtn.rel = "noopener";
          foot.appendChild(linkBtn);
        } else if ((item.previewType === "image" || item.previewType === "video" || item.previewType === "svg") && item.previewSrc) {
          const previewLabel = item.previewType === "video" ? "播放视频" : "预览检查";
          const btn = el("button", "small-btn", previewLabel);
          btn.type = "button";
          btn.addEventListener("click", function () {
            openLightbox({
              type: item.previewType,
              src: item.previewSrc,
              title: item.title,
              path: item.path,
              summary: item.summary
            });
          });
          foot.appendChild(btn);
        } else {
          const copyBtn = el("button", "small-btn", "复制路径");
          copyBtn.type = "button";
          copyBtn.addEventListener("click", function () {
            copyText(item.path, copyBtn);
          });
          foot.appendChild(copyBtn);
        }

        card.appendChild(foot);
        grid.appendChild(card);
      });
    }

    searchInput.addEventListener("input", function () {
      query = searchInput.value;
      renderGrid();
    });

    renderCategories();
    renderGrid();
  }

  /* Shared Split Comparison Slider Helper */
  function bindComparisonSlider(opts) {
    const pairs = asArray(opts.pairs);
    const tabsWrap = opts.tabsWrap;
    const stage = opts.stage;
    const leftImg = opts.leftImg;
    const rightImg = opts.rightImg;
    const leftLabel = opts.leftLabel;
    const rightLabel = opts.rightLabel;
    const captionEl = opts.captionEl;
    const rangeInput = opts.rangeInput;
    const pctEl = opts.pctEl;

    if (!stage || !rangeInput || !pairs.length) return;

    let activeIdx = 0;

    function setSplit(pct) {
      const clamped = Math.max(0, Math.min(100, Math.round(pct)));
      stage.style.setProperty("--split", clamped + "%");
      rangeInput.value = String(clamped);
      if (pctEl) pctEl.textContent = clamped + "%";
    }

    function applyPair(idx) {
      activeIdx = idx;
      const p = pairs[idx];
      if (!p) return;
      if (leftImg) {
        leftImg.src = p.leftSrc;
        leftImg.alt = p.leftLabel || "左侧图";
      }
      if (rightImg) {
        rightImg.src = p.rightSrc;
        rightImg.alt = p.rightLabel || "右侧图";
      }
      if (leftLabel) leftLabel.textContent = p.leftLabel || "Before";
      if (rightLabel) rightLabel.textContent = p.rightLabel || "After";
      if (captionEl) captionEl.textContent = p.caption || "";

      if (tabsWrap) {
        tabsWrap.querySelectorAll("button").forEach(function (btn, i) {
          const active = i === activeIdx;
          btn.classList.toggle("is-active", active);
          btn.setAttribute("aria-pressed", active ? "true" : "false");
        });
      }
    }

    if (tabsWrap) {
      clear(tabsWrap);
      pairs.forEach(function (pair, idx) {
        const btn = el("button", "tab-pill" + (idx === 0 ? " is-active" : ""), pair.label);
        btn.type = "button";
        btn.setAttribute("aria-pressed", idx === 0 ? "true" : "false");
        btn.addEventListener("click", function () {
          applyPair(idx);
        });
        tabsWrap.appendChild(btn);
      });
    }

    rangeInput.addEventListener("input", function () {
      setSplit(Number(rangeInput.value));
    });

    let dragging = false;
    function updateFromClientX(clientX) {
      const rect = stage.getBoundingClientRect();
      if (!rect.width) return;
      const pct = ((clientX - rect.left) / rect.width) * 100;
      setSplit(pct);
    }

    stage.addEventListener("pointerdown", function (ev) {
      dragging = true;
      stage.setPointerCapture(ev.pointerId);
      updateFromClientX(ev.clientX);
    });
    stage.addEventListener("pointermove", function (ev) {
      if (!dragging) return;
      updateFromClientX(ev.clientX);
    });
    stage.addEventListener("pointerup", function () {
      dragging = false;
    });
    stage.addEventListener("pointercancel", function () {
      dragging = false;
    });

    applyPair(0);
    setSplit(50);
  }

  /* Physics: Before/After Split Comparison Slider + Matrix + R6 & GripperMonitor */
  function initComparisonSlider() {
    bindComparisonSlider({
      pairs: DATA.comparisonPairs,
      tabsWrap: document.getElementById("compare-tabs"),
      stage: document.getElementById("compare-stage"),
      leftImg: document.getElementById("compare-left-img"),
      rightImg: document.getElementById("compare-right-img"),
      leftLabel: document.getElementById("compare-left-label"),
      rightLabel: document.getElementById("compare-right-label"),
      captionEl: document.getElementById("compare-caption"),
      rangeInput: document.getElementById("compare-range"),
      pctEl: document.getElementById("compare-pct")
    });
  }

  function initSensitivityMatrix() {
    const rows = asArray(DATA.sensitivityMatrix);
    const tbody = document.getElementById("sensitivity-tbody");
    const filterWrap = document.getElementById("matrix-filters");
    if (!tbody || !filterWrap) return;

    let currentFilter = "all";

    const passCount = rows.filter(function (r) {
      return r.status === "pass";
    }).length;
    const failCount = rows.filter(function (r) {
      return r.status === "fail";
    }).length;

    const btnAll = filterWrap.querySelector('[data-matrix-filter="all"]');
    const btnPass = filterWrap.querySelector('[data-matrix-filter="pass"]');
    const btnFail = filterWrap.querySelector('[data-matrix-filter="fail"]');
    if (btnAll) btnAll.textContent = "全部 (" + rows.length + ")";
    if (btnPass) btnPass.textContent = "通过 (" + passCount + ")";
    if (btnFail) btnFail.textContent = "暴露反例 (" + failCount + ")";

    function renderRows() {
      clear(tbody);
      const visible = rows.filter(function (r) {
        return currentFilter === "all" || r.status === currentFilter;
      });
      visible.forEach(function (row) {
        const tr = document.createElement("tr");

        const tdCond = document.createElement("td");
        tdCond.appendChild(el("div", "mono", row.id));
        tdCond.appendChild(el("strong", "", row.condition));
        tr.appendChild(tdCond);

        tr.appendChild(el("td", "mono", row.params));
        tr.appendChild(el("td", "", row.mujocoResult));
        tr.appendChild(el("td", "", row.isaacResult));

        const tdStatus = document.createElement("td");
        const isPass = row.status === "pass";
        const badge = el("span", "status-badge " + (isPass ? "is-ok" : "is-bad"), isPass ? "PASS" : "EXPOSED FAIL");
        tdStatus.appendChild(badge);
        tr.appendChild(tdStatus);

        tr.appendChild(el("td", "", row.note));
        tbody.appendChild(tr);
      });
    }

    filterWrap.addEventListener("click", function (ev) {
      const btn = ev.target.closest("button[data-matrix-filter]");
      if (!btn) return;
      currentFilter = btn.getAttribute("data-matrix-filter") || "all";
      filterWrap.querySelectorAll("button").forEach(function (b) {
        const active = b === btn;
        b.classList.toggle("is-active", active);
        b.setAttribute("aria-pressed", active ? "true" : "false");
      });
      renderRows();
    });

    renderRows();
  }

  function renderBowlAndGripper() {
    const facts = DATA.bowlAndGripperFacts || {};

    const bowlWrap = document.getElementById("bowl-stats");
    if (bowlWrap) {
      clear(bowlWrap);
      asArray(facts.bowlStats).forEach(function (item) {
        const box = el("div", "mini-stat");
        box.appendChild(el("span", "mini-stat-val", item.value));
        box.appendChild(el("span", "mini-stat-lbl", item.label));
        if (item.detail) box.appendChild(el("span", "mini-stat-det", item.detail));
        bowlWrap.appendChild(box);
      });
    }

    const fsmWrap = document.getElementById("gripper-states");
    if (fsmWrap) {
      clear(fsmWrap);
      asArray(facts.gripperStates).forEach(function (st) {
        const node = el("div", "fsm-node" + (st.code === "BLOCKED" ? " is-blocked" : ""));
        node.appendChild(el("span", "fsm-code", st.code));
        node.appendChild(el("span", "fsm-name", st.name));
        node.appendChild(el("span", "fsm-desc", st.desc));
        fsmWrap.appendChild(node);
      });
    }

    const gStatsWrap = document.getElementById("gripper-stats");
    if (gStatsWrap) {
      clear(gStatsWrap);
      asArray(facts.gripperStats).forEach(function (item) {
        const box = el("div", "mini-stat");
        box.appendChild(el("span", "mini-stat-val", item.value));
        box.appendChild(el("span", "mini-stat-lbl", item.label));
        if (item.detail) box.appendChild(el("span", "mini-stat-det", item.detail));
        gStatsWrap.appendChild(box);
      });
    }
  }

  /* Agent & Defect Bar Charts (Inline SVG) */
  function estimateSvgTextWidth(str, cjkUnit, asciiUnit) {
    const text = String(str || "");
    let total = 0;
    for (let i = 0; i < text.length; i++) {
      total += text.charCodeAt(i) > 127 ? cjkUnit : asciiUnit;
    }
    return total;
  }

  function buildBarChartSvg(chart) {
    const SVG_NS = "http://www.w3.org/2000/svg";
    const bars = asArray(chart.bars);
    const maxVal = Math.max.apply(
      null,
      bars.map(function (b) {
        return Number(b.value) || 0;
      }).concat([1])
    );

    let maxEstLabelWidth = 0;
    let maxEstDisplayWidth = 0;
    bars.forEach(function (b) {
      const lw = estimateSvgTextWidth(b.label || "", 12.5, 7.2);
      const dw = estimateSvgTextWidth(b.display || String(b.value || ""), 11.5, 7.4);
      if (lw > maxEstLabelWidth) maxEstLabelWidth = lw;
      if (dw > maxEstDisplayWidth) maxEstDisplayWidth = dw;
    });

    const width = 480;
    const rowH = 42;
    const topPad = 8;
    const height = topPad + bars.length * rowH + 6;
    const labelW = Math.max(136, Math.min(220, Math.ceil(maxEstLabelWidth + 18)));
    const rightPad = Math.max(76, Math.min(130, Math.ceil(maxEstDisplayWidth + 14)));
    const barMaxW = Math.max(120, width - labelW - rightPad);

    const svg = document.createElementNS(SVG_NS, "svg");
    svg.setAttribute("viewBox", "0 0 " + width + " " + height);
    svg.setAttribute("class", "chart-svg");
    svg.setAttribute("role", "img");
    svg.setAttribute("aria-label", chart.title || "柱状图");

    bars.forEach(function (bar, idx) {
      const y = topPad + idx * rowH;
      const ratio = Math.max(0.03, (Number(bar.value) || 0) / maxVal);
      const bw = Math.round(barMaxW * ratio);

      const lbl = document.createElementNS(SVG_NS, "text");
      lbl.setAttribute("x", "0");
      lbl.setAttribute("y", String(y + 19));
      lbl.setAttribute("fill", bar.highlight ? "#f3f2ee" : "#a09e97");
      lbl.setAttribute("font-size", "11.5");
      lbl.setAttribute("font-family", "inherit");
      lbl.textContent = bar.label || "";
      svg.appendChild(lbl);

      const track = document.createElementNS(SVG_NS, "rect");
      track.setAttribute("x", String(labelW));
      track.setAttribute("y", String(y + 6));
      track.setAttribute("width", String(barMaxW));
      track.setAttribute("height", "18");
      track.setAttribute("rx", "5");
      track.setAttribute("fill", "#15171a");
      track.setAttribute("stroke", "#2a2d34");
      svg.appendChild(track);

      const rect = document.createElementNS(SVG_NS, "rect");
      rect.setAttribute("x", String(labelW));
      rect.setAttribute("y", String(y + 6));
      rect.setAttribute("width", String(bw));
      rect.setAttribute("height", "18");
      rect.setAttribute("rx", "5");
      rect.setAttribute("fill", bar.highlight ? "#f3f2ee" : "#494c54");
      svg.appendChild(rect);

      const valText = document.createElementNS(SVG_NS, "text");
      valText.setAttribute("x", String(width));
      valText.setAttribute("y", String(y + 19));
      valText.setAttribute("text-anchor", "end");
      valText.setAttribute("fill", bar.highlight ? "#f3f2ee" : "#a09e97");
      valText.setAttribute("font-size", "11.5");
      valText.setAttribute("font-weight", bar.highlight ? "700" : "500");
      valText.setAttribute("font-family", "JetBrains Mono, Consolas, monospace");
      valText.textContent = bar.display || String(bar.value || "");
      svg.appendChild(valText);
    });

    return svg;
  }

  function renderAgentAndHighlights() {
    const chartsWrap = document.getElementById("bar-charts");
    if (chartsWrap) {
      clear(chartsWrap);
      asArray(DATA.barCharts).forEach(function (chart) {
        const card = el("article", "chart-card");
        const head = el("div", "chart-head");
        const titles = el("div");
        titles.appendChild(el("h3", "chart-title", chart.title));
        if (chart.subtitle) titles.appendChild(el("p", "chart-sub", chart.subtitle));
        head.appendChild(titles);
        if (chart.improvement) head.appendChild(el("span", "chart-imp", chart.improvement));
        card.appendChild(head);
        card.appendChild(buildBarChartSvg(chart));
        chartsWrap.appendChild(card);
      });
    }

    const hl = DATA.vlaAndAnomalyHighlights || {};

    function fillMiniStats(containerId, arr) {
      const wrap = document.getElementById(containerId);
      if (!wrap) return;
      clear(wrap);
      asArray(arr).forEach(function (item) {
        const box = el("div", "mini-stat");
        box.appendChild(el("span", "mini-stat-val", item.value));
        box.appendChild(el("span", "mini-stat-lbl", item.label));
        if (item.detail) box.appendChild(el("span", "mini-stat-det", item.detail));
        wrap.appendChild(box);
      });
    }

    fillMiniStats("patchcore-metrics", hl.patchcoreMetrics);
    fillMiniStats("handeye-metrics", hl.handeyeMetrics);
    fillMiniStats("pilot-stats", hl.pilotStats);

    const dmImg = document.getElementById("decision-map-img");
    const dmBtn = document.getElementById("decision-map-btn");
    if (dmImg && hl.decisionMapSrc) dmImg.src = hl.decisionMapSrc;
    if (dmBtn) {
      dmBtn.addEventListener("click", function () {
        openLightbox({
          type: "image",
          src: (dmImg && dmImg.getAttribute("src")) || hl.decisionMapSrc,
          title: "ScanZone & PatchCore 决策分布图",
          path: hl.decisionMapSrc || "results/scan-zone/decision_map.png",
          summary: "展示扫码区域判定与腕部异常检测响应边界。"
        });
      });
    }

    const heImg = document.getElementById("handeye-img");
    const heBtn = document.getElementById("handeye-btn");
    if (heImg && hl.handeyeImgSrc) heImg.src = hl.handeyeImgSrc;
    if (heBtn) {
      heBtn.addEventListener("click", function () {
        openLightbox({
          type: "image",
          src: (heImg && heImg.getAttribute("src")) || hl.handeyeImgSrc,
          title: "多姿态手眼标定验证采样",
          path: hl.handeyeImgSrc || "results/handeye-sim/poses40/images/poses-seed900001.jpg",
          summary: "6-seed 手眼标定误差稳定在 0.9–2.1 mm / 0.08–0.25°。"
        });
      });
    }
  }

  /* Simulation Gallery & Pilot Visual */
  function renderSimulation() {
    const galleryWrap = document.getElementById("gallery-renders");
    if (galleryWrap) {
      clear(galleryWrap);
      asArray(DATA.galleryRenders).forEach(function (item) {
        const card = el("article", "gallery-card");
        const btn = el("button", "img-zoom-btn");
        btn.type = "button";
        btn.setAttribute("aria-label", "放大查看 " + (item.title || ""));
        const img = document.createElement("img");
        img.src = item.src;
        img.alt = item.title || "仿真渲染";
        img.loading = "lazy";
        btn.appendChild(img);
        btn.addEventListener("click", function () {
          openLightbox({
            type: "image",
            src: item.src,
            title: item.title,
            path: item.src,
            summary: item.caption
          });
        });
        card.appendChild(btn);
        card.appendChild(el("h3", "", item.title));
        card.appendChild(el("p", "", item.caption));
        galleryWrap.appendChild(card);
      });
    }

    const hl = DATA.vlaAndAnomalyHighlights || {};
    const d415Img = document.getElementById("d415-keyframes-img");
    const d415Btn = document.getElementById("d415-keyframes-btn");
    if (d415Img && hl.stage2D415KeyframesSrc) d415Img.src = hl.stage2D415KeyframesSrc;
    if (d415Btn) {
      d415Btn.addEventListener("click", function () {
        openLightbox({
          type: "image",
          src: (d415Img && d415Img.getAttribute("src")) || hl.stage2D415KeyframesSrc,
          title: "Stage 2 D415 相机坐标系关键帧序列",
          path: hl.stage2D415KeyframesSrc || "results/verification-physics-v2/stage2_d415_v2/stage2_keyframes.png",
          summary: "v2-audited 571 frames SUCCESS；D415 相机坐标系裁剪无效像素降至 1.89%。"
        });
      });
    }
  }

  /* Replay Video Evidence Player */
  function initReplayPlayer() {
    const clips = asArray(DATA.replayClips);
    const groupWrap = document.getElementById("replay-group-filters");
    const listWrap = document.getElementById("replay-clip-list");
    const videoEl = document.getElementById("replay-video");
    const titleEl = document.getElementById("replay-title");
    const badgeEl = document.getElementById("replay-badge");
    const summaryEl = document.getElementById("replay-summary");
    const metricsEl = document.getElementById("replay-metrics");
    const sourceEl = document.getElementById("replay-source");

    if (!listWrap || !videoEl || !clips.length) return;

    let activeGroup = "all";
    let activeClipId = clips[0].id;

    function selectClip(clip) {
      if (!clip) return;
      activeClipId = clip.id;

      videoEl.pause();
      if (clip.poster) {
        videoEl.setAttribute("poster", clip.poster);
      } else {
        videoEl.removeAttribute("poster");
      }
      videoEl.src = clip.src;
      videoEl.load();

      if (titleEl) titleEl.textContent = clip.label;
      if (badgeEl) {
        badgeEl.textContent = clip.badge || "CLIP";
        badgeEl.className = "status-badge";
        if (clip.badgeTone === "ok") badgeEl.classList.add("is-ok");
        else if (clip.badgeTone === "warn") badgeEl.classList.add("is-warn");
        else if (clip.badgeTone === "bad") badgeEl.classList.add("is-bad");
      }
      if (summaryEl) summaryEl.textContent = clip.summary || "";
      if (sourceEl) {
        sourceEl.textContent = "视频: " + clip.src + (clip.sourceDoc ? "  |  文档: " + clip.sourceDoc : "");
      }

      if (metricsEl) {
        clear(metricsEl);
        asArray(clip.metrics).forEach(function (m) {
          const box = el("div", "replay-metric-box");
          box.appendChild(el("span", "replay-metric-k", m.k));
          box.appendChild(el("span", "replay-metric-v", m.v));
          metricsEl.appendChild(box);
        });
      }

      renderList();
    }

    function renderList() {
      clear(listWrap);
      const visible = clips.filter(function (c) {
        return activeGroup === "all" || c.group === activeGroup;
      });
      visible.forEach(function (clip) {
        const active = clip.id === activeClipId;
        const btn = el("button", "replay-item" + (active ? " is-active" : ""));
        btn.type = "button";
        btn.setAttribute("role", "option");
        btn.setAttribute("aria-selected", active ? "true" : "false");

        const top = el("div", "replay-item-top");
        top.appendChild(el("span", "replay-item-title", clip.label));
        if (clip.badge) {
          const b = el("span", "status-badge", clip.badge);
          if (clip.badgeTone === "ok") b.classList.add("is-ok");
          else if (clip.badgeTone === "warn") b.classList.add("is-warn");
          else if (clip.badgeTone === "bad") b.classList.add("is-bad");
          top.appendChild(b);
        }
        btn.appendChild(top);
        btn.appendChild(el("span", "replay-item-sub", clip.summary || clip.src));
        btn.addEventListener("click", function () {
          selectClip(clip);
        });
        listWrap.appendChild(btn);
      });
    }

    if (groupWrap) {
      groupWrap.addEventListener("click", function (ev) {
        const btn = ev.target.closest("button[data-replay-group]");
        if (!btn) return;
        activeGroup = btn.getAttribute("data-replay-group") || "all";
        groupWrap.querySelectorAll("button").forEach(function (b) {
          const active = b === btn;
          b.classList.toggle("is-active", active);
          b.setAttribute("aria-pressed", active ? "true" : "false");
        });
        const firstInGroup = clips.find(function (c) {
          return activeGroup === "all" || c.group === activeGroup;
        });
        if (firstInGroup && !clips.some(function (c) {
          return c.id === activeClipId && (activeGroup === "all" || c.group === activeGroup);
        })) {
          selectClip(firstInGroup);
        } else {
          renderList();
        }
      });
    }

    selectClip(clips[0]);
  }

  /* Architecture SVG Switcher (Warm-Paper Stage) */
  function initArchitectureSwitcher() {
    const diagrams = asArray(DATA.architectureDiagrams);
    const tabsWrap = document.getElementById("arch-tabs");
    const descEl = document.getElementById("arch-desc");
    const imgEl = document.getElementById("arch-svg-img");
    const rawLink = document.getElementById("arch-raw-link");
    const zoomBtn = document.getElementById("arch-zoom-btn");

    if (!tabsWrap || !imgEl || !diagrams.length) return;

    let activeIdx = 0;

    function selectDiagram(idx) {
      activeIdx = idx;
      const d = diagrams[idx];
      if (!d) return;
      imgEl.src = d.src;
      imgEl.alt = d.label || "架构图";
      if (descEl) descEl.textContent = d.description || "";
      if (rawLink) rawLink.href = d.src;

      tabsWrap.querySelectorAll("button").forEach(function (b, i) {
        const active = i === activeIdx;
        b.classList.toggle("is-active", active);
        b.setAttribute("aria-pressed", active ? "true" : "false");
      });
    }

    clear(tabsWrap);
    diagrams.forEach(function (d, idx) {
      const btn = el("button", "tab-pill" + (idx === 0 ? " is-active" : ""), d.label);
      btn.type = "button";
      btn.setAttribute("aria-pressed", idx === 0 ? "true" : "false");
      btn.addEventListener("click", function () {
        selectDiagram(idx);
      });
      tabsWrap.appendChild(btn);
    });

    if (zoomBtn) {
      zoomBtn.addEventListener("click", function () {
        const d = diagrams[activeIdx] || {};
        openLightbox({
          type: "svg",
          src: d.src,
          title: d.label,
          path: d.src,
          summary: d.description
        });
      });
    }

    selectDiagram(0);
  }

  /* Copyable CLI Commands */
  function renderCommands() {
    const grid = document.getElementById("commands-grid");
    if (!grid) return;
    clear(grid);
    asArray(DATA.commands).forEach(function (item) {
      const card = el("article", "cmd-card");
      const head = el("div", "cmd-head");
      head.appendChild(el("span", "cmd-label", item.label));
      const copyBtn = el("button", "small-btn", "复制命令");
      copyBtn.type = "button";
      copyBtn.addEventListener("click", function () {
        copyText(item.cmd, copyBtn);
      });
      head.appendChild(copyBtn);
      card.appendChild(head);

      const pre = el("pre", "cmd-code", item.cmd);
      card.appendChild(pre);
      if (item.note) card.appendChild(el("p", "cmd-note", item.note));
      grid.appendChild(card);
    });
  }

  /* Homepage Physics Simulation Section (#physics-sim) */
  function renderPhysicsSim() {
    const sec = document.getElementById("physics-sim");
    const ps = DATA.physicsSim;
    if (!sec || !ps) return;

    /* Sub-block A: Dual-Engine Platform Cards & Comparison Table */
    const platWrap = document.getElementById("sim-platform-cards");
    if (platWrap) {
      clear(platWrap);
      asArray(ps.platforms).forEach(function (plat) {
        const card = el("article", "panel sim-platform-card");
        const head = el("div", "panel-head-inline");
        head.appendChild(el("h3", "subhead", plat.name));
        if (plat.badge) head.appendChild(el("span", "mono tag-pill", plat.badge));
        card.appendChild(head);

        if (plat.role) card.appendChild(el("p", "sim-role", plat.role));
        if (plat.summary) card.appendChild(el("p", "muted-note", plat.summary));
        if (plat.versionNote) card.appendChild(el("p", "version-note", plat.versionNote));

        const metrics = el("div", "mini-stat-grid");
        asArray(plat.metrics).forEach(function (m) {
          const box = el("div", "mini-stat");
          box.appendChild(el("span", "mini-stat-val", m.v));
          box.appendChild(el("span", "mini-stat-lbl", m.k));
          metrics.appendChild(box);
        });
        card.appendChild(metrics);

        const list = el("ul", "sim-strength-list");
        asArray(plat.strengths).forEach(function (s) {
          list.appendChild(el("li", "", s));
        });
        card.appendChild(list);

        platWrap.appendChild(card);
      });
    }

    const cmpBody = document.getElementById("sim-comparison-tbody");
    if (cmpBody) {
      clear(cmpBody);
      asArray(ps.comparisonRows).forEach(function (row) {
        const tr = document.createElement("tr");
        const th = document.createElement("th");
        th.scope = "row";
        th.textContent = row.dim || "";
        tr.appendChild(th);
        tr.appendChild(el("td", "", row.mujoco));
        tr.appendChild(el("td", "", row.isaac));
        cmpBody.appendChild(tr);
      });
    }

    /* Sub-block B: Concave Bowl Collision Engineering Story */
    const bowl = ps.bowlStory || {};
    const bowlLead = document.getElementById("sim-bowl-lead");
    if (bowlLead && bowl.lead) bowlLead.textContent = bowl.lead;

    const storyWrap = document.getElementById("sim-bowl-story-grid");
    if (storyWrap) {
      clear(storyWrap);
      const stages = [
        { code: "01 · 单凸包陷阱", tone: "is-bad", title: bowl.problemTitle, points: bowl.problemPoints },
        { code: "02 · 早期近似 R0", tone: "is-warn", title: bowl.r0Title, points: bowl.r0Points },
        { code: "03 · 采纳方案 R6", tone: "is-ok", title: bowl.r6Title, points: bowl.r6Points }
      ];
      stages.forEach(function (st) {
        const card = el("article", "panel sim-story-card");
        const head = el("div", "panel-head-inline");
        head.appendChild(el("span", "status-badge " + st.tone, st.code));
        card.appendChild(head);
        if (st.title) card.appendChild(el("h4", "sim-story-title", st.title));
        const ul = el("ul", "sim-story-points");
        asArray(st.points).forEach(function (pt) {
          ul.appendChild(el("li", "", pt));
        });
        card.appendChild(ul);
        storyWrap.appendChild(card);
      });
    }

    const gateWrap = document.getElementById("sim-bowl-gates");
    if (gateWrap) {
      clear(gateWrap);
      asArray(bowl.gateHighlights).forEach(function (g) {
        const tile = el("div", "stat-tile");
        tile.appendChild(el("span", "stat-tile-val", g.v));
        tile.appendChild(el("span", "stat-tile-lbl", g.k));
        gateWrap.appendChild(tile);
      });
    }

    const closeupsWrap = document.getElementById("sim-bowl-closeups");
    if (closeupsWrap) {
      clear(closeupsWrap);
      asArray(bowl.closeups).forEach(function (c) {
        const card = el("article", "panel sim-closeup-card");
        const head = el("div", "panel-head-inline");
        const toneClass =
          c.badgeTone === "ok"
            ? "is-ok"
            : c.badgeTone === "warn"
              ? "is-warn"
              : c.badgeTone === "bad"
                ? "is-bad"
                : "is-info";
        head.appendChild(el("span", "status-badge " + toneClass, c.tag || c.id));
        card.appendChild(head);

        const btn = el("button", "img-zoom-btn sim-closeup-zoom");
        btn.type = "button";
        btn.setAttribute("aria-label", "放大查看 " + (c.title || ""));
        const img = document.createElement("img");
        img.src = c.src;
        img.alt = c.title || "碗碰撞体特写";
        img.loading = "lazy";
        btn.appendChild(img);
        btn.addEventListener("click", function () {
          openLightbox({
            type: "image",
            src: c.src,
            title: c.title,
            path: c.src,
            summary: c.caption
          });
        });
        card.appendChild(btn);

        card.appendChild(el("h4", "sim-closeup-title", c.title));
        card.appendChild(el("p", "muted-note", c.caption));
        closeupsWrap.appendChild(card);
      });
    }

    /* Sub-block C: 2x2 Render Matrix + 4-Pair Interactive Wipe Slider */
    const rm = ps.renderMatrix || {};
    const rmCap = document.getElementById("sim-render-caption");
    if (rmCap && rm.caption) rmCap.textContent = rm.caption;

    const rmGrid = document.getElementById("sim-render-grid");
    if (rmGrid) {
      clear(rmGrid);
      asArray(rm.cells).forEach(function (cell) {
        const card = el("article", "panel sim-matrix-card");
        const top = el("div", "inv-card-top");
        top.appendChild(el("span", "inv-subcat", cell.engine));
        top.appendChild(el("span", "inv-metric", cell.mode));
        card.appendChild(top);

        const btn = el("button", "img-zoom-btn sim-matrix-zoom");
        btn.type = "button";
        btn.setAttribute("aria-label", "放大查看 " + (cell.title || ""));
        const img = document.createElement("img");
        img.src = cell.src;
        img.alt = cell.title || "引擎对照渲染";
        img.loading = "lazy";
        btn.appendChild(img);
        btn.addEventListener("click", function () {
          openLightbox({
            type: "image",
            src: cell.src,
            title: cell.title,
            path: cell.src,
            summary: cell.note
          });
        });
        card.appendChild(btn);

        card.appendChild(el("h4", "sim-matrix-title", cell.title));
        card.appendChild(el("p", "muted-note", cell.note));
        rmGrid.appendChild(card);
      });
    }

    bindComparisonSlider({
      pairs: rm.sliderPairs,
      tabsWrap: document.getElementById("sim-compare-tabs"),
      stage: document.getElementById("sim-compare-stage"),
      leftImg: document.getElementById("sim-compare-left-img"),
      rightImg: document.getElementById("sim-compare-right-img"),
      leftLabel: document.getElementById("sim-compare-left-label"),
      rightLabel: document.getElementById("sim-compare-right-label"),
      captionEl: document.getElementById("sim-compare-caption"),
      rangeInput: document.getElementById("sim-compare-range"),
      pctEl: document.getElementById("sim-compare-pct")
    });

    /* Sub-block D: Curated Simulation Assets */
    const assetsGrid = document.getElementById("sim-featured-assets");
    if (assetsGrid) {
      clear(assetsGrid);
      asArray(ps.featuredAssets).forEach(function (item) {
        const card = el("article", "inv-card");

        const top = el("div", "inv-card-top");
        top.appendChild(el("span", "inv-subcat", item.category || "仿真资产"));
        if (item.metric) top.appendChild(el("span", "inv-metric", item.metric));
        card.appendChild(top);

        if (item.src) {
          const btn = el("button", "img-zoom-btn sim-asset-thumb");
          btn.type = "button";
          btn.setAttribute("aria-label", "放大查看 " + (item.title || ""));
          const img = document.createElement("img");
          img.src = item.src;
          img.alt = item.title || "仿真资产预览";
          img.loading = "lazy";
          btn.appendChild(img);
          btn.addEventListener("click", function () {
            openLightbox({
              type: "image",
              src: item.src,
              title: item.title,
              path: item.path || item.src,
              summary: item.summary
            });
          });
          card.appendChild(btn);
        }

        card.appendChild(el("h4", "inv-title", item.title));
        card.appendChild(el("p", "inv-path", item.path));
        card.appendChild(el("p", "inv-summary", item.summary));

        const foot = el("div", "inv-card-foot");
        const zoomBtn = el("button", "small-btn", "放大查看");
        zoomBtn.type = "button";
        zoomBtn.addEventListener("click", function () {
          openLightbox({
            type: "image",
            src: item.src,
            title: item.title,
            path: item.path || item.src,
            summary: item.summary
          });
        });
        foot.appendChild(zoomBtn);

        const rawLink = item.linkHash || "#inventory";
        const invHref = rawLink.indexOf("inventory.html") === 0 ? rawLink : "inventory.html" + rawLink;
        const invLink = el("a", "small-btn", "台账详情 ↗");
        invLink.href = invHref;
        foot.appendChild(invLink);

        card.appendChild(foot);
        assetsGrid.appendChild(card);
      });
    }
  }

  /* Interactive Top-Down Orbit Kinematics Simulator (#orbit-sim) */
  function initOrbitKinematicsSim(orbitSim) {
    const svg = document.getElementById("orbit-svg");
    const modeTabs = document.getElementById("orbit-mode-tabs");
    const phiRange = document.getElementById("orbit-phi-range");
    const phiValEl = document.getElementById("orbit-phi-val");
    const playBtn = document.getElementById("orbit-play-btn");
    const telWrap = document.getElementById("orbit-telemetry");
    const noteEl = document.getElementById("orbit-mode-note");
    const modes = asArray(orbitSim && orbitSim.modes);

    if (!svg || !phiRange || !modes.length) return;

    const SVG_NS = "http://www.w3.org/2000/svg";
    const mountMm = Number(orbitSim.mountMm) || 57;
    let activeModeIdx = 0;
    let phiDeg = Number(phiRange.value) || 35;

    const reduceMotion = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    let isPlaying = false;
    let rafId = null;
    let lastTs = 0;

    function svgEl(tag, attrs) {
      const node = document.createElementNS(SVG_NS, tag);
      if (attrs) {
        Object.keys(attrs).forEach(function (k) {
          node.setAttribute(k, String(attrs[k]));
        });
      }
      return node;
    }

    function computePoint(mode, deg) {
      const rad = (deg * Math.PI) / 180;
      const hu = Number(mode.halfUMm) || 15.9;
      const hv = Number(mode.halfVMm) || 15.9;
      const st = Number(mode.standoffMm) || Number(orbitSim.standoffMm) || 35;
      const camX = (hu + st) * Math.cos(rad);
      const camY = (hv + st) * Math.sin(rad);
      const rCam = Math.hypot(camX, camY) || 1;
      const ux = camX / rCam;
      const uy = camY / rCam;
      const jawX = camX - mountMm * ux;
      const jawY = camY - mountMm * uy;
      const ecc = Math.hypot(jawX, jawY);
      const dx = Math.max(0, Math.abs(camX) - hu);
      const dy = Math.max(0, Math.abs(camY) - hv);
      const surfDist = Math.hypot(dx, dy);
      return { hu: hu, hv: hv, camX: camX, camY: camY, jawX: jawX, jawY: jawY, ecc: ecc, surfDist: surfDist };
    }

    /* Static & dynamic layers inside #orbit-svg */
    clear(svg);
    const staticGroup = svgEl("g");
    const dynamicGroup = svgEl("g");
    svg.appendChild(staticGroup);
    svg.appendChild(dynamicGroup);

    const fovPoly = svgEl("polygon", {
      fill: "rgba(69, 196, 214, 0.14)",
      stroke: "rgba(69, 196, 214, 0.45)",
      "stroke-width": "0.9"
    });
    const strutLine = svgEl("line", {
      stroke: "#e6a23c",
      "stroke-width": "2.2",
      "stroke-linecap": "round"
    });
    const jawDot = svgEl("circle", { r: "4.2", fill: "#e6a23c", stroke: "#0f1012", "stroke-width": "1.2" });
    const camDot = svgEl("circle", { r: "4.6", fill: "#45c4d6", stroke: "#0f1012", "stroke-width": "1.2" });
    const strutLabel = svgEl("text", {
      fill: "#e6a23c",
      "font-size": "7.2",
      "font-family": "JetBrains Mono, Consolas, monospace",
      "text-anchor": "middle"
    });
    strutLabel.textContent = mountMm + " mm";

    dynamicGroup.appendChild(fovPoly);
    dynamicGroup.appendChild(strutLine);
    dynamicGroup.appendChild(jawDot);
    dynamicGroup.appendChild(camDot);
    dynamicGroup.appendChild(strutLabel);

    /* Telemetry DOM boxes updated in place */
    const telFields = [
      { key: "phi", label: "方位角 φ" },
      { key: "cam", label: "腕部相机 (X, Y)" },
      { key: "jaw", label: "夹爪旋转轴 (X, Y)" },
      { key: "ecc", label: "旋转轴偏心距 ||jaw||" },
      { key: "dist", label: "相机距砖面最近距离" }
    ];
    const telValNodes = {};
    if (telWrap) {
      clear(telWrap);
      telFields.forEach(function (f) {
        const box = el("div", "mini-stat");
        const valNode = el("span", "mini-stat-val mono", "--");
        box.appendChild(valNode);
        box.appendChild(el("span", "mini-stat-lbl", f.label));
        telWrap.appendChild(box);
        telValNodes[f.key] = valNode;
      });
    }

    function drawStaticGeometry(mode) {
      clear(staticGroup);

      /* Subtle coordinate crosshairs */
      staticGroup.appendChild(svgEl("line", { x1: -108, y1: 0, x2: 108, y2: 0, stroke: "#2a2d34", "stroke-width": "0.8" }));
      staticGroup.appendChild(svgEl("line", { x1: 0, y1: -88, x2: 0, y2: 88, stroke: "#2a2d34", "stroke-width": "0.8" }));

      const xLbl = svgEl("text", { x: 104, y: -4, fill: "#706e68", "font-size": "6.5", "text-anchor": "end", "font-family": "JetBrains Mono, Consolas, monospace" });
      xLbl.textContent = "+X (mm)";
      staticGroup.appendChild(xLbl);

      const yLbl = svgEl("text", { x: 4, y: -81, fill: "#706e68", "font-size": "6.5", "font-family": "JetBrains Mono, Consolas, monospace" });
      yLbl.textContent = "+Y";
      staticGroup.appendChild(yLbl);

      /* Brick rectangle */
      const hu = Number(mode.halfUMm) || 15.9;
      const hv = Number(mode.halfVMm) || 15.9;
      staticGroup.appendChild(
        svgEl("rect", {
          x: -hu,
          y: -hv,
          width: hu * 2,
          height: hv * 2,
          rx: 2,
          fill: "rgba(230, 126, 34, 0.22)",
          stroke: "#e67e22",
          "stroke-width": "1.4"
        })
      );

      /* Sample 72 points for outer cyan camera ellipse & inner amber jaw curve */
      const camPts = [];
      const jawPts = [];
      let maxEcc = 0;
      for (let d = 0; d < 360; d += 5) {
        const pt = computePoint(mode, d);
        camPts.push(pt.camX.toFixed(2) + "," + (-pt.camY).toFixed(2));
        jawPts.push(pt.jawX.toFixed(2) + "," + (-pt.jawY).toFixed(2));
        if (pt.ecc > maxEcc) maxEcc = pt.ecc;
      }

      staticGroup.appendChild(
        svgEl("polygon", {
          points: camPts.join(" "),
          fill: "none",
          stroke: "#45c4d6",
          "stroke-width": "1.3",
          "stroke-dasharray": "4 3"
        })
      );

      if (maxEcc < 0.6) {
        staticGroup.appendChild(
          svgEl("circle", {
            cx: 0,
            cy: 0,
            r: 5.8,
            fill: "none",
            stroke: "#e6a23c",
            "stroke-width": "1.4"
          })
        );
      } else {
        staticGroup.appendChild(
          svgEl("polygon", {
            points: jawPts.join(" "),
            fill: "none",
            stroke: "#e6a23c",
            "stroke-width": "1.4"
          })
        );
      }

      if (noteEl) noteEl.textContent = mode.note || "";
    }

    function updateDynamic(deg) {
      phiDeg = ((deg % 360) + 360) % 360;
      const mode = modes[activeModeIdx];
      const pt = computePoint(mode, phiDeg);

      const camSx = pt.camX;
      const camSy = -pt.camY;
      const jawSx = pt.jawX;
      const jawSy = -pt.jawY;

      strutLine.setAttribute("x1", jawSx.toFixed(2));
      strutLine.setAttribute("y1", jawSy.toFixed(2));
      strutLine.setAttribute("x2", camSx.toFixed(2));
      strutLine.setAttribute("y2", camSy.toFixed(2));

      jawDot.setAttribute("cx", jawSx.toFixed(2));
      jawDot.setAttribute("cy", jawSy.toFixed(2));
      camDot.setAttribute("cx", camSx.toFixed(2));
      camDot.setAttribute("cy", camSy.toFixed(2));

      const midX = (jawSx + camSx) / 2;
      const midY = (jawSy + camSy) / 2 - 5;
      strutLabel.setAttribute("x", midX.toFixed(2));
      strutLabel.setAttribute("y", midY.toFixed(2));

      /* Inward FOV cone from camera toward origin */
      const toOrigX = -camSx;
      const toOrigY = -camSy;
      const len = Math.hypot(toOrigX, toOrigY) || 1;
      const dirX = toOrigX / len;
      const dirY = toOrigY / len;
      const perpX = -dirY;
      const perpY = dirX;
      const coneLen = Math.min(28, len * 0.52);
      const coneHalfW = coneLen * 0.38;
      const c1x = camSx + dirX * coneLen + perpX * coneHalfW;
      const c1y = camSy + dirY * coneLen + perpY * coneHalfW;
      const c2x = camSx + dirX * coneLen - perpX * coneHalfW;
      const c2y = camSy + dirY * coneLen - perpY * coneHalfW;
      fovPoly.setAttribute(
        "points",
        camSx.toFixed(1) + "," + camSy.toFixed(1) + " " + c1x.toFixed(1) + "," + c1y.toFixed(1) + " " + c2x.toFixed(1) + "," + c2y.toFixed(1)
      );

      phiRange.value = String(Math.round(phiDeg));
      if (phiValEl) phiValEl.textContent = Math.round(phiDeg) + "°";

      if (telValNodes.phi) telValNodes.phi.textContent = Math.round(phiDeg) + "°";
      if (telValNodes.cam) telValNodes.cam.textContent = pt.camX.toFixed(1) + ", " + pt.camY.toFixed(1) + " mm";
      if (telValNodes.jaw) telValNodes.jaw.textContent = pt.jawX.toFixed(1) + ", " + pt.jawY.toFixed(1) + " mm";
      if (telValNodes.ecc) telValNodes.ecc.textContent = pt.ecc.toFixed(1) + " mm";
      if (telValNodes.dist) telValNodes.dist.textContent = pt.surfDist.toFixed(1) + " mm";
    }

    function stopAnim() {
      isPlaying = false;
      if (rafId) cancelAnimationFrame(rafId);
      rafId = null;
      if (playBtn) {
        playBtn.textContent = "自动播放";
        playBtn.setAttribute("aria-pressed", "false");
      }
    }

    function tick(ts) {
      if (!isPlaying) return;
      if (!lastTs) lastTs = ts;
      const dt = Math.min(0.1, (ts - lastTs) / 1000);
      lastTs = ts;
      updateDynamic(phiDeg + dt * 38);
      rafId = requestAnimationFrame(tick);
    }

    function startAnim() {
      if (isPlaying) return;
      isPlaying = true;
      lastTs = 0;
      if (playBtn) {
        playBtn.textContent = "暂停动画";
        playBtn.setAttribute("aria-pressed", "true");
      }
      rafId = requestAnimationFrame(tick);
    }

    if (modeTabs) {
      clear(modeTabs);
      modes.forEach(function (mode, idx) {
        const btn = el("button", "tab-pill" + (idx === 0 ? " is-active" : ""), mode.label);
        btn.type = "button";
        btn.setAttribute("aria-pressed", idx === 0 ? "true" : "false");
        btn.addEventListener("click", function () {
          activeModeIdx = idx;
          modeTabs.querySelectorAll("button").forEach(function (b, i) {
            const active = i === activeModeIdx;
            b.classList.toggle("is-active", active);
            b.setAttribute("aria-pressed", active ? "true" : "false");
          });
          drawStaticGeometry(modes[activeModeIdx]);
          updateDynamic(phiDeg);
        });
        modeTabs.appendChild(btn);
      });
    }

    phiRange.addEventListener("input", function () {
      stopAnim();
      updateDynamic(Number(phiRange.value));
    });

    if (playBtn) {
      playBtn.addEventListener("click", function () {
        if (isPlaying) stopAnim();
        else startAnim();
      });
    }

    drawStaticGeometry(modes[0]);
    updateDynamic(phiDeg);
    if (!reduceMotion && "IntersectionObserver" in window) {
      const simEl = document.getElementById("orbit-sim");
      let autoTriggered = false;
      const io = new IntersectionObserver(
        function (entries) {
          entries.forEach(function (entry) {
            if (entry.isIntersecting && !autoTriggered) {
              autoTriggered = true;
              startAnim();
            } else if (!entry.isIntersecting && isPlaying) {
              stopAnim();
            }
          });
        },
        { threshold: 0.25 }
      );
      if (simEl) io.observe(simEl);
    }
  }

  /* Homepage Defect Generation, Detection & Motion Section (#defect-detect) */
  function renderDefectDetect() {
    const sec = document.getElementById("defect-detect");
    const dd = DATA.defectDetect;
    if (!sec || !dd) return;

    /* Sub-block A: Definition, Rules, Samples, Montage */
    const def = dd.definition || {};
    const defLead = document.getElementById("defect-def-lead");
    if (defLead && def.lead) defLead.textContent = def.lead;

    const rulesWrap = document.getElementById("defect-rules");
    if (rulesWrap) {
      clear(rulesWrap);
      asArray(def.rules).forEach(function (r) {
        const box = el("article", "mini-stat defect-rule-card");
        box.appendChild(el("span", "mini-stat-lbl", r.k));
        box.appendChild(el("span", "mini-stat-val mono", r.v));
        if (r.detail) box.appendChild(el("span", "mini-stat-det", r.detail));
        rulesWrap.appendChild(box);
      });
    }

    const samplesWrap = document.getElementById("defect-samples");
    if (samplesWrap) {
      clear(samplesWrap);
      asArray(def.samples).forEach(function (s) {
        const card = el("article", "panel sim-closeup-card");
        const head = el("div", "panel-head-inline");
        const tone = s.badgeTone === "ok" ? "is-ok" : s.badgeTone === "warn" ? "is-warn" : s.badgeTone === "bad" ? "is-bad" : "is-info";
        head.appendChild(el("span", "status-badge " + tone, s.tag || s.id));
        card.appendChild(head);

        const btn = el("button", "img-zoom-btn sim-closeup-zoom");
        btn.type = "button";
        btn.setAttribute("aria-label", "放大查看 " + (s.title || ""));
        const img = document.createElement("img");
        img.src = s.src;
        img.alt = s.title || "缺陷样本";
        img.loading = "lazy";
        btn.appendChild(img);
        btn.addEventListener("click", function () {
          openLightbox({ type: "image", src: s.src, title: s.title, path: s.src, summary: s.caption });
        });
        card.appendChild(btn);

        card.appendChild(el("h4", "sim-closeup-title", s.title));
        card.appendChild(el("p", "muted-note", s.caption));
        samplesWrap.appendChild(card);
      });
    }

    const montageWrap = document.getElementById("defect-montage");
    if (montageWrap && def.montage) {
      clear(montageWrap);
      const m = def.montage;
      const head = el("div", "panel-head-inline");
      head.appendChild(el("h3", "subhead", m.title));
      head.appendChild(el("span", "mono tag-pill", "cross_var · 8-seed 多样性对照"));
      montageWrap.appendChild(head);

      const btn = el("button", "img-zoom-btn defect-montage-zoom");
      btn.type = "button";
      btn.setAttribute("aria-label", "放大查看 " + (m.title || ""));
      const img = document.createElement("img");
      img.src = m.src;
      img.alt = m.title || "随机黑叉多样性图";
      img.loading = "lazy";
      btn.appendChild(img);
      btn.addEventListener("click", function () {
        openLightbox({ type: "image", src: m.src, title: m.title, path: m.src, summary: m.caption });
      });
      montageWrap.appendChild(btn);
      if (m.caption) montageWrap.appendChild(el("p", "muted-note", m.caption));
    }

    /* Sub-block B: Model Contrast, Two Heads, SVG Architecture, Charts & Benchmark Table */
    const mod = dd.model || {};
    const modLead = document.getElementById("defect-model-lead");
    if (modLead && mod.lead) modLead.textContent = mod.lead;

    const contrastWrap = document.getElementById("defect-contrast");
    if (contrastWrap) {
      clear(contrastWrap);
      [
        { title: mod.anomalibTitle, points: mod.anomalibPoints },
        { title: mod.crossnetTitle, points: mod.crossnetPoints }
      ].forEach(function (col) {
        const panel = el("article", "panel");
        panel.appendChild(el("h3", "", col.title || ""));
        const ul = el("ul", "sim-story-points");
        asArray(col.points).forEach(function (pt) {
          ul.appendChild(el("li", "", pt));
        });
        panel.appendChild(ul);
        contrastWrap.appendChild(panel);
      });
    }

    const headsWrap = document.getElementById("defect-heads");
    if (headsWrap) {
      clear(headsWrap);
      asArray(mod.twoHeads).forEach(function (h) {
        const card = el("article", "panel head-spot-card");
        const top = el("div", "panel-head-inline");
        top.appendChild(el("span", "status-badge is-ok", h.badge || h.id));
        top.appendChild(el("span", "mono tag-pill", "Head · " + h.id));
        card.appendChild(top);
        card.appendChild(el("h4", "sim-story-title", h.name));

        const dl = el("dl", "head-dl");
        [
          ["网络结构", h.arch],
          ["监督损失", h.loss],
          ["打分规则", h.scoreRule],
          ["工程分工", h.why]
        ].forEach(function (pair) {
          const row = el("div", "head-dl-row");
          row.appendChild(el("dt", "mono", pair[0]));
          row.appendChild(el("dd", "", pair[1]));
          dl.appendChild(row);
        });
        card.appendChild(dl);
        headsWrap.appendChild(card);
      });
    }

    if (mod.archSvg) {
      const archTitle = document.getElementById("defect-arch-title");
      const archCap = document.getElementById("defect-arch-caption");
      const archImg = document.getElementById("defect-arch-img");
      const archRaw = document.getElementById("defect-arch-raw");
      const archZoom = document.getElementById("defect-arch-zoom");
      const archStage = document.getElementById("defect-arch-stage");
      if (archTitle) archTitle.textContent = mod.archSvg.title;
      if (archCap) archCap.textContent = mod.archSvg.caption || "";
      if (archImg) archImg.src = mod.archSvg.src;
      if (archRaw) archRaw.href = mod.archSvg.src;

      function openArch() {
        openLightbox({
          type: "svg",
          darkStage: true,
          src: mod.archSvg.src,
          title: mod.archSvg.title,
          path: mod.archSvg.src,
          summary: mod.archSvg.caption
        });
      }
      if (archZoom) archZoom.addEventListener("click", openArch);
      if (archStage) archStage.addEventListener("click", openArch);
    }

    const chartsWrap = document.getElementById("defect-charts");
    if (chartsWrap) {
      clear(chartsWrap);
      asArray(mod.compareCharts).forEach(function (chart) {
        const card = el("article", "chart-card");
        const head = el("div", "chart-head");
        const titles = el("div");
        titles.appendChild(el("h4", "chart-title", chart.title));
        if (chart.subtitle) titles.appendChild(el("p", "chart-sub", chart.subtitle));
        head.appendChild(titles);
        if (chart.improvement) head.appendChild(el("span", "chart-imp", chart.improvement));
        card.appendChild(head);
        card.appendChild(buildBarChartSvg(chart));
        chartsWrap.appendChild(card);
      });
    }

    const benchBody = document.getElementById("defect-bench-tbody");
    if (benchBody) {
      clear(benchBody);
      asArray(mod.benchmarkRows).forEach(function (r) {
        const tr = document.createElement("tr");
        const tdModel = document.createElement("td");
        tdModel.appendChild(el("strong", "", r.model));
        tr.appendChild(tdModel);
        tr.appendChild(el("td", "", r.scope));
        tr.appendChild(el("td", "mono", r.auroc));
        tr.appendChild(el("td", "mono", r.recall));
        tr.appendChild(el("td", "mono", r.fpr));
        tr.appendChild(el("td", "", r.note));
        benchBody.appendChild(tr);
      });
    }

    /* Sub-block C: Motion Stages, Orbit Simulator, 2x2 Visuals & Relocation Stats */
    const mot = dd.motion || {};
    const motLead = document.getElementById("defect-motion-lead");
    if (motLead && mot.lead) motLead.textContent = mot.lead;

    const stagesWrap = document.getElementById("defect-stages");
    if (stagesWrap) {
      clear(stagesWrap);
      asArray(mot.stages).forEach(function (st) {
        const card = el("article", "panel sim-story-card");
        const top = el("div", "panel-head-inline");
        top.appendChild(el("span", "step-num mono", st.num));
        if (st.tag) top.appendChild(el("span", "tag-pill mono", st.tag));
        card.appendChild(top);
        card.appendChild(el("h4", "sim-story-title", st.title));
        card.appendChild(el("p", "muted-note", st.summary));

        const mGrid = el("div", "mini-stat-grid");
        asArray(st.metrics).forEach(function (m) {
          const box = el("div", "mini-stat");
          box.appendChild(el("span", "mini-stat-val", m.v));
          box.appendChild(el("span", "mini-stat-lbl", m.k));
          mGrid.appendChild(box);
        });
        card.appendChild(mGrid);
        stagesWrap.appendChild(card);
      });
    }

    initOrbitKinematicsSim(mot.orbitSim);

    const motVisWrap = document.getElementById("defect-motion-visuals");
    if (motVisWrap) {
      clear(motVisWrap);
      const reduceMotion = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
      asArray(mot.visuals).forEach(function (v) {
        const card = el("article", "panel sim-matrix-card");
        const top = el("div", "panel-head-inline");
        const tone = v.badgeTone === "ok" ? "is-ok" : v.badgeTone === "warn" ? "is-warn" : v.badgeTone === "bad" ? "is-bad" : "is-info";
        top.appendChild(el("span", "status-badge " + tone, v.tag || v.id));

        const actions = el("div", "motion-card-actions");

        if (v.type === "video") {
          const mediaBox = el("div", "img-zoom-btn sim-matrix-zoom sim-motion-media");
          const vid = document.createElement("video");
          vid.className = "sim-motion-video";
          vid.src = v.src;
          if (v.poster) vid.poster = v.poster;
          vid.muted = true;
          vid.loop = true;
          vid.playsInline = true;
          vid.preload = "metadata";
          if (!reduceMotion) vid.autoplay = true;
          vid.setAttribute("aria-label", v.title || "3D 运动规划动画");
          mediaBox.appendChild(vid);

          const toggleBtn = el("button", "small-btn", reduceMotion ? "播放动画" : "暂停动画");
          toggleBtn.type = "button";
          toggleBtn.addEventListener("click", function () {
            if (vid.paused) {
              const p = vid.play();
              if (p && typeof p.catch === "function") p.catch(function () {});
              toggleBtn.textContent = "暂停动画";
            } else {
              vid.pause();
              toggleBtn.textContent = "播放动画";
            }
          });
          vid.addEventListener("play", function () {
            toggleBtn.textContent = "暂停动画";
          });
          vid.addEventListener("pause", function () {
            toggleBtn.textContent = "播放动画";
          });
          actions.appendChild(toggleBtn);

          const zoomBtn = el("button", "small-btn", "放大查看");
          zoomBtn.type = "button";
          function openVideoBox() {
            openLightbox({
              type: "video",
              src: v.src,
              poster: v.poster,
              title: v.title,
              path: v.src,
              summary: v.caption
            });
          }
          zoomBtn.addEventListener("click", openVideoBox);
          mediaBox.addEventListener("click", openVideoBox);
          actions.appendChild(zoomBtn);

          top.appendChild(actions);
          card.appendChild(top);
          card.appendChild(mediaBox);
        } else {
          const zoomBtn = el("button", "small-btn", "放大查看");
          zoomBtn.type = "button";
          function openImgBox() {
            openLightbox({
              type: "image",
              paperStage: Boolean(v.paperStage),
              src: v.src,
              title: v.title,
              path: v.src,
              summary: v.caption
            });
          }
          zoomBtn.addEventListener("click", openImgBox);
          actions.appendChild(zoomBtn);
          top.appendChild(actions);
          card.appendChild(top);

          const btn = el("button", "img-zoom-btn sim-matrix-zoom" + (v.paperStage ? " is-paper-btn" : ""));
          btn.type = "button";
          btn.setAttribute("aria-label", "放大查看 " + (v.title || ""));
          const img = document.createElement("img");
          img.src = v.src;
          img.alt = v.title || "环扫运动规划图";
          img.loading = "lazy";
          if (v.paperStage) {
            const stage = el("div", "svg-paper-stage motion-paper-stage");
            stage.appendChild(img);
            btn.appendChild(stage);
          } else {
            btn.appendChild(img);
          }
          btn.addEventListener("click", openImgBox);
          card.appendChild(btn);
        }

        card.appendChild(el("h4", "sim-matrix-title", v.title));
        card.appendChild(el("p", "muted-note", v.caption));
        motVisWrap.appendChild(card);
      });
    }

    const relocWrap = document.getElementById("defect-reloc-stats");
    if (relocWrap) {
      clear(relocWrap);
      asArray(mot.relocationStats).forEach(function (rs) {
        const tile = el("div", "stat-tile");
        tile.appendChild(el("span", "stat-tile-val", rs.v));
        tile.appendChild(el("span", "stat-tile-lbl", rs.k));
        if (rs.detail) tile.appendChild(el("span", "stat-tile-det", rs.detail));
        relocWrap.appendChild(tile);
      });
    }
  }

  /* Stage 1: Scripted Teacher (#stage1-teacher) */
  function renderStage1Teacher() {
    const sec = document.getElementById("stage1-teacher");
    const st = DATA.stage1Teacher;
    if (!sec || !st) return;

    const leadEl = document.getElementById("stage1-lead");
    if (leadEl && st.lead) leadEl.textContent = st.lead;

    /* Sub-block A: Privileged 3D Inputs vs Blocked Secrets */
    const privWrap = document.getElementById("stage1-privileged");
    if (privWrap) {
      clear(privWrap);
      asArray(st.privilegedInputs).forEach(function (item) {
        const row = el("div", "contract-item");
        const title = item.title || item.name || item.label || item.k || "";
        const val = item.value || item.v || item.key || "";
        const desc = item.desc || item.detail || item.summary || "";
        const head = el("div", "contract-item-head");
        head.appendChild(el("strong", "", title));
        if (val && val !== title) head.appendChild(el("span", "mono contract-item-code", val));
        row.appendChild(head);
        if (desc) row.appendChild(el("p", "muted-note", desc));
        privWrap.appendChild(row);
      });
    }

    const blockedWrap = document.getElementById("stage1-blocked");
    if (blockedWrap) {
      clear(blockedWrap);
      const bs = st.blockedSecrets;
      if (Array.isArray(bs)) {
        bs.forEach(function (item) {
          const row = el("div", "contract-item");
          const title = item.title || item.name || item.label || item.k || "";
          const val = item.value || item.v || "";
          const desc = item.desc || item.detail || item.summary || "";
          const head = el("div", "contract-item-head");
          head.appendChild(el("strong", "", title));
          if (val && val !== title) head.appendChild(el("span", "mono contract-item-code", val));
          row.appendChild(head);
          if (desc) row.appendChild(el("p", "muted-note", desc));
          blockedWrap.appendChild(row);
        });
      } else if (bs && typeof bs === "object") {
        const groups = [
          { label: "禁止读取的状态字段", items: bs.forbiddenKeys || bs.keys },
          { label: "文件名 / 任务名正则守卫", items: bs.regexGuards || bs.patterns || bs.filenameGuards }
        ];
        groups.forEach(function (g) {
          const list = asArray(g.items);
          if (!list.length) return;
          const row = el("div", "contract-item");
          row.appendChild(el("strong", "", g.label));
          const chips = el("div", "tag-row");
          list.forEach(function (token) {
            chips.appendChild(el("span", "tag-pill mono", token));
          });
          row.appendChild(chips);
          blockedWrap.appendChild(row);
        });
        const guardDesc = bs.failClosedRule || bs.guard || bs.rule || bs.summary || bs.note || "";
        if (guardDesc) {
          const row = el("div", "contract-item");
          row.appendChild(el("strong", "", "越界读取强制中断机制"));
          row.appendChild(el("p", "muted-note", guardDesc));
          blockedWrap.appendChild(row);
        }
      }
    }

    /* Sub-block B: Stage 1 Execution DAG + 4 Callouts */
    const dag = st.dag || {};
    const dagTitle = document.getElementById("stage1-dag-title");
    const dagCap = document.getElementById("stage1-dag-caption");
    const dagImg = document.getElementById("stage1-dag-img");
    const dagRaw = document.getElementById("stage1-dag-raw");
    const dagZoom = document.getElementById("stage1-dag-zoom");
    const dagStage = document.getElementById("stage1-dag-stage");

    if (dagTitle && dag.title) dagTitle.textContent = dag.title;
    if (dagCap && dag.caption) dagCap.textContent = dag.caption;
    if (dagImg && dag.src) dagImg.src = dag.src;
    if (dagRaw && dag.src) dagRaw.href = dag.src;

    function openDagModal() {
      openLightbox({
        type: "svg",
        darkStage: true,
        src: dag.src || "showcase/media/stage1_teacher_dag.svg?v=r9",
        title: dag.title || "阶段 1 闭环执行有向无环图",
        path: dag.src || "showcase/media/stage1_teacher_dag.svg?v=r9",
        summary: dag.caption || ""
      });
    }
    if (dagZoom) dagZoom.addEventListener("click", openDagModal);
    if (dagStage) dagStage.addEventListener("click", openDagModal);

    const calloutsWrap = document.getElementById("stage1-dag-callouts");
    if (calloutsWrap) {
      clear(calloutsWrap);
      asArray(dag.callouts).forEach(function (c) {
        const card = el("article", "panel dag-callout-card");
        const top = el("div", "panel-head-inline");
        if (c.tag || c.step || c.id) {
          top.appendChild(el("span", "tag-pill mono", c.tag || c.step || c.id));
        }
        if (c.badge) {
          const tone = c.badgeTone === "bad" ? "is-bad" : c.badgeTone === "warn" ? "is-warn" : c.badgeTone === "ok" ? "is-ok" : "is-info";
          top.appendChild(el("span", "status-badge " + tone, c.badge));
        }
        if (top.childNodes.length) card.appendChild(top);
        card.appendChild(el("h4", "sim-story-title", c.title || c.name || c.k || ""));
        card.appendChild(el("p", "muted-note", c.summary || c.detail || c.desc || c.v || ""));
        calloutsWrap.appendChild(card);
      });
    }

    /* Sub-block C: Gripper Recovery & 660-Episode Regression + Bridge */
    const recWrap = document.getElementById("stage1-gripper-recovery");
    if (recWrap) {
      clear(recWrap);
      const gr = st.gripperRecovery;
      const head = el("div", "panel-head-inline");
      head.appendChild(el("h3", "subhead", (gr && gr.title) || "基于 4 项本体物理信号的夹爪卡滞自恢复机制"));
      head.appendChild(el("span", "mono tag-pill", "660 回合闭环物理回归验证"));
      recWrap.appendChild(head);

      if (gr && gr.summary) {
        recWrap.appendChild(el("p", "muted-note", gr.summary));
      }

      if (Array.isArray(gr)) {
        const grid = el("div", "mini-stat-grid");
        gr.forEach(function (item) {
          const box = el("div", "mini-stat");
          box.appendChild(el("span", "mini-stat-val", item.v || item.value || ""));
          box.appendChild(el("span", "mini-stat-lbl", item.k || item.label || item.title || ""));
          if (item.detail || item.desc) box.appendChild(el("span", "mini-stat-det", item.detail || item.desc));
          grid.appendChild(box);
        });
        recWrap.appendChild(grid);
      } else if (gr && typeof gr === "object") {
        const signals = asArray(gr.signals);
        if (signals.length) {
          const sigRow = el("div", "tag-row");
          signals.forEach(function (s) {
            sigRow.appendChild(el("span", "tag-pill mono", typeof s === "string" ? s : (s.name || s.k || "")));
          });
          recWrap.appendChild(sigRow);
        }
        const metrics = asArray(gr.metrics || gr.highlights || gr.items);
        if (metrics.length) {
          const grid = el("div", "mini-stat-grid");
          metrics.forEach(function (m) {
            const box = el("div", "mini-stat");
            box.appendChild(el("span", "mini-stat-val", m.v || m.value || ""));
            box.appendChild(el("span", "mini-stat-lbl", m.k || m.label || m.title || ""));
            if (m.detail || m.desc) box.appendChild(el("span", "mini-stat-det", m.detail || m.desc));
            grid.appendChild(box);
          });
          recWrap.appendChild(grid);
        }
        if (gr.ladder || gr.openLadder) {
          recWrap.appendChild(el("p", "muted-note mono", "夹爪预备开口阶梯：" + (gr.ladder || gr.openLadder)));
        }
      }
    }

    const regWrap = document.getElementById("stage1-regression-stats");
    if (regWrap) {
      clear(regWrap);
      asArray(st.regressionStats).forEach(function (rs) {
        const tile = el("div", "stat-tile");
        tile.appendChild(el("span", "stat-tile-val", rs.v || rs.value || ""));
        tile.appendChild(el("span", "stat-tile-lbl", rs.k || rs.label || ""));
        if (rs.detail) tile.appendChild(el("span", "stat-tile-det", rs.detail));
        regWrap.appendChild(tile);
      });
    }

    const bridgeEl = document.getElementById("stage1-bridge");
    if (bridgeEl) {
      clear(bridgeEl);
      if (st.bridgeNote) {
        bridgeEl.appendChild(el("span", "mono", "向下一阶段过渡"));
        bridgeEl.appendChild(el("span", "", st.bridgeNote));
      } else {
        bridgeEl.hidden = true;
      }
    }

    /* Sub-block B2: Interactive 7-Phase Episode Timeline */
    const tlWrap = document.getElementById("stage1-timeline");
    const pt = st.phaseTimeline;
    if (tlWrap) {
      clear(tlWrap);
      const phases = asArray(pt && pt.phases);
      if (!pt || !phases.length) {
        tlWrap.hidden = true;
      } else {
        tlWrap.hidden = false;
        const panel = el("div", "panel timeline-panel");
        const head = el("div", "panel-head-inline");
        const headLeft = el("div");
        headLeft.appendChild(el("h3", "subhead", pt.title || "单回合 7 阶段物理耗时分布"));
        if (pt.lead) headLeft.appendChild(el("p", "muted-note", pt.lead));
        head.appendChild(headLeft);
        if (pt.totalFrames || pt.hz) {
          const totalSec = pt.totalFrames && pt.hz ? "（" + (pt.totalFrames / pt.hz).toFixed(1) + " 秒）" : "";
          head.appendChild(
            el("span", "mono tag-pill", "总计 " + (pt.totalFrames || "--") + " 帧 @ " + (pt.hz || 30) + " Hz" + totalSec)
          );
        }
        panel.appendChild(head);

        const track = el("div", "timeline-track");
        track.setAttribute("role", "tablist");
        track.setAttribute("aria-label", "7 阶段时间轴");

        const legend = el("div", "timeline-legend");
        const readout = el("div", "timeline-readout");
        const roHead = el("div", "panel-head-inline");
        const roTitle = el("h4", "sim-story-title", "");
        const roBadge = el("span", "mono tag-pill", "");
        roHead.appendChild(roTitle);
        roHead.appendChild(roBadge);
        readout.appendChild(roHead);

        const roMetrics = el("div", "mini-stat-grid timeline-ro-metrics");
        const roFrames = el("div", "mini-stat");
        const roFramesVal = el("span", "mini-stat-val mono", "");
        roFrames.appendChild(roFramesVal);
        roFrames.appendChild(el("span", "mini-stat-lbl", "起始–结束帧区间"));

        const roDur = el("div", "mini-stat");
        const roDurVal = el("span", "mini-stat-val mono", "");
        roDur.appendChild(roDurVal);
        roDur.appendChild(el("span", "mini-stat-lbl", "占用帧数 / 耗时"));

        const roPct = el("div", "mini-stat");
        const roPctVal = el("span", "mini-stat-val mono", "");
        roPct.appendChild(roPctVal);
        roPct.appendChild(el("span", "mini-stat-lbl", "全流程时间占比"));

        roMetrics.appendChild(roFrames);
        roMetrics.appendChild(roDur);
        roMetrics.appendChild(roPct);
        readout.appendChild(roMetrics);

        const roSummary = el("p", "muted-note timeline-ro-summary", "");
        readout.appendChild(roSummary);

        const defaultTones = ["slate", "cyan", "amber", "ok", "indigo", "rose", "grey"];
        const segBtns = [];
        const legBtns = [];

        function setActivePhase(idx) {
          const ph = phases[idx];
          if (!ph) return;
          segBtns.forEach(function (b, i) {
            const act = i === idx;
            b.classList.toggle("is-active", act);
            b.setAttribute("aria-selected", act ? "true" : "false");
          });
          legBtns.forEach(function (b, i) {
            b.classList.toggle("is-active", i === idx);
          });
          roTitle.textContent = ph.name || "";
          roBadge.textContent = "阶段 " + (idx + 1) + " / " + phases.length;
          roFramesVal.textContent = "第 " + ph.startFrame + " – " + ph.endFrame + " 帧";
          const secStr = ph.seconds !== undefined ? Number(ph.seconds).toFixed(2) + " 秒" : "";
          roDurVal.textContent = ph.frames + " 帧" + (secStr ? " (" + secStr + ")" : "");
          roPctVal.textContent = Number(ph.pct).toFixed(1) + "%";
          roSummary.textContent = ph.summary || "";
        }

        phases.forEach(function (ph, idx) {
          const tone = ph.colorTone || defaultTones[idx % defaultTones.length];
          const seg = el("button", "timeline-seg");
          seg.type = "button";
          seg.setAttribute("role", "tab");
          seg.setAttribute("data-tone", tone);
          seg.style.width = Number(ph.pct) + "%";
          seg.setAttribute("aria-label", (ph.name || "") + " " + Number(ph.pct).toFixed(1) + "%");
          if (Number(ph.pct) >= 10) {
            seg.appendChild(el("span", "timeline-seg-txt", ph.name));
          } else if (Number(ph.pct) >= 5) {
            seg.appendChild(el("span", "timeline-seg-txt mono", Math.round(Number(ph.pct)) + "%"));
          }
          seg.addEventListener("click", function () {
            setActivePhase(idx);
          });
          seg.addEventListener("mouseenter", function () {
            setActivePhase(idx);
          });
          seg.addEventListener("focus", function () {
            setActivePhase(idx);
          });
          track.appendChild(seg);
          segBtns.push(seg);

          const leg = el("button", "timeline-leg-pill");
          leg.type = "button";
          const dot = el("i", "timeline-dot");
          dot.setAttribute("data-tone", tone);
          leg.appendChild(dot);
          leg.appendChild(el("span", "", ph.name + " · " + Number(ph.pct).toFixed(1) + "%"));
          leg.addEventListener("click", function () {
            setActivePhase(idx);
          });
          legend.appendChild(leg);
          legBtns.push(leg);
        });

        panel.appendChild(track);
        panel.appendChild(legend);
        panel.appendChild(readout);
        tlWrap.appendChild(panel);
        setActivePhase(0);
      }
    }

    /* Sub-block C2: Before vs After Recovery Video Comparison */
    const cmpWrap = document.getElementById("stage1-case-compare");
    const rc = st.recoveryComparison;
    if (cmpWrap) {
      clear(cmpWrap);
      const cards = asArray(rc && rc.cards);
      if (!rc || !cards.length) {
        cmpWrap.hidden = true;
      } else {
        cmpWrap.hidden = false;
        const head = el("div", "sim-subhead");
        head.appendChild(el("h3", "subhead", rc.title || "卡滞失败案例 vs 夹爪自恢复对照实拍"));
        if (rc.lead) head.appendChild(el("p", "muted-note", rc.lead));
        cmpWrap.appendChild(head);

        const grid = el("div", "case-compare-grid");
        const reduceMotion = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
        cards.forEach(function (c) {
          const card = el("article", "panel sim-matrix-card case-compare-card");
          const top = el("div", "panel-head-inline");
          const tone = c.badgeTone === "ok" ? "is-ok" : c.badgeTone === "warn" ? "is-warn" : c.badgeTone === "bad" ? "is-bad" : "is-info";
          top.appendChild(el("span", "status-badge " + tone, c.badge || c.id));

          const actions = el("div", "motion-card-actions");
          const mediaBox = el("div", "img-zoom-btn sim-matrix-zoom case-video-box");
          const vid = document.createElement("video");
          vid.className = "case-compare-video";
          vid.src = c.src;
          if (c.poster) vid.poster = c.poster;
          vid.muted = true;
          vid.loop = true;
          vid.playsInline = true;
          vid.preload = "metadata";
          if (!reduceMotion) vid.autoplay = true;
          vid.setAttribute("aria-label", c.title || "恢复对照视频");
          mediaBox.appendChild(vid);

          const toggleBtn = el("button", "small-btn", reduceMotion ? "播放动画" : "暂停动画");
          toggleBtn.type = "button";
          toggleBtn.addEventListener("click", function () {
            if (vid.paused) {
              const p = vid.play();
              if (p && typeof p.catch === "function") p.catch(function () {});
              toggleBtn.textContent = "暂停动画";
            } else {
              vid.pause();
              toggleBtn.textContent = "播放动画";
            }
          });
          vid.addEventListener("play", function () {
            toggleBtn.textContent = "暂停动画";
          });
          vid.addEventListener("pause", function () {
            toggleBtn.textContent = "播放动画";
          });
          actions.appendChild(toggleBtn);

          function openCaseBox() {
            openLightbox({
              type: "video",
              src: c.src,
              poster: c.poster,
              title: c.title,
              path: c.src,
              summary: c.summary
            });
          }
          const zoomBtn = el("button", "small-btn", "放大查看");
          zoomBtn.type = "button";
          zoomBtn.addEventListener("click", openCaseBox);
          mediaBox.addEventListener("click", openCaseBox);
          actions.appendChild(zoomBtn);

          top.appendChild(actions);
          card.appendChild(top);
          card.appendChild(mediaBox);
          card.appendChild(el("h4", "sim-matrix-title", c.title));

          const statsArr = asArray(c.stats);
          if (statsArr.length) {
            const sg = el("div", "mini-stat-grid");
            statsArr.forEach(function (stItem) {
              const box = el("div", "mini-stat");
              box.appendChild(el("span", "mini-stat-val mono", stItem.v));
              box.appendChild(el("span", "mini-stat-lbl", stItem.k));
              sg.appendChild(box);
            });
            card.appendChild(sg);
          }
          if (c.summary) card.appendChild(el("p", "muted-note", c.summary));
          grid.appendChild(card);
        });
        cmpWrap.appendChild(grid);
      }
    }
  }

  /* Information Visibility Tiers Bridge (#info-tiers) */
  function renderParadigmTiers() {
    const sec = document.getElementById("info-tiers");
    const pt = DATA.paradigmTiers;
    if (!sec) return;
    if (!pt || !asArray(pt.rows).length) {
      sec.hidden = true;
      return;
    }
    sec.hidden = false;

    const eb = document.getElementById("tiers-eyebrow");
    const titleEl = document.getElementById("tiers-title");
    const leadEl = document.getElementById("tiers-lead");
    const thead = document.getElementById("tiers-thead");
    const tbody = document.getElementById("tiers-tbody");

    if (eb && pt.eyebrow) eb.textContent = pt.eyebrow;
    if (titleEl && pt.title) titleEl.textContent = pt.title;
    if (leadEl && pt.lead) leadEl.textContent = pt.lead;

    if (thead) {
      clear(thead);
      const cols = asArray(pt.columns);
      if (cols.length) {
        const tr = document.createElement("tr");
        cols.forEach(function (col) {
          tr.appendChild(el("th", "", col));
        });
        thead.appendChild(tr);
      }
    }

    if (tbody) {
      clear(tbody);
      asArray(pt.rows).forEach(function (row) {
        const tr = document.createElement("tr");
        const tdTier = document.createElement("td");
        const tone = row.badgeTone === "ok" ? "is-ok" : row.badgeTone === "warn" ? "is-warn" : row.badgeTone === "bad" ? "is-bad" : "is-info";
        tdTier.appendChild(el("span", "status-badge " + tone, row.tier || ""));
        tr.appendChild(tdTier);
        tr.appendChild(el("td", "", row.scope || ""));
        tr.appendChild(el("td", "", row.hidden || ""));
        tr.appendChild(el("td", "", row.role || ""));
        tbody.appendChild(tr);
      });
    }
  }

  /* Stage 2: Agent Planner (#stage2-agent) */
  function renderStage2Agent() {
    const sec = document.getElementById("stage2-agent");
    const s2 = DATA.stage2Agent;
    if (!sec) return;
    if (!s2) {
      sec.hidden = true;
      return;
    }
    sec.hidden = false;

    const leadEl = document.getElementById("stage2-lead");
    if (leadEl && s2.lead) leadEl.textContent = s2.lead;

    /* Sub-block A: 3 Core Pillars */
    const pillarsWrap = document.getElementById("stage2-pillars-grid");
    if (pillarsWrap) {
      clear(pillarsWrap);
      asArray(s2.pillars).forEach(function (p) {
        const card = el("article", "panel pillar-card");
        const top = el("div", "panel-head-inline");
        top.appendChild(el("h3", "subhead", p.title || p.name || ""));
        if (p.badge) {
          const tone = p.badgeTone === "ok" ? "is-ok" : p.badgeTone === "warn" ? "is-warn" : p.badgeTone === "bad" ? "is-bad" : "is-info";
          top.appendChild(el("span", "status-badge " + tone, p.badge));
        }
        card.appendChild(top);

        if (p.summary) card.appendChild(el("p", "muted-note", p.summary));

        const pts = asArray(p.highlights || p.points || p.bullets);
        if (pts.length) {
          const ul = el("ul", "sim-story-points pillar-points");
          pts.forEach(function (item) {
            ul.appendChild(el("li", "", item));
          });
          card.appendChild(ul);
        }

        const stats = asArray(p.stats);
        if (stats.length) {
          const sg = el("div", "mini-stat-grid pillar-stats");
          stats.forEach(function (m) {
            const box = el("div", "mini-stat");
            box.appendChild(el("span", "mini-stat-val mono", m.v || m.value || ""));
            box.appendChild(el("span", "mini-stat-lbl", m.k || m.label || ""));
            sg.appendChild(box);
          });
          card.appendChild(sg);
        }

        pillarsWrap.appendChild(card);
      });
    }

    /* Shared Layered SVG Switcher Helper for #stage2-arch & #stage2-mcp-tools */
    function bindLayeredSvgPanel(opts) {
      const cfg = opts.config || {};
      const tabsEl = document.getElementById(opts.tabsId);
      const titleEl = document.getElementById(opts.titleId);
      const capEl = document.getElementById(opts.captionId);
      const imgEl = document.getElementById(opts.imgId);
      const badgeEl = document.getElementById(opts.badgeId);
      const rawEl = document.getElementById(opts.rawId);
      const zoomEl = document.getElementById(opts.zoomId);
      const stageEl = document.getElementById(opts.stageId);

      const layers = asArray(cfg.layers);
      const fallback = opts.fallback;
      let activeLayer = layers.length ? layers[0] : fallback;

      function applyLayer(layer) {
        if (!layer) return;
        activeLayer = layer;
        if (titleEl && (layer.title || cfg.title)) titleEl.textContent = layer.title || cfg.title;
        if (capEl) capEl.textContent = layer.caption || cfg.caption || "";
        if (imgEl && layer.src) {
          imgEl.src = layer.src;
          imgEl.alt = layer.alt || layer.title || fallback.alt || "";
        }
        if (badgeEl) badgeEl.textContent = layer.badge || layer.label || "";
        if (rawEl && (layer.rawHref || layer.src)) rawEl.href = layer.rawHref || layer.src;

        if (tabsEl) {
          tabsEl.querySelectorAll("button[data-layer]").forEach(function (btn) {
            const isAct = btn.getAttribute("data-layer") === layer.id;
            btn.classList.toggle("is-active", isAct);
            btn.setAttribute("aria-selected", isAct ? "true" : "false");
          });
        }
      }

      if (tabsEl && layers.length) {
        clear(tabsEl);
        layers.forEach(function (layer, idx) {
          const btn = el("button", "arch-layer-btn" + (idx === 0 ? " is-active" : ""), layer.label || layer.id);
          btn.type = "button";
          btn.setAttribute("data-layer", layer.id || String(idx));
          btn.setAttribute("role", "tab");
          btn.setAttribute("aria-selected", idx === 0 ? "true" : "false");
          btn.addEventListener("click", function () {
            applyLayer(layer);
          });
          tabsEl.appendChild(btn);
        });
      } else if (tabsEl) {
        tabsEl.hidden = true;
      }

      applyLayer(activeLayer);

      function openModal() {
        const layer = activeLayer || fallback;
        openLightbox({
          type: "svg",
          darkStage: true,
          src: layer.src || fallback.src,
          title: layer.lightboxTitle || layer.title || fallback.title,
          path: layer.src || fallback.src,
          summary: layer.lightboxSummary || layer.caption || ""
        });
      }
      if (zoomEl) zoomEl.addEventListener("click", openModal);
      if (stageEl) stageEl.addEventListener("click", openModal);
    }

    /* Sub-block B: Architecture SVG (Outer / Inner Layers) & 3 Callouts */
    const arch = s2.arch || {};
    bindLayeredSvgPanel({
      config: arch,
      tabsId: "stage2-arch-tabs",
      titleId: "stage2-arch-title",
      captionId: "stage2-arch-caption",
      imgId: "stage2-arch-img",
      badgeId: "stage2-arch-badge",
      rawId: "stage2-arch-raw",
      zoomId: "stage2-arch-zoom",
      stageId: "stage2-arch-stage",
      fallback: {
        id: "outer",
        label: "外层",
        badge: "外层架构 · MCP 协议与任务编排",
        title: arch.title || "阶段 2 外层架构：MCP 工具协议、任务编排与多进程服务",
        caption: arch.caption || "",
        src: arch.src || "showcase/media/stage2_agent_outer.svg?v=r11",
        rawHref: arch.src || "showcase/media/stage2_agent_outer.svg?v=r11",
        alt: "阶段 2 智能体规划器系统架构图"
      }
    });

    /* Sub-block B2: MCP Tool Categories (Omniscient vs Realistic) */
    const mcpPanel = document.getElementById("stage2-mcp-tools");
    const mcpCfg = s2.mcpTools;
    if (mcpPanel) {
      if (!mcpCfg || !asArray(mcpCfg.layers).length) {
        mcpPanel.hidden = true;
      } else {
        mcpPanel.hidden = false;
        bindLayeredSvgPanel({
          config: mcpCfg,
          tabsId: "stage2-mcp-tabs",
          titleId: "stage2-mcp-title",
          captionId: "stage2-mcp-caption",
          imgId: "stage2-mcp-img",
          badgeId: "stage2-mcp-badge",
          rawId: "stage2-mcp-raw",
          zoomId: "stage2-mcp-zoom",
          stageId: "stage2-mcp-stage",
          fallback: {
            id: "omniscient",
            label: "全知模式",
            badge: "全知模式 · 11 项通用工具 + 1 项场景真值工具",
            title: "MCP 工具与功能全景：全知模式（仿真真值辅助基线）",
            caption: "",
            src: "showcase/media/stage2_mcp_omniscient.svg?v=r13",
            rawHref: "showcase/media/stage2_mcp_omniscient.svg?v=r13",
            alt: "全知模式 MCP 可用工具与功能全景图"
          }
        });
      }
    }

    const calloutsWrap = document.getElementById("stage2-arch-callouts");
    if (calloutsWrap) {
      clear(calloutsWrap);
      asArray(arch.callouts).forEach(function (c) {
        const card = el("article", "panel dag-callout-card");
        const top = el("div", "panel-head-inline");
        if (c.tag || c.step || c.id) top.appendChild(el("span", "tag-pill mono", c.tag || c.step || c.id));
        if (c.badge) {
          const tone = c.badgeTone === "ok" ? "is-ok" : c.badgeTone === "warn" ? "is-warn" : c.badgeTone === "bad" ? "is-bad" : "is-info";
          top.appendChild(el("span", "status-badge " + tone, c.badge));
        }
        if (top.childNodes.length) card.appendChild(top);
        card.appendChild(el("h4", "sim-story-title", c.title || c.name || c.k || ""));
        card.appendChild(el("p", "muted-note", c.summary || c.detail || c.desc || c.v || ""));
        calloutsWrap.appendChild(card);
      });
    }

    /* Sub-block B3: Eye-to-Hand ArUco Calibration Animation & Solved Extrinsics */
    const heSec = document.getElementById("stage2-handeye");
    const hc = s2.handeyeCalib;
    if (heSec) {
      if (!hc) {
        heSec.hidden = true;
      } else {
        heSec.hidden = false;
        const heTitle = document.getElementById("stage2-handeye-title");
        const heCap = document.getElementById("stage2-handeye-caption");
        const heVid = document.getElementById("stage2-handeye-video");
        const heWrap = document.getElementById("stage2-handeye-video-wrap");
        const heToggle = document.getElementById("stage2-handeye-toggle");
        const heReplay = document.getElementById("stage2-handeye-replay");
        const heZoom = document.getElementById("stage2-handeye-zoom");
        const heExt = document.getElementById("stage2-handeye-extrinsics");

        if (heTitle && hc.title) heTitle.textContent = hc.title;
        if (heCap && hc.caption) heCap.textContent = hc.caption;

        const reduceMotion = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
        if (heVid) {
          if (hc.posterSrc) heVid.poster = hc.posterSrc;
          if (hc.videoSrc && heVid.getAttribute("src") !== hc.videoSrc) {
            heVid.src = hc.videoSrc;
          }
          if (hc.videoAlt) heVid.setAttribute("aria-label", hc.videoAlt);
          if (reduceMotion) {
            heVid.autoplay = false;
            heVid.pause();
          }
          if (heToggle) {
            heToggle.textContent = heVid.paused ? "播放动画" : "暂停动画";
            heToggle.addEventListener("click", function () {
              if (heVid.paused) {
                const p = heVid.play();
                if (p && typeof p.catch === "function") p.catch(function () {});
                heToggle.textContent = "暂停动画";
              } else {
                heVid.pause();
                heToggle.textContent = "播放动画";
              }
            });
            heVid.addEventListener("play", function () {
              heToggle.textContent = "暂停动画";
            });
            heVid.addEventListener("pause", function () {
              heToggle.textContent = "播放动画";
            });
          }
          if (heReplay) {
            heReplay.addEventListener("click", function () {
              heVid.currentTime = 0;
              const p = heVid.play();
              if (p && typeof p.catch === "function") p.catch(function () {});
            });
          }
        }

        function openHandeyeModal() {
          openLightbox({
            type: "video",
            src: hc.videoSrc || "showcase/media/stage2_handeye_calib.mp4?v=r14",
            poster: hc.posterSrc || "showcase/media/stage2_handeye_calib.png?v=r14",
            title: hc.lightboxTitle || hc.title || "眼在手外二维码标定动画",
            path: hc.videoSrc || "showcase/media/stage2_handeye_calib.mp4?v=r14",
            summary: hc.lightboxSummary || hc.caption || ""
          });
        }
        if (heZoom) heZoom.addEventListener("click", openHandeyeModal);
        if (heWrap) heWrap.addEventListener("click", openHandeyeModal);

        if (heExt) {
          clear(heExt);
          const mCard = el("div", "extrinsics-matrix-card");
          const mHead = el("div", "extrinsics-matrix-head");
          mHead.appendChild(el("h4", "sim-matrix-title", hc.matrixLabel || "4×4 齐次变换矩阵（基座 ← 相机）"));
          if (hc.matrixSub) mHead.appendChild(el("p", "muted-note", hc.matrixSub));
          mCard.appendChild(mHead);

          const rows = asArray(hc.matrixRows);
          if (rows.length) {
            const mGrid = el("div", "extrinsics-matrix-grid");
            rows.forEach(function (row) {
              asArray(row).forEach(function (cellVal, colIdx) {
                const cell = el("span", "extrinsics-cell mono" + (colIdx === 3 ? " is-trans" : ""), cellVal);
                mGrid.appendChild(cell);
              });
            });
            mCard.appendChild(mGrid);
          }
          heExt.appendChild(mCard);

          const metrics = asArray(hc.metrics);
          if (metrics.length) {
            const mg = el("div", "extrinsics-metrics-grid");
            metrics.forEach(function (m) {
              const box = el("div", "mini-stat");
              box.appendChild(el("span", "mini-stat-val mono", m.value || m.v || ""));
              box.appendChild(el("span", "mini-stat-lbl", m.label || m.k || ""));
              if (m.detail) box.appendChild(el("span", "mini-stat-det", m.detail));
              mg.appendChild(box);
            });
            heExt.appendChild(mg);
          }

          if (hc.note) {
            heExt.appendChild(el("p", "muted-note extrinsics-note", hc.note));
          }
        }
      }
    }

    /* Sub-block C: Charts, KPIs & Bridge */
    const chartsWrap = document.getElementById("stage2-charts");
    if (chartsWrap) {
      clear(chartsWrap);
      asArray(s2.charts).forEach(function (chart) {
        const card = el("article", "chart-card");
        const head = el("div", "chart-head");
        const titles = el("div");
        titles.appendChild(el("h4", "chart-title", chart.title || ""));
        if (chart.subtitle) titles.appendChild(el("p", "chart-sub", chart.subtitle));
        head.appendChild(titles);
        const badgeText = chart.improvement || chart.badge || "";
        if (badgeText) head.appendChild(el("span", "chart-imp", badgeText));
        card.appendChild(head);
        card.appendChild(buildBarChartSvg(chart));
        chartsWrap.appendChild(card);
      });
    }

    const kpiWrap = document.getElementById("stage2-kpis");
    if (kpiWrap) {
      clear(kpiWrap);
      asArray(s2.kpis).forEach(function (item) {
        const tile = el("div", "stat-tile");
        tile.appendChild(el("span", "stat-tile-val", item.v || item.value || ""));
        tile.appendChild(el("span", "stat-tile-lbl", item.k || item.label || ""));
        if (item.detail) tile.appendChild(el("span", "stat-tile-det", item.detail));
        kpiWrap.appendChild(tile);
      });
    }

    const bridgeEl = document.getElementById("stage2-bridge");
    if (bridgeEl) {
      clear(bridgeEl);
      if (s2.bridgeNote) {
        bridgeEl.hidden = false;
        bridgeEl.appendChild(el("span", "mono", "向阶段 3 策略蒸馏过渡"));
        bridgeEl.appendChild(el("span", "", s2.bridgeNote));
      } else {
        bridgeEl.hidden = true;
      }
    }
  }

  /* Boot */
  document.addEventListener("DOMContentLoaded", function () {
    initPlaceholderControls();
    initScrollSpy();
    initHeroVideo();
    initLightbox();
    renderHero();
    renderPhysicsSim();
    renderDefectDetect();
    renderParadigmTiers();
    renderStage1Teacher();
    renderStage2Agent();
    renderOverview();
    initInventory();
    initComparisonSlider();
    initSensitivityMatrix();
    renderBowlAndGripper();
    renderAgentAndHighlights();
    renderSimulation();
    initReplayPlayer();
    initArchitectureSwitcher();
    renderCommands();
  });
})();

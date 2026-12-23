/* Reusable interactive SVG flowchart & HTML grid diagram renderer.
 * Reads structured bilingual data from window.ARMIGO_DIAGRAMS[id].
 * Responds to window.ARMIGO_PREFS.lang and "armigo:langchange".
 */
(function () {
  "use strict";

  var SVG_NS = "http://www.w3.org/2000/svg";
  var TONES = ["muted", "cyan", "ok", "amber", "bad", "rose"];

  var UI = {
    hintFlow: {
      en: "Hover any box to inspect details · Click to lock · Esc to reset",
      zh: "悬停节点查看细节 · 点击锁定 · Esc 取消",
    },
    hintGrid: {
      en: "Hover any tool to inspect details · Click to lock · Esc to reset",
      zh: "悬停工具查看细节 · 点击锁定 · Esc 取消",
    },
    openFull: {
      en: "Open full page ↗",
      zh: "独立页打开 ↗",
    },
    locked: {
      en: "Locked · Click to unlock",
      zh: "已锁定 · 点击解除",
    },
    overviewBadge: {
      en: "OVERVIEW",
      zh: "总览",
    },
  };

  function getLang() {
    return window.ARMIGO_PREFS && window.ARMIGO_PREFS.lang === "zh" ? "zh" : "en";
  }

  function L(val) {
    if (val == null) return "";
    if (typeof val === "string") return val;
    var lang = getLang();
    return val[lang] != null ? val[lang] : val.en != null ? val.en : val.zh || "";
  }

  function svgEl(tag, attrs, parent) {
    var el = document.createElementNS(SVG_NS, tag);
    if (attrs) {
      Object.keys(attrs).forEach(function (k) {
        if (attrs[k] != null) el.setAttribute(k, String(attrs[k]));
      });
    }
    if (parent) parent.appendChild(el);
    return el;
  }

  function htmlEl(tag, cls, text, parent) {
    var el = document.createElement(tag);
    if (cls) el.className = cls;
    if (text != null) el.textContent = text;
    if (parent) parent.appendChild(el);
    return el;
  }

  function switchTabOrNavigate(host, node) {
    if (node.switchTab) {
      var tabsBox = host.closest("[data-tabs]");
      if (tabsBox) {
        var targetBtn = tabsBox.querySelector('[data-tab="' + node.switchTab + '"]');
        if (targetBtn) {
          targetBtn.click();
          return true;
        }
      }
    }
    if (node.href) {
      window.location.href = node.href;
      return true;
    }
    return false;
  }

  /* The part of the window that no fixed bar covers. clientHeight ignores a phone's address bar coming and going. */
  function clearView() {
    var tabs = document.querySelector(".tabs, .dg-page-bar");
    var rail = document.querySelector(".rail");
    var bar = rail ? rail.getBoundingClientRect() : null;
    var height = document.documentElement.clientHeight;
    var foot = bar && bar.width > bar.height && bar.top > height / 2 ? bar.height : 0;
    var top = tabs && getComputedStyle(tabs).position === "sticky" ? tabs.offsetHeight + 24 : 12;
    return { top: top, bottom: height - foot - 12, foot: foot };
  }

  /* Scroll so that the figure and its description are both in view, with as much of the heading as fits. */
  function reveal(figure, heading) {
    var root = figure.querySelector(".dg-root");
    var stage = root ? root.querySelector(".dg-stage, .dg-grid-stage") : figure;
    var view = clearView();
    var end = (root || figure).getBoundingClientRect().bottom;
    var starts = [heading, root, stage].filter(Boolean).map(function (el) { return el.getBoundingClientRect().top; });
    var start = starts.find(function (y) { return end - y <= view.bottom - view.top; });
    if (start == null) start = starts[starts.length - 1];
    else if (start >= view.top && end <= view.bottom) return;
    window.scrollBy({ top: start - view.top });
  }

  document.addEventListener("click", function (ev) {
    var tab = ev.target.closest("[data-tabs] [data-tab]");
    var summary = tab ? null : ev.target.closest("summary");
    var box = tab ? tab.closest("[data-tabs]") : summary && summary.parentElement;
    if (!box || !box.querySelector(".dg-host") || (summary && box.querySelector("[data-tabs]"))) return;
    requestAnimationFrame(function () { // the panel is shown, then measured by its ResizeObserver
      requestAnimationFrame(function () {
        if (summary && !box.open) return;
        reveal(box.querySelector(tab ? "[data-panel]:not([hidden])" : "figure"), tab ? tab.parentElement : summary);
      });
    });
  });

  function mount(host) {
    if (!host || host.dataset.dgMounted === "1") return;
    var id = host.getAttribute("data-diagram");
    var data = window.ARMIGO_DIAGRAMS && window.ARMIGO_DIAGRAMS[id];
    if (!data) return;

    host.dataset.dgMounted = "1";
    var isGrid = data.type === "grid";
    var standaloneUrl = host.getAttribute("data-standalone");
    var uid = "dg-" + id + "-" + Math.random().toString(36).slice(2, 7);

    var state = { hoveredId: null, lockedId: null };
    var itemMap = {};
    var itemEls = {};
    var edgeEls = [];

    if (isGrid) {
      (data.banners || []).forEach(function (b) { itemMap[b.id] = b; });
      (data.categories || []).forEach(function (c) {
        (c.tools || []).forEach(function (t) { itemMap[t.id] = t; });
      });
    } else {
      (data.nodes || []).forEach(function (n) { itemMap[n.id] = n; });
    }

    var hintKey = isGrid ? UI.hintGrid : UI.hintFlow;
    var root = htmlEl("div", "dg-root", null, host);
    var toolbar = htmlEl("div", "dg-toolbar", null, root);
    var hintWrap = htmlEl("span", "dg-hint", null, toolbar);
    htmlEl("span", "dg-hint-dot", null, hintWrap);
    var hintText = htmlEl("span", null, L(hintKey), hintWrap);
    var openLink = null;
    if (standaloneUrl) {
      openLink = htmlEl("a", "dg-open-link", L(UI.openFull), toolbar);
      openLink.href = standaloneUrl;
    }

    var stage = htmlEl("div", isGrid ? "dg-grid-stage" : "dg-stage", null, root);
    var inspector = htmlEl("div", "dg-inspector", null, root);
    inspector.setAttribute("aria-live", "polite");

    var svg = null;

    function bindInteractive(el, item) {
      el.addEventListener("pointerenter", function (ev) {
        if (ev.pointerType === "touch") return;
        if (!state.lockedId) {
          state.hoveredId = item.id;
          updateView();
        }
      });
      el.addEventListener("pointerleave", function (ev) {
        if (ev.pointerType === "touch") return;
        if (!state.lockedId && state.hoveredId === item.id) {
          state.hoveredId = null;
          updateView();
        }
      });
      el.addEventListener("click", function (ev) {
        ev.stopPropagation();
        if (item.action && switchTabOrNavigate(host, item)) return;
        if (state.lockedId === item.id) {
          state.lockedId = null;
          state.hoveredId = null;
        } else {
          state.lockedId = item.id;
        }
        updateView();
      });
      el.addEventListener("focus", function () {
        if (!state.lockedId) {
          state.hoveredId = item.id;
          updateView();
        }
      });
      el.addEventListener("blur", function () {
        if (!state.lockedId && state.hoveredId === item.id) {
          state.hoveredId = null;
          updateView();
        }
      });
      el.addEventListener("keydown", function (ev) {
        if (ev.key === "Enter" || ev.key === " ") {
          ev.preventDefault();
          if (item.action && switchTabOrNavigate(host, item)) return;
          if (state.lockedId === item.id) {
            state.lockedId = null;
            state.hoveredId = null;
          } else {
            state.lockedId = item.id;
          }
          updateView();
        } else if (ev.key === "Escape") {
          state.lockedId = null;
          state.hoveredId = null;
          updateView();
        }
      });
    }

    function buildSvg() {
      stage.innerHTML = "";
      itemEls = {};
      edgeEls = [];

      svg = svgEl("svg", {
        class: "dg-svg",
        viewBox: data.viewBox,
        role: "group",
        "aria-label": L(data.title),
      }, stage);

      var defs = svgEl("defs", null, svg);
      TONES.forEach(function (tone) {
        var m = svgEl("marker", {
          id: uid + "-arr-" + tone,
          viewBox: "0 0 10 10",
          refX: "8.2",
          refY: "5",
          markerWidth: "6",
          markerHeight: "6",
          orient: "auto-start-reverse",
        }, defs);
        svgEl("path", {
          d: "M 0 1.4 L 8.5 5 L 0 8.6 z",
          class: "dg-marker-" + tone,
        }, m);
      });

      var vb = data.viewBox.split(/\s+/).map(Number);
      var bg = svgEl("rect", {
        x: 0,
        y: 0,
        width: vb[2] || 1240,
        height: vb[3] || 420,
        fill: "transparent",
      }, svg);
      bg.addEventListener("click", function () {
        if (state.lockedId || state.hoveredId) {
          state.lockedId = null;
          state.hoveredId = null;
          updateView();
        }
      });

      // Group containers underneath edges & nodes
      if (data.groups && data.groups.length) {
        var groupLayer = svgEl("g", { class: "dg-groups" }, svg);
        data.groups.forEach(function (grp) {
          var g = svgEl("g", { class: "dg-group", "data-tone": grp.tone || "muted" }, groupLayer);
          var rAttrs = {
            class: "dg-group-rect",
            x: grp.x,
            y: grp.y,
            width: grp.w,
            height: grp.h,
            rx: 11,
          };
          if (grp.dashed) rAttrs["stroke-dasharray"] = "6 4";
          svgEl("rect", rAttrs, g);
          if (grp.label) {
            var lbl = svgEl("text", { x: grp.x + 14, y: grp.y + 19, class: "dg-group-label" }, g);
            lbl.textContent = L(grp.label);
          }
        });
      }

      // Edges
      var edgeLayer = svgEl("g", { class: "dg-edges" }, svg);
      (data.edges || []).forEach(function (e) {
        var tone = e.tone || "muted";
        var g = svgEl("g", { class: "dg-edge", "data-tone": tone }, edgeLayer);
        var refs = e.nodes ? e.nodes.slice() : [e.from, e.to].filter(Boolean);
        var paths = e.paths || (e.d ? [{ d: e.d, arrow: e.arrow !== false, arrowStart: !!e.arrowStart }] : []);
        paths.forEach(function (p) {
          var attrs = { d: p.d };
          if (e.dashed || p.dashed) attrs["stroke-dasharray"] = "5 4";
          if (p.arrow !== false) attrs["marker-end"] = "url(#" + uid + "-arr-" + tone + ")";
          if (p.arrowStart || e.arrowStart) attrs["marker-start"] = "url(#" + uid + "-arr-" + tone + ")";
          svgEl("path", attrs, g);
        });
        edgeEls.push({ el: g, nodes: refs });
      });

      // Nodes
      var nodeLayer = svgEl("g", { class: "dg-nodes" }, svg);
      (data.nodes || []).forEach(function (n) {
        var hasBadge = !!n.badge;
        var g = svgEl("g", {
          class: "dg-node",
          role: "button",
          tabindex: "0",
          "data-id": n.id,
          "data-tone": n.tone || "muted",
          "data-tint": n.tint ? "true" : null,
          "aria-label": L(n.title) + (n.sub ? " — " + L(n.sub) : ""),
        }, nodeLayer);

        var rectAttrs = {
          class: "dg-node-rect",
          x: n.x,
          y: n.y,
          width: n.w,
          height: n.h,
          rx: n.action ? 8 : 10,
        };
        if (n.dashed) rectAttrs["stroke-dasharray"] = "5 4";
        svgEl("rect", rectAttrs, g);

        var padX = 14;
        var cy = n.y + n.h / 2;
        if (n.action) {
          var aEl = svgEl("text", { x: n.x + n.w / 2, y: cy + 4, "text-anchor": "middle", class: "dg-t-action" }, g);
          aEl.textContent = L(n.title);
        } else if (hasBadge) {
          var bText = svgEl("text", { x: n.x + padX, y: cy - 7, class: "dg-t-badge" }, g);
          bText.textContent = L(n.badge);
          var tText = svgEl("text", { x: n.x + padX, y: cy + 13, class: "dg-t-title" + (n.h <= 52 ? " is-compact" : "") }, g);
          tText.textContent = L(n.title);
        } else {
          var tEl = svgEl("text", { x: n.x + padX, y: cy + 5, class: "dg-t-title" + (n.h <= 52 ? " is-compact" : "") }, g);
          tEl.textContent = L(n.title);
        }

        bindInteractive(g, n);
        itemEls[n.id] = g;
      });
    }

    function buildGrid() {
      stage.innerHTML = "";
      itemEls = {};
      edgeEls = [];

      stage.addEventListener("click", function () {
        if (state.lockedId || state.hoveredId) {
          state.lockedId = null;
          state.hoveredId = null;
          updateView();
        }
      });

      if (data.banners && data.banners.length) {
        var bRow = htmlEl("div", "dg-banner-row", null, stage);
        data.banners.forEach(function (b) {
          var btn = htmlEl("button", "dg-banner", null, bRow);
          btn.type = "button";
          btn.setAttribute("data-id", b.id);
          btn.setAttribute("data-tone", b.tone || "muted");
          btn.setAttribute("aria-pressed", "false");
          if (b.badge) htmlEl("span", "dg-banner-badge", L(b.badge), btn);
          htmlEl("span", "dg-banner-title", L(b.title), btn);
          bindInteractive(btn, b);
          itemEls[b.id] = btn;
        });
      }

      var cGrid = htmlEl("div", "dg-cat-grid", null, stage);
      (data.categories || []).forEach(function (cat) {
        var card = htmlEl("section", "dg-cat-card", null, cGrid);
        card.setAttribute("data-tone", cat.tone || "muted");
        if (cat.highlight) card.setAttribute("data-highlight", "true");

        var head = htmlEl("div", "dg-cat-head", null, card);
        htmlEl("h4", "dg-cat-title", L(cat.title), head);
        if (cat.count) htmlEl("span", "dg-cat-count", L(cat.count), head);

        var list = htmlEl("div", "dg-tool-list", null, card);
        (cat.tools || []).forEach(function (tool) {
          var btn = htmlEl("button", "dg-tool-chip" + (tool.wide ? " is-wide" : ""), null, list);
          btn.type = "button";
          btn.setAttribute("data-id", tool.id);
          btn.setAttribute("data-tone", tool.tone || cat.tone || "muted");
          if (tool.dashed) btn.setAttribute("data-dashed", "true");
          btn.setAttribute("aria-pressed", "false");
          htmlEl("span", null, L(tool.title), btn);
          if (tool.tag) {
            var tg = htmlEl("span", "dg-tool-tag", L(tool.tag), btn);
            tg.setAttribute("data-tone", tool.tagTone || tool.tone || cat.tone || "muted");
          }
          bindInteractive(btn, tool);
          itemEls[tool.id] = btn;
        });
      });
    }

    function renderInspector(activeId) {
      inspector.innerHTML = "";
      if (!activeId || !itemMap[activeId]) {
        var head = htmlEl("div", "dg-insp-head", null, inspector);
        htmlEl("span", "dg-pill", L(UI.overviewBadge), head).setAttribute("data-tone", data.overviewTone || "cyan");
        htmlEl("h4", "dg-insp-title", L(data.title), head);
        htmlEl("p", "dg-insp-lead", L(data.takeaway), inspector);
        if (data.legend && data.legend.length) {
          var leg = htmlEl("div", "dg-legend", null, inspector);
          data.legend.forEach(function (item) {
            var li = htmlEl("span", "dg-legend-item", null, leg);
            htmlEl("span", "dg-swatch", null, li).setAttribute("data-tone", item.tone || "muted");
            htmlEl("span", null, L(item.label), li);
          });
        }
        return;
      }

      var node = itemMap[activeId];
      var h = htmlEl("div", "dg-insp-head", null, inspector);
      var pillLabel = L(node.category || node.badge || node.tag || UI.overviewBadge);
      htmlEl("span", "dg-pill", pillLabel, h).setAttribute("data-tone", node.tone || "muted");
      htmlEl("h4", "dg-insp-title", L(node.title), h);
      if (state.lockedId === activeId) {
        var btn = htmlEl("button", "dg-lock-btn", L(UI.locked), h);
        btn.type = "button";
        btn.addEventListener("click", function () {
          state.lockedId = null;
          state.hoveredId = null;
          updateView();
        });
      }

      if (node.sub) {
        htmlEl("p", "dg-insp-sub", L(node.sub), inspector);
      }
      if (node.lead) {
        htmlEl("p", "dg-insp-lead", L(node.lead), inspector);
      }
      var bullets = node.details ? L(node.details) : null;
      if (Array.isArray(bullets) && bullets.length) {
        var ul = htmlEl("ul", "dg-bullets" + (bullets.length >= 3 ? " is-two-col" : ""), null, inspector);
        bullets.forEach(function (line) {
          htmlEl("li", null, line, ul);
        });
      }
      var metrics = node.metrics ? L(node.metrics) : null;
      if (Array.isArray(metrics) && metrics.length) {
        var row = htmlEl("div", "dg-metrics", null, inspector);
        metrics.forEach(function (m) {
          htmlEl("span", "dg-metric", m, row);
        });
      }
    }

    function updateView() {
      var activeId = state.lockedId || state.hoveredId;

      if (isGrid) {
        stage.classList.toggle("has-focus", !!activeId);
        Object.keys(itemEls).forEach(function (nid) {
          var el = itemEls[nid];
          el.classList.toggle("is-active", nid === activeId);
          el.setAttribute("aria-pressed", String(state.lockedId === nid));
        });
      } else {
        var related = {};
        if (activeId) {
          svg.classList.add("has-focus");
          edgeEls.forEach(function (item) {
            var hit = item.nodes.indexOf(activeId) >= 0;
            item.el.classList.toggle("is-lit", hit);
            if (hit) {
              item.nodes.forEach(function (rid) { related[rid] = true; });
            }
          });
          Object.keys(itemEls).forEach(function (nid) {
            var el = itemEls[nid];
            var isActive = nid === activeId;
            el.classList.toggle("is-active", isActive);
            el.classList.toggle("is-related", !isActive && !!related[nid]);
            el.setAttribute("aria-pressed", String(state.lockedId === nid));
          });
        } else {
          svg.classList.remove("has-focus");
          edgeEls.forEach(function (item) { item.el.classList.remove("is-lit"); });
          Object.keys(itemEls).forEach(function (nid) {
            var el = itemEls[nid];
            el.classList.remove("is-active", "is-related");
            el.setAttribute("aria-pressed", "false");
          });
        }
      }

      renderInspector(activeId);
    }

    var lastWidth = 0;
    var lastHeight = 0;
    function lockInspectorHeight() {
      var w = root.clientWidth;
      if (w < 100) return;
      lastWidth = w;
      lastHeight = document.documentElement.clientHeight;
      var savedActive = state.lockedId || state.hoveredId;
      inspector.style.height = "";
      if (svg) svg.style.maxHeight = "";
      var maxH = 196;
      renderInspector(null);
      maxH = Math.max(maxH, Math.ceil(inspector.getBoundingClientRect().height));
      Object.keys(itemMap).forEach(function (itemId) {
        renderInspector(itemId);
        maxH = Math.max(maxH, Math.ceil(inspector.getBoundingClientRect().height));
      });
      renderInspector(savedActive);
      /* Figure and description should fit the window together: first the figure gives a little, then the description
       * scrolls inside. Beside a figure that is still too tall it sticks to the bottom of the window. */
      var view = clearView();
      var over = stage.offsetHeight + maxH - (view.bottom - view.top);
      if (svg && over > 0 && w > 780) {
        var full = svg.getBoundingClientRect().height;
        var give = Math.min(over, full * 0.12);
        svg.style.maxHeight = full - give + "px";
        over -= give;
      }
      if (over > 0) maxH = Math.min(maxH, Math.max(196, maxH - over, isGrid ? (view.bottom - view.top) * 0.4 : 0));
      inspector.style.height = maxH + "px";
      inspector.style.bottom = view.foot + "px";
      inspector.classList.toggle("is-sticky", stage.offsetHeight + maxH > view.bottom - view.top + 1);
    }

    function build() {
      if (isGrid) buildGrid();
      else buildSvg();
    }

    document.addEventListener("keydown", function (ev) {
      if (ev.key === "Escape" && (state.lockedId || state.hoveredId)) {
        state.lockedId = null;
        state.hoveredId = null;
        updateView();
      }
    });

    document.addEventListener("armigo:langchange", function () {
      hintText.textContent = L(hintKey);
      if (openLink) openLink.textContent = L(UI.openFull);
      build();
      updateView();
      lockInspectorHeight();
    });

    if (typeof ResizeObserver !== "undefined") {
      new ResizeObserver(function () {
        var w = root.clientWidth;
        if (w >= 100 && w !== lastWidth) {
          lockInspectorHeight();
        }
      }).observe(root);
    }
    window.addEventListener("resize", function () {
      if (document.documentElement.clientHeight !== lastHeight) lockInspectorHeight();
    });

    build();
    updateView();
    lockInspectorHeight();
  }

  window.ARMIGO_DIAGRAM_MOUNT = mount;

  document.addEventListener("DOMContentLoaded", function () {
    document.querySelectorAll("[data-diagram]").forEach(mount);
  });
})();

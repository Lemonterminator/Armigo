/* Engineering overview timeline: positions milestones by date, stacks labels so they
 * never overlap, and shows one detail card at a time. All text lives in the markup
 * (translated by prefs.js), so this file only does layout and interaction.
 */
(function () {
  "use strict";

  var DAY = 86400000;
  var TIER_H = 26; // px between stacked label tiers
  var LABEL_TOP = 36; // first label tier offset inside a lane
  var GAP = 10; // min horizontal gap between labels in one tier

  function parse(d) {
    var p = d.split("-");
    return Date.UTC(+p[0], +p[1] - 1, +p[2]);
  }

  function T(s) {
    return window.ARMIGO_PREFS ? window.ARMIGO_PREFS.t(s) : s;
  }

  function init() {
    var section = document.getElementById("timeline");
    if (!section) return;
    var grid = section.querySelector(".tl-grid");
    var axis = section.querySelector(".tl-axis");
    var t0 = parse(grid.getAttribute("data-start"));
    var t1 = parse(grid.getAttribute("data-end"));
    var days = Math.round((t1 - t0) / DAY) + 1;

    var SPREAD = 18; // px between same-day milestones in one row, centred on the day

    buildAxis(axis, grid, t0, days);

    var rows = Array.prototype.slice.call(section.querySelectorAll(".tl-row"));
    rows.forEach(function (row) {
      var lane = row.querySelector(".tl-lane");
      var span = row.querySelector(".tl-span");
      var s = Math.round((parse(row.getAttribute("data-start")) - t0) / DAY);
      var e = Math.round((parse(row.getAttribute("data-end")) - t0) / DAY);
      span.style.left = (s / days) * 100 + "%";
      span.style.width = ((e - s + 1) / days) * 100 + "%";

      var ms = Array.prototype.slice.call(row.querySelectorAll(".tl-ms"));
      var byDay = {};
      ms.forEach(function (b) {
        var d = Math.round((parse(b.getAttribute("data-date")) - t0) / DAY);
        (byDay[d] = byDay[d] || []).push(b);
      });
      Object.keys(byDay).forEach(function (d) {
        var list = byDay[d];
        list.forEach(function (b, k) {
          b._day = +d;
          b._off = k - (list.length - 1) / 2;
        });
      });
      lane._ms = ms;
    });

    const detail = section.querySelector(".tl-detail");
    const scroller = section.querySelector(".tl-scroll");
    function layout() {
      detail.style.width = scroller.clientWidth + "px";
      rows.forEach(function (row) {
        var lane = row.querySelector(".tl-lane");
        var W = lane.clientWidth;
        var ms = lane._ms;
        var tiers = []; // right edge of last label per tier
        ms.forEach(function (b) {
          var label = b.querySelector(".tl-ms-label");
          b.classList.remove("is-left", "is-right");
          var x = ((b._day + 0.5) / days) * W + b._off * SPREAD;
          b.style.left = x + "px";
          var w = label.offsetWidth;
          var x0 = x - w / 2;
          if (x0 < 6) {
            b.classList.add("is-left");
            x0 = x - 12;
          } else if (x0 + w > W - 6) {
            b.classList.add("is-right");
            x0 = x - w + 12;
          }
          var tier = 0;
          while (tier < tiers.length && tiers[tier] + GAP > x0) tier++;
          tiers[tier] = x0 + w;
          label.style.top = LABEL_TOP + tier * TIER_H + "px";
          label.style.setProperty("--tl-stem", 6 + tier * TIER_H + "px");
        });
        lane.style.minHeight = LABEL_TOP + Math.max(1, tiers.length) * TIER_H + 8 + "px";
      });
    }

    // Detail card switching
    var buttons = Array.prototype.slice.call(section.querySelectorAll(".tl-ms"));
    var cards = Array.prototype.slice.call(section.querySelectorAll(".tl-card"));
    function select(btn, focusCard) {
      var id = btn.getAttribute("data-target");
      buttons.forEach(function (b) {
        var on = b === btn;
        b.classList.toggle("is-active", on);
        b.setAttribute("aria-pressed", on ? "true" : "false");
      });
      cards.forEach(function (c) {
        c.hidden = c.id !== id;
      });
      // Keep the selected record beside its milestone, even on a narrow screen.
      const row = btn.closest(".tl-row");
      if (row.nextElementSibling !== detail) row.after(detail);
      if (focusCard) {
        var br = btn.getBoundingClientRect();
        var sr = scroller.getBoundingClientRect();
        if (br.left < sr.left + 260 || br.right > sr.right - 20) {
          scroller.scrollLeft += br.left - sr.left - sr.width / 2;
        }
      }
    }
    buttons.forEach(function (b) {
      b.addEventListener("click", function () {
        select(b, false);
      });
    });
    section.querySelector(".tl-grid").addEventListener("keydown", function (ev) {
      if (ev.key !== "ArrowRight" && ev.key !== "ArrowLeft") return;
      var i = buttons.indexOf(document.activeElement);
      if (i < 0) return;
      ev.preventDefault();
      var next = buttons[(i + (ev.key === "ArrowRight" ? 1 : -1) + buttons.length) % buttons.length];
      next.focus();
      select(next, true);
    });

    // Start with the latest milestone.
    select(buttons[buttons.length - 1], false);

    layout();
    var raf = 0;
    // While the archive is collapsed its lanes have no measurable width.
    section.querySelector(".build-history")?.addEventListener("toggle", function (event) {
      if (event.target.open) layout();
    });
    window.addEventListener("resize", function () {
      cancelAnimationFrame(raf);
      raf = requestAnimationFrame(layout);
    });
    // prefs.js fires langchange before swapping text; re-measure afterwards.
    document.addEventListener("armigo:langchange", function () {
      setTimeout(function () {
        buildAxis(axis, grid, t0, days);
        layout();
      }, 0);
    });
    if (document.fonts && document.fonts.ready) document.fonts.ready.then(layout);
  }

  function buildAxis(axis, grid, t0, days) {
    axis.innerHTML = "";
    var old = grid.querySelector(".tl-gridlines");
    if (old) old.remove();
    var lines = document.createElement("div");
    lines.className = "tl-gridlines";
    lines.setAttribute("aria-hidden", "true");
    for (var i = 0; i < days; i++) {
      var d = new Date(t0 + i * DAY);
      var m = d.getUTCMonth() + 1;
      var dd = d.getUTCDate();
      var left = ((i + 0.5) / days) * 100 + "%";
      var tick = document.createElement("span");
      tick.className = "tl-tick" + (i % 2 ? " is-minor" : "");
      tick.style.left = left;
      tick.textContent = m + "/" + dd;
      axis.appendChild(tick);
      if (i % 7 === 0) {
        var wk = document.createElement("span");
        wk.className = "tl-week";
        wk.style.left = (i / days) * 100 + "%";
        var lab = document.createElement("span");
        lab.className = "tl-week-label";
        lab.textContent = T("第 " + (i / 7 + 1) + " 周");
        wk.appendChild(lab);
        axis.appendChild(wk);
      }
      var gl = document.createElement("span");
      gl.style.left = (i / days) * 100 + "%";
      if (i % 7 === 0) gl.className = "is-week";
      lines.appendChild(gl);
    }
    grid.appendChild(lines);
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();

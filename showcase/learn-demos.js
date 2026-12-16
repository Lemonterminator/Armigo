/* Learn page demos: IK target dragging, behaviour cloning vs DAgger drift, and the PPO / GRPO / DSRL switch.
 * All labels live in learn.html so prefs.js translates them; this file only writes numbers and geometry. */
(function () {
  "use strict";

  const NS = "http://www.w3.org/2000/svg";
  const D2R = Math.PI / 180;
  const still = window.matchMedia("(prefers-reduced-motion: reduce)");

  function el(tag, attrs, parent) {
    const n = document.createElementNS(NS, tag);
    Object.keys(attrs || {}).forEach(function (k) {
      n.setAttribute(k, String(attrs[k]));
    });
    if (parent) parent.appendChild(n);
    return n;
  }

  function clamp(v, lo, hi) {
    return Math.max(lo, Math.min(hi, v));
  }

  /* ---------------------------------------------------------------- inverse kinematics */
  function initIk() {
    const svg = document.getElementById("ik-stage");
    if (!svg) return;
    const root = svg.closest(".demo-ik");

    /* SO-101 side view, the same numbers as ik-lab.js (mm, degrees). */
    const R0 = 69.2, Z0 = 116.6, L1 = 116.0, L2 = 135.0, L3 = 159.7, BASE = 76.0, OFF2 = -73.8, OFF3 = 2.8;
    const LIM = [[-100, 100], [-96.8, 96.8], [-95, 95]];
    const START = [11.5, -51.6, 85.9];
    const VIEW = { r0: -40, z0: -40, s: 1.05, x: 60, y: 446 };
    const px = function (r) { return VIEW.x + (r - VIEW.r0) * VIEW.s; };
    const py = function (z) { return VIEW.y - (z - VIEW.z0) * VIEW.s; };

    function fk(q) {
      const a = (BASE - q[0]) * D2R, b = a + (OFF2 - q[1]) * D2R, c = b + (OFF3 - q[2]) * D2R;
      const p1 = [R0 + L1 * Math.cos(a), Z0 + L1 * Math.sin(a)];
      const p2 = [p1[0] + L2 * Math.cos(b), p1[1] + L2 * Math.sin(b)];
      return { pts: [[R0, Z0], p1, p2, [p2[0] + L3 * Math.cos(c), p2[1] + L3 * Math.sin(c)]], phi: c };
    }

    function error(q, t, down) {
      const f = fk(q), tip = f.pts[3];
      const e = [t[0] - tip[0], t[1] - tip[1]];
      // 100 mm per radian puts the direction error on the same scale as the position error.
      if (down) e.push(100 * Math.atan2(Math.sin(-Math.PI / 2 - f.phi), Math.cos(-Math.PI / 2 - f.phi)));
      return { e: e, f: f };
    }

    function gauss(A, b) {
      const n = b.length;
      for (let c = 0; c < n; c++) {
        let p = c;
        for (let r = c + 1; r < n; r++) if (Math.abs(A[r][c]) > Math.abs(A[p][c])) p = r;
        [A[c], A[p]] = [A[p], A[c]];
        [b[c], b[p]] = [b[p], b[c]];
        for (let r = c + 1; r < n; r++) {
          const m = A[r][c] / A[c][c];
          for (let k = c; k < n; k++) A[r][k] -= m * A[c][k];
          b[r] -= m * b[c];
        }
      }
      for (let r = n - 1; r >= 0; r--) {
        for (let k = r + 1; k < n; k++) b[r] -= A[r][k] * b[k];
        b[r] /= A[r][r];
      }
      return b;
    }

    /* dq = J^T (J J^T + lambda^2 I)^-1 e, clipped to the joint limits after every step. */
    function solve(t, seed, lam, down) {
      let q = seed.slice(), top = { all: Infinity, i: 0 };
      const path = [q.slice()];
      for (let it = 0; it < 200; it++) {
        const r = error(q, t, down), tip = r.f.pts[3];
        const all = Math.hypot.apply(null, r.e);
        if (all < top.all) top = { all: all, i: path.length - 1 };
        if (all < 0.5) break;
        const J = r.e.map(function () { return [0, 0, 0]; });
        for (let j = 0; j < 3; j++) {
          const o = r.f.pts[j]; // every joint angle decreases the link direction, hence the sign
          J[0][j] = (tip[1] - o[1]);
          J[1][j] = -(tip[0] - o[0]);
          if (down) J[2][j] = -100;
        }
        const A = J.map(function (a, i) {
          return J.map(function (b, k) {
            return a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + (i === k ? lam * lam : 0);
          });
        });
        const y = gauss(A, r.e.slice());
        const next = q.map(function (v, j) {
          let d = 0;
          for (let i = 0; i < y.length; i++) d += J[i][j] * y[i];
          return clamp(v + d / D2R, LIM[j][0], LIM[j][1]);
        });
        const moved = Math.hypot(next[0] - q[0], next[1] - q[1], next[2] - q[2]);
        q = next;
        path.push(q.slice());
        if (moved < 1e-3) break;
      }
      // Out of reach the iteration can wander, so stop at the closest pose it found, not the last one.
      if (Math.hypot.apply(null, error(q, t, down).e) > top.all) {
        path.length = top.i + 1;
        q = path[top.i].slice();
      }
      const end = error(q, t, down).e;
      return { q: q, path: path, err: Math.hypot(end[0], end[1]), all: Math.hypot.apply(null, end) };
    }

    const pick = function (s) { return root.querySelector(s); };
    const lamIn = pick("[data-ik-lam]"), downIn = pick("[data-ik-down]"), play = pick("[data-ik-play]");
    const dots = root.querySelectorAll("[data-ik-dot]"), outs = root.querySelectorAll("[data-ik-q]");

    el("line", { x1: 10, x2: 630, y1: py(0), y2: py(0), class: "e base" }, svg);
    el("rect", { x: px(R0) - 24, y: py(Z0), width: 48, height: py(0) - py(Z0), rx: 8, class: "n" }, svg);
    const ghosts = el("g", { class: "ik-ghosts" }, svg);
    const gap = el("line", { class: "e bad dash" }, svg);
    const arm = el("polyline", { class: "e arm one" }, svg);
    const joints = [0, 1, 2].map(function () { return el("circle", { r: 8, class: "d joint" }, svg); });
    const grip = el("path", { class: "e ik-grip" }, svg);
    const target = el("g", { class: "ik-target", tabindex: 0, role: "img", "aria-label": ARMIGO_PREFS.t("目标点，用方向键移动") }, svg);
    el("circle", { r: 26, class: "ik-hit" }, target);
    el("circle", { r: 14, class: "ring" }, target);
    el("circle", { r: 5, class: "d hot" }, target);

    let t = [262, 60], last = null, timer = 0;

    function points(q) {
      return fk(q).pts.map(function (p) { return px(p[0]).toFixed(1) + "," + py(p[1]).toFixed(1); }).join(" ");
    }

    function draw(q) {
      const f = fk(q), tip = f.pts[3];
      arm.setAttribute("points", points(q));
      joints.forEach(function (c, i) {
        c.setAttribute("cx", px(f.pts[i][0]));
        c.setAttribute("cy", py(f.pts[i][1]));
      });
      const ux = Math.cos(f.phi), uy = -Math.sin(f.phi), x = px(tip[0]), y = py(tip[1]);
      grip.setAttribute("d", [-1, 1].map(function (s) {
        const bx = x - ux * 14 - uy * 9 * s, by = y - uy * 14 + ux * 9 * s;
        return "M" + (x - ux * 14) + " " + (y - uy * 14) + " L" + bx + " " + by + " L" + (bx + ux * 18) + " " + (by + uy * 18);
      }).join(" "));
      gap.setAttribute("x1", x);
      gap.setAttribute("y1", y);
      gap.setAttribute("x2", px(t[0]));
      gap.setAttribute("y2", py(t[1]));
      q.forEach(function (v, i) {
        outs[i].textContent = v.toFixed(0) + "°";
        dots[i].style.left = ((v - LIM[i][0]) / (LIM[i][1] - LIM[i][0])) * 100 + "%";
      });
    }

    function report(err, it, ok) {
      pick("[data-ik-err]").textContent = err.toFixed(1);
      pick("[data-ik-it]").textContent = String(it);
      pick("[data-ik-ok]").hidden = !ok;
      pick("[data-ik-no]").hidden = ok;
      gap.style.display = err < 1.5 ? "none" : "";
    }

    function update() {
      window.clearTimeout(timer);
      ghosts.textContent = "";
      const lam = 4 * Math.pow(60, lamIn.value / 100); // 4 .. 240 mm
      let best = solve(t, START, lam, downIn.checked);
      // A joint limit can trap the solver: try two other elbow shapes, as our own solver retries looser settings.
      [[60, -60, 20], [-40, 60, 60], [40, 40, -20]].forEach(function (s) {
        if (best.all < 1) return;
        const other = solve(t, s, lam, downIn.checked);
        if (other.all < best.all - 0.5) best = other;
      });
      // Still out of reach: finish with heavy damping, which settles at the nearest pose instead of jumping past it.
      if (best.all >= 1) {
        const calm = solve(t, best.q, 240, downIn.checked);
        if (calm.all < best.all) best = { q: calm.q, path: best.path.concat(calm.path.slice(1)), err: calm.err, all: calm.all };
      }
      last = best;
      target.setAttribute("transform", "translate(" + px(t[0]) + " " + py(t[1]) + ")");
      draw(best.q);
      report(best.err, best.path.length - 1, best.all < 1);
    }

    function moveTo(r, z) {
      t = [clamp(r, 0, 455), clamp(z, 0, 290)];
      update();
    }

    function fromEvent(ev) {
      const m = svg.getScreenCTM().inverse();
      const p = new DOMPoint(ev.clientX, ev.clientY).matrixTransform(m);
      moveTo((p.x - VIEW.x) / VIEW.s + VIEW.r0, (VIEW.y - p.y) / VIEW.s + VIEW.z0);
    }

    target.addEventListener("pointerdown", function (ev) {
      ev.preventDefault();
      target.focus({ preventScroll: true });
      target.setPointerCapture(ev.pointerId);
    });
    target.addEventListener("pointermove", function (ev) {
      if (target.hasPointerCapture(ev.pointerId)) fromEvent(ev);
    });
    target.addEventListener("keydown", function (ev) {
      const d = { ArrowLeft: [-8, 0], ArrowRight: [8, 0], ArrowUp: [0, 8], ArrowDown: [0, -8] }[ev.key];
      if (!d) return;
      ev.preventDefault();
      moveTo(t[0] + d[0], t[1] + d[1]);
    });
    lamIn.addEventListener("input", update);
    downIn.addEventListener("change", update);
    document.addEventListener("armigo:langchange", function () {
      target.setAttribute("aria-label", ARMIGO_PREFS.t("目标点，用方向键移动"));
    });

    play.addEventListener("click", function () {
      update();
      const path = last.path, ok = last.all < 1;
      let i = 0;
      (function step() {
        if (i > 0) el("polyline", { points: points(path[i - 1]), class: "e ik-ghost" }, ghosts);
        const r = error(path[i], t, downIn.checked);
        draw(path[i]);
        report(Math.hypot(r.e[0], r.e[1]), i, ok && i === path.length - 1);
        if (++i < path.length) timer = window.setTimeout(step, still.matches ? 0 : clamp(2600 / path.length, 30, 420));
      })();
    });
    update();
  }

  /* ---------------------------------------------------------------- behaviour cloning vs DAgger */
  function initDrift() {
    const stages = Array.from(document.querySelectorAll("[data-drift]"));
    if (!stages.length) return;
    const push = document.querySelector("[data-drift-push]"), btn = document.querySelector("[data-drift-play]");
    const N = 70, KICK = 18, X0 = 26, DX = 5.9, MID = 128;
    const BAND = { bc: 13, dagger: 56 };
    const ref = function (i) { return MID + 34 * Math.sin((i / N) * Math.PI * 1.7 + 0.5); };
    const X = function (i) { return X0 + i * DX; };

    /* A toy student. Inside the covered band it steers back; outside, it no longer knows how and keeps drifting. */
    function run(width, kick) {
      const d = [0];
      for (let i = 1; i <= N; i++) {
        let v = d[i - 1];
        const sure = Math.exp(-(v / width) * (v / width));
        v += -0.12 * v * sure + 1.5 * Math.sign(v) * (1 - sure);
        if (i === KICK) v += kick;
        d.push(clamp(v, -110, 110));
      }
      return d;
    }

    const lanes = stages.map(function (svg) {
      const w = BAND[svg.getAttribute("data-drift")];
      const idx = Array.from({ length: N + 1 }, function (_, i) { return i; });
      const edge = function (s) { return idx.map(function (i) { return X(i).toFixed(1) + " " + (ref(i) + s * w).toFixed(1); }); };
      el("path", { d: "M" + edge(-1).join(" L") + " L" + edge(1).reverse().join(" L") + " Z", class: "band" }, svg);
      el("path", { d: "M" + idx.map(function (i) { return X(i).toFixed(1) + " " + ref(i).toFixed(1); }).join(" L"), class: "e dash" }, svg);
      el("rect", { x: X(N) - 11, y: ref(N) - 11, width: 22, height: 22, rx: 4, class: "drift-brick" }, svg);
      const kick = el("path", { class: "e hot thick", "marker-end": "url(#ar-hot)" }, svg);
      const trail = el("path", { class: "e acc thick" }, svg);
      const dot = el("circle", { r: 7, class: "d joint" }, svg);
      return { w: w, svg: svg, trail: trail, dot: dot, kick: kick, box: svg.parentNode };
    });

    let frame = 0;
    function verdict(l, state) {
      l.box.querySelector("[data-ok]").hidden = state !== "ok";
      l.box.querySelector("[data-no]").hidden = state !== "no";
      l.box.querySelector("[data-run]").hidden = state !== "run";
    }

    function paint(l, d, n) {
      l.trail.setAttribute("d", "M" + d.slice(0, n + 1).map(function (v, i) { return X(i).toFixed(1) + " " + (ref(i) + v).toFixed(1); }).join(" L"));
      l.dot.setAttribute("cx", X(n));
      l.dot.setAttribute("cy", ref(n) + d[n]);
      const big = Math.abs(d[KICK] - d[KICK - 1]) > 6;
      l.kick.style.display = n >= KICK && big ? "" : "none";
      l.kick.setAttribute("d", "M" + X(KICK) + " " + (ref(KICK) - 14) + " L" + X(KICK) + " " + (ref(KICK) + d[KICK] - 10));
    }

    function play(animate) {
      window.cancelAnimationFrame(frame);
      const kick = Number(push.value);
      const runs = lanes.map(function (l) { return run(l.w, kick); });
      const end = function (l, d) { verdict(l, Math.abs(d[N]) < 11 ? "ok" : "no"); };
      if (!animate || still.matches) {
        lanes.forEach(function (l, k) { paint(l, runs[k], N); end(l, runs[k]); });
        return;
      }
      lanes.forEach(function (l) { verdict(l, "run"); });
      let t0 = null;
      frame = window.requestAnimationFrame(function tick(now) {
        if (t0 === null) t0 = now;
        const n = Math.min(N, Math.floor((now - t0) / 34));
        lanes.forEach(function (l, k) {
          paint(l, runs[k], n);
          if (n === N) end(l, runs[k]);
        });
        if (n < N) frame = window.requestAnimationFrame(tick);
      });
    }
    btn.addEventListener("click", function () { play(true); });
    push.addEventListener("input", function () { play(false); });
    play(false);
  }

  /* ---------------------------------------------------------------- PPO / GRPO / DSRL switch */
  function initRl() {
    const root = document.querySelector(".rl-demo");
    if (!root) return;
    const tabs = Array.from(root.querySelectorAll("[data-rl]"));
    tabs.forEach(function (b) {
      b.addEventListener("click", function () {
        const m = b.getAttribute("data-rl");
        root.setAttribute("data-method", m);
        tabs.forEach(function (o) { o.setAttribute("aria-pressed", String(o === b)); });
        root.querySelectorAll("[data-rl-info]").forEach(function (d) { d.hidden = d.getAttribute("data-rl-info") !== m; });
      });
    });
  }

  /* ---------------------------------------------------------------- latency ladder */
  function initLatency() {
    const root = document.getElementById("lat-demo");
    if (!root) return;
    /* Measured medians: [round trip ms, model ms]. Key = graph, binary, compile, fuse. */
    const MS = {
      "0000": [195.2, 180.9], "0100": [184.8, 183.0],
      "1000": [47.7, 33.4], "1100": [35.2, 33.4],
      "1010": [34.1, 19.3], "1110": [21.3, 19.1],
      "1011": [32.2, 17.9], "1111": [19.8, 17.9]
    };
    const ORDER = ["graph", "binary", "compile", "fuse"];
    const NEEDS = { compile: "graph", fuse: "compile" };
    const FULL = 200;
    const FRAME = 1000 / 30;
    const box = {};
    ORDER.forEach(function (k) { box[k] = root.querySelector('[data-lat="' + k + '"]'); });
    const pick = function (s) { return root.querySelector(s); };
    let timer = 0;

    function bar(which, ms) {
      pick('[data-lat-model="' + which + '"]').style.width = (ms[1] / FULL) * 100 + "%";
      pick('[data-lat-net="' + which + '"]').style.width = ((ms[0] - ms[1]) / FULL) * 100 + "%";
    }

    function update() {
      ORDER.forEach(function (k) {
        const need = NEEDS[k];
        if (!need) return;
        box[k].disabled = !box[need].checked;
        if (box[k].disabled) box[k].checked = false;
      });
      const ms = MS[ORDER.map(function (k) { return box[k].checked ? "1" : "0"; }).join("")];
      bar("now", ms);
      pick("[data-lat-ms]").textContent = ms[0].toFixed(1);
      pick("[data-lat-frames]").textContent = (ms[0] / FRAME).toFixed(2);
      pick("[data-lat-x]").textContent = (MS["0000"][0] / ms[0]).toFixed(1);
      pick("[data-ok]").hidden = ms[0] > FRAME;
      pick("[data-no]").hidden = ms[0] <= FRAME;
    }

    ORDER.forEach(function (k) {
      box[k].addEventListener("change", function () {
        window.clearTimeout(timer);
        update();
      });
    });
    pick("[data-lat-play]").addEventListener("click", function () {
      window.clearTimeout(timer);
      ORDER.forEach(function (k) { box[k].checked = false; });
      update();
      let i = 0;
      timer = window.setTimeout(function next() {
        box[ORDER[i]].checked = true;
        update();
        i += 1;
        if (i < ORDER.length) timer = window.setTimeout(next, 1300);
      }, 900);
    });
    bar("base", MS["0000"]);
    update();
  }

  document.addEventListener("DOMContentLoaded", function () {
    initLatency();
    initIk();
    initDrift();
    initRl();
  });
})();

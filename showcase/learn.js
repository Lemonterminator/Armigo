/* Learn page: the route of stops with one topic beside it, and the deep dives (open by link). */
(function () {
  "use strict";

  /* One topic at a time beside the route. Without scripting the page shows all of them in order.
   * A topic with data-for is a side topic: it explains something used by that topic on the main line. */
  function route() {
    const T = window.ARMIGO_PREFS.t;
    const main = document.querySelector("main");
    const side = main.querySelector(".learn-hero");
    const steps = Array.from(document.querySelectorAll(".learn-step"));
    const topics = [];
    document.querySelectorAll(".learn-group").forEach(function (group, stop) {
      Array.from(group.querySelector(".wrap").children).forEach(function (el) {
        if (el.classList.contains("sec-head")) return;
        if (el.classList.contains("learn-topic")) {
          topics.push({ id: el.id, of: el.dataset.for, group: group, stop: stop, nodes: [], chip: side.querySelector('.learn-chips a[href="#' + el.id + '"]') });
        }
        topics[topics.length - 1].nodes.push(el); // demos and the "next" note belong to the topic before them
      });
    });
    const line = topics.filter(function (t) { return !t.of; });
    let current = null;

    function link(href, className, text) {
      const a = document.createElement("a");
      a.href = href;
      a.className = className;
      a.textContent = text;
      return a;
    }
    const back = link("#main-content", "btn learn-back", "");
    const strip = document.createElement("nav");
    strip.className = "learn-strip";
    steps.forEach(function (step, n) {
      strip.append(link(step.querySelector(".learn-step-head").hash, "stop-n", n));
    });
    const sides = document.createElement("div");
    sides.className = "learn-sides";
    const turn = document.createElement("div");

    function mark(els) {
      els.forEach(function (el, n) {
        el.classList.toggle("is-past", n < current.stop);
        el.classList.toggle("is-here", n === current.stop);
      });
    }
    /* Keep the current topic in view in the route without moving the page. */
    function reveal(a) {
      const y = a.getBoundingClientRect().top - side.getBoundingClientRect().top;
      if (y < 8 || y > side.clientHeight - 96) side.scrollTop += y - side.clientHeight / 3;
    }
    function labels() {
      back.textContent = T("全部主题");
      strip.setAttribute("aria-label", T("学习地图"));
      Array.from(strip.children).forEach(function (a, n) { a.setAttribute("aria-label", steps[n].querySelector("strong").textContent); });
      const owner = current.of || current.id;
      sides.replaceChildren(document.createElement("span"));
      sides.firstChild.textContent = T("顺便查");
      topics.forEach(function (t) {
        if (t.of === owner && t !== current) sides.append(link("#" + t.id, "small-btn", t.chip.textContent));
      });
      sides.hidden = sides.children.length < 2;
      const to = current.of ? topics.find(function (t) { return t.id === owner; }) : line[line.indexOf(current) - 1];
      turn.replaceChildren();
      turn.hidden = !to;
      if (to) turn.append(link("#" + to.id, "btn main", T(current.of ? "回到主线：" : "上一个：") + " " + to.chip.textContent));
    }
    /* A topic starts at the top of its panel, so the stop above it stays in view. */
    function place(el, first) {
      if (el && el.id !== current.id && el !== current.group && main !== el) el.scrollIntoView();
      else if (!first || el) scrollTo({ top: document.querySelector(".pages").offsetTop, behavior: "instant" }); // below the title screen
    }
    function show(first) {
      const id = decodeURIComponent(location.hash.slice(1));
      const el = id && document.getElementById(id);
      const hit = el && topics.find(function (t) {
        return t.group === el || t.nodes.some(function (n) { return n.contains(el); });
      });
      const next = hit || current || topics[0];
      main.toggleAttribute("data-open", !!hit);
      if (next !== current) {
        current = next;
        topics.forEach(function (t) {
          t.nodes.forEach(function (n) { n.hidden = t !== current; });
          t.group.hidden = t.group !== current.group;
          t.chip.removeAttribute("aria-current");
        });
        current.chip.setAttribute("aria-current", "true");
        mark(steps);
        mark(Array.from(strip.children));
        const wrap = current.group.querySelector(".wrap");
        const head = wrap.querySelector(".sec-head");
        head.classList.toggle("is-first", current.stop > 0 && head.nextElementSibling === current.nodes[0]);
        wrap.prepend(back, strip);
        const note = current.nodes[current.nodes.length - 1];
        if (note.classList.contains("learn-next")) note.before(sides);
        else wrap.append(sides);
        wrap.append(turn);
        labels();
        reveal(current.chip);
      }
      place(el, first);
    }

    main.classList.add("is-list");
    show(true);
    addEventListener("hashchange", function () { show(false); });
    /* On a direct visit the browser makes its own jump to the topic, past the stop. */
    addEventListener("load", function () {
      const el = location.hash.length > 1 && document.getElementById(decodeURIComponent(location.hash.slice(1)));
      if (el) setTimeout(function () { place(el, true); });
    });
    document.addEventListener("armigo:langchange", function () { setTimeout(labels); });
  }

  /* A link to a deep dive opens it. */
  function openFromHash() {
    const b = location.hash.length > 1 && document.getElementById(decodeURIComponent(location.hash.slice(1)));
    if (b && b.classList.contains("learn-mid") && !b.open) {
      b.open = true;
      b.scrollIntoView();
    }
  }

  document.addEventListener("DOMContentLoaded", function () {
    route();
    openFromHash();
    addEventListener("hashchange", openFromHash);
  });
})();

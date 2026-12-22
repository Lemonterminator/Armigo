/* Learn page: the topic list, and the deep dives (open all, open by link). */
(function () {
  "use strict";

  const STORE = "armigo.learn.mid";

  /* One topic at a time beside the list of topics. Without scripting the page shows all of them in order. */
  function list() {
    const main = document.querySelector("main");
    const chips = Array.from(document.querySelectorAll(".learn-chips a"));
    const topics = [];
    document.querySelectorAll(".learn-group > .wrap").forEach(function (wrap) {
      Array.from(wrap.children).forEach(function (el) {
        if (el.classList.contains("sec-head")) return;
        if (el.classList.contains("learn-topic")) topics.push({ id: el.id, group: wrap.parentElement, nodes: [] });
        topics[topics.length - 1].nodes.push(el); // a demo belongs to the topic before it
      });
    });
    const T = window.ARMIGO_PREFS.t;
    const back = document.createElement("a");
    back.className = "btn learn-back";
    back.href = "#main-content";
    const turn = document.createElement("nav");
    turn.className = "learn-turn";
    const side = main.querySelector(".learn-hero");
    let current = -1;

    function chip(i) {
      return chips.find(function (a) { return a.hash === "#" + topics[i].id; });
    }
    /* Keep the current topic in view in the list, clear of the fade, without moving the page. */
    function reveal(a) {
      const y = a.getBoundingClientRect().top - side.getBoundingClientRect().top;
      if (y < 8 || y > side.clientHeight - 96) side.scrollTop += y - side.clientHeight / 3;
    }
    function labels() {
      back.textContent = T("全部主题");
      turn.setAttribute("aria-label", T("上一个和下一个主题"));
      turn.replaceChildren();
      [[current - 1, "上一个：", "btn"], [current + 1, "下一个：", "btn main"]].forEach(function (x) {
        if (!topics[x[0]]) return turn.append(document.createElement("span"));
        const a = document.createElement("a");
        a.className = x[2];
        a.href = "#" + topics[x[0]].id;
        a.textContent = T(x[1]) + " " + chip(x[0]).textContent;
        turn.append(a);
      });
    }
    function show(first) {
      const id = decodeURIComponent(location.hash.slice(1));
      const el = id && document.getElementById(id);
      let next = topics.findIndex(function (t) {
        return el && (t.group === el || t.nodes.some(function (n) { return n.contains(el); }));
      });
      main.toggleAttribute("data-open", next >= 0);
      if (next < 0) next = Math.max(current, 0);
      if (next !== current) {
        current = next;
        topics.forEach(function (t, i) {
          t.nodes.forEach(function (n) { n.hidden = i !== next; });
        });
        document.querySelectorAll(".learn-group").forEach(function (g) { g.hidden = g !== topics[next].group; });
        chips.forEach(function (a) { a.removeAttribute("aria-current"); });
        chip(next).setAttribute("aria-current", "true");
        const wrap = topics[next].group.querySelector(".wrap");
        wrap.prepend(back);
        wrap.append(turn);
        reveal(chip(next));
        labels();
      }
      if (el && el.id !== topics[current].id && el !== topics[current].group && main !== el) el.scrollIntoView();
      else if (!first || el) scrollTo({ top: 0, behavior: "instant" });
    }

    main.classList.add("is-list");
    show(true);
    addEventListener("hashchange", function () { show(false); });
    document.addEventListener("armigo:langchange", function () { setTimeout(labels); });
  }

  function intermediate() {
    const blocks = Array.from(document.querySelectorAll(".learn-mid"));
    const button = document.querySelector("[data-mid-toggle]");

    function setAll(open) {
      blocks.forEach(function (b) {
        b.open = open;
      });
    }

    function label() {
      const open = blocks.every(function (b) {
        return b.open;
      });
      button.setAttribute("aria-pressed", String(open));
      button.querySelector("[data-when-open]").hidden = !open;
      button.querySelector("[data-when-closed]").hidden = open;
      return open;
    }

    function openFromHash() {
      const b = location.hash.length > 1 && document.getElementById(decodeURIComponent(location.hash.slice(1)));
      if (b && b.classList.contains("learn-mid") && !b.open) {
        b.open = true;
        b.scrollIntoView();
      }
    }

    try {
      if (localStorage.getItem(STORE) === "open") {
        setAll(true);
        /* The page just grew, so the browser's own jump to #something landed too early. */
        const target = location.hash.length > 1 && document.getElementById(decodeURIComponent(location.hash.slice(1)));
        if (target) target.scrollIntoView();
      }
    } catch (e) {
      /* private mode */
    }
    label();
    openFromHash();
    window.addEventListener("hashchange", openFromHash);
    blocks.forEach(function (b) {
      b.addEventListener("toggle", label);
    });
    button.addEventListener("click", function () {
      const open = !label();
      setAll(open);
      label();
      try {
        localStorage.setItem(STORE, open ? "open" : "closed");
      } catch (e) {
        /* private mode */
      }
    });
  }

  document.addEventListener("DOMContentLoaded", function () {
    list();
    intermediate();
  });
})();

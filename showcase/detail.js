/* Engineering detail pages: section highlight, detail menu, picture zoom, figure tabs. */
(function () {
  "use strict";

  function spy() {
    const links = Array.from(document.querySelectorAll(".home-nav a[data-spy]"));
    if (!links.length || !("IntersectionObserver" in window)) return;
    const nav = links[0].parentElement;
    const io = new IntersectionObserver(
      function (entries) {
        entries.forEach(function (entry) {
          const link = links.find(function (l) {
            return l.hash === "#" + entry.target.id;
          });
          link.classList.toggle("is-active", entry.isIntersecting);
          if (entry.isIntersecting) nav.scrollLeft = link.offsetLeft - (nav.clientWidth - link.offsetWidth) / 2;
        });
      },
      { rootMargin: "-35% 0px -64% 0px" }
    );
    links.forEach(function (l) {
      io.observe(document.querySelector(l.hash));
    });
  }

  function menu() {
    const m = document.getElementById("detail-menu");
    document.addEventListener("click", function (ev) {
      if (m.open && !m.contains(ev.target)) m.open = false;
    });
    document.addEventListener("keydown", function (ev) {
      if (ev.key !== "Escape" || !m.open) return;
      m.open = false;
      m.querySelector("summary").focus();
    });
  }

  function zoom() {
    const dlg = document.getElementById("zoom-dialog");
    const img = dlg.querySelector("img");
    const cap = dlg.querySelector("p");
    document.querySelectorAll("[data-zoom]").forEach(function (btn) {
      btn.addEventListener("click", function () {
        const own = btn.querySelector("img");
        const fig = btn.closest("figure");
        const text = fig.querySelector("figcaption");
        img.src = btn.getAttribute("data-zoom");
        img.alt = own.alt;
        cap.textContent = text ? text.textContent : "";
        dlg.dataset.ground = fig.classList.contains("is-dark") ? "dark" : fig.classList.contains("is-paper") ? "paper" : "";
        dlg.showModal();
      });
    });
    dlg.addEventListener("click", function (ev) {
      if (ev.target === dlg || ev.target.closest("[data-close]")) dlg.close();
    });
  }

  function tabs() {
    document.querySelectorAll("[data-tabs]").forEach(function (box) {
      const buttons = Array.from(box.querySelectorAll("[data-tab]"));
      buttons.forEach(function (b) {
        b.addEventListener("click", function () {
          buttons.forEach(function (o) {
            const on = o === b;
            o.classList.toggle("is-active", on);
            o.setAttribute("aria-selected", String(on));
            box.querySelector('[data-panel="' + o.dataset.tab + '"]').hidden = !on;
          });
        });
      });
    });
  }

  function wipe() {
    document.querySelectorAll("[data-wipe]").forEach(function (box) {
      const buttons = Array.from(box.querySelectorAll("button"));
      box.querySelector("input").addEventListener("input", function (ev) {
        box.style.setProperty("--x", ev.target.value + "%");
      });
      buttons.forEach(function (b) {
        b.addEventListener("click", function () {
          buttons.forEach(function (o) {
            o.classList.toggle("is-active", o === b);
            o.setAttribute("aria-pressed", String(o === b));
          });
          ["left", "right"].forEach(function (side) {
            box.querySelector('[data-side="' + side + '"]').src = b.dataset[side];
            box.querySelector('[data-name="' + side + '"]').textContent = b.dataset[side + "Name"];
          });
          window.ARMIGO_PREFS.refresh(box);
        });
      });
    });
  }

  /* site.js rewrites the simulator's text while it runs; keep it in the chosen language. */
  function translateLab() {
    const lab = document.getElementById("defect-detect");
    if (!lab || !window.ARMIGO_PREFS) return;
    new MutationObserver(function () {
      window.ARMIGO_PREFS.refresh(lab);
    }).observe(lab, { childList: true, characterData: true, subtree: true });
  }

  document.addEventListener("DOMContentLoaded", function () {
    spy();
    menu();
    zoom();
    tabs();
    wipe();
    translateLab();
  });
})();

/* Shared by every page: theme button, menus next to their buttons, tabs that follow the reader. */
(function () {
  "use strict";

  const prefs = window.ARMIGO_PREFS;

  function placeMenus() {
    document.querySelectorAll(".menu[popover]").forEach(function (menu) {
      const button = document.querySelector('[popovertarget="' + menu.id + '"]');
      menu.addEventListener("toggle", function (ev) {
        if (ev.newState !== "open") return;
        const b = button.getBoundingClientRect();
        const bottomBar = innerWidth < 600;
        const corner = b.top < innerHeight / 2 && b.left > innerWidth / 2;
        const left = corner ? b.right - menu.offsetWidth : bottomBar ? b.left + b.width / 2 - menu.offsetWidth / 2 : b.right + 12;
        const top = corner ? b.bottom + 12 : bottomBar ? b.top - menu.offsetHeight - 16 : b.top + b.height / 2 - menu.offsetHeight / 2;
        menu.style.left = Math.max(8, Math.min(left, innerWidth - menu.offsetWidth - 8)) + "px";
        menu.style.top = Math.max(8, Math.min(top, innerHeight - menu.offsetHeight - 8)) + "px";
        (menu.querySelector('[aria-pressed="true"], [aria-current]') || menu.firstElementChild).focus();
      });
      menu.addEventListener("click", function (ev) {
        if (!ev.target.closest("button, a")) return;
        menu.hidePopover();
        button.focus();
      });
    });
  }

  function theme() {
    document.querySelector("[data-theme-toggle]").addEventListener("click", function () {
      prefs.setTheme(prefs.theme === "dark" ? "light" : "dark");
    });
  }

  function tabs() {
    const bar = document.querySelector(".tabs");
    if (!bar) return;
    const links = Array.from(bar.querySelectorAll("a"));
    const sections = links.map(function (a) {
      return document.querySelector(a.hash);
    });
    let current = -1;
    function update() {
      const end = innerHeight + scrollY >= document.documentElement.scrollHeight - 4;
      let now = 0;
      sections.forEach(function (s, i) {
        if (s.getBoundingClientRect().top < innerHeight * 0.35) now = i;
      });
      if (end) now = links.length - 1;
      if (now === current) return;
      current = now;
      links.forEach(function (a, i) {
        if (i === now) a.setAttribute("aria-current", "true");
        else a.removeAttribute("aria-current");
      });
      bar.scrollTo({ left: links[now].offsetLeft - (bar.clientWidth - links[now].offsetWidth) / 2 });
    }
    addEventListener("scroll", update, { passive: true });
    addEventListener("resize", update);
    update();
  }

  /* Until a clip has its first data the browser keeps the full-screen button off. Load that when the clip comes near. */
  function videos() {
    if (!("IntersectionObserver" in window)) return;
    const near = new IntersectionObserver(function (entries) {
      entries.forEach(function (e) {
        if (!e.isIntersecting) return;
        near.unobserve(e.target);
        if (e.target.preload === "none") e.target.preload = "metadata";
      });
    }, { rootMargin: "50% 0px" });
    document.querySelectorAll('video[controls][preload="none"]').forEach(function (v) { near.observe(v); });
  }

  document.addEventListener("DOMContentLoaded", function () {
    videos();
    placeMenus();
    theme();
    tabs();
  });
})();

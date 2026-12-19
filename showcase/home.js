// Shared navigation and playback on the showcase and engineering overview.
(function () {
  "use strict";

  // Preserve incoming links to sections that moved off the original homepage.
  const moved = {
    "physics-sim": "sim.html#engines",
    "stage1-teacher": "sim.html#teacher",
    "stage2-agent": "agent.html#decide",
    "wrist-orbit": "agent.html#views",
    "harness": "agent.html#rounds",
    "defect-detect": "agent.html#detector",
    "stage3-vla": "policy.html#input",
    "inference-opt": "inference.html#inf-overview",
    "timeline": "overview.html#timeline",
    "architecture": "overview.html#architecture",
    "conclusion": "overview.html#evaluation",
    "falsified": "overview.html#falsified"
  };
  function redirectOldSection() {
    const key = location.hash.slice(1);
    const target = Object.hasOwn(moved, key) && moved[key];
    if (target && document.body.classList.contains("tour")) location.replace(target);
  }
  redirectOldSection();
  window.addEventListener("hashchange", redirectOldSection);

  function initNavigation() {
    const links = Array.from(document.querySelectorAll("[data-nav]"));
    const sections = links.map(link => document.querySelector(link.hash));
    function update() {
      const bottom = window.scrollY + innerHeight >= document.documentElement.scrollHeight - 2;
      const active = bottom ? links.length - 1 : sections.reduce((current, section, i) =>
        section.getBoundingClientRect().top <= innerHeight * 0.35 ? i : current, 0);
      links.forEach((link, i) => {
        link.classList.toggle("is-active", i === active);
        if (i === active) link.setAttribute("aria-current", "location");
        else link.removeAttribute("aria-current");
      });
    }
    window.addEventListener("scroll", update, { passive: true });
    window.addEventListener("resize", update);
    update();
  }

  function initCamera() {
    const camera = document.querySelector(".camera");
    if (!camera) return;
    const video = camera.querySelector("video");
    const play = camera.querySelector(".play");
    const seek = camera.querySelector("input");
    const time = camera.querySelector(".clock");
    const views = camera.querySelectorAll("[data-view]");
    // The four synchronized cameras share one 2x2 recording and one playback clock.
    video.controls = false;
    camera.querySelector("figcaption").hidden = false;
    camera.dataset.angle = "front";
    views.forEach(button => button.addEventListener("click", () => {
      camera.dataset.angle = button.dataset.view;
      views.forEach(other => other.setAttribute("aria-pressed", String(other === button)));
    }));
    function toggle() {
      if (video.paused) video.play().catch(() => {
        if (video.error) showToast(T("视频加载失败，请刷新页面重试。"));
      });
      else video.pause();
    }
    function playback() {
      play.classList.toggle("playing", !video.paused);
      play.setAttribute("aria-label", T(video.paused ? "播放" : "暂停"));
    }
    function progress() {
      if (!Number.isFinite(video.duration)) return;
      seek.max = video.duration;
      seek.value = video.currentTime;
      const format = seconds => Math.floor(seconds / 60) + ":" + String(Math.floor(seconds % 60)).padStart(2, "0");
      time.textContent = format(video.currentTime) + " / " + format(video.duration);
      seek.setAttribute("aria-valuetext", time.textContent);
    }
    play.addEventListener("click", toggle);
    video.addEventListener("click", toggle);
    video.addEventListener("loadedmetadata", progress);
    video.addEventListener("timeupdate", progress);
    video.addEventListener("play", playback);
    video.addEventListener("pause", playback);
    document.addEventListener("armigo:langchange", playback);
    seek.addEventListener("input", () => { video.currentTime = Number(seek.value); });
    if ("IntersectionObserver" in window) {
      const observer = new IntersectionObserver(entries => {
        if (!entries[0].isIntersecting) video.pause();
      });
      observer.observe(camera);
    }
    progress();
    playback();
  }

  function initChoices() {
    const group = document.querySelector(".choice-buttons");
    if (!group) return;
    const buttons = Array.from(group.querySelectorAll("button"));
    group.hidden = false;
    function select(button, start) {
      buttons.forEach(option => {
        const video = document.getElementById(option.getAttribute("aria-controls"));
        const selected = option === button;
        option.setAttribute("aria-pressed", String(selected));
        video.hidden = !selected;
        if (!selected) video.pause();
        else if (start) video.play().catch(() => { /* Native controls remain available. */ });
      });
    }
    buttons.forEach(button => button.addEventListener("click", () => select(button, true)));
    select(buttons[0], false);
  }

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

  function initPairedVideoSync() {
    const syncBtn = document.getElementById("paired-sync-btn");
    const vidA = document.getElementById("sim-fail-video");
    const vidB = document.getElementById("sim-pass-video");
    if (!syncBtn || !vidA || !vidB) return;

    syncBtn.hidden = false;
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

  // The native details menu also closes on outside click or Escape.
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
    initNavigation();
    initDetailMenu();
    initCamera();
    initChoices();
    initPairedVideoSync();
    initCopyContact();
  });
})();

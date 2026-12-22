/* Homepage: old section links, inspection clips, paired replay, copy the address. */
(function () {
  "use strict";

  // Sections that left the first homepage; other sites still link to them.
  const MOVED = {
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
  const T = window.ARMIGO_PREFS.t;

  function redirect() {
    const key = location.hash.slice(1);
    if (Object.hasOwn(MOVED, key)) location.replace(MOVED[key]);
  }

  function clips() {
    const group = document.querySelector(".picks");
    const buttons = Array.from(group.querySelectorAll("button"));
    group.hidden = false;
    function select(button, start) {
      buttons.forEach(function (b) {
        const video = document.getElementById(b.getAttribute("aria-controls"));
        const on = b === button;
        b.setAttribute("aria-pressed", String(on));
        video.hidden = !on;
        if (!on) video.pause();
        else if (start) video.play().catch(function () { /* the native controls stay available */ });
      });
    }
    buttons.forEach(function (b) { b.addEventListener("click", function () { select(b, true); }); });
    select(buttons[0], false);
  }

  function pair() {
    const button = document.getElementById("paired-sync-btn");
    const videos = [document.getElementById("sim-fail-video"), document.getElementById("sim-pass-video")];
    const playing = function () { return videos.some(function (v) { return !v.paused; }); };
    const label = function () { button.textContent = T(playing() ? "同时暂停" : "同步播放对照"); };
    button.hidden = false;
    button.addEventListener("click", function () {
      const stop = playing();
      videos.forEach(function (v) {
        if (stop) return v.pause();
        v.currentTime = 0;
        v.play().catch(function () { /* the native controls stay available */ });
      });
    });
    videos.forEach(function (v) { ["play", "pause", "ended"].forEach(function (e) { v.addEventListener(e, label); }); });
    document.addEventListener("armigo:langchange", function () { setTimeout(label); });
    label();
  }

  function copy() {
    const button = document.getElementById("copy-email-btn");
    const toast = document.getElementById("toast");
    let timer = 0;
    button.addEventListener("click", function () {
      const address = button.dataset.copyText;
      const say = function (zh) {
        toast.textContent = T(zh) + address;
        toast.hidden = false;
        clearTimeout(timer);
        timer = setTimeout(function () { toast.hidden = true; }, 2600);
      };
      if (!navigator.clipboard) return say("邮箱：");
      navigator.clipboard.writeText(address).then(function () { say("已复制邮箱："); }, function () { say("邮箱："); });
    });
  }

  redirect();
  addEventListener("hashchange", redirect);
  document.addEventListener("DOMContentLoaded", function () {
    clips();
    pair();
    copy();
  });
})();

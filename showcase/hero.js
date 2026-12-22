/* Second screen: one 2 x 2 recording, cropped to one of its cameras. */
(function () {
  "use strict";

  const T = window.ARMIGO_PREFS.t;
  const show = document.getElementById("hero");
  const video = show.querySelector("video");
  const tag = show.querySelector(".cam");
  const dock = show.querySelector(".dock");
  const play = dock.querySelector(".play");
  const seek = dock.querySelector("input");
  const clock = dock.querySelector(".clock");
  const views = Array.from(show.querySelectorAll(".views button"));
  const NAMES = { front: "正面相机", wrist: "腕部相机", top: "俯视相机", all: "四视角" };
  let label = NAMES.front;

  function say(zh) {
    label = zh;
    tag.textContent = T(zh);
  }
  function playback() {
    play.classList.toggle("playing", !video.paused);
    play.setAttribute("aria-label", T(video.paused ? "播放" : "暂停"));
  }
  function progress() {
    if (!Number.isFinite(video.duration)) return;
    seek.max = video.duration;
    seek.value = video.currentTime;
    clock.textContent = "0:" + String(Math.floor(video.currentTime)).padStart(2, "0");
    seek.setAttribute("aria-valuetext", clock.textContent);
  }
  video.controls = false;
  dock.hidden = false;
  show.querySelector(".views").hidden = false;
  tag.hidden = false;
  views.forEach(function (button) {
    button.addEventListener("click", function () {
      show.dataset.view = button.dataset.view;
      views.forEach(function (b) { b.setAttribute("aria-pressed", String(b === button)); });
      say(NAMES[button.dataset.view]);
    });
  });
  play.addEventListener("click", function () {
    if (video.paused) video.play().catch(function () { if (video.error) say("视频加载失败，请刷新页面重试。"); });
    else video.pause();
  });
  seek.addEventListener("input", function () { video.currentTime = Number(seek.value); });
  ["loadedmetadata", "timeupdate"].forEach(function (e) { video.addEventListener(e, progress); });
  ["play", "pause"].forEach(function (e) { video.addEventListener(e, playback); });
  document.addEventListener("armigo:langchange", function () {
    setTimeout(function () { say(label); playback(); });
  });
  new IntersectionObserver(function (entries) {
    if (!entries[0].isIntersecting) video.pause();
  }).observe(show);
  progress();
  say(label);
  playback();
})();

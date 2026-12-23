/* First screen: a sorting run in 3D with a camera that follows it. The step to the second screen is in opening.js. */
(function () {
  "use strict";

  const T = window.ARMIGO_PREFS.t;
  const FILM_SPEED = 2; // the fallback video was recorded at twice real time
  const HINT_S = 4; // the arrow appears this long before the end
  /* What is shown, and the frame at which each part starts. The 3D scene replays one recorded run of the agent
   * (scripts/media/record_agent_hero.py): the parts are the nodes it entered, with the decision that led there. */
  const AGENT = {
    source: "LangGraph 运行回放",
    last: 2032,
    parts: [
      [0, "手臂就位", "prepare"],
      [191, "Qwen 决定：先看四个侧面", "choose_view → scan_wrist"],
      [581, "侧面没有黑叉，抓起来看底面", "choose_view → present_bottom"],
      [1413, "底面有黑叉，放进粉色碗", "choose_view → place"],
      [2032, "分拣正确", "evaluate"]
    ]
  };
  /* The fallback video shows another run, in which a script decides everything. */
  const FILM = {
    source: "脚本演示",
    last: 1872,
    parts: [[0, "抓起远处的积木"], [139, "放到手边"], [314, "腕部相机绕一圈，看侧面"], [670, "举起来，看底面"], [1080, "放下，重新抓取"], [1565, "有黑叉，放进粉色碗"]]
  };

  const cover = document.querySelector(".cover");
  const scene = cover.querySelector(".cover-scene");
  const foot = cover.querySelector(".cover-foot");
  const play = cover.querySelector(".cover-play");
  const think = cover.querySelector(".cover-think");
  const now = cover.querySelector(".cover-now");
  const node = cover.querySelector(".cover-node");
  const source = cover.querySelector(".cover-source");
  let run = AGENT;
  let nodes = [];
  const speeds = Array.from(cover.querySelectorAll(".cover-speed button"));
  const bar = cover.querySelector(".cover-bar");
  const next = cover.querySelector(".cover-next");
  const still = matchMedia("(prefers-reduced-motion: reduce)");
  let onScreen = false;
  let speed = 2; // times real time

  /* The run: a clock for the 3D scene, or a video where 3D does not start. Both have the same few methods. */
  let clip = null;
  let wanted = !still.matches; // the visitor did not pause it

  function sceneClip(viewer) {
    let at = 0, since = 0, running = false;
    const read = function () {
      if (running) at = Math.min(at + (performance.now() - since) / 1000 * speed / viewer.seconds, 1);
      since = performance.now();
      if (at >= 1) running = false;
      return at;
    };
    viewer.follow(read);
    return {
      get seconds() { return viewer.seconds / speed; },
      get at() { return read(); },
      get running() { read(); return running; },
      seek: function (u) { read(); at = u; },
      play: function () {
        if (read() >= 1) { at = 0; viewer.direct(); }
        running = true;
      },
      pause: function () { read(); running = false; },
      pace: function (times) { read(); speed = times; },
      show: function (on) { viewer.active(on); }
    };
  }

  function videoClip() {
    const box = document.createElement("div");
    const video = document.createElement("video");
    box.className = "cover-film";
    video.src = matchMedia("(max-width: 640px)").matches ? "showcase/media/hero_isaac_small.mp4" : "showcase/media/hero_isaac.mp4";
    video.muted = true;
    video.playsInline = true;
    video.defaultPlaybackRate = video.playbackRate = speed / FILM_SPEED;
    box.append(video);
    scene.replaceChildren(box);
    return {
      get seconds() { return (video.duration || 31) / video.playbackRate; },
      get at() { return video.duration ? video.currentTime / video.duration : 0; },
      get running() { return !video.paused; },
      seek: function (u) { if (video.duration) video.currentTime = u * video.duration; },
      play: function () { video.play().catch(function () { /* stays on the first picture; the play button remains */ }); },
      pause: function () { video.pause(); },
      pace: function (times) { speed = times; video.defaultPlaybackRate = video.playbackRate = times / FILM_SPEED; },
      show: function () { /* a paused video costs nothing */ }
    };
  }

  function paint() {
    const at = clip.at;
    const frame = at * run.last + 0.01;
    const index = run.parts.filter(function (p) { return p[0] <= frame; }).length - 1;
    const part = run.parts[index][1];
    const label = T(clip.running ? "暂停" : at >= 1 ? "重播" : "播放");
    if (now.dataset.part !== part) {
      now.dataset.part = part;
      now.textContent = T(part);
      node.textContent = run.parts[index][2] || "";
      source.textContent = T(run.source);
      now.classList.remove("is-new");
      void now.offsetWidth; // starts the fade again
      now.classList.add("is-new");
      nodes.forEach(function (dot, i) { dot.className = i < index ? "is-done" : i === index ? "is-now" : ""; });
    }
    think.classList.toggle("is-running", clip.running);
    if (document.activeElement !== bar || clip.running) bar.value = at;
    bar.style.setProperty("--at", at);
    bar.setAttribute("aria-valuetext", Math.round(at * 100) + "%");
    if (play.getAttribute("aria-label") !== label) play.setAttribute("aria-label", label);
    play.dataset.state = clip.running ? "playing" : at >= 1 ? "ended" : "paused";
    if (!clip.running || (1 - at) * clip.seconds < HINT_S) next.classList.add("is-on");
  }

  function tick() {
    if (!onScreen || !clip) return;
    paint();
    requestAnimationFrame(tick);
  }

  function visible() {
    const on = onScreen && !document.hidden;
    if (!clip) return;
    clip.show(on);
    if (on && wanted) clip.play();
    else if (!on) clip.pause();
  }

  async function start() {
    try {
      const base = new URL("showcase/hero3d/", document.baseURI);
      const query = new URLSearchParams(location.search);
      if (query.has("no3d")) throw new Error("switched off");
      const module = await import(new URL("hero3d.js?v=3", base));
      const viewer = await module.mount(scene, { data: new URL("hero3d.bin?v=2", base), forceWebGL: query.has("webgl") });
      const name = function () { viewer.canvas.setAttribute("aria-label", T("可拖动的 3D 场景，方向键旋转")); };
      name();
      document.addEventListener("armigo:langchange", function () { setTimeout(name); });
      cover.dataset.backend = viewer.backend;
      clip = sceneClip(viewer);
      ["pointerdown", "keydown"].forEach(function (e) {
        viewer.canvas.addEventListener(e, function () { cover.classList.add("is-turned"); }, { once: true });
      });
    } catch (error) {
      console.info("3D scene not available, playing the video:", error.message);
      scene.replaceChildren();
      cover.dataset.backend = "video";
      cover.classList.add("is-turned");
      run = FILM;
      clip = videoClip();
    }
    nodes = run.parts.map(function () { return document.createElement("li"); });
    think.querySelector(".cover-nodes").append(...nodes);
    think.hidden = foot.hidden = false;
    scene.classList.add("is-ready");
    visible();
    requestAnimationFrame(tick);
  }

  play.addEventListener("click", function () {
    wanted = !clip.running;
    if (wanted) clip.play();
    else clip.pause();
  });
  speeds.forEach(function (button) {
    button.addEventListener("click", function () {
      clip.pace(Number(button.dataset.speed));
      speeds.forEach(function (b) { b.setAttribute("aria-pressed", b === button); });
    });
  });
  bar.addEventListener("input", function () { clip.seek(Number(bar.value)); });
  document.addEventListener("visibilitychange", visible);
  document.addEventListener("armigo:langchange", function () {
    setTimeout(function () { now.dataset.part = ""; });
  });
  new IntersectionObserver(function (entries) {
    const was = onScreen;
    onScreen = entries[0].isIntersecting;
    if (onScreen === was) return;
    if (onScreen && !cover.dataset.started) {
      cover.dataset.started = "yes";
      start();
    } else {
      visible();
      requestAnimationFrame(tick);
    }
  }).observe(cover);
})();

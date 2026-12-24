/* First screen: a sorting run in 3D with a camera that follows it. The step to the second screen is in opening.js. */
(function () {
  "use strict";

  const T = window.ARMIGO_PREFS.t;
  const FILM_SPEED = 2; // the fallback video was recorded at twice real time
  const TIP_MS = 1000; // how long the note about dragging stays, before it fades and the run starts
  const TIP_FADE_MS = 600; // as in front.css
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
  const tip = cover.querySelector(".cover-tip");
  const isLight = function () { return document.documentElement.dataset.theme === "light"; };
  const still = matchMedia("(prefers-reduced-motion: reduce)");
  let onScreen = false;
  let speed = 2; // times real time
  let paintTable = null; // tells the scene which theme is on
  let greeting = false; // the run waits for the note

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
    if (on && wanted && !greeting) clip.play();
    else if (!on) clip.pause();
  }

  /* The first time in a visit, a note in the middle says that the scene can be turned. */
  function greet(canvas) {
    try {
      if (sessionStorage.getItem("armigo.tip")) return;
      sessionStorage.setItem("armigo.tip", "seen");
    } catch (error) { /* no storage: show it each time */ }
    let left = false;
    const leave = function () {
      if (left) return;
      left = true;
      tip.classList.add("is-gone");
      setTimeout(function () {
        tip.hidden = true;
        greeting = false;
        visible();
      }, still.matches ? 0 : TIP_FADE_MS);
    };
    greeting = true;
    tip.hidden = false;
    canvas.addEventListener("pointerdown", leave, { once: true });
    setTimeout(leave, TIP_MS);
  }

  /* Resolves with a scene that draws. A graphics device can also go away later: then the next way to show the run takes over. */
  async function mount(forceWebGL) {
    const base = new URL("showcase/hero3d/", document.baseURI);
    const module = await import(new URL("hero3d.js?v=5", base));
    return new Promise(function (resolve, reject) {
      let viewer = null;
      const onLost = function (why) {
        if (!viewer) return reject(new Error(why));
        console.info("3D scene lost:", why);
        try { viewer.dispose(); } catch (error) { /* nothing left to free */ }
        show(viewer.backend === "WebGPU" ? [true] : []);
      };
      module.mount(scene, { data: new URL("hero3d.bin?v=2", base), forceWebGL: forceWebGL, light: isLight(), onLost: onLost })
        .then(function (v) { viewer = v; resolve(v); }, reject);
    });
  }

  /* ways: the 3D back ends to try, each entry says whether to force WebGL. The video comes after them. */
  async function show(ways) {
    const before = clip;
    try {
      if (!ways.length) throw new Error("no back end left");
      scene.replaceChildren();
      const viewer = await mount(ways[0]);
      const name = function () { viewer.canvas.setAttribute("aria-label", T("可拖动的 3D 场景，方向键旋转")); };
      name();
      document.addEventListener("armigo:langchange", function () { setTimeout(name); });
      cover.dataset.backend = viewer.backend;
      viewer.light(isLight());
      paintTable = viewer.light;
      clip = sceneClip(viewer);
      if (before) clip.seek(before.at);
      if (!before) greet(viewer.canvas);
    } catch (error) {
      if (ways.length > 1) return show(ways.slice(1));
      console.info("3D scene not available, playing the video:", error.message);
      scene.replaceChildren();
      cover.dataset.backend = "video";
      paintTable = null;
      run = FILM;
      clip = videoClip();
    }
    nodes = run.parts.map(function () { return document.createElement("li"); });
    think.querySelector(".cover-nodes").replaceChildren(...nodes);
    now.dataset.part = "";
    think.hidden = foot.hidden = false;
    scene.classList.add("is-ready");
    if (before && run === AGENT && before.at >= 1) return clip.show(onScreen && !document.hidden); // it had ended: do not start again
    visible();
    if (!before) requestAnimationFrame(tick);
  }

  function start() {
    const query = new URLSearchParams(location.search);
    return show(query.has("no3d") ? [] : query.has("webgl") ? [true] : [false, true]);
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
  new MutationObserver(function () { if (paintTable) paintTable(isLight()); })
    .observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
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

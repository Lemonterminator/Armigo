/* First screen: the sorting run in 3D with a camera that follows it, and the full-page step to the second screen. */
(function () {
  "use strict";

  const T = window.ARMIGO_PREFS.t;
  const SPEED = 3; // times real time
  const HINT_S = 4; // the arrow appears this long before the end
  const FLIP_MS = 900;
  // Frame of the run at which each part starts.
  const PARTS = [[0, "抓起远处的积木"], [139, "放到手边"], [314, "腕部相机绕一圈，看侧面"], [670, "举起来，看底面"], [1080, "放下，重新抓取"], [1565, "有黑叉，放进粉色碗"]];
  const LAST = 1872;

  const root = document.documentElement;
  const cover = document.querySelector(".cover");
  const view = cover.querySelector(".cover-view");
  const scene = cover.querySelector(".cover-scene");
  const foot = cover.querySelector(".cover-foot");
  const play = cover.querySelector(".cover-play");
  const now = cover.querySelector(".cover-now");
  const bar = cover.querySelector(".cover-bar");
  const next = cover.querySelector(".cover-next");
  const still = matchMedia("(prefers-reduced-motion: reduce)");
  let onScreen = false;

  /* The run: a clock for the 3D scene, or a video where 3D does not start. Both have the same few methods. */
  let clip = null;
  let wanted = !still.matches; // the visitor did not pause it

  function sceneClip(viewer) {
    const seconds = viewer.seconds / SPEED;
    let at = 0, since = 0, running = false;
    const read = function () {
      if (running) at = Math.min(at + (performance.now() - since) / 1000 / seconds, 1);
      since = performance.now();
      if (at >= 1) running = false;
      return at;
    };
    viewer.follow(read);
    return {
      seconds: seconds,
      get at() { return read(); },
      get running() { read(); return running; },
      seek: function (u) { read(); at = u; },
      play: function () {
        if (read() >= 1) { at = 0; viewer.direct(); }
        running = true;
      },
      pause: function () { read(); running = false; },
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
    box.append(video);
    scene.replaceChildren(box);
    return {
      get seconds() { return video.duration || 31; },
      get at() { return video.duration ? video.currentTime / video.duration : 0; },
      get running() { return !video.paused; },
      seek: function (u) { if (video.duration) video.currentTime = u * video.duration; },
      play: function () { video.play().catch(function () { /* stays on the first picture; the play button remains */ }); },
      pause: function () { video.pause(); },
      show: function () { /* a paused video costs nothing */ }
    };
  }

  function paint() {
    const at = clip.at;
    const frame = at * LAST;
    const part = PARTS.filter(function (p) { return p[0] <= frame; }).pop()[1];
    const label = T(clip.running ? "暂停" : at >= 1 ? "重播" : "播放");
    if (now.dataset.part !== part) {
      now.dataset.part = part;
      now.textContent = T(part);
    }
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
      const module = await import(new URL("hero3d.js?v=2", base));
      const viewer = await module.mount(scene, { data: new URL("hero3d.bin?v=1", base), forceWebGL: query.has("webgl") });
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
      clip = videoClip();
    }
    foot.hidden = false;
    scene.classList.add("is-ready");
    visible();
    requestAnimationFrame(tick);
  }

  play.addEventListener("click", function () {
    wanted = !clip.running;
    if (wanted) clip.play();
    else clip.pause();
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

  /* One gesture moves one full page between the first and the second screen. The scroll snapping in front.css covers
   * touch and the scroll bar; wheel, trackpad and keys are taken over here because browsers snap them unevenly. */
  let moving = false;
  let coasting = false; // a trackpad keeps sending wheel events after the fingers left
  let lastWheel = 0;
  const height = function () { return cover.offsetHeight; };

  function flip(down) {
    const from = scrollY;
    const to = down ? height() : 0;
    if (moving || Math.abs(from - to) < 2) return;
    const began = performance.now();
    const time = still.matches ? 0 : FLIP_MS;
    moving = true;
    root.style.scrollSnapType = "none";
    (function step() {
      const x = time ? Math.min((performance.now() - began) / time, 1) : 1;
      const eased = x < 0.5 ? 8 * x * x * x * x : 1 - Math.pow(-2 * x + 2, 4) / 2;
      scrollTo({ top: from + (to - from) * eased, behavior: "instant" });
      if (x < 1) return requestAnimationFrame(step);
      root.style.scrollSnapType = "";
      moving = false;
      coasting = true;
      lastWheel = performance.now();
    })();
  }

  addEventListener("wheel", function (e) {
    if (e.ctrlKey || Math.abs(e.deltaX) > Math.abs(e.deltaY)) return;
    const time = performance.now();
    const pause = time - lastWheel;
    const y = scrollY, h = height();
    lastWheel = time;
    if (moving || (coasting && pause < 140)) return e.preventDefault();
    coasting = false;
    const size = e.deltaMode === 1 ? 40 : e.deltaMode === 2 ? innerHeight : 1;
    if (y < h - 1) {
      e.preventDefault();
      flip(e.deltaY > 0);
    } else if (e.deltaY < 0 && y + e.deltaY * size < h) {
      e.preventDefault();
      if (y <= h + 2) return flip(false);
      coasting = true; // stop at the top of the second screen first
      scrollTo({ top: h, behavior: "smooth" });
    }
  }, { passive: false, capture: true });

  addEventListener("keydown", function (e) {
    if (e.defaultPrevented || e.ctrlKey || e.altKey || e.metaKey || e.target.closest("input, select, video, canvas, [popover]")) return;
    const press = e.key === " " && e.target.closest("button, a, summary");
    const down = ["ArrowDown", "PageDown"].includes(e.key) || (e.key === " " && !e.shiftKey);
    const up = ["ArrowUp", "PageUp"].includes(e.key) || (e.key === " " && e.shiftKey);
    if (press || (!down && !up)) return;
    const y = scrollY, h = height();
    if (down && y < h - 1) {
      e.preventDefault();
      flip(true);
    } else if (up && y <= h + 2 && y > 0) {
      e.preventDefault();
      flip(false);
    }
  });

  addEventListener("scrollend", function () { // should the browser's own snapping ever leave the page in between
    const y = scrollY, h = height();
    if (y > 1 && y < h - 1) flip(y > h / 2);
  });

  next.addEventListener("click", function (e) {
    e.preventDefault();
    flip(true);
  });

  /* The scene stays behind a little while the second screen slides over it; the rail arrives with the second screen. */
  function place() {
    const p = Math.min(scrollY / height(), 1);
    view.style.setProperty("--p", still.matches ? 0 : p);
    document.body.classList.toggle("at-cover", p < 0.5);
  }
  addEventListener("scroll", place, { passive: true });
  addEventListener("resize", place);
  place();
})();

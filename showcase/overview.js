// Each chapter owns its illustration in the HTML. On wide screens the same
// figures share a sticky viewport, so changing chapters never duplicates media.
(function () {
  "use strict";

  const layout = document.querySelector(".build-layout");
  const screen = layout.querySelector(".build-screen");
  const steps = Array.from(layout.querySelectorAll(".build-step"));
  const figures = steps.map(step => step.querySelector(".build-figure"));
  const bar = document.querySelector(".bar");
  const index = document.querySelector(".step-index");
  const links = Array.from(index.querySelectorAll("a"));
  const pin = matchMedia("(min-width: 961px) and (min-height: 570px)");
  const reduced = matchMedia("(prefers-reduced-motion: reduce)");
  const archive = document.querySelector(".build-history");
  let active = -1;
  let readingTop = 0;
  let frame = 0;

  function select(current) {
    if (active === current) return;
    active = current;
    steps.forEach((step, i) => {
      const selected = i === current;
      step.classList.toggle("is-current", selected);
      figures[i].hidden = pin.matches && !selected;
      if (selected) links[i].setAttribute("aria-current", "step");
      else links[i].removeAttribute("aria-current");
    });
  }

  function update() {
    frame = 0;
    // Switch as the next question reaches the upper part of the reading area.
    const line = readingTop + (innerHeight - readingTop) * 0.35;
    let current = 0;
    steps.forEach((step, i) => {
      if (step.getBoundingClientRect().top <= line) current = i;
    });
    select(current);
  }

  function queueUpdate() {
    if (!frame) frame = requestAnimationFrame(update);
  }

  function measure() {
    const headerHeight = Math.ceil(bar.getBoundingClientRect().height);
    const indexHeight = Math.ceil(index.getBoundingClientRect().height);
    readingTop = headerHeight + indexHeight;
    document.body.style.setProperty("--bar-height", headerHeight + "px");
    document.body.style.setProperty("--steps-height", indexHeight + "px");
    queueUpdate();
  }

  function arrange() {
    const pinned = pin.matches;
    layout.classList.toggle("is-pinned", pinned);
    screen.hidden = !pinned;
    figures.forEach((figure, i) => {
      if (pinned) screen.append(figure);
      else steps[i].querySelector(".build-copy").after(figure);
    });
    active = -1;
    measure();
    update();
  }

  // Native controls stay available if autoplay is blocked or motion is reduced.
  function watchReplays() {
    if (!("IntersectionObserver" in window)) return;
    const manuallyPaused = new WeakSet();
    const visible = new Set();
    const pending = new Map();
    const observer = new IntersectionObserver(entries => {
      for (const entry of entries) {
        const video = entry.target;
        clearTimeout(pending.get(video));
        if (!entry.isIntersecting || entry.intersectionRatio === 0) {
          visible.delete(video);
          video.pause();
        } else {
          visible.add(video);
          if (entry.intersectionRatio < 0.6) continue;
          // Don't load every intervening clip during a long anchor jump.
          pending.set(video, setTimeout(() => {
            if (manuallyPaused.has(video) || !video.muted || reduced.matches
                || navigator.connection?.saveData || !video.paused) return;
            video.play().catch(() => { /* Native controls remain available. */ });
          }, 220));
        }
      }
    }, { threshold: [0, 0.6] });
    layout.querySelectorAll("video").forEach(video => {
      video.addEventListener("pause", () => {
        if (visible.has(video) && video.clientHeight) manuallyPaused.add(video);
      });
      video.addEventListener("play", () => manuallyPaused.delete(video));
      observer.observe(video);
    });
  }

  // The scene's progress strip is also its clock. Pausing the animations
  // freezes both the illustration and the time left before the next scene.
  function watchMechanism(figure) {
    const options = Array.from(figure.querySelectorAll(".scene-options button"));
    const scenes = Array.from(figure.querySelectorAll(".scene"));
    const toggle = figure.querySelector(".motion-switch");
    let position = 0;
    let visible = true;
    let playing = true;
    let single = false;
    let finished = false;

    function sync() {
      toggle.hidden = reduced.matches;
      figure.classList.toggle("cycling", playing);
      figure.classList.toggle("running", visible && !document.hidden && playing);
    }

    function show(i) {
      position = i;
      finished = false;
      options.forEach((option, j) => {
        option.setAttribute("aria-pressed", String(j === i));
        scenes[j].inert = j !== i;
      });
      // Restart the shared pick-and-place drawing as the controller changes.
      figure.classList.remove("animated");
      void figure.offsetWidth;
      figure.classList.toggle("animated", !reduced.matches);
      sync();
    }

    options.forEach((option, i) => option.addEventListener("click", () => {
      single = true;
      playing = true;
      show(i);
    }));
    toggle.addEventListener("click", () => {
      playing = !playing;
      if (playing) single = false;
      if (playing && finished) show(position);
      else sync();
    });
    figure.addEventListener("animationend", event => {
      if (event.animationName !== "scene-clock" || event.target !== scenes[position]) return;
      if (single || scenes[position].contains(document.activeElement)) {
        playing = false;
        finished = true;
        sync();
      } else show((position + 1) % scenes.length);
    });
    if ("IntersectionObserver" in window) {
      visible = false;
      new IntersectionObserver(([entry]) => {
        visible = entry.intersectionRatio >= 0.45;
        sync();
      }, { threshold: 0.45 }).observe(figure);
    }
    reduced.addEventListener("change", () => show(position));
    document.addEventListener("visibilitychange", sync);
    show(0);
  }

  function openTimeline() {
    if (location.hash === "#timeline" || location.hash.startsWith("#tl-")) {
      archive.open = true;
    }
  }

  arrange();
  layout.querySelectorAll(".mechanism").forEach(watchMechanism);
  watchReplays();
  openTimeline();
  pin.addEventListener("change", arrange);
  window.addEventListener("scroll", queueUpdate, { passive: true });
  window.addEventListener("resize", measure);
  window.addEventListener("hashchange", openTimeline);
  window.addEventListener("pageshow", queueUpdate);
  document.addEventListener("armigo:langchange", () => requestAnimationFrame(measure));
  if ("ResizeObserver" in window) {
    const sizes = new ResizeObserver(measure);
    sizes.observe(bar);
    sizes.observe(index);
    sizes.observe(layout);
  }
})();

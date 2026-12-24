/* The full-page step between a first screen that fills the window (.cover) and the page below it. */
(function () {
  "use strict";

  const FLIP_MS = 900;
  const root = document.documentElement;
  const cover = document.querySelector(".cover");
  const view = cover.querySelector(".cover-view");
  const next = cover.querySelector(".cover-next");
  const still = matchMedia("(prefers-reduced-motion: reduce)");

  /* One gesture moves one full page between the first and the second screen. The scroll snapping in opening.css covers
   * touch and the scroll bar; wheel, trackpad and keys are taken over here because browsers snap them unevenly. */
  /* data-gate: on the homepage the first screen belongs to the 3D scene, and only the arrow leads on. */
  const gate = cover.hasAttribute("data-gate");
  const shut = function () { return gate && scrollY < 1; };
  function call() { // somebody tried to scroll: point at the arrow
    next.classList.remove("is-called");
    void next.offsetWidth; // starts the animation again
    next.classList.add("is-called");
  }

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
    if (moving || (coasting && pause < 140)) {
      e.stopPropagation();
      return e.preventDefault();
    }
    coasting = false;
    if (shut()) {
      if (e.target.closest("canvas")) return; // zooms the scene
      e.preventDefault();
      return call();
    }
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
    if (shut() && (down || e.key === "End") && !press) {
      e.preventDefault();
      return call();
    }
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

  let touched = null;
  if (gate) {
    cover.addEventListener("pointerdown", function (e) { touched = e.pointerType === "touch" && e.isPrimary ? e : null; });
    cover.addEventListener("pointerup", function (e) {
      const up = touched && e.isPrimary ? touched.clientY - e.clientY : 0;
      if (up > 60 && up > 2 * Math.abs(e.clientX - touched.clientX)) call();
      touched = null;
    });
  }

  addEventListener("scrollend", function () { // should the browser's own snapping ever leave the page in between
    const y = scrollY, h = height();
    if (y > 1 && y < h - 1) flip(y > h / 2);
  });

  next.addEventListener("click", function (e) {
    e.preventDefault();
    flip(true);
  });

  /* The scene stays behind a little while the second screen slides over it; on the homepage the rail arrives with the second screen. */
  function place() {
    const p = Math.min(scrollY / height(), 1);
    view.style.setProperty("--p", still.matches ? 0 : p);
    document.body.classList.toggle("at-cover", p < 0.5);
    root.classList.toggle("is-resting", scrollY < 1);
  }
  addEventListener("scroll", place, { passive: true });
  addEventListener("resize", place);
  place();
})();

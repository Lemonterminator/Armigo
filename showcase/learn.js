/* Learn page: current group in the top bar, and the intermediate blocks (open all, open by link). */
(function () {
  "use strict";

  const STORE = "armigo.learn.mid";

  function spy() {
    const wrap = document.querySelector(".home-nav");
    const links = Array.from(document.querySelectorAll(".home-nav a[data-nav-target]"));
    if (!links.length || !("IntersectionObserver" in window)) return;

    const io = new IntersectionObserver(
      function (entries) {
        entries.forEach(function (entry) {
          const link = links.find(function (l) {
            return l.getAttribute("data-nav-target") === entry.target.id;
          });
          link.classList.toggle("is-active", entry.isIntersecting);
          if (entry.isIntersecting) {
            wrap.scrollLeft = link.offsetLeft - (wrap.clientWidth - link.offsetWidth) / 2;
          }
        });
      },
      { rootMargin: "-35% 0px -64% 0px" }
    );
    links.forEach(function (l) {
      const sec = document.getElementById(l.getAttribute("data-nav-target"));
      if (sec) io.observe(sec);
    });
  }

  function intermediate() {
    const blocks = Array.from(document.querySelectorAll(".learn-mid"));
    const button = document.querySelector("[data-mid-toggle]");

    function setAll(open) {
      blocks.forEach(function (b) {
        b.open = open;
      });
    }

    function label() {
      const open = blocks.every(function (b) {
        return b.open;
      });
      button.setAttribute("aria-pressed", String(open));
      button.querySelector("[data-when-open]").hidden = !open;
      button.querySelector("[data-when-closed]").hidden = open;
      return open;
    }

    function openFromHash() {
      const b = location.hash.length > 1 && document.getElementById(decodeURIComponent(location.hash.slice(1)));
      if (b && b.classList.contains("learn-mid") && !b.open) {
        b.open = true;
        b.scrollIntoView();
      }
    }

    try {
      if (localStorage.getItem(STORE) === "open") {
        setAll(true);
        /* The page just grew, so the browser's own jump to #something landed too early. */
        const target = location.hash.length > 1 && document.getElementById(decodeURIComponent(location.hash.slice(1)));
        if (target) target.scrollIntoView();
      }
    } catch (e) {
      /* private mode */
    }
    label();
    openFromHash();
    window.addEventListener("hashchange", openFromHash);
    blocks.forEach(function (b) {
      b.addEventListener("toggle", label);
    });
    button.addEventListener("click", function () {
      const open = !label();
      setAll(open);
      label();
      try {
        localStorage.setItem(STORE, open ? "open" : "closed");
      } catch (e) {
        /* private mode */
      }
    });
  }

  document.addEventListener("DOMContentLoaded", function () {
    spy();
    intermediate();
  });
})();

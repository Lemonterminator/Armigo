/* Top bar, shared by every page: the engineering menu also closes on an outside click or Escape. */
(function () {
  "use strict";

  const menu = document.getElementById("detail-menu");
  document.addEventListener("click", function (ev) {
    if (menu.open && !menu.contains(ev.target)) menu.open = false;
  });
  document.addEventListener("keydown", function (ev) {
    if (ev.key !== "Escape" || !menu.open) return;
    menu.open = false;
    menu.querySelector("summary").focus();
  });
})();

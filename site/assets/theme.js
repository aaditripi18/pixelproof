/* light/dark toggle: follows the system until the visitor picks one (kept in this browser only) */
(function () {
  "use strict";
  var root = document.documentElement;
  var saved = null;
  try { saved = window.localStorage.getItem("pixelproof-theme"); } catch (e) { saved = null; }
  if (saved === "light" || saved === "dark") root.setAttribute("data-theme", saved);
  function current() {
    var t = root.getAttribute("data-theme");
    if (t) return t;
    return window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  }
  document.addEventListener("DOMContentLoaded", function () {
    var b = document.getElementById("theme-toggle");
    if (!b) return;
    var label = function () { b.textContent = current() === "dark" ? "Light theme" : "Dark theme"; };
    label();
    b.addEventListener("click", function () {
      var next = current() === "dark" ? "light" : "dark";
      root.setAttribute("data-theme", next);
      try { window.localStorage.setItem("pixelproof-theme", next); } catch (e) { /* private mode */ }
      label();
    });
  });
})();

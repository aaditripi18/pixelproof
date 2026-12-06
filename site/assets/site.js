/* pixelproof pages: theme, tooltips, copy buttons, map tabs, hypothesis filter, contents highlight.
   Loaded in <head> so a remembered theme applies before the first paint; everything else waits for the DOM. */
(function () {
  "use strict";
  var root = document.documentElement;
  try {
    var saved = window.localStorage.getItem("pixelproof-theme");
    if (saved === "light" || saved === "dark") root.dataset.theme = saved;
  } catch (e) { /* storage blocked: follow the system */ }

  function ready() {
    var tb = document.getElementById("theme");
    var isDark = function () {
      return root.dataset.theme ? root.dataset.theme === "dark" : window.matchMedia("(prefers-color-scheme: dark)").matches;
    };
    if (tb) tb.addEventListener("click", function () {
      var t = isDark() ? "light" : "dark";
      root.dataset.theme = t;
      try { window.localStorage.setItem("pixelproof-theme", t); } catch (e) { /* private mode */ }
    });

    // tooltips: "title|line|line"
    var tip = document.createElement("div");
    tip.className = "tip"; tip.setAttribute("role", "tooltip"); document.body.appendChild(tip);
    var cur = null;
    function show(el) {
      cur = el; tip.textContent = "";
      el.dataset.tip.split("|").forEach(function (line, i) {
        var d = document.createElement("div"); d.textContent = line; if (!i) d.className = "tip-h"; tip.appendChild(d);
      });
      tip.style.display = "block";
      var r = el.getBoundingClientRect(), w = tip.offsetWidth, h = tip.offsetHeight;
      var x = r.left + r.width / 2 - w / 2, y = r.top - h - 10;
      if (y < 64) y = r.bottom + 10;
      x = Math.max(8, Math.min(window.innerWidth - w - 8, x));
      tip.style.left = x + "px"; tip.style.top = y + "px";
    }
    function hide() { cur = null; tip.style.display = "none"; }
    document.querySelectorAll("[data-tip]").forEach(function (el) {
      el.addEventListener("mouseenter", function () { show(el); });
      el.addEventListener("mouseleave", hide);
      el.addEventListener("focus", function () { show(el); });
      el.addEventListener("blur", hide);
      el.addEventListener("click", function (ev) { ev.stopPropagation(); if (cur === el) hide(); else show(el); });
    });
    document.addEventListener("click", hide);
    window.addEventListener("scroll", hide, { passive: true });

    // copy buttons copy the commands, without comments or prompts
    document.querySelectorAll("[data-copy]").forEach(function (b) {
      b.addEventListener("click", function () {
        var src = document.querySelector(b.dataset.copy);
        var text = src.innerText.split("\n").filter(function (l) { return l.charAt(0) !== "#"; })
          .map(function (l) { return l.replace(/^\$ /, ""); }).join("\n");
        if (!navigator.clipboard) return;
        navigator.clipboard.writeText(text).then(function () {
          b.textContent = "Copied"; setTimeout(function () { b.textContent = "Copy"; }, 1500);
        }, function () { /* clipboard refused */ });
      });
    });

    // map: one operator at a time
    var tabs = document.querySelectorAll(".tab[data-panel]");
    tabs.forEach(function (t) {
      t.addEventListener("click", function () {
        tabs.forEach(function (x) {
          x.setAttribute("aria-selected", String(x === t));
          x.tabIndex = x === t ? 0 : -1;
          document.getElementById(x.dataset.panel).hidden = x !== t;
        });
      });
    });

    // hypotheses: filter by verdict
    var chips = document.querySelectorAll(".chip[data-f]");
    chips.forEach(function (c) {
      c.addEventListener("click", function () {
        chips.forEach(function (x) { x.setAttribute("aria-pressed", String(x === c)); });
        document.querySelectorAll(".h-card").forEach(function (h) { h.hidden = c.dataset.f !== "all" && h.dataset.v !== c.dataset.f; });
      });
    });

    // contents: mark the section being read
    var links = Array.prototype.slice.call(document.querySelectorAll(".toc a[data-toc]"));
    var heads = links.map(function (a) { return document.getElementById(a.dataset.toc); }).filter(Boolean);
    if (heads.length) {
      var mark = function () {
        var on = null;
        heads.forEach(function (h) { if (h.getBoundingClientRect().top < window.innerHeight * 0.35) on = h.id; });
        links.forEach(function (a) { a.classList.toggle("on", a.dataset.toc === on); });
      };
      window.addEventListener("scroll", mark, { passive: true }); mark();
    }
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", ready); else ready();
})();

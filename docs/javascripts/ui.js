/* ==========================================================================
   OpenAgent Eval — Watermelon UI interactive enhancements
   Zero-dependency, compatible with MkDocs Material instant navigation.
   ========================================================================== */

(function () {
  "use strict";

  function initCopyPills(root) {
    var buttons = root.querySelectorAll("[data-wm-copy]");
    buttons.forEach(function (btn) {
      if (btn.dataset.wmBound === "1") return;
      btn.dataset.wmBound = "1";

      var label = btn.querySelector(".wm-copy-pill__action");
      // Capture the idle label once, so a click during "Copied" can't save it.
      var idleLabel = (label && label.textContent) || "Copy";
      var resetTimer = null;

      btn.addEventListener("click", function () {
        var text = btn.getAttribute("data-wm-copy") || "";

        function showCopied() {
          btn.classList.add("is-copied");
          if (label) label.textContent = "Copied";
          if (resetTimer !== null) window.clearTimeout(resetTimer);
          resetTimer = window.setTimeout(function () {
            btn.classList.remove("is-copied");
            if (label) label.textContent = idleLabel;
            resetTimer = null;
          }, 1800);
        }

        if (navigator.clipboard && navigator.clipboard.writeText) {
          navigator.clipboard.writeText(text).then(showCopied).catch(function () {
            fallbackCopy(text, showCopied);
          });
        } else {
          fallbackCopy(text, showCopied);
        }
      });
    });
  }

  function fallbackCopy(text, done) {
    var ta = document.createElement("textarea");
    ta.value = text;
    ta.setAttribute("readonly", "");
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    try {
      // execCommand returns false when copying is unsupported or blocked.
      if (document.execCommand("copy")) done();
    } catch (_err) {
      // Clipboard restriction: keep the label unchanged
    }
    document.body.removeChild(ta);
  }

  function initTabs(root) {
    var groups = root.querySelectorAll("[data-wm-tabs]");
    groups.forEach(function (group) {
      if (group.dataset.wmBound === "1") return;
      group.dataset.wmBound = "1";

      var tabs = Array.prototype.slice.call(group.querySelectorAll('[role="tab"]'));
      var panels = Array.prototype.slice.call(group.querySelectorAll('[role="tabpanel"]'));

      function activate(targetId) {
        tabs.forEach(function (tab) {
          var active = tab.getAttribute("aria-controls") === targetId;
          tab.setAttribute("aria-selected", active ? "true" : "false");
          tab.tabIndex = active ? 0 : -1;
          tab.classList.toggle("is-active", active);
        });
        panels.forEach(function (panel) {
          var active = panel.id === targetId;
          panel.hidden = !active;
          panel.classList.toggle("is-active", active);
        });
      }

      tabs.forEach(function (tab, idx) {
        tab.addEventListener("click", function () {
          activate(tab.getAttribute("aria-controls"));
        });
        tab.addEventListener("keydown", function (e) {
          if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
            e.preventDefault();
            var dir = e.key === "ArrowRight" ? 1 : -1;
            var next = tabs[(idx + dir + tabs.length) % tabs.length];
            next.focus();
            activate(next.getAttribute("aria-controls"));
          }
        });
      });
    });
  }

  function initSpotlight(root) {
    if (window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
      return;
    }
    var cards = root.querySelectorAll(".wm-bento__card, .wm-stat, .wm-cmd-card, .wm-provider-card");
    cards.forEach(function (card) {
      if (card.dataset.wmSpot === "1") return;
      card.dataset.wmSpot = "1";

      card.addEventListener("pointermove", function (e) {
        var rect = card.getBoundingClientRect();
        var x = e.clientX - rect.left;
        var y = e.clientY - rect.top;
        card.style.setProperty("--mx", x + "px");
        card.style.setProperty("--my", y + "px");
      });
    });
  }

  function initFilters(root) {
    var groups = root.querySelectorAll("[data-wm-filter]");
    groups.forEach(function (group) {
      if (group.dataset.wmBound === "1") return;
      group.dataset.wmBound = "1";

      var targetSelector = group.getAttribute("data-wm-filter");
      var grid = targetSelector ? document.querySelector(targetSelector) : null;
      if (!grid) return;

      var buttons = Array.prototype.slice.call(group.querySelectorAll("[data-filter]"));
      var items = Array.prototype.slice.call(grid.querySelectorAll("[data-category]"));

      buttons.forEach(function (btn) {
        btn.addEventListener("click", function () {
          var value = btn.getAttribute("data-filter");
          buttons.forEach(function (b) {
            var isCurrent = b === btn;
            b.classList.toggle("is-active", isCurrent);
            b.setAttribute("aria-pressed", isCurrent ? "true" : "false");
          });
          items.forEach(function (item) {
            var cat = item.getAttribute("data-category");
            var match = value === "all" || cat === value;
            item.hidden = !match;
          });
        });
      });
    });
  }

  function initReveal(root) {
    if (window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
      return;
    }
    if (!("IntersectionObserver" in window)) return;

    var nodes = root.querySelectorAll("[data-wm-reveal]");
    var observer = new IntersectionObserver(
      function (entries) {
        entries.forEach(function (entry) {
          if (entry.isIntersecting) {
            entry.target.classList.add("is-visible");
            observer.unobserve(entry.target);
          }
        });
      },
      { threshold: 0.08, rootMargin: "0px 0px -30px 0px" }
    );

    nodes.forEach(function (node) {
      if (node.dataset.wmRevealBound === "1") return;
      node.dataset.wmRevealBound = "1";
      node.classList.add("wm-reveal-ready");
      observer.observe(node);
    });
  }

  function boot() {
    initCopyPills(document);
    initTabs(document);
    initSpotlight(document);
    initFilters(document);
    initReveal(document);
  }

  // MkDocs Material instant navigation hook
  if (typeof document$ !== "undefined" && document$.subscribe) {
    document$.subscribe(boot);
  } else if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", boot);
  } else {
    boot();
  }
})();

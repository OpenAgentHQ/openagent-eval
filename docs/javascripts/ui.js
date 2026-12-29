/* ==========================================================================
   OpenAgent Eval — Documentation UI interactive enhancements
   Zero-dependency, ES5-safe, compatible with MkDocs Material instant nav.
   ========================================================================== */

(function () {
  "use strict";

  var CHECK_ICON =
    '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><path d="M20 6L9 17l-5-5"/></svg>';

  var liveTimer = null;

  function prefersReducedMotion() {
    return (
      typeof window.matchMedia === "function" &&
      window.matchMedia("(prefers-reduced-motion: reduce)").matches
    );
  }

  function getLiveRegion() {
    var existing = document.querySelector("[data-oae-live]");
    if (existing) return existing;
    var region = document.createElement("div");
    region.className = "oae-sr-only";
    region.setAttribute("aria-live", "polite");
    region.setAttribute("aria-atomic", "true");
    region.setAttribute("data-oae-live", "1");
    document.body.appendChild(region);
    return region;
  }

  function announce(message) {
    var region = getLiveRegion();
    if (liveTimer !== null) window.clearTimeout(liveTimer);
    region.textContent = "";
    liveTimer = window.setTimeout(function () {
      region.textContent = message;
      liveTimer = null;
    }, 20);
  }

  function fallbackCopy(text, done) {
    var ta = document.createElement("textarea");
    ta.value = text;
    ta.setAttribute("readonly", "");
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    ta.style.pointerEvents = "none";
    document.body.appendChild(ta);
    ta.select();
    try {
      // execCommand returns false when copying is unsupported or blocked.
      if (document.execCommand("copy")) done();
    } catch (_err) {
      // Clipboard restriction: leave button state unchanged.
    } finally {
      document.body.removeChild(ta);
    }
  }

  function initCopyPills(root) {
    var buttons = root.querySelectorAll("[data-wm-copy]");
    Array.prototype.forEach.call(buttons, function (btn) {
      if (btn.dataset.wmBound === "1") return;
      btn.dataset.wmBound = "1";

      var label = btn.querySelector(".wm-copy-pill__action");
      var isIconOnly = !label && btn.classList.contains("wb-copy-btn");
      // Capture idle state once so repeated clicks during "Copied" restore cleanly.
      var idleLabel = label ? label.textContent : "";
      var idleAriaLabel = btn.getAttribute("aria-label");
      var idleTitle = btn.getAttribute("title");
      var idleIconMarkup = isIconOnly ? btn.innerHTML : "";
      var resetTimer = null;

      btn.addEventListener("click", function () {
        var text = btn.getAttribute("data-wm-copy") || "";

        function showCopied() {
          btn.classList.add("is-copied");
          btn.setAttribute("aria-label", "Copied to clipboard");
          btn.setAttribute("title", "Copied");
          if (label) {
            label.textContent = "Copied";
          } else if (isIconOnly) {
            btn.innerHTML = CHECK_ICON;
          }
          announce("Copied to clipboard");

          if (resetTimer !== null) window.clearTimeout(resetTimer);
          resetTimer = window.setTimeout(function () {
            btn.classList.remove("is-copied");
            if (idleAriaLabel !== null) {
              btn.setAttribute("aria-label", idleAriaLabel);
            } else {
              btn.removeAttribute("aria-label");
            }
            if (idleTitle !== null) {
              btn.setAttribute("title", idleTitle);
            } else {
              btn.removeAttribute("title");
            }
            if (label) {
              label.textContent = idleLabel;
            } else if (isIconOnly) {
              btn.innerHTML = idleIconMarkup;
            }
            resetTimer = null;
          }, 1800);
        }

        if (navigator.clipboard && navigator.clipboard.writeText) {
          navigator.clipboard.writeText(text).then(showCopied, function () {
            fallbackCopy(text, showCopied);
          });
        } else {
          fallbackCopy(text, showCopied);
        }
      });
    });
  }

  function initTabs(root) {
    var groups = root.querySelectorAll("[data-wm-tabs]");
    Array.prototype.forEach.call(groups, function (group) {
      if (group.dataset.wmBound === "1") return;
      group.dataset.wmBound = "1";

      var tabs = Array.prototype.slice.call(group.querySelectorAll('[role="tab"]'));
      var panels = Array.prototype.slice.call(group.querySelectorAll('[role="tabpanel"]'));
      var guideLink = group.querySelector(".wb-guide-link");

      function updateGuideLink(activeTab) {
        if (!guideLink || !activeTab) return;
        var href = activeTab.getAttribute("data-guide-href");
        var text = activeTab.getAttribute("data-guide-label");
        if (href) guideLink.setAttribute("href", href);
        if (text) guideLink.textContent = text;
      }

      function activate(targetId) {
        var activeTab = null;
        tabs.forEach(function (tab) {
          var active = tab.getAttribute("aria-controls") === targetId;
          tab.setAttribute("aria-selected", active ? "true" : "false");
          tab.tabIndex = active ? 0 : -1;
          tab.classList.toggle("is-active", active);
          if (active) activeTab = tab;
        });
        panels.forEach(function (panel) {
          var active = panel.id === targetId;
          panel.hidden = !active;
          panel.classList.toggle("is-active", active);
        });
        updateGuideLink(activeTab);
      }

      var initialActive = tabs.filter(function (tab) {
        return tab.getAttribute("aria-selected") === "true";
      })[0] || tabs[0];
      if (initialActive) {
        updateGuideLink(initialActive);
      }

      tabs.forEach(function (tab, idx) {
        tab.addEventListener("click", function () {
          activate(tab.getAttribute("aria-controls"));
        });
        tab.addEventListener("keydown", function (e) {
          var nextIdx = null;
          if (e.key === "ArrowRight") {
            nextIdx = (idx + 1) % tabs.length;
          } else if (e.key === "ArrowLeft") {
            nextIdx = (idx - 1 + tabs.length) % tabs.length;
          } else if (e.key === "Home") {
            nextIdx = 0;
          } else if (e.key === "End") {
            nextIdx = tabs.length - 1;
          }
          if (nextIdx !== null) {
            e.preventDefault();
            var next = tabs[nextIdx];
            next.focus();
            activate(next.getAttribute("aria-controls"));
          }
        });
      });
    });
  }

  function initSpotlight(root) {
    if (prefersReducedMotion()) return;
    var cards = root.querySelectorAll(
      ".wm-bento__card, .wm-stat, .wm-cmd-card, .wm-provider-card, .oae-path-card"
    );
    Array.prototype.forEach.call(cards, function (card) {
      if (card.dataset.wmSpot === "1") return;
      card.dataset.wmSpot = "1";

      card.addEventListener("pointermove", function (e) {
        var rect = card.getBoundingClientRect();
        card.style.setProperty("--mx", e.clientX - rect.left + "px");
        card.style.setProperty("--my", e.clientY - rect.top + "px");
      });
    });
  }

  function initFilters(root) {
    var groups = root.querySelectorAll("[data-wm-filter]");
    Array.prototype.forEach.call(groups, function (group) {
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
    if (prefersReducedMotion()) return;
    if (!("IntersectionObserver" in window)) return;

    var nodes = root.querySelectorAll("[data-wm-reveal]");
    if (!nodes.length) return;

    var observer = new IntersectionObserver(
      function (entries) {
        entries.forEach(function (entry) {
          if (entry.isIntersecting) {
            entry.target.classList.add("is-visible");
            observer.unobserve(entry.target);
          }
        });
      },
      { threshold: 0.05, rootMargin: "0px 0px -20px 0px" }
    );

    Array.prototype.forEach.call(nodes, function (node) {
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

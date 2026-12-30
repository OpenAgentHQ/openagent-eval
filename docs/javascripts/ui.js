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

  var CONTRIBUTORS_PAGE_SIZE = 100;
  var CONTRIBUTORS_MAX_PAGES = 5;

  function readContributorCache(key) {
    try {
      return JSON.parse(window.sessionStorage.getItem(key));
    } catch (_err) {
      return null; // Storage blocked or corrupt: fetch again.
    }
  }

  function writeContributorCache(key, people) {
    try {
      window.sessionStorage.setItem(key, JSON.stringify(people));
    } catch (_err) {
      // Storage blocked or full: the list still renders, just uncached.
    }
  }

  function fetchContributors(repo, page, found) {
    var url =
      "https://api.github.com/repos/" + repo +
      "/contributors?per_page=" + CONTRIBUTORS_PAGE_SIZE + "&page=" + page;
    return window.fetch(url).then(function (response) {
      if (!response.ok) throw new Error("GitHub API returned " + response.status);
      return response.json();
    }).then(function (batch) {
      var people = found.concat(
        batch.filter(function (user) {
          return user.type === "User";
        }).map(function (user) {
          return { login: user.login, avatar: user.avatar_url, commits: user.contributions };
        })
      );
      if (batch.length === CONTRIBUTORS_PAGE_SIZE && page < CONTRIBUTORS_MAX_PAGES) {
        return fetchContributors(repo, page + 1, people);
      }
      return people;
    });
  }

  function createPersonCard(person) {
    var item = document.createElement("li");
    var link = document.createElement("a");
    link.className = "oae-person";
    link.href = "https://github.com/" + encodeURIComponent(person.login);

    var photo = document.createElement("img");
    photo.className = "oae-person__photo";
    photo.alt = "";
    photo.width = 44;
    photo.height = 44;
    photo.loading = "lazy";
    photo.src = person.avatar + (person.avatar.indexOf("?") === -1 ? "?" : "&") + "s=96";

    var body = document.createElement("span");
    body.className = "oae-person__body";
    var name = document.createElement("span");
    name.className = "oae-person__name";
    name.textContent = "@" + person.login;
    var meta = document.createElement("span");
    meta.className = "oae-person__meta";
    meta.textContent = person.commits + (person.commits === 1 ? " commit" : " commits");

    body.appendChild(name);
    body.appendChild(meta);
    link.appendChild(photo);
    link.appendChild(body);
    item.appendChild(link);
    return item;
  }

  function initContributors(root) {
    var box = root.querySelector("[data-oae-contributors]");
    if (!box || box.dataset.oaeBound === "1" || !window.fetch) return;
    box.dataset.oaeBound = "1";

    var repo = box.getAttribute("data-oae-contributors");
    var cacheKey = "oae-contributors:" + repo;
    var hidden = (box.getAttribute("data-oae-exclude") || "").toLowerCase().split(",");
    Array.prototype.forEach.call(root.querySelectorAll("[data-oae-maintainer]"), function (el) {
      hidden.push(el.getAttribute("data-oae-maintainer").toLowerCase());
    });

    function render(people) {
      var list = document.createElement("ul");
      list.className = "oae-people";
      people.forEach(function (person) {
        if (hidden.indexOf(person.login.toLowerCase()) === -1) {
          list.appendChild(createPersonCard(person));
        }
      });
      // The fallback link stays in place if there is nobody to show.
      if (list.children.length) box.replaceChildren(list);
    }

    var cached = readContributorCache(cacheKey);
    if (cached) {
      render(cached);
      return;
    }
    fetchContributors(repo, 1, []).then(function (people) {
      writeContributorCache(cacheKey, people);
      render(people);
    }).catch(function (err) {
      // Offline or rate limited: the page keeps its link to GitHub's own list.
      console.warn("Could not load contributors:", err);
    });
  }

  function boot() {
    initCopyPills(document);
    initTabs(document);
    initSpotlight(document);
    initFilters(document);
    initReveal(document);
    initContributors(document);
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

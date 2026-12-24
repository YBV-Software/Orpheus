(() => {
  "use strict";

  const goalConfig = window.YBV_DONATION_GOAL || {
    currentEur: 0,
    targetEur: 150,
    revolutUrl: "https://revolut.me/yanismkbt",
  };

  const REDUCED_MOTION = window.matchMedia("(prefers-reduced-motion: reduce)");
  let prefersReducedMotion = REDUCED_MOTION.matches;
  REDUCED_MOTION.addEventListener("change", (event) => {
    prefersReducedMotion = event.matches;
  });

  // =========================================================================
  // Clipboard Utility
  // =========================================================================
  async function copyToClipboard(text) {
    if (navigator.clipboard && window.isSecureContext) {
      await navigator.clipboard.writeText(text);
      return true;
    }
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.setAttribute("readonly", "");
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    const ok = document.execCommand("copy");
    document.body.removeChild(ta);
    return ok;
  }

  function wireCopyButton(button, defaultLabel, copiedLabel = "Copied!") {
    if (!button) {
      return;
    }
    let timer = null;
    button.addEventListener("click", async () => {
      const text = button.getAttribute("data-copy-text") || "";
      if (!text) {
        return;
      }
      try {
        await copyToClipboard(text);
        button.textContent = copiedLabel;
        button.classList.add("is-copied");
        if (timer) {
          window.clearTimeout(timer);
        }
        timer = window.setTimeout(() => {
          button.textContent = defaultLabel;
          button.classList.remove("is-copied");
        }, 2000);
      } catch {
        button.textContent = "Copy failed";
      }
    });
  }

  // =========================================================================
  // 1. Donation Goal Sync & Anchored Navbar Donations Popover
  // =========================================================================
  function initDonations() {
    const target = Math.max(1, Number(goalConfig.targetEur) || 150);
    const current = Math.max(0, Number(goalConfig.currentEur) || 0);
    const ratio = Math.min(1, current / target);
    const label = `\u20AC${current} / \u20AC${target}`;

    document.querySelectorAll("[data-goal-amount]").forEach((el) => {
      el.textContent = label;
    });
    document.querySelectorAll("[data-goal-fill]").forEach((el) => {
      el.style.transform = `scaleX(${ratio})`;
    });

    const bar = document.getElementById("donation-goal-bar");
    if (bar) {
      bar.setAttribute("aria-valuemax", String(target));
      bar.setAttribute("aria-valuenow", String(current));
    }

    const toggleBtn = document.getElementById("donations-toggle");
    const popover = document.getElementById("donations-popover");
    const closeBtn = document.getElementById("donations-close");
    const copyBtn = document.getElementById("copy-revolut-btn");
    const anchor = document.getElementById("donations-anchor");

    wireCopyButton(copyBtn, "Copy", "Copied!");

    if (!toggleBtn || !popover || !anchor) {
      return;
    }

    let isOpen = false;
    let hideTimer = null;

    function openPopover() {
      if (hideTimer) {
        window.clearTimeout(hideTimer);
        hideTimer = null;
      }
      isOpen = true;
      toggleBtn.setAttribute("aria-expanded", "true");
      popover.hidden = false;
      void popover.offsetWidth;
      popover.classList.add("is-open");
    }

    function closePopover(restoreFocus = false) {
      if (!isOpen) {
        return;
      }
      isOpen = false;
      popover.classList.remove("is-open");
      toggleBtn.setAttribute("aria-expanded", "false");

      const delay = prefersReducedMotion ? 0 : 160;
      hideTimer = window.setTimeout(() => {
        if (!isOpen) {
          popover.hidden = true;
        }
      }, delay);

      if (restoreFocus) {
        toggleBtn.focus();
      }
    }

    toggleBtn.addEventListener("click", (event) => {
      event.stopPropagation();
      if (isOpen) {
        closePopover(false);
      } else {
        openPopover();
      }
    });

    if (closeBtn) {
      closeBtn.addEventListener("click", () => closePopover(true));
    }

    document.addEventListener("click", (event) => {
      if (isOpen && !anchor.contains(event.target)) {
        closePopover(false);
      }
    });

    document.addEventListener("keydown", (event) => {
      if (event.key === "Escape" && isOpen) {
        closePopover(true);
      }
    });
  }

  // =========================================================================
  // 2. Verify & Install Trust Drawer (SHA-256 + SmartScreen)
  // =========================================================================
  function initTrustDrawer() {
    const toggle = document.getElementById("trust-drawer-toggle");
    const panel = document.getElementById("trust-drawer-panel");
    const copySha = document.getElementById("copy-sha256-btn");

    wireCopyButton(copySha, "Copy SHA-256", "Copied!");

    if (!toggle || !panel) {
      return;
    }

    toggle.addEventListener("click", () => {
      const expanded = toggle.getAttribute("aria-expanded") === "true";
      toggle.setAttribute("aria-expanded", String(!expanded));
      panel.hidden = expanded;
    });

    document.querySelectorAll('a[href="#trust-drawer"]').forEach((link) => {
      link.addEventListener("click", () => {
        toggle.setAttribute("aria-expanded", "true");
        panel.hidden = false;
      });
    });
  }

  // =========================================================================
  // 3. Full-Width Interface Showcase (Pill Tabs, Fallback & Lightbox)
  // =========================================================================
  function initShowcase() {
    const VIEWS = {
      studio: {
        src: "assets/screenshots/studio-mode.png",
        alt: "Orpheus Studio Mode desktop workspace with multi-track timeline, color grading, local Auto Subtitles, and GPU export",
        title: "Studio Mode",
        chip: "STUDIO MODE",
        desc: "Full multi-track NLE workspace with offline Whisper captions, silence cut, and GPU MP4 export",
      },
      creator: {
        src: "assets/screenshots/creator-mode.png",
        alt: "Orpheus Creator Mode showing redesigned 9:16 vertical Shorts workflow, smart reframing, and bold animated captions",
        title: "Creator Mode (Shorts)",
        chip: "CREATOR MODE (SHORTS)",
        desc: "Redesigned 9:16 vertical Shorts workflow with smart reframing, auto captions, and punchy hooks",
      },
    };

    const tabs = Array.from(document.querySelectorAll("[data-showcase-tab]"));
    const slides = Array.from(document.querySelectorAll("[data-showcase-slide]"));
    const stagePanel = document.getElementById("showcase-stage");
    const chipEl = document.getElementById("showcase-chip");
    const descEl = document.getElementById("showcase-desc");
    const zoomTrigger = document.getElementById("showcase-zoom-trigger");

    const lightbox = document.getElementById("showcase-lightbox");
    const lightboxImg = document.getElementById("lightbox-img");
    const lightboxTitle = document.getElementById("lightbox-title");
    const lightboxDesc = document.getElementById("lightbox-desc");
    const lightboxClose = document.getElementById("lightbox-close");
    const lightboxFallback = document.getElementById("lightbox-fallback");
    const lightboxFallbackTitle = document.getElementById("lightbox-fallback-title");
    const lightboxFallbackHint = document.getElementById("lightbox-fallback-hint");

    if (!tabs.length || !slides.length) {
      return;
    }

    let activeKey = "studio";
    let lightboxOpen = false;
    let lightboxHideTimer = null;

    // Detect missing placeholder screenshots cleanly so the 1920x1080 note is shown
    slides.forEach((slide) => {
      const img = slide.querySelector("img");
      if (!img) {
        slide.classList.add("is-missing");
        return;
      }

      const markMissing = () => slide.classList.add("is-missing");
      const markLoaded = () => slide.classList.remove("is-missing");

      img.addEventListener("error", markMissing);
      img.addEventListener("load", markLoaded);

      if (img.complete && img.naturalWidth === 0) {
        markMissing();
      }
    });

    function activateView(key) {
      const view = VIEWS[key];
      if (!view) {
        return;
      }
      activeKey = key;

      tabs.forEach((tab) => {
        const isActive = tab.getAttribute("data-showcase-tab") === key;
        tab.classList.toggle("is-active", isActive);
        tab.setAttribute("aria-selected", String(isActive));
        tab.tabIndex = isActive ? 0 : -1;
        if (isActive && stagePanel) {
          stagePanel.setAttribute("aria-labelledby", tab.id);
        }
      });

      slides.forEach((slide) => {
        const isActive = slide.getAttribute("data-showcase-slide") === key;
        slide.classList.toggle("is-active", isActive);
      });

      if (chipEl) chipEl.textContent = view.chip;
      if (descEl) descEl.textContent = view.desc;
      if (zoomTrigger) {
        zoomTrigger.setAttribute("aria-label", `Inspect ${view.title} screenshot at full size`);
      }
    }

    tabs.forEach((tab, index) => {
      tab.addEventListener("click", () => {
        activateView(tab.getAttribute("data-showcase-tab"));
      });

      tab.addEventListener("keydown", (event) => {
        if (event.key !== "ArrowRight" && event.key !== "ArrowLeft") {
          return;
        }
        event.preventDefault();
        const delta = event.key === "ArrowRight" ? 1 : -1;
        const nextTab = tabs[(index + delta + tabs.length) % tabs.length];
        activateView(nextTab.getAttribute("data-showcase-tab"));
        nextTab.focus();
      });
    });

    function openLightbox() {
      if (!lightbox) {
        return;
      }
      const view = VIEWS[activeKey];
      const activeSlide = slides.find((s) => s.getAttribute("data-showcase-slide") === activeKey);
      const isMissing = !activeSlide || activeSlide.classList.contains("is-missing");

      if (lightboxHideTimer) {
        window.clearTimeout(lightboxHideTimer);
        lightboxHideTimer = null;
      }

      if (lightboxTitle) lightboxTitle.textContent = view.chip;
      if (lightboxDesc) lightboxDesc.textContent = view.desc;

      if (lightboxImg && lightboxFallback) {
        if (isMissing) {
          lightboxImg.hidden = true;
          lightboxImg.removeAttribute("src");
          lightboxFallback.hidden = false;
          if (lightboxFallbackTitle) lightboxFallbackTitle.textContent = view.title;
          if (lightboxFallbackHint) {
            lightboxFallbackHint.innerHTML = `Drop a <code>1920\u00D71080</code> PNG capture at <code>${view.src}</code>`;
          }
        } else {
          lightboxFallback.hidden = true;
          lightboxImg.hidden = false;
          lightboxImg.src = view.src;
          lightboxImg.alt = view.alt;
        }
      }

      lightboxOpen = true;
      lightbox.hidden = false;
      document.body.style.overflow = "hidden";
      void lightbox.offsetWidth;
      lightbox.classList.add("is-open");

      if (lightboxClose) {
        lightboxClose.focus();
      }
    }

    function closeLightbox(restoreFocus = true) {
      if (!lightbox || !lightboxOpen) {
        return;
      }
      lightboxOpen = false;
      lightbox.classList.remove("is-open");
      document.body.style.overflow = "";

      const delay = prefersReducedMotion ? 0 : 220;
      lightboxHideTimer = window.setTimeout(() => {
        if (!lightboxOpen) {
          lightbox.hidden = true;
        }
      }, delay);

      if (restoreFocus && zoomTrigger) {
        zoomTrigger.focus();
      }
    }

    if (zoomTrigger) {
      zoomTrigger.addEventListener("click", openLightbox);
    }

    if (lightboxClose) {
      lightboxClose.addEventListener("click", () => closeLightbox(true));
    }

    if (lightbox) {
      lightbox.querySelectorAll("[data-lightbox-close]").forEach((el) => {
        el.addEventListener("click", () => closeLightbox(true));
      });
    }

    document.addEventListener("keydown", (event) => {
      if (event.key === "Escape" && lightboxOpen) {
        closeLightbox(true);
      }
    });

    activateView(activeKey);
  }

  // =========================================================================
  // 4. Scroll-Triggered "What's New" Floating Card
  // =========================================================================
  function initWhatsNew() {
    const card = document.getElementById("whats-new-card");
    const closeBtn = document.getElementById("whats-new-close");
    if (!card) {
      return;
    }

    const STORAGE_KEY = "orpheus_whats_new_dismissed_v2";
    const SCROLL_THRESHOLD = 300;

    let dismissed = false;
    try {
      dismissed = window.localStorage.getItem(STORAGE_KEY) === "1";
    } catch {
      dismissed = false;
    }

    if (dismissed) {
      card.hidden = true;
      return;
    }

    let rafId = null;

    function syncVisibility() {
      rafId = null;
      if (dismissed) {
        return;
      }
      const shouldShow = window.scrollY > SCROLL_THRESHOLD;
      card.classList.toggle("is-visible", shouldShow);
      card.setAttribute("aria-hidden", String(!shouldShow));
    }

    function onScroll() {
      if (rafId === null) {
        rafId = window.requestAnimationFrame(syncVisibility);
      }
    }

    window.addEventListener("scroll", onScroll, { passive: true });
    syncVisibility();

    if (closeBtn) {
      closeBtn.addEventListener("click", () => {
        dismissed = true;
        card.classList.remove("is-visible");
        card.setAttribute("aria-hidden", "true");
        try {
          window.localStorage.setItem(STORAGE_KEY, "1");
        } catch {
          // Ignore storage errors in restricted browsing modes
        }
        window.removeEventListener("scroll", onScroll);
      });
    }
  }

  // =========================================================================
  // 5. Custom Animated Timeline Playhead Scroll Indicator
  // =========================================================================
  function initScrollProgress() {
    const rail = document.getElementById("timeline-scroll-rail");
    const track = document.getElementById("timeline-rail-track");
    const fill = document.getElementById("timeline-rail-fill");
    const head = document.getElementById("timeline-rail-head");
    const tcEl = document.getElementById("timeline-rail-tc");

    if (!rail) {
      return;
    }

    let targetRatio = 0;
    let currentRatio = 0;
    let rafId = null;
    let idleTimer = null;
    let isDragging = false;
    let isHovered = false;

    function readScrollRatio() {
      const doc = document.documentElement;
      const maxScroll = Math.max(0, doc.scrollHeight - window.innerHeight);
      return maxScroll > 0 ? Math.min(1, Math.max(0, window.scrollY / maxScroll)) : 0;
    }

    function formatTimecode(ratio) {
      const totalSec = Math.round(ratio * 60);
      const mins = Math.floor(totalSec / 60);
      const secs = totalSec % 60;
      return `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
    }

    function paint(ratio) {
      if (fill) {
        fill.style.transform = `translateX(-50%) scaleY(${ratio.toFixed(4)})`;
      }
      if (head && track) {
        const trackH = track.clientHeight || 1;
        const headHalf = (head.offsetHeight || 4) / 2;
        const y = ratio * trackH;
        head.style.transform = `translate3d(-50%, ${(y - headHalf).toFixed(2)}px, 0)`;
      }
      const tc = formatTimecode(ratio);
      if (tcEl) {
        tcEl.textContent = tc;
      }
      rail.setAttribute("aria-valuenow", String(Math.round(ratio * 100)));
      rail.setAttribute("aria-valuetext", tc);
    }

    function tick() {
      rafId = null;
      if (prefersReducedMotion || isDragging) {
        currentRatio = targetRatio;
        paint(currentRatio);
        return;
      }
      const delta = targetRatio - currentRatio;
      if (Math.abs(delta) < 0.0004) {
        currentRatio = targetRatio;
        paint(currentRatio);
        return;
      }
      currentRatio += delta * 0.18;
      paint(currentRatio);
      rafId = window.requestAnimationFrame(tick);
    }

    function requestTick() {
      if (rafId === null) {
        rafId = window.requestAnimationFrame(tick);
      }
    }

    function pulseActive() {
      if (!rail) {
        return;
      }
      rail.classList.add("is-active");
      if (idleTimer) {
        window.clearTimeout(idleTimer);
      }
      idleTimer = window.setTimeout(() => {
        if (!isHovered && !isDragging) {
          rail.classList.remove("is-active");
        }
      }, 1000);
    }

    function onScroll() {
      targetRatio = readScrollRatio();
      pulseActive();
      requestTick();
    }

    function scrollToClientY(clientY, smooth) {
      if (!track) {
        return;
      }
      const rect = track.getBoundingClientRect();
      if (rect.height <= 0) {
        return;
      }
      const ratio = Math.min(1, Math.max(0, (clientY - rect.top) / rect.height));
      const doc = document.documentElement;
      const maxScroll = Math.max(0, doc.scrollHeight - window.innerHeight);
      const destY = ratio * maxScroll;
      targetRatio = ratio;
      if (smooth && !prefersReducedMotion) {
        window.scrollTo({ top: destY, behavior: "smooth" });
      } else {
        window.scrollTo({ top: destY, behavior: "instant" });
      }
      requestTick();
    }

    if (rail) {
      rail.addEventListener("pointerenter", () => {
        isHovered = true;
      });
      rail.addEventListener("pointerleave", () => {
        isHovered = false;
      });

      rail.addEventListener("pointerdown", (event) => {
        if (event.button !== 0) {
          return;
        }
        event.preventDefault();
        isDragging = true;
        rail.classList.add("is-dragging", "is-active");
        if (rail.setPointerCapture) {
          rail.setPointerCapture(event.pointerId);
        }
        scrollToClientY(event.clientY, false);
      });

      rail.addEventListener("pointermove", (event) => {
        if (!isDragging) {
          return;
        }
        scrollToClientY(event.clientY, false);
      });

      const endDrag = (event) => {
        if (!isDragging) {
          return;
        }
        isDragging = false;
        rail.classList.remove("is-dragging");
        if (rail.releasePointerCapture && rail.hasPointerCapture && rail.hasPointerCapture(event.pointerId)) {
          rail.releasePointerCapture(event.pointerId);
        }
        pulseActive();
      };

      rail.addEventListener("pointerup", endDrag);
      rail.addEventListener("pointercancel", endDrag);

      rail.addEventListener("keydown", (event) => {
        const doc = document.documentElement;
        const maxScroll = Math.max(0, doc.scrollHeight - window.innerHeight);
        let next = null;
        if (event.key === "ArrowDown" || event.key === "PageDown") {
          next = Math.min(1, targetRatio + 0.1);
        } else if (event.key === "ArrowUp" || event.key === "PageUp") {
          next = Math.max(0, targetRatio - 0.1);
        } else if (event.key === "Home") {
          next = 0;
        } else if (event.key === "End") {
          next = 1;
        }
        if (next !== null) {
          event.preventDefault();
          window.scrollTo({ top: next * maxScroll, behavior: prefersReducedMotion ? "instant" : "smooth" });
        }
      });
    }

    window.addEventListener("scroll", onScroll, { passive: true });
    window.addEventListener("resize", () => {
      targetRatio = readScrollRatio();
      paint(currentRatio);
    }, { passive: true });

    targetRatio = readScrollRatio();
    currentRatio = targetRatio;
    paint(currentRatio);
  }

  // =========================================================================
  // 6. Spotlight Surfaces & Product Rail ScrollSpy
  // =========================================================================
  function initSpotlights() {
    const els = Array.from(document.querySelectorAll("[data-spotlight]"));
    if (!els.length || !window.matchMedia("(pointer: fine)").matches) {
      return;
    }

    els.forEach((el) => {
      let rafId = null;
      let mx = 0;
      let my = 0;

      el.addEventListener("pointermove", (event) => {
        if (prefersReducedMotion) {
          return;
        }
        const rect = el.getBoundingClientRect();
        mx = event.clientX - rect.left;
        my = event.clientY - rect.top;
        if (rafId === null) {
          rafId = window.requestAnimationFrame(() => {
            el.style.setProperty("--mx", `${mx.toFixed(1)}px`);
            el.style.setProperty("--my", `${my.toFixed(1)}px`);
            rafId = null;
          });
        }
      }, { passive: true });
    });
  }

  function initRailScrollSpy() {
    const links = Array.from(document.querySelectorAll("[data-section-link]"));
    if (!links.length || !("IntersectionObserver" in window)) {
      return;
    }

    const targets = links
      .map((l) => document.getElementById(l.getAttribute("data-section-link")))
      .filter(Boolean);

    if (!targets.length) {
      return;
    }

    const observer = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (!entry.isIntersecting) {
            return;
          }
          const activeId = entry.target.id;
          links.forEach((link) => {
            link.classList.toggle("is-active", link.getAttribute("data-section-link") === activeId);
          });
        });
      },
      { rootMargin: "-25% 0px -60% 0px", threshold: 0.01 }
    );

    targets.forEach((target) => observer.observe(target));
  }

  function initContact() {
    const copyEmailBtn = document.getElementById("copy-contact-email-btn");
    wireCopyButton(copyEmailBtn, "Copy", "Copied!");
  }

  // =========================================================================
  // Bootstrap
  // =========================================================================
  initDonations();
  initTrustDrawer();
  initContact();
  initShowcase();
  initWhatsNew();
  initScrollProgress();
  initSpotlights();
  initRailScrollSpy();
})();

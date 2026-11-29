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

    // If user clicks rail SHA-256 shortcut, auto-open the drawer
    document.querySelectorAll('a[href="#trust-drawer"]').forEach((link) => {
      link.addEventListener("click", () => {
        toggle.setAttribute("aria-expanded", "true");
        panel.hidden = false;
      });
    });
  }

  // =========================================================================
  // 3. Interactive Orpheus Workspace Tabs (Preloaded Real Screenshots)
  // =========================================================================
  function initWorkspaceTabs() {
    const MODES = {
      studio: {
        src: "assets/orpheus-studio-mode.jpg",
        alt: "Orpheus Studio Mode desktop workspace showing Project bin, Program monitor, local Auto Subtitles, Auto-Cut Silence controls, and multi-track timeline",
        file: "Studio Mode \u2022 Main_Edit.orph",
        chip: "STUDIO MODE \u2022 MULTI-TRACK + LOCAL AI",
        desc: "Real Windows screenshot \u2014 Auto Subtitles & Auto-Cut Silence running locally",
      },
      creator: {
        src: "assets/orpheus-creator-mode.jpg",
        alt: "Orpheus Creator Mode showing AI prompt bar, smart 9:16 vertical framing, local Auto Subtitles, and bold title hooks",
        file: "Creator Mode \u2022 Vertical_Clips.orph",
        chip: "CREATOR MODE \u2022 9:16 CLIPS & HOOKS",
        desc: "Convert widescreen footage into vertical clips with local subtitles and title hooks",
      },
      import: {
        src: "assets/orpheus-import.jpg",
        alt: "Orpheus Media Import screen showing drag-and-drop file dropzone and starter media bin",
        file: "Media Import \u2022 Drag & Drop Local Files",
        chip: "MEDIA IMPORT \u2022 INSTANT LOCAL INGEST",
        desc: "Drop MP4, MOV, MKV, WAV, or PNG files straight from disk with zero cloud upload",
      },
      home: {
        src: "assets/orpheus-home.jpg",
        alt: "Orpheus Home Screen showing Creator Mode, Studio Mode, and Recent Projects",
        file: "Home \u2022 Pick Creator or Studio Mode",
        chip: "HOME SCREEN \u2022 CREATOR & STUDIO MODES",
        desc: "Jump straight into Creator Mode for quick clips or Studio Mode for full editing",
      },
    };

    Object.values(MODES).forEach((m) => {
      const preload = new Image();
      preload.src = m.src;
    });

    const tabs = Array.from(document.querySelectorAll("[data-mode]"));
    const img = document.getElementById("app-stage-img");
    const fileLabel = document.getElementById("window-file-label");
    const chip = document.getElementById("stage-mode-chip");
    const desc = document.getElementById("stage-mode-desc");
    const panel = document.getElementById("app-stage-panel");

    if (!tabs.length || !img) {
      return;
    }

    function activateMode(modeKey) {
      const mode = MODES[modeKey];
      if (!mode) {
        return;
      }

      tabs.forEach((tab) => {
        const active = tab.getAttribute("data-mode") === modeKey;
        tab.classList.toggle("is-active", active);
        tab.setAttribute("aria-selected", String(active));
        if (active && panel) {
          panel.setAttribute("aria-labelledby", tab.id);
        }
      });

      img.src = mode.src;
      img.alt = mode.alt;
      if (fileLabel) fileLabel.textContent = mode.file;
      if (chip) chip.textContent = mode.chip;
      if (desc) desc.textContent = mode.desc;
    }

    tabs.forEach((tab) => {
      tab.addEventListener("click", () => {
        activateMode(tab.getAttribute("data-mode"));
      });
    });
  }

  // =========================================================================
  // 4. Interactive Timeline Preview
  // =========================================================================
  function initTimelineScrubber() {
    const range = document.getElementById("timeline-scrubber");
    const playhead = document.getElementById("scrub-playhead");
    const tcEl = document.getElementById("scrubber-timecode");
    const statePill = document.getElementById("scrubber-state-pill");
    const captionEl = document.getElementById("live-caption-text");
    const silenceBtn = document.getElementById("silence-toggle");
    const savedMetric = document.getElementById("saved-metric");
    const tracksEl = document.getElementById("scrub-tracks");
    const nextCutBtn = document.getElementById("next-cut-btn");

    if (!range || !playhead) {
      return;
    }

    let autoCutEnabled = true;

    const SILENCE_SPANS = [
      [170, 260],
      [480, 590],
      [770, 850],
    ];

    const CUT_POINTS = [215, 350, 535, 675, 810, 915];

    const CAPTIONS = [
      { max: 170, text: "\u201CWelcome back \u2014 edit YouTube videos, podcasts, or quick clips right on your PC.\u201D" },
      { max: 260, silence: true, text: "[Silent pause spotted \u2014 automatically trimmed by Auto-Cut Silence]" },
      { max: 480, text: "\u201CSmooth scrubbing across long edits, podcasts, or quick clips.\u201D" },
      { max: 590, silence: true, text: "[Long break detected \u2014 removed cleanly with natural breathing room]" },
      { max: 770, text: "\u201CAuto Subtitles generated locally on your computer with zero internet needed.\u201D" },
      { max: 850, silence: true, text: "[Quiet gap skipped automatically to keep pacing tight]" },
      { max: 1001, text: "\u201CReady to export to MP4, Premiere, DaVinci Resolve, VEGAS, or .srt.\u201D" },
    ];

    const SAMPLE_TOTAL_SECONDS = 3200;

    function formatTimecode(permille) {
      const totalSeconds = Math.round((permille / 1000) * SAMPLE_TOTAL_SECONDS);
      const hrs = Math.floor(totalSeconds / 3600);
      const mins = Math.floor((totalSeconds % 3600) / 60);
      const secs = totalSeconds % 60;
      const pad = (n) => String(n).padStart(2, "0");
      return `${pad(hrs)}:${pad(mins)}:${pad(secs)}`;
    }

    function updateScrubber(val) {
      const num = Math.min(1000, Math.max(0, Number(val) || 0));
      const pct = (num / 10).toFixed(1);
      playhead.style.left = `calc((100% - 48px) * ${(num / 1000).toFixed(4)})`;

      const tc = formatTimecode(num);
      if (tcEl) tcEl.textContent = tc;

      const inSilence = SILENCE_SPANS.some(([start, end]) => num >= start && num <= end);
      if (statePill) {
        if (inSilence) {
          statePill.textContent = autoCutEnabled ? "PAUSE CUT" : "SILENT PAUSE";
          statePill.classList.add("is-silence");
        } else {
          statePill.textContent = "SPEAKING";
          statePill.classList.remove("is-silence");
        }
      }

      const cue = CAPTIONS.find((c) => num <= c.max) || CAPTIONS[CAPTIONS.length - 1];
      if (captionEl) {
        if (cue.silence && !autoCutEnabled) {
          captionEl.textContent = "[Silent pause kept \u2014 turn on Auto-Cut Silence to trim it automatically]";
        } else {
          captionEl.textContent = cue.text;
        }
      }

      range.setAttribute("aria-valuetext", `${tc} (${pct}%)`);
    }

    range.addEventListener("input", (event) => {
      updateScrubber(event.target.value);
    });

    if (silenceBtn) {
      silenceBtn.addEventListener("click", () => {
        autoCutEnabled = !autoCutEnabled;
        silenceBtn.classList.toggle("is-active", autoCutEnabled);
        silenceBtn.setAttribute("aria-pressed", String(autoCutEnabled));
        const labelSpan = silenceBtn.querySelector("span:last-child");
        if (labelSpan) {
          labelSpan.textContent = autoCutEnabled ? "Auto-Cut Silence: ON" : "Auto-Cut Silence: OFF";
        }
        if (tracksEl) {
          tracksEl.classList.toggle("is-silence-off", !autoCutEnabled);
        }
        if (savedMetric) {
          savedMetric.textContent = autoCutEnabled ? "3 pauses removed" : "All pauses kept";
        }
        updateScrubber(range.value);
      });
    }

    if (nextCutBtn) {
      nextCutBtn.addEventListener("click", () => {
        const current = Number(range.value) || 0;
        const next = CUT_POINTS.find((pt) => pt > current + 8) ?? CUT_POINTS[0];
        range.value = String(next);
        updateScrubber(next);
      });
    }

    updateScrubber(range.value);
  }

  // =========================================================================
  // 5. Interactive Export Pipeline Diagram
  // =========================================================================
  function initExportPipeline() {
    const TARGETS = {
      xml: {
        filename: "my_video_cuts.xml",
        spec: "PREMIERE PRO & DAVINCI RESOLVE",
        title: "Premiere Pro & DaVinci Resolve (.xml)",
        desc: "Open your cut timeline directly in Premiere or Resolve with all cuts intact—no need to re-render or duplicate your original video files.",
        snippet: `<xmeml version="4">
  <sequence id="orpheus-edit-01">
    <name>Main_Video_AutoCut</name>
    <rate><timebase>60</timebase></rate>
    <clipitem id="clip-001">
      <start>0</start><end>14820</end> <!-- silent pauses removed -->
    </clipitem>
  </sequence>
</xmeml>`,
        steps: [
          "Use Auto-Cut Silence and Auto Subtitles inside Orpheus.",
          "Click <strong>Export \u2192 Premiere / Resolve (.xml)</strong> to save in under a second.",
          "Import the <code>.xml</code> file in Premiere Pro or Resolve to continue polishing.",
        ],
      },
      edl: {
        filename: "my_video_cuts.edl",
        spec: "VEGAS PRO EDIT LIST",
        title: "VEGAS Pro (.edl)",
        desc: "Transfer your timeline edits cleanly into VEGAS Pro in one click with exact cut points linked straight to your original footage.",
        snippet: `TITLE: ORPHEUS_TIMELINE_CUTS
FCM: NON-DROP FRAME

001  AX       V     C        00:00:00:00 00:08:14:12 00:00:00:00 00:08:14:12
* FROM CLIP NAME: RECORDING_MAIN.MP4
002  AX       V     C        00:09:02:04 00:21:45:20 00:08:14:12 00:20:57:28`,
        steps: [
          "Trim pauses and arrange your clips on the Orpheus timeline.",
          "Click <strong>Export \u2192 VEGAS Pro (.edl)</strong> to generate a clean edit list.",
          "Open VEGAS Pro \u2192 <strong>File \u2192 Open</strong> and keep editing seamlessly.",
        ],
      },
      srt: {
        filename: "auto_subtitles.srt",
        spec: "UNIVERSAL SUBTITLES",
        title: "Subtitles (.srt)",
        desc: "Ready-to-use subtitle files generated locally from your audio—perfect for YouTube uploads, podcasts, social clips, or any video player.",
        snippet: `1
00:00:04,200 --> 00:00:07,850
Welcome back — everything here runs locally on your PC.

2
00:00:07,920 --> 00:00:11,400
Silent pauses removed and captions timed automatically.`,
        steps: [
          "Pick your language and caption style in the Auto Subtitles panel.",
          "Generate accurate captions locally—no cloud upload or character limits.",
          "Save as <code>.srt</code> for YouTube, Premiere Pro, Resolve, or social platforms.",
        ],
      },
      mp4: {
        filename: "Final_Video_1080p60.mp4",
        spec: "DIRECT VIDEO EXPORT",
        title: "Direct Video (.mp4)",
        desc: "Fast, hardware-accelerated video export ready for upload—with zero watermarks, clean color grading, and optional burned-in captions.",
        snippet: `ORPHEUS DIRECT VIDEO EXPORT
Format:     MP4 (Hardware-Accelerated H.264 / HEVC)
Layouts:    16:9 Widescreen  |  9:16 Vertical Clips
Audio:      Clean Stereo AAC
Watermarks: None  |  Uploads Required: None`,
        steps: [
          "Finish cuts, 9:16 vertical framing, colors, and captions in Orpheus.",
          "Click <strong>Export</strong> and pick your preferred MP4 quality.",
          "Render right on your PC at full hardware speed, ready to share.",
        ],
      },
    };

    const buttons = Array.from(document.querySelectorAll("[data-export]"));
    const panel = document.getElementById("pipeline-inspector");
    const filenameEl = document.getElementById("inspector-filename");
    const specEl = document.getElementById("inspector-spec");
    const snippetEl = document.getElementById("inspector-snippet");
    const titleEl = document.getElementById("inspector-title");
    const descEl = document.getElementById("inspector-desc");
    const stepsEl = document.getElementById("inspector-steps");

    if (!buttons.length || !panel) {
      return;
    }

    function selectExport(key) {
      const cfg = TARGETS[key];
      if (!cfg) {
        return;
      }
      buttons.forEach((btn) => {
        const active = btn.getAttribute("data-export") === key;
        btn.classList.toggle("is-active", active);
        btn.setAttribute("aria-selected", String(active));
        if (active) {
          panel.setAttribute("aria-labelledby", btn.id);
        }
      });

      if (filenameEl) filenameEl.textContent = cfg.filename;
      if (specEl) specEl.textContent = cfg.spec;
      if (snippetEl) snippetEl.textContent = cfg.snippet;
      if (titleEl) titleEl.textContent = cfg.title;
      if (descEl) descEl.textContent = cfg.desc;
      if (stepsEl) {
        stepsEl.innerHTML = cfg.steps.map((s) => `<li>${s}</li>`).join("");
      }
    }

    buttons.forEach((btn) => {
      btn.addEventListener("click", () => {
        selectExport(btn.getAttribute("data-export"));
      });
    });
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

  // =========================================================================
  // Bootstrap
  // =========================================================================
  initDonations();
  initTrustDrawer();
  initWorkspaceTabs();
  initTimelineScrubber();
  initExportPipeline();
  initSpotlights();
  initRailScrollSpy();
})();

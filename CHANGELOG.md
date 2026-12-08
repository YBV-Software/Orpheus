# Changelog

All notable changes to **Orpheus** are documented in this file.

## [2.0.0] — 2026-12-08

### Added
- **AI Video Studio (Local Wan 2.2 TI2V-5B):** Replaced the experimental All-In-One tab with a production-ready local Text-to-Video (`Create from Text`) and Image-to-Video (`Animate Image`) generator provisioned on demand into `%LOCALAPPDATA%\Orpheus\ai-video\`.
- **Built-In LoRA Skill Adapters:** Automatic provisioning and blending for `turbo_fast.safetensors` (6-step ~4x speedup in **Fast** quality mode), `camera_motion.safetensors` (Auto, Slow Push-In, Drone Orbit, FPV Fly-Through, Crash Zoom, Handheld, Static Tripod), and `cinematic_detail.safetensors`.
- **Hardware Readiness & Dynamic Render-Time Estimator:** Automatic Green / Yellow / Red GPU compatibility badge (`Optimal`, `Compatible`, `Limited`) with plain-English tooltips and live `estimate_render_time` readout on the **Generate Video** CTA.
- **Smart Prompt Refiner & Visual Style Grid:** 6 distinct Style & Effects cards (**Cinematic**, **Dark Doc**, **Cyber Neon**, **Eerie Mist**, **High Action**, **Subtle Motion**), `Refine Prompt`, and 1-click **Quick Refine** suggestion chips, plus Playhead Frame Capture and **Add to Timeline** integration.

## [1.0.14] — 2026-12-04

### Added
- **Stream VOD Chapterizer:** Adaptive CLIP ViT-B/32 visual memory, Saerens EM + Viterbi chapter detection, HUD OCR, and batch lossless MP4 / NLE XML chapter export.
- **Inspector UI Redesign:** Unified dark Resolve/Linear inspector theme across AI Tools panels.

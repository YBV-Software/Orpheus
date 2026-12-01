//! Local pure-Rust Stream VOD Chapterizer (`ai.vodChapters`, `ai.vodChapters.youtubeText`).
//!
//! Splits long stream VODs (including 10+ hour recordings) into titled, color-coded timeline
//! chapters without decoding every frame into RAM:
//!
//! 1. **Sparse Keyframe / Interval Sampling:** Samples frames every 10 seconds (bounded to
//!    `MAX_SAMPLES` frames so 10+ hour VODs stay fast and constant-memory), downscaling each
//!    sampled frame to <= 160 px and immediately dropping the pixel buffer after computing a
//!    compact `FrameSignature`.
//! 2. **Sustained Layout Transition Detection:** Requires >= 45 seconds of sustained new visual
//!    layout/HUD/face-cam state before confirming a chapter boundary so brief Alt+Tabs or loading
//!    screens do not create false cuts.
//! 3. **Topic & Title Classification:** Combines visual layout heuristics (`TalkingHead`,
//!    `GamingHud`, `DesktopReact`), local Whisper/sequence transcript keywords from the first
//!    45 seconds of each segment, and optional local Ollama summarization.
//! 4. **Undoable Timeline Application:** Splits unlocked video/audio tracks at each chapter
//!    boundary via `filmcraft_edit::razor` and attaches color-coded `MarkerKind::Chapter`
//!    markers in one `Session::edit_group("Stream VOD Chapterizer", ...)` edit.

use std::io::Read;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use filmcraft_export::{Progress, Report};
use filmcraft_media::{FrameRequest, SharedSource};
use filmcraft_project::{ItemId, Label, Marker, MarkerId, MarkerKind, Sequence, TrackKind};
use filmcraft_time::Tick;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::commands::{CommandSpec, NamedKeys, always, bad, bool_p, has_seq, str_p};
use crate::subtitles::next_job_id;
use crate::{EngineError, Job, Result, Session};

/// Default sparse sampling interval in seconds for long VOD chapter detection when not using adaptive cadence.
pub const DEFAULT_SAMPLE_INTERVAL_SEC: f64 = 20.0;
/// Minimum sustained duration in seconds required to confirm a new chapter boundary on long VODs.
pub const DEFAULT_MIN_CHAPTER_SEC: f64 = 45.0;

/// Compute an adaptive frame sampling interval (seconds) based on total timeline duration:
/// - `<= 2 min`: `3.0s` (clamped so at least 6 samples are taken)
/// - `<= 15 min`: `10.0s`
/// - `> 15 min`: `20.0s`
pub fn adaptive_sample_interval_sec(total_duration_sec: f64) -> f64 {
    if !total_duration_sec.is_finite() || total_duration_sec <= 0.1 {
        return 3.0;
    }
    if total_duration_sec <= 120.0 {
        (total_duration_sec / 6.0).clamp(0.5, 3.0)
    } else if total_duration_sec <= 900.0 {
        10.0
    } else {
        20.0
    }
}

/// Build sorted, deduplicated sample timestamps combining the adaptive grid with mandatory
/// per-clip samples (`clip_start + 1.0s` and `clip_midpoint`) so short clips in multi-clip
/// timelines are never skipped.
pub fn build_adaptive_sample_timestamps(
    total_duration_sec: f64,
    clip_spans: &[(f64, f64)],
    explicit_interval_sec: Option<f64>,
) -> Vec<f64> {
    if !total_duration_sec.is_finite() || total_duration_sec <= 0.1 {
        return Vec::new();
    }
    let base_interval = explicit_interval_sec
        .filter(|v| v.is_finite() && *v >= 0.5)
        .unwrap_or_else(|| adaptive_sample_interval_sec(total_duration_sec));
    let step = (total_duration_sec / MAX_SAMPLES as f64).max(base_interval);

    let mut pts = Vec::new();
    let mut t = 0.0_f64;
    while t < total_duration_sec && pts.len() < MAX_SAMPLES {
        pts.push(t);
        t += step;
    }
    for &(s, e) in clip_spans {
        if !s.is_finite() || !e.is_finite() || e <= s + 0.1 {
            continue;
        }
        let dur = e - s;
        let early = (s + 1.0_f64.min(dur * 0.25)).min(total_duration_sec - 0.05).max(0.0);
        let mid = (s + dur * 0.5).min(total_duration_sec - 0.05).max(0.0);
        pts.push(early);
        pts.push(mid);
    }
    pts.sort_by(f64::total_cmp);
    let mut deduped: Vec<f64> = Vec::with_capacity(pts.len());
    for p in pts {
        if deduped.last().is_none_or(|&prev| (p - prev) >= 0.25) {
            deduped.push(p);
            if deduped.len() >= MAX_SAMPLES {
                break;
            }
        }
    }
    deduped
}
/// Downscaled longest frame dimension (px) for constant-memory layout / CLIP analysis.
const ANALYSIS_MAX_DIM: f64 = 224.0;
/// Maximum sampled frames per run to bound CPU and memory on 12-hour+ VODs.
const MAX_SAMPLES: usize = 7_200;

/// Expandable zero-shot CLIP vision prompt catalog mapping primary prompt text to clean chapter titles.
pub const VOD_CATEGORY_CATALOG: &[(&str, &str)] = &[
    ("Grand Theft Auto V gameplay screenshot", "GTA V"),
    ("CS2 competitive FPS gameplay screenshot", "Counter-Strike 2"),
    ("LoL MOBA gameplay screenshot", "League of Legends"),
    ("Valorant FPS gameplay holding vandal or phantom rifle", "Valorant"),
    ("Fortnite battle royale gameplay screenshot", "Fortnite"),
    ("Minecraft voxel world screenshot", "Minecraft"),
    ("Escape from Tarkov FPS gameplay in forest or abandoned building", "Escape from Tarkov"),
    ("Formula 1 racing simulator gameplay screenshot", "F1 Racing"),
    ("Elden Ring souls-like RPG gameplay screenshot", "Elden Ring"),
    ("Apex Legends battle royale FPS screenshot", "Apex Legends"),
    ("streamer face webcam talking to camera in room with microphone", "Just Chatting"),
    ("reaction video browser window with streamer webcam overlay", "Reacting"),
    ("dark mode code editor IDE programming software on computer screen", "Live Coding"),
];

/// Multi-prompt visual ensembles for zero-shot CLIP classification (averaged L2-normalized text embedding per category).
pub const VOD_CATEGORY_ENSEMBLES: &[(&str, &[&str])] = &[
    (
        "GTA V",
        &[
            "third person open world car driving in sunny city street with rectangular bottom-left minimap",
            "GTA 5 action crime game character walking in Los Santos city",
            "Grand Theft Auto V gameplay screenshot",
            "Grand Theft Auto 5 third person character with health and armor bars under minimap",
        ],
    ),
    (
        "Counter-Strike 2",
        &[
            "first person tactical shooter holding assault rifle or knife with round timer at top center",
            "Counter-Strike CS2 Mirage Dust2 Inferno map first person gun view",
            "CS2 competitive FPS gameplay screenshot",
            "first person tactical FPS with player avatars at top center and kill feed top right",
        ],
    ),
    (
        "League of Legends",
        &[
            "isometric top-down fantasy MOBA map Summoner's Rift with bottom-center ability icon bar and square minimap in bottom-right corner",
            "League of Legends champion with floating green health bar fighting minions in lane",
            "League of Legends PC gameplay HUD screenshot",
        ],
    ),
    (
        "Valorant",
        &[
            "first person tactical hero shooter with colorful abilities and spike round timer at top",
            "Valorant FPS gameplay holding vandal or phantom rifle",
            "Valorant stylized cartoon tactical shooter screenshot",
        ],
    ),
    (
        "Fortnite",
        &[
            "third person colorful cartoon battle royale shooter building wood ramps outdoors",
            "Fortnite gameplay character with pickaxe and weapon slots bottom right",
            "Fortnite battle royale gameplay screenshot",
        ],
    ),
    (
        "Minecraft",
        &[
            "first person blocky voxel sandbox game with pixelated grass trees and item hotbar at bottom",
            "Minecraft gameplay with heart health bar and hunger icons",
            "Minecraft voxel world screenshot",
        ],
    ),
    (
        "Escape from Tarkov",
        &[
            "realistic dark gritty first person military survival shooter holding tactical rifle outdoors",
            "Escape from Tarkov FPS gameplay in forest or abandoned building",
            "Escape from Tarkov inventory loot stash and tactical shooter screenshot",
        ],
    ),
    (
        "F1 Racing",
        &[
            "Formula 1 open wheel race car cockpit view driving on asphalt racetrack with speed HUD",
            "F1 racing game broadcast camera on circuit with driver leaderboard on left",
            "Formula 1 racing simulator gameplay screenshot",
        ],
    ),
    (
        "Elden Ring",
        &[
            "third person dark fantasy action RPG knight fighting boss with red health bar top left",
            "Elden Ring gameplay character with sword and shield in open fantasy landscape",
            "Elden Ring souls-like RPG gameplay screenshot",
        ],
    ),
    (
        "Apex Legends",
        &[
            "first person sci-fi battle royale shooter with futuristic rifle and squad shield bars bottom left",
            "Apex Legends gameplay with health shield bars and minimap top left",
            "Apex Legends battle royale FPS screenshot",
        ],
    ),
    (
        "Just Chatting",
        &[
            "streamer face webcam talking to camera in room with microphone",
            "person sitting in gaming chair talking to webcam with studio lighting",
            "full screen webcam livestream talking head portrait",
        ],
    ),
    (
        "Reacting",
        &[
            "YouTube web browser window with video player title and comments sidebar on desktop",
            "watching a video inside Chrome browser with URL address bar and tabs",
            "desktop web browser social media feed or news article on computer screen",
        ],
    ),
    (
        "Live Coding",
        &[
            "dark mode code editor IDE programming software on computer screen",
            "software developer terminal and source code text editor screenshot",
            "live coding programming tutorial screen capture",
        ],
    ),
];

const CHAPTER_COLORS: [Label; 6] = [Label::Cerulean, Label::Green, Label::Mango, Label::Violet, Label::Rose, Label::Teal];

/// Visual layout classification for a sampled VOD frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum VisualLayoutKind {
    TalkingHead,
    GamingHud,
    DesktopReact,
}

impl VisualLayoutKind {
    pub fn default_title(self) -> &'static str {
        match self {
            Self::TalkingHead => "Just Chatting",
            Self::GamingHud => "Gameplay",
            Self::DesktopReact => "Reacting",
        }
    }
}

/// Compact per-sample visual signature (no raw pixels retained in RAM).
#[derive(Clone, Debug, PartialEq)]
pub struct FrameSignature {
    pub time_sec: f64,
    pub layout: VisualLayoutKind,
    pub luma_grid: [f32; 16],
    pub color_hist: [f32; 12],
    pub center_skin_ratio: f32,
    pub edge_hud_energy: f32,
    pub center_action_energy: f32,
}

fn neutral_signature(time_sec: f64) -> FrameSignature {
    FrameSignature {
        time_sec,
        layout: VisualLayoutKind::DesktopReact,
        luma_grid: [0.0; 16],
        color_hist: [0.0; 12],
        center_skin_ratio: 0.0,
        edge_hud_energy: 0.0,
        center_action_energy: 0.0,
    }
}

/// A detected or applied stream VOD chapter segment.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ChapterMarker {
    pub start_ms: u64,
    pub end_ms: u64,
    pub title: String,
    pub color: String,
}

/// Summary report returned by `ai.vodChapters`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VodChapterReport {
    pub seq: ItemId,
    pub chapters_created: usize,
    pub splits_applied: usize,
    pub used_ollama: bool,
    pub chapters: Vec<ChapterMarker>,
}

/// Pending background chapterizer job polled by `Session::poll`.
pub struct PendingVodChapterJob {
    pub job: u64,
    pub seq: ItemId,
    pub split_clips: bool,
    pub epoch: u64,
    pub result: Arc<Mutex<Option<(Vec<ChapterMarker>, bool)>>>,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn check_cancelled(prog: Option<&Progress>) -> Result<()> {
    if prog.is_some_and(|p| p.cancel.load(Ordering::Relaxed)) {
        return Err(EngineError::Other("Cancelled".into()));
    }
    Ok(())
}

/// Format milliseconds as `HH:MM:SS` for YouTube chapter timestamps.
pub fn format_hms_ms(ms: u64) -> String {
    let total_secs = ms / 1000;
    let h = total_secs / 3600;
    let m = (total_secs % 3600) / 60;
    let s = total_secs % 60;
    format!("{h:02}:{m:02}:{s:02}")
}

/// Format all chapter markers (or all markers if no `MarkerKind::Chapter` markers exist)
/// into YouTube timestamp lines (`HH:MM:SS Title`).
pub fn format_youtube_chapters(seq: &Sequence) -> String {
    let mut markers: Vec<&Marker> = seq.markers.iter().filter(|m| m.kind == MarkerKind::Chapter).collect();
    if markers.is_empty() {
        markers = seq.markers.iter().collect();
    }
    markers.sort_by_key(|m| m.start);
    let mut lines = Vec::with_capacity(markers.len());
    for (idx, m) in markers.iter().enumerate() {
        let ms = (m.start.seconds().max(0.0).round() * 1000.0) as u64;
        let title = if m.name.trim().is_empty() { format!("Chapter {}", idx + 1) } else { m.name.trim().to_string() };
        lines.push(format!("{} {title}", format_hms_ms(ms)));
    }
    lines.join("\n")
}

/// Largest chapter count the chapterizer attaches (bounds markers, splits and batch exports).
pub const MAX_CHAPTERS: usize = 500;

/// A Windows-safe, unique, numbered file name for chapter `index` (0-based) of `total`, such as
/// `01_Just_Chatting.mp4`.
///
/// The zero-padded running number keeps two chapters with the same title (or titles that sanitize
/// to the same text) from overwriting each other. Every character that is not a letter or digit
/// (including the Windows-invalid `<>:"/\|?*`, control characters and dots) becomes `_`; Unicode
/// letters such as Cyrillic are kept.
pub fn chapter_export_filename(index: usize, total: usize, title: &str, ext: &str) -> String {
    let width = total.max(index.saturating_add(1)).to_string().len().max(2);
    let mut slug = String::new();
    let mut last_was_underscore = true;
    for c in title.trim().chars() {
        if c.is_alphanumeric() {
            slug.push(c);
            last_was_underscore = false;
        } else if !last_was_underscore {
            slug.push('_');
            last_was_underscore = true;
        }
    }
    let slug: String = slug.trim_matches('_').chars().take(40).collect();
    let slug = slug.trim_matches('_');
    let slug = if slug.is_empty() { format!("Chapter_{}", index.saturating_add(1)) } else { slug.to_string() };
    let ext: String = ext.chars().filter(char::is_ascii_alphanumeric).collect();
    let ext = if ext.is_empty() { "mp4".to_string() } else { ext };
    format!("{:0width$}_{slug}.{ext}", index.saturating_add(1))
}

/// `(title, start_seconds, end_seconds)` for every chapter marker, ready for batch export.
///
/// A chapter without its own duration (a hand-made marker) runs to the next chapter or the end of
/// the sequence; ranges are clamped to `seq_duration`, chapters that start past the end or are
/// shorter than 0.1 s are dropped, and at most [`MAX_CHAPTERS`] are returned.
pub fn chapter_export_ranges(markers: &[Marker], seq_duration: Tick) -> Vec<(String, f64, f64)> {
    let dur = seq_duration.seconds();
    if dur.is_nan() || dur <= 0.0 {
        return Vec::new();
    }
    let mut chapters: Vec<&Marker> = markers.iter().filter(|m| m.kind == MarkerKind::Chapter).collect();
    chapters.sort_by_key(|m| m.start);
    chapters.truncate(MAX_CHAPTERS);
    let mut out = Vec::with_capacity(chapters.len());
    for (i, m) in chapters.iter().enumerate() {
        let start = m.start.seconds().max(0.0);
        if start >= dur {
            continue;
        }
        let own_end = (m.duration > Tick::ZERO).then(|| (m.start + m.duration).seconds());
        let next_start = chapters.get(i + 1).map(|n| n.start.seconds());
        let end = own_end.or(next_start).unwrap_or(dur).min(dur);
        if end - start < 0.1 {
            continue;
        }
        out.push((m.name.clone(), start, end));
    }
    out
}

/// Compute a compact `FrameSignature` from an RGBA8 buffer and drop pixel dependence.
pub fn classify_frame_rgba(rgba: &[u8], width: usize, height: usize, time_sec: f64) -> FrameSignature {
    let time_sec = if time_sec.is_finite() { time_sec.max(0.0) } else { 0.0 };
    let neutral = neutral_signature(time_sec);
    let Some(expected_len) = width.checked_mul(height).and_then(|n| n.checked_mul(4)) else {
        return neutral;
    };
    if width < 8 || height < 8 || rgba.len() < expected_len {
        return neutral;
    }

    let mut grid_sum = [0.0_f64; 16];
    let mut grid_cnt = [0_usize; 16];
    let mut quad_rgb = [0.0_f64; 12];
    let mut quad_cnt = [0_usize; 4];
    let mut center_skin = 0_usize;
    let mut center_total = 0_usize;
    let mut center_grad_sum = 0.0_f64;
    let mut center_grad_cnt = 0_usize;
    let mut edge_grad_sum = 0.0_f64;
    let mut edge_total = 0_usize;
    let mut bright_ui_pixels = 0_usize;
    let mut total_pixels = 0_usize;

    let luma_at = |x: usize, y: usize| -> f32 {
        let idx = y.saturating_mul(width).saturating_add(x).saturating_mul(4);
        let r = f32::from(rgba.get(idx).copied().unwrap_or(0));
        let g = f32::from(idx.checked_add(1).and_then(|i| rgba.get(i)).copied().unwrap_or(0));
        let b = f32::from(idx.checked_add(2).and_then(|i| rgba.get(i)).copied().unwrap_or(0));
        (0.299 * r + 0.587 * g + 0.114 * b) / 255.0
    };

    for y in 0..height {
        let gy = (y.saturating_mul(4) / height).min(3);
        let qy = usize::from(y >= height / 2);
        let in_center_y = y >= height / 5 && y <= height.saturating_mul(4) / 5;
        let in_edge_band = y < height / 6 || y >= height.saturating_mul(5) / 6;
        for x in 0..width {
            let idx = y.saturating_mul(width).saturating_add(x).saturating_mul(4);
            let r = f32::from(rgba.get(idx).copied().unwrap_or(0));
            let g = f32::from(idx.checked_add(1).and_then(|i| rgba.get(i)).copied().unwrap_or(0));
            let b = f32::from(idx.checked_add(2).and_then(|i| rgba.get(i)).copied().unwrap_or(0));
            let luma = (0.299 * r + 0.587 * g + 0.114 * b) / 255.0;

            let gx = (x.saturating_mul(4) / width).min(3);
            let cell = gy * 4 + gx;
            grid_sum[cell] += luma as f64;
            grid_cnt[cell] += 1;
            total_pixels += 1;

            let qx = usize::from(x >= width / 2);
            let quad = qy * 2 + qx;
            quad_rgb[quad * 3] += f64::from(r) / 255.0;
            quad_rgb[quad * 3 + 1] += f64::from(g) / 255.0;
            quad_rgb[quad * 3 + 2] += f64::from(b) / 255.0;
            quad_cnt[quad] += 1;

            if luma > 0.82 && (r - g).abs() < 18.0 && (g - b).abs() < 18.0 {
                bright_ui_pixels += 1;
            }

            let in_center_x = x >= width / 4 && x <= width.saturating_mul(3) / 4;
            if in_center_x && in_center_y {
                center_total += 1;
                // Simple YCbCr skin-chroma heuristic for webcam/talking-head framing.
                let cb = 128.0 - 0.168_736 * r - 0.331_264 * g + 0.5 * b;
                let cr = 128.0 + 0.5 * r - 0.418_688 * g - 0.081_312 * b;
                if (77.0..=127.0).contains(&cb) && (133.0..=173.0).contains(&cr) && r > 60.0 {
                    center_skin += 1;
                }
                if x + 1 < width && y + 1 < height {
                    let dx = (luma_at(x + 1, y) - luma).abs();
                    let dy = (luma_at(x, y + 1) - luma).abs();
                    center_grad_sum += f64::from(dx + dy);
                    center_grad_cnt += 1;
                }
            }

            let in_edge_x = x < width / 6 || x >= width.saturating_mul(5) / 6;
            if (in_edge_band || in_edge_x) && x + 1 < width && y + 1 < height {
                let dx = (luma_at(x + 1, y) - luma).abs();
                let dy = (luma_at(x, y + 1) - luma).abs();
                edge_grad_sum += (dx + dy) as f64;
                edge_total += 1;
            }
        }
    }

    let mut luma_grid = [0.0_f32; 16];
    for i in 0..16 {
        if grid_cnt[i] > 0 {
            luma_grid[i] = (grid_sum[i] / grid_cnt[i] as f64) as f32;
        }
    }
    let mut color_hist = [0.0_f32; 12];
    for q in 0..4 {
        if quad_cnt[q] > 0 {
            let denom = quad_cnt[q] as f64;
            color_hist[q * 3] = (quad_rgb[q * 3] / denom) as f32;
            color_hist[q * 3 + 1] = (quad_rgb[q * 3 + 1] / denom) as f32;
            color_hist[q * 3 + 2] = (quad_rgb[q * 3 + 2] / denom) as f32;
        }
    }

    let center_skin_ratio = if center_total > 0 { center_skin as f32 / center_total as f32 } else { 0.0 };
    let edge_hud_energy = if edge_total > 0 { (edge_grad_sum / edge_total as f64) as f32 } else { 0.0 };
    let center_action_energy = if center_grad_cnt > 0 { (center_grad_sum / center_grad_cnt as f64) as f32 } else { 0.0 };
    let bright_ratio = if total_pixels > 0 { bright_ui_pixels as f32 / total_pixels as f32 } else { 0.0 };

    // Compare edge HUD detail vs center action vs centered skin framing so colorful gameplay
    // with corner webcams is not misclassified as full-screen Just Chatting.
    let layout = if center_skin_ratio >= 0.16 && edge_hud_energy < 0.09 {
        VisualLayoutKind::TalkingHead
    } else if bright_ratio >= 0.28 && edge_hud_energy >= 0.045 {
        VisualLayoutKind::DesktopReact
    } else if edge_hud_energy >= 0.065 || (center_action_energy >= 0.075 && center_skin_ratio < 0.16) {
        VisualLayoutKind::GamingHud
    } else if center_skin_ratio >= 0.11 {
        VisualLayoutKind::TalkingHead
    } else {
        VisualLayoutKind::DesktopReact
    };

    FrameSignature { time_sec, layout, luma_grid, color_hist, center_skin_ratio, edge_hud_energy, center_action_energy }
}

fn signature_l1_distance(a: &FrameSignature, b: &FrameSignature) -> f32 {
    let mut luma_sum = 0.0_f32;
    for i in 0..16 {
        luma_sum += (a.luma_grid[i] - b.luma_grid[i]).abs();
    }
    let mut color_sum = 0.0_f32;
    for i in 0..12 {
        color_sum += (a.color_hist[i] - b.color_hist[i]).abs();
    }
    let energy_diff = (a.edge_hud_energy - b.edge_hud_energy).abs() + (a.center_action_energy - b.center_action_energy).abs();
    (luma_sum / 16.0) * 0.45 + (color_sum / 12.0) * 0.45 + energy_diff * 0.25
}

/// Detect sustained chapter boundaries from sparse `FrameSignature` samples.
///
/// A new chapter is confirmed only when the new layout/visual state persists for at least
/// `min_chapter_sec` (default 45s), preventing brief Alt+Tabs or loading screens from creating
/// false splits.
pub fn detect_sustained_chapters(signatures: &[FrameSignature], total_duration_sec: f64, min_chapter_sec: f64) -> Vec<(f64, f64, VisualLayoutKind)> {
    detect_sustained_chapters_with_hints(signatures, total_duration_sec, min_chapter_sec, &[])
}

fn detect_sustained_chapters_with_hints(
    signatures: &[FrameSignature],
    total_duration_sec: f64,
    min_chapter_sec: f64,
    clip_boundaries_sec: &[f64],
) -> Vec<(f64, f64, VisualLayoutKind)> {
    let min_dur = if min_chapter_sec.is_finite() { min_chapter_sec.max(10.0) } else { DEFAULT_MIN_CHAPTER_SEC };
    if !total_duration_sec.is_finite() || total_duration_sec <= 0.1 {
        return Vec::new();
    }
    let Some(first) = signatures.first() else {
        return vec![(0.0, total_duration_sec, VisualLayoutKind::TalkingHead)];
    };

    let mut chapters: Vec<(f64, f64, VisualLayoutKind)> = Vec::new();
    let mut current_start = 0.0_f64;
    let mut current_layout = first.layout;
    let mut anchor_sig = first.clone();

    let mut candidate_start: Option<f64> = None;
    let mut candidate_layout: Option<VisualLayoutKind> = None;
    let mut candidate_sig: Option<FrameSignature> = None;
    let mut prev_t = first.time_sec;

    for sig in signatures.iter().skip(1) {
        let min_b = current_start + min_dur;
        let idx = if prev_t >= min_b { clip_boundaries_sec.partition_point(|&b| b <= prev_t) } else { clip_boundaries_sec.partition_point(|&b| b < min_b) };
        let crossed_clip = clip_boundaries_sec.get(idx).copied().filter(|&b| b > prev_t && b <= sig.time_sec);
        prev_t = sig.time_sec;
        let dist = signature_l1_distance(&anchor_sig, sig);
        let layout_changed = sig.layout != current_layout;
        let major_visual_shift = dist >= 0.18 || (crossed_clip.is_some() && dist >= 0.09);

        if let Some(boundary) = crossed_clip
            && (layout_changed || dist >= 0.12)
            && total_duration_sec - boundary >= min_dur * 0.5
        {
            chapters.push((current_start, boundary, current_layout));
            current_start = boundary;
            current_layout = sig.layout;
            anchor_sig = sig.clone();
            candidate_start = None;
            candidate_layout = None;
            candidate_sig = None;
            continue;
        }

        if !layout_changed && !major_visual_shift {
            candidate_start = None;
            candidate_layout = None;
            candidate_sig = None;
            continue;
        }

        match (candidate_start, candidate_layout) {
            (Some(cs), Some(cl)) if cl == sig.layout || signature_l1_distance(candidate_sig.as_ref().unwrap_or(sig), sig) < 0.15 => {
                // Candidate state is holding steady. Confirm once it has been sustained >= min_dur
                // and the previous chapter also meets a sensible minimum span.
                if sig.time_sec - cs >= min_dur && cs - current_start >= min_dur {
                    chapters.push((current_start, cs, current_layout));
                    current_start = cs;
                    current_layout = sig.layout;
                    anchor_sig = candidate_sig.take().unwrap_or_else(|| sig.clone());
                    candidate_start = None;
                    candidate_layout = None;
                }
            }
            _ => {
                candidate_start = Some(sig.time_sec);
                candidate_layout = Some(sig.layout);
                candidate_sig = Some(sig.clone());
            }
        }
    }

    if total_duration_sec - current_start >= 1.0 || chapters.is_empty() {
        chapters.push((current_start, total_duration_sec, current_layout));
    } else if let Some(last) = chapters.last_mut() {
        last.1 = total_duration_sec;
    }

    chapters
}

fn extract_transcript_topic_title(transcript_snippet: &str) -> Option<String> {
    const STOPWORDS: &[&str] = &[
        "the",
        "and",
        "for",
        "that",
        "this",
        "with",
        "from",
        "have",
        "just",
        "like",
        "what",
        "when",
        "your",
        "about",
        "they",
        "them",
        "been",
        "were",
        "will",
        "would",
        "there",
        "their",
        "here",
        "then",
        "into",
        "some",
        "more",
        "very",
        "also",
        "really",
        "actually",
        "going",
        "gonna",
        "yeah",
        "okay",
        "right",
        "well",
        "guys",
        "today",
        "let",
        "lets",
        "we're",
        "you're",
        "don't",
        "can't",
        "it's",
        "that's",
        "това",
        "което",
        "като",
        "защото",
        "много",
        "само",
        "сега",
        "тук",
        "така",
        "след",
        "преди",
        "между",
        "около",
        "дори",
        "вече",
        "още",
        "всички",
        "някои",
        "може",
        "трябва",
        "искам",
        "днес",
        "здравейте",
        "добре",
        "нещо",
    ];
    let mut counts: std::collections::HashMap<String, (usize, usize)> = std::collections::HashMap::new();
    for (pos, raw) in transcript_snippet.split_whitespace().enumerate() {
        let cleaned: String = raw.chars().filter(|c| c.is_alphanumeric() || *c == '-').collect();
        let lower = cleaned.to_lowercase();
        if lower.chars().count() < 4 || STOPWORDS.contains(&lower.as_str()) || lower.chars().all(|c| c.is_ascii_digit()) {
            continue;
        }
        counts.entry(lower).and_modify(|(cnt, _)| *cnt += 1).or_insert((1, pos));
    }
    if counts.is_empty() {
        return None;
    }
    let mut ranked: Vec<(String, usize, usize)> = counts.into_iter().map(|(w, (c, p))| (w, c, p)).collect();
    ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.2.cmp(&b.2)));
    let top: Vec<String> = ranked
        .into_iter()
        .take(3)
        .map(|(w, _, _)| {
            let mut chars = w.chars();
            match chars.next() {
                Some(first) => format!("{}{}", first.to_uppercase(), chars.as_str()),
                None => w,
            }
        })
        .collect();
    if top.is_empty() { None } else { Some(top.join(" ")) }
}

/// Match game/topic keywords from transcript text in the first 45 seconds of a chapter,
/// falling back to extracted content keywords before generic visual layout labels.
pub fn classify_chapter_title(layout: VisualLayoutKind, transcript_snippet: &str) -> String {
    let lower = transcript_snippet.to_ascii_lowercase();
    let keywords: [(&[&str], &str); 14] = [
        (&["escape from tarkov", "tarkov", "scav", "pmc"], "Escape from Tarkov"),
        (&["counter-strike 2", "counter strike", "cs2", "csgo", "mirage", "inferno"], "Counter-Strike 2"),
        (&["minecraft", "creeper", "nether", "redstone", "ender dragon"], "Minecraft"),
        (&["valorant", "radiant", "vandal", "spike"], "Valorant"),
        (&["fortnite", "battle royale", "tilted"], "Fortnite"),
        (&["elden ring", "malenia", "tarnished", "soulslike"], "Elden Ring"),
        (&["apex legends", "apex", "kings canyon"], "Apex Legends"),
        (&["league of legends", "summoner", "baron"], "League of Legends"),
        (&["gta", "grand theft auto", "los santos"], "GTA V"),
        (&["just chatting", "q&a", "catching up", "ama"], "Just Chatting"),
        (&["reacting", "reaction", "watch this video", "tier list"], "Reacting"),
        (&["podcast", "interview", "guest"], "Podcast & Discussion"),
        (&["coding", "programming", "rust", "refactor"], "Live Coding"),
        (&["intro", "starting soon", "welcome back"], "Stream Intro"),
    ];

    for (patterns, title) in keywords {
        if patterns.iter().any(|p| lower.contains(p)) {
            return title.to_string();
        }
    }
    if let Some(topic) = extract_transcript_topic_title(transcript_snippet) {
        return topic;
    }
    layout.default_title().to_string()
}

/// Parse LLM-returned `(start_ms, title)` topic boundaries, snap any boundary within 15 seconds
/// of a visual layout cut point, and build contiguous `ChapterMarker` spans covering `0..total_ms`.
pub fn parse_and_snap_llm_chapters(
    mut llm_boundaries: Vec<(u64, String)>,
    visual_boundaries_ms: &[u64],
    total_duration_ms: u64,
    min_gap_ms: u64,
) -> Vec<ChapterMarker> {
    if total_duration_ms == 0 || llm_boundaries.is_empty() {
        return Vec::new();
    }
    const SNAP_WINDOW_MS: u64 = 15_000;
    let min_gap = min_gap_ms.clamp(5_000, 30_000);

    for (ms, _) in &mut llm_boundaries {
        if *ms > 0
            && let Some(&snap) = visual_boundaries_ms.iter().filter(|&&vb| vb > 0).min_by_key(|&&vb| vb.abs_diff(*ms))
            && snap.abs_diff(*ms) <= SNAP_WINDOW_MS
        {
            *ms = snap;
        }
        *ms = (*ms).min(total_duration_ms.saturating_sub(1_000));
    }

    llm_boundaries.sort_by_key(|(ms, _)| *ms);
    let mut deduped: Vec<(u64, String)> = Vec::new();
    for (ms, raw_title) in llm_boundaries {
        let title = raw_title.trim();
        let clean_title = if title.is_empty() { format!("Chapter {}", deduped.len() + 1) } else { title.chars().take(48).collect() };
        if let Some(last) = deduped.last_mut() {
            if ms.saturating_sub(last.0) < min_gap {
                continue;
            }
        } else if ms > 0 {
            deduped.push((0, "Stream Intro".into()));
        }
        deduped.push((ms, clean_title));
    }
    if deduped.is_empty() {
        return Vec::new();
    }
    deduped.truncate(MAX_CHAPTERS);
    if deduped[0].0 != 0 {
        deduped[0].0 = 0;
    }

    let mut out = Vec::with_capacity(deduped.len());
    for i in 0..deduped.len() {
        let start_ms = deduped[i].0;
        let end_ms = deduped.get(i + 1).map_or(total_duration_ms, |(next_ms, _)| *next_ms).max(start_ms.saturating_add(1_000)).min(total_duration_ms);
        let color = CHAPTER_COLORS[i % CHAPTER_COLORS.len()];
        out.push(ChapterMarker { start_ms, end_ms, title: deduped[i].1.clone(), color: color.name().to_string() });
    }
    out
}

fn build_transcript_chunks(transcript: &[(f64, f64, String)]) -> Vec<Value> {
    if transcript.is_empty() {
        return Vec::new();
    }
    let total_end = transcript.last().map_or(0.0, |(_, e, _)| *e);
    let bucket_sec = (total_end / 100.0).max(30.0);
    let mut chunks = Vec::new();
    let mut cur_start = transcript[0].0;
    let mut cur_buf = String::new();

    for (s, _, text) in transcript {
        if *s - cur_start >= bucket_sec && !cur_buf.is_empty() {
            chunks.push(json!({
                "startMs": (cur_start.max(0.0) * 1000.0).round() as u64,
                "text": cur_buf.trim().chars().take(240).collect::<String>(),
            }));
            cur_start = *s;
            cur_buf.clear();
            if chunks.len() >= 120 {
                break;
            }
        }
        if !cur_buf.is_empty() {
            cur_buf.push(' ');
        }
        cur_buf.push_str(text);
    }
    if !cur_buf.is_empty() && chunks.len() < 120 {
        chunks.push(json!({
            "startMs": (cur_start.max(0.0) * 1000.0).round() as u64,
            "text": cur_buf.trim().chars().take(240).collect::<String>(),
        }));
    }
    chunks
}

fn try_detect_chapters_with_ollama(
    endpoint: &str,
    transcript: &[(f64, f64, String)],
    visual_boundaries_ms: &[u64],
    total_duration_ms: u64,
) -> Option<Vec<ChapterMarker>> {
    if transcript.is_empty() {
        return None;
    }
    let trimmed = endpoint.trim().trim_end_matches('/');
    if trimmed.is_empty() || !(trimmed.starts_with("http://127.0.0.1") || trimmed.starts_with("http://localhost") || trimmed.starts_with("http://[::1]")) {
        return None;
    }
    let chunks = build_transcript_chunks(transcript);
    if chunks.is_empty() {
        return None;
    }

    let url = format!("{trimmed}/api/generate");
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .https_only(false)
        .timeout_connect(Some(Duration::from_millis(1_500)))
        .timeout_recv_response(Some(Duration::from_secs(12)))
        .user_agent("Orpheus/1.0")
        .build()
        .new_agent();

    let prompt = format!(
        "Analyze this timestamped stream VOD transcript and visual cut hints (visualBoundariesMs: {visual_boundaries_ms:?}). \
        Identify both topic shifts inside Just Chatting / discussion segments and game or activity transitions. \
        Return JSON {{\"chapters\": [{{\"startMs\": 0, \"title\": \"Concise 2-5 Word Title\"}}]}} ordered by startMs. \
        Transcript chunks: {}",
        serde_json::to_string(&chunks).unwrap_or_default()
    );
    let body = json!({ "model": "llama3.2", "prompt": prompt, "stream": false, "format": "json" });
    let body_bytes = serde_json::to_vec(&body).unwrap_or_default();
    let resp = agent.post(&url).header("Content-Type", "application/json").send(&body_bytes).ok()?;
    let mut text = String::new();
    resp.into_body().into_reader().take(131_072).read_to_string(&mut text).ok()?;
    let outer = serde_json::from_str::<Value>(&text).ok()?;
    let inner_str = outer.get("response").and_then(Value::as_str)?;
    let parsed = serde_json::from_str::<Value>(inner_str).ok()?;
    let arr = parsed.get("chapters").and_then(Value::as_array)?;

    let mut boundaries = Vec::with_capacity(arr.len());
    for entry in arr {
        let Some(ms) = entry.get("startMs").and_then(Value::as_u64) else { continue };
        let Some(title) = entry.get("title").and_then(Value::as_str) else { continue };
        boundaries.push((ms, title.to_string()));
    }
    let chapters = parse_and_snap_llm_chapters(boundaries, visual_boundaries_ms, total_duration_ms, 20_000);
    if chapters.is_empty() { None } else { Some(chapters) }
}

fn try_refine_titles_with_ollama(endpoint: &str, drafts: &mut [(f64, f64, VisualLayoutKind, String, String)]) -> bool {
    let trimmed = endpoint.trim().trim_end_matches('/');
    if trimmed.is_empty() || !(trimmed.starts_with("http://127.0.0.1") || trimmed.starts_with("http://localhost") || trimmed.starts_with("http://[::1]")) {
        return false;
    }
    let url = format!("{trimmed}/api/generate");
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .https_only(false)
        .timeout_connect(Some(Duration::from_millis(1_500)))
        .timeout_recv_response(Some(Duration::from_secs(5)))
        .user_agent("Orpheus/1.0")
        .build()
        .new_agent();

    let summary_rows: Vec<Value> = drafts
        .iter()
        .enumerate()
        .map(|(i, (s, e, layout, title, snippet))| {
            let short_snip: String = snippet.chars().take(180).collect();
            json!({
                "index": i,
                "startSec": s.round(),
                "endSec": e.round(),
                "layout": layout,
                "heuristicTitle": title,
                "transcript": short_snip,
            })
        })
        .collect();

    let prompt = format!(
        "Given these stream VOD chapters, return JSON {{\"titles\": [\"...\"]}} with concise 2-5 word titles in the same order: {}",
        serde_json::to_string(&summary_rows).unwrap_or_default()
    );
    let body = json!({ "model": "llama3.2", "prompt": prompt, "stream": false, "format": "json" });
    let body_bytes = serde_json::to_vec(&body).unwrap_or_default();
    let Ok(resp) = agent.post(&url).header("Content-Type", "application/json").send(&body_bytes) else {
        return false;
    };
    let mut text = String::new();
    if resp.into_body().into_reader().take(65_536).read_to_string(&mut text).is_err() {
        return false;
    }
    let Ok(outer) = serde_json::from_str::<Value>(&text) else {
        return false;
    };
    let Some(inner_str) = outer.get("response").and_then(Value::as_str) else {
        return false;
    };
    let Ok(parsed) = serde_json::from_str::<Value>(inner_str) else {
        return false;
    };
    let Some(titles) = parsed.get("titles").and_then(Value::as_array) else {
        return false;
    };

    let mut applied = false;
    for (idx, item) in drafts.iter_mut().enumerate() {
        if let Some(t) = titles.get(idx).and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty()) {
            item.3 = t.chars().take(48).collect();
            applied = true;
        }
    }
    applied
}

fn collect_transcript_snippets(seq: &Sequence) -> Vec<(f64, f64, String)> {
    let mut out = Vec::new();
    for ct in &seq.caption_tracks {
        for cap in &ct.captions {
            let s = cap.start.seconds();
            let e = cap.end().seconds();
            let t = cap.text.trim();
            if !t.is_empty() {
                out.push((s, e, t.to_string()));
            }
        }
    }
    out.sort_by(|a, b| a.0.total_cmp(&b.0));
    out
}

fn snippet_for_window(transcript: &[(f64, f64, String)], max_seg_dur: f64, start_sec: f64, window_sec: f64) -> String {
    if transcript.is_empty() {
        return String::new();
    }
    let end_sec = start_sec + window_sec;
    // `transcript` is sorted by segment start time; bound both ends with binary search so
    // 12-hour timelines with 15,000+ captions stay O(log N + K) per sample.
    let hi = transcript.partition_point(|(s, _, _)| *s <= end_sec);
    let lookback = start_sec - max_seg_dur.max(0.0);
    let lo = transcript[..hi].partition_point(|(s, _, _)| *s < lookback);
    transcript[lo..hi].iter().filter(|(s, e, _)| *e >= start_sec && *s <= end_sec).map(|(_, _, t)| t.as_str()).collect::<Vec<_>>().join(" ")
}

/// Smooth a sequence of per-sample vision category predictions with a sliding majority-vote window
/// (`window_radius = 1` -> 3-sample window) so brief Alt+Tabs or loading screens never split chapters.
pub fn smooth_category_predictions(raw: &[Option<String>], window_radius: usize) -> Vec<Option<String>> {
    let n = raw.len();
    if n == 0 || window_radius == 0 {
        return raw.to_vec();
    }
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let lo = i.saturating_sub(window_radius);
        let hi = (i + window_radius + 1).min(n);
        let mut counts: std::collections::HashMap<&str, usize> = std::collections::HashMap::new();
        for item in &raw[lo..hi] {
            if let Some(lbl) = item.as_deref() {
                *counts.entry(lbl).or_insert(0) += 1;
            }
        }
        let center = raw[i].as_deref();
        let center_votes = center.and_then(|c| counts.get(c).copied()).unwrap_or(0);
        let best = counts
            .into_iter()
            .max_by(|(la, ca), (lb, cb)| ca.cmp(cb).then_with(|| lb.cmp(la)));
        let chosen = match (best, center) {
            (Some((lbl, cnt)), Some(_)) if cnt > center_votes => Some(lbl.to_string()),
            (_, Some(c)) => Some(c.to_string()),
            (Some((lbl, _)), None) => Some(lbl.to_string()),
            (None, None) => None,
        };
        out.push(chosen);
    }
    out
}

/// Smooth per-sample vision predictions using a dynamic window (`1` when `< 6` samples, `3` otherwise)
/// while never bleeding votes across explicit clip cut boundaries in `clip_boundaries_sec`.
pub fn smooth_category_predictions_with_boundaries(
    sample_times: &[f64],
    raw: &[Option<String>],
    clip_boundaries_sec: &[f64],
) -> Vec<Option<String>> {
    let n = raw.len();
    if n < 6 || sample_times.len() != n {
        return raw.to_vec();
    }
    let seg_of = |t: f64| -> usize { clip_boundaries_sec.partition_point(|&b| b <= t + 1e-4) };
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let my_seg = seg_of(sample_times[i]);
        let lo = i.saturating_sub(1);
        let hi = (i + 2).min(n);
        let mut counts: std::collections::HashMap<&str, usize> = std::collections::HashMap::new();
        for j in lo..hi {
            if seg_of(sample_times[j]) == my_seg
                && let Some(lbl) = raw[j].as_deref()
            {
                *counts.entry(lbl).or_insert(0) += 1;
            }
        }
        let center = raw[i].as_deref();
        let center_votes = center.and_then(|c| counts.get(c).copied()).unwrap_or(0);
        let best = counts.into_iter().max_by(|(la, ca), (lb, cb)| ca.cmp(cb).then_with(|| lb.cmp(la)));
        let chosen = match (best, center) {
            (Some((lbl, cnt)), Some(_)) if cnt > center_votes => Some(lbl.to_string()),
            (_, Some(c)) => Some(c.to_string()),
            (Some((lbl, _)), None) => Some(lbl.to_string()),
            (None, None) => None,
        };
        out.push(chosen);
    }
    out
}

/// Merge contiguous smoothed vision category predictions `(time_sec, title)` into clean chapter markers,
/// snapping category transitions onto nearby clip cut boundaries when present.
pub fn chapters_from_vision_predictions_with_boundaries(
    sample_times: &[f64],
    smoothed: &[Option<String>],
    total_duration_sec: f64,
    min_chapter_sec: f64,
    clip_boundaries_sec: &[f64],
) -> Vec<ChapterMarker> {
    if sample_times.is_empty() || sample_times.len() != smoothed.len() || !total_duration_sec.is_finite() || total_duration_sec <= 0.1 {
        return Vec::new();
    }
    let mut runs: Vec<(f64, f64, String, bool)> = Vec::new();
    let mut prev_t = 0.0_f64;
    for (idx, (&t, pred)) in sample_times.iter().zip(smoothed.iter()).enumerate() {
        let Some(title) = pred.as_deref().filter(|s| !s.is_empty()) else {
            prev_t = t;
            continue;
        };
        let next_t = sample_times.get(idx + 1).copied().unwrap_or(total_duration_sec).min(total_duration_sec);
        if let Some(last) = runs.last_mut()
            && last.2 == title
        {
            last.1 = next_t;
        } else {
            let mut start = if runs.is_empty() { 0.0 } else { t };
            let mut on_clip_cut = false;
            if !runs.is_empty()
                && let Some(&b) = clip_boundaries_sec.iter().find(|&&b| b > prev_t + 1e-4 && b <= t + 0.5)
            {
                start = b;
                on_clip_cut = true;
                if let Some(prev) = runs.last_mut() {
                    prev.1 = b;
                }
            }
            runs.push((start, next_t, title.to_string(), on_clip_cut));
        }
        prev_t = t;
    }
    if runs.is_empty() {
        return Vec::new();
    }
    if let Some(last) = runs.last_mut() {
        last.1 = total_duration_sec;
    }
    let mut merged: Vec<(f64, f64, String)> = Vec::new();
    for (s, e, title, on_clip_cut) in runs {
        let eff_min = if on_clip_cut { min_chapter_sec.min(3.0) } else { min_chapter_sec };
        if let Some(prev) = merged.last_mut()
            && (e - s) < eff_min
        {
            prev.1 = e;
            continue;
        }
        if let Some(prev) = merged.last_mut()
            && prev.2 == title
        {
            prev.1 = e;
            continue;
        }
        merged.push((s, e, title));
    }
    merged.truncate(MAX_CHAPTERS);
    merged
        .into_iter()
        .enumerate()
        .map(|(i, (s, e, title))| {
            let color = CHAPTER_COLORS[i % CHAPTER_COLORS.len()];
            ChapterMarker {
                start_ms: (s.max(0.0) * 1000.0).round() as u64,
                end_ms: (e.max(s) * 1000.0).round() as u64,
                title,
                color: color.name().to_string(),
            }
        })
        .collect()
}

/// Merge contiguous smoothed vision category predictions `(time_sec, title)` into clean chapter markers.
pub fn chapters_from_vision_predictions(
    sample_times: &[f64],
    smoothed: &[Option<String>],
    total_duration_sec: f64,
    min_chapter_sec: f64,
) -> Vec<ChapterMarker> {
    chapters_from_vision_predictions_with_boundaries(sample_times, smoothed, total_duration_sec, min_chapter_sec, &[])
}

/// Append a flushed diagnostic checkpoint to `<data_dir>/vod_debug.log` (`%AppData%\Orpheus\vod_debug.log`).
#[cfg(all(not(target_arch = "wasm32"), not(test)))]
fn vod_debug_log(msg: &str) {
    use std::io::Write as _;
    let Some(dir) = crate::autosave::default_data_dir() else { return };
    let _ = std::fs::create_dir_all(&dir);
    let path = dir.join("vod_debug.log");
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
        let ts = chrono::Utc::now().to_rfc3339();
        let _ = writeln!(f, "[{ts}] {msg}");
        let _ = f.flush();
    }
}

#[cfg(any(target_arch = "wasm32", test))]
fn vod_debug_log(_msg: &str) {}

/// Extract a single 224x224 RGBA8 frame at `media_sec` from a local video file via fast FFmpeg seek.
#[cfg(not(target_arch = "wasm32"))]
fn sample_frame_ffmpeg_rgba(path: &str, media_sec: f64) -> Option<(Vec<u8>, usize, usize)> {
    const DIM: usize = 224;
    const EXPECTED_BYTES: usize = DIM * DIM * 4;
    if path.trim().is_empty() || !std::path::Path::new(path).is_file() || !media_sec.is_finite() {
        return None;
    }
    vod_debug_log(&format!("ffmpeg_sample: start media_sec={media_sec:.3} path={path}"));
    let mut cmd = std::process::Command::new("ffmpeg");
    cmd.args([
        "-v",
        "error",
        "-ss",
        &format!("{:.3}", media_sec.max(0.0)),
        "-i",
        path,
        "-frames:v",
        "1",
        "-vf",
        "scale=224:224:flags=bicubic",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgba",
        "pipe:1",
    ]);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt as _;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    let out = cmd.output().ok()?;
    if !out.status.success() || out.stdout.len() < EXPECTED_BYTES {
        vod_debug_log(&format!("ffmpeg_sample: skipped status={} bytes={}", out.status, out.stdout.len()));
        return None;
    }
    let rgba = out.stdout[..EXPECTED_BYTES].to_vec();
    let (pixels, rem) = rgba.as_chunks::<4>();
    if rgba.len() != EXPECTED_BYTES || pixels.len() != DIM * DIM || !rem.is_empty() {
        vod_debug_log(&format!("ffmpeg_sample: invalid rgba buffer len={}", rgba.len()));
        return None;
    }
    Some((rgba, DIM, DIM))
}

#[cfg(target_arch = "wasm32")]
fn sample_frame_ffmpeg_rgba(_path: &str, _media_sec: f64) -> Option<(Vec<u8>, usize, usize)> {
    None
}

fn encode_base64(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = u32::from(chunk[0]);
        let b1 = u32::from(chunk.get(1).copied().unwrap_or(0));
        let b2 = u32::from(chunk.get(2).copied().unwrap_or(0));
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((triple >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((triple >> 12) & 0x3F) as usize] as char);
        out.push(if chunk.len() > 1 { TABLE[((triple >> 6) & 0x3F) as usize] as char } else { '=' });
        out.push(if chunk.len() > 2 { TABLE[(triple & 0x3F) as usize] as char } else { '=' });
    }
    out
}

#[cfg(not(target_arch = "wasm32"))]
fn try_classify_frame_ollama_vision(endpoint: &str, rgba: &[u8], width: usize, height: usize) -> Option<String> {
    let trimmed = endpoint.trim().trim_end_matches('/');
    if trimmed.is_empty() || !(trimmed.starts_with("http://127.0.0.1") || trimmed.starts_with("http://localhost") || trimmed.starts_with("http://[::1]")) {
        return None;
    }
    let img = image::RgbaImage::from_raw(width as u32, height as u32, rgba.to_vec())?;
    let rgb = image::DynamicImage::ImageRgba8(img).to_rgb8();
    let mut jpeg_buf = Vec::new();
    let mut enc = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpeg_buf, 75);
    enc.encode_image(&rgb).ok()?;
    let b64 = encode_base64(&jpeg_buf);

    let url = format!("{trimmed}/api/generate");
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .https_only(false)
        .timeout_connect(Some(Duration::from_millis(1_000)))
        .timeout_recv_response(Some(Duration::from_secs(6)))
        .user_agent("Orpheus/1.0")
        .build()
        .new_agent();

    let labels: Vec<&str> = VOD_CATEGORY_CATALOG.iter().map(|(_, t)| *t).collect();
    let prompt = format!(
        "Identify the game or stream activity in this screenshot. Reply with ONLY JSON {{\"category\": \"...\"}} choosing from: {} or exact game title.",
        labels.join(", ")
    );
    for model in ["qwen2.5vl", "llava"] {
        let body = json!({ "model": model, "prompt": prompt, "images": [b64], "stream": false, "format": "json" });
        let body_bytes = serde_json::to_vec(&body).unwrap_or_default();
        let Ok(resp) = agent.post(&url).header("Content-Type", "application/json").send(&body_bytes) else {
            continue;
        };
        let mut text = String::new();
        if resp.into_body().into_reader().take(16_384).read_to_string(&mut text).is_err() {
            continue;
        }
        if let Ok(outer) = serde_json::from_str::<Value>(&text)
            && let Some(inner) = outer.get("response").and_then(Value::as_str)
            && let Ok(parsed) = serde_json::from_str::<Value>(inner)
            && let Some(cat) = parsed.get("category").and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty())
        {
            return Some(cat.chars().take(48).collect());
        }
    }
    None
}

#[cfg(target_arch = "wasm32")]
fn try_classify_frame_ollama_vision(_endpoint: &str, _rgba: &[u8], _width: usize, _height: usize) -> Option<String> {
    None
}

struct SampleSourceClip {
    timeline_start: f64,
    timeline_end: f64,
    source_in: f64,
    speed: f64,
    src_w: u32,
    src_h: u32,
    file_path: Option<String>,
    src: Option<SharedSource>,
}

fn find_active_clip(tracks: &[Vec<SampleSourceClip>], t: f64) -> Option<&SampleSourceClip> {
    for tr in tracks {
        let pos = tr.partition_point(|c| c.timeline_start <= t);
        if let Some(c) = pos.checked_sub(1).and_then(|i| tr.get(i))
            && c.timeline_end > c.timeline_start
            && t >= c.timeline_start
            && t < c.timeline_end
        {
            return Some(c);
        }
    }
    None
}

/// Average a slice of equal-length embeddings element-wise and L2-normalize the result.
pub fn average_l2_embeddings(embeds: &[Vec<f32>]) -> Option<Vec<f32>> {
    let dim = embeds.first()?.len();
    if dim < 8 || embeds.iter().any(|e| e.len() != dim) {
        return None;
    }
    let mut avg = vec![0.0_f32; dim];
    for e in embeds {
        for (dst, &v) in avg.iter_mut().zip(e.iter()) {
            if v.is_finite() {
                *dst += v;
            }
        }
    }
    let inv = (embeds.len() as f32).recip();
    for v in &mut avg {
        *v *= inv;
    }
    crate::ai_models::l2_normalize(&mut avg);
    Some(avg)
}

/// Inspect a clip's source filename (e.g. `Counter-Strike 2_replay.mp4`, `Grand Theft Auto V.mp4`)
/// and return a strong category score boost when it explicitly names a known game.
/// Generic names (`Replay_2024.mp4`, `2026-01-01.mp4`) return `None` so CLIP vision decides.
pub fn filename_game_hint(path: &str) -> Option<(&'static str, f32)> {
    let fname = std::path::Path::new(path).file_name().and_then(|s| s.to_str()).unwrap_or(path);
    let normalized: String = fname
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c.to_ascii_lowercase() } else { ' ' })
        .collect();
    let padded = format!(" {normalized} ");
    const PATTERNS: &[(&str, &[&str])] = &[
        ("Counter-Strike 2", &["counter strike 2", "counter strike", " cs2 ", " csgo "]),
        ("GTA V", &["grand theft auto v", "grand theft auto 5", "grand theft auto", " gta v ", " gta 5 ", " gtav ", " gta5 "]),
        ("League of Legends", &["league of legends tm client", "league of legends", "leagueclient", " lol "]),
        ("Valorant", &["valorant"]),
        ("Fortnite", &["fortnite"]),
        ("Minecraft", &["minecraft"]),
        ("Escape from Tarkov", &["escape from tarkov", "tarkov"]),
        ("F1 Racing", &["formula 1", " f1 20", " f1 22", " f1 23", " f1 24", " f1 25"]),
        ("Elden Ring", &["elden ring"]),
        ("Apex Legends", &["apex legends"]),
        ("Just Chatting", &["just chatting"]),
    ];
    for &(title, pats) in PATTERNS {
        if pats.iter().any(|p| padded.contains(p)) {
            return Some((title, 0.14));
        }
    }
    None
}

/// Match game HUD or transcript keywords into a category boost `(category_title, boost)`.
pub fn hud_text_cue_boost(text: &str) -> Option<(&'static str, f32)> {
    let lower = text.to_ascii_lowercase();
    if lower.trim().is_empty() {
        return None;
    }
    const CUES: &[(&str, &[&str])] = &[
        ("Counter-Strike 2", &["counter-terrorists", "counter terrorists", "terrorists", "bomb has been planted", "cs2", "mirage", "dust2", "dust 2", "inferno", "anubis", "awp"]),
        ("GTA V", &["los santos", "wasted", "busted", "mission passed", "grand theft auto", "gta v", "gta 5", "vinewood", "blaine county", "trevor", "franklin"]),
        ("League of Legends", &["summoner", "minions", "turret", "dragon", "baron", "pentakill", "first blood", "nexus", "quadra kill", "triple kill", "inhibitor", "rift herald", "league of legends"]),
        ("Valorant", &["spike planted", "spike defused", "flawless", "thrifty", "valorant", "vandal", "radiant"]),
        ("Fortnite", &["victory royale", "eliminations", "storm shrinking", "fortnite", "battle bus"]),
        ("Minecraft", &["minecraft", "creeper", "ender dragon", "redstone", "crafting table"]),
        ("Apex Legends", &["apex champions", "ring closing", "squads left", "apex legends", "kill leader"]),
        ("Escape from Tarkov", &["escape from tarkov", "tarkov", "extraction", "scav", "pmc"]),
        ("Elden Ring", &["great enemy felled", "site of grace", "elden ring", "tarnished"]),
        ("F1 Racing", &["fastest lap", "safety car", "pit lane", "formula 1"]),
        ("Just Chatting", &["just chatting", "q&a", "catching up"]),
        ("Reacting", &["reacting", "watch this video", "tier list"]),
        ("Live Coding", &["live coding", "pull request", "cargo test", "compiler"]),
    ];
    for &(title, keywords) in CUES {
        if keywords.iter().any(|kw| lower.contains(kw)) {
            return Some((title, 0.08));
        }
    }
    None
}

fn is_game_category(title: &str) -> bool {
    !matches!(title, "Just Chatting" | "Reacting" | "Live Coding")
}

/// Select the top CLIP category only if it exceeds `min_score` and stands out above the mean score
/// by at least `min_margin_over_mean` (preventing flat/collapsed scores from picking an arbitrary game).
///
/// Additionally, `"Reacting"` must clearly beat the top game category (by at least `0.025`) so a
/// gameplay stream with a corner facecam or HUD is never misclassified as `"Reacting"`.
pub fn select_clip_category_with_margin(
    ranked: &[(&'static str, f32)],
    min_score: f32,
    min_margin_over_mean: f32,
) -> Option<(&'static str, f32, f32)> {
    let &(top_title, top_score) = ranked.first()?;
    if !top_score.is_finite() || ranked.is_empty() {
        return None;
    }
    let sum: f32 = ranked.iter().filter(|(_, s)| s.is_finite()).map(|(_, s)| *s).sum();
    let mean = sum / ranked.len() as f32;
    let margin = top_score - mean;

    if top_title == "Reacting"
        && let Some(&(game_title, game_score)) = ranked.iter().find(|(t, _)| is_game_category(t))
    {
        let game_margin = game_score - mean;
        if game_score >= min_score && game_margin >= min_margin_over_mean && (top_score - game_score) < 0.025 {
            return Some((game_title, game_score, game_margin));
        }
    }

    if top_score >= min_score && margin >= min_margin_over_mean {
        Some((top_title, top_score, margin))
    } else {
        None
    }
}

/// Best-effort Windows native WinRT OCR (`Windows.Media.Ocr.OcrEngine`) on a single sampled frame
/// to extract crisp HUD text (e.g. "Terrorists", "Los Santos", "Wasted", "Minions") when CLIP
/// scores are close. Runs with `CREATE_NO_WINDOW` and degrades cleanly to `None`.
#[cfg(all(windows, not(test)))]
fn try_windows_ocr_frame(path: &str, media_sec: f64) -> Option<String> {
    use std::os::windows::process::CommandExt as _;
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    if path.trim().is_empty() || !std::path::Path::new(path).is_file() || !media_sec.is_finite() {
        return None;
    }
    let tmp_png = std::env::temp_dir().join(format!("orpheus_vod_ocr_{}.png", std::process::id()));
    let tmp_str = tmp_png.to_string_lossy().into_owned();
    let mut ff = std::process::Command::new("ffmpeg");
    ff.args([
        "-v",
        "error",
        "-y",
        "-ss",
        &format!("{:.3}", media_sec.max(0.0)),
        "-i",
        path,
        "-frames:v",
        "1",
        "-vf",
        "scale=960:-2",
        &tmp_str,
    ]);
    ff.creation_flags(CREATE_NO_WINDOW);
    let ok = ff.status().is_ok_and(|s| s.success());
    if !ok || !tmp_png.is_file() {
        let _ = std::fs::remove_file(&tmp_png);
        return None;
    }
    let escaped = tmp_str.replace('\'', "''");
    let ps_script = format!(
        "$ErrorActionPreference='SilentlyContinue'; \
         Add-Type -AssemblyName System.Runtime.WindowsRuntime; \
         [void][Windows.Storage.StorageFile,Windows.Storage,ContentType=WindowsRuntime]; \
         [void][Windows.Graphics.Imaging.BitmapDecoder,Windows.Graphics.Imaging,ContentType=WindowsRuntime]; \
         [void][Windows.Media.Ocr.OcrEngine,Windows.Foundation,ContentType=WindowsRuntime]; \
         $asTask=[System.WindowsRuntimeSystemExtensions].GetMethods()|?{{$_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'}}|select -First 1; \
         function Await($op,$t){{$m=$asTask.MakeGenericMethod($t);$task=$m.Invoke($null,@($op));$task.Wait(2500)|Out-Null;if($task.IsCompleted){{$task.Result}}}}; \
         $f=Await ([Windows.Storage.StorageFile]::GetFileFromPathAsync('{escaped}')) ([Windows.Storage.StorageFile]); \
         if(-not $f){{exit 0}}; \
         $s=Await ($f.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.Streams.IRandomAccessStream]); \
         $dec=Await ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($s)) ([Windows.Graphics.Imaging.BitmapDecoder]); \
         $bmp=Await ($dec.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap]); \
         $eng=[Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages(); \
         if($eng -and $bmp){{$res=Await ($eng.RecognizeAsync($bmp)) ([Windows.Media.Ocr.OcrResult]); if($res){{Write-Output $res.Text}}}}"
    );
    let mut ps = std::process::Command::new("powershell");
    ps.args(["-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", &ps_script]);
    ps.creation_flags(CREATE_NO_WINDOW);
    let out = ps.output().ok();
    let _ = std::fs::remove_file(&tmp_png);
    let text = out.filter(|o| o.status.success()).map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())?;
    if text.is_empty() { None } else { Some(text) }
}

#[cfg(any(not(windows), test))]
fn try_windows_ocr_frame(_path: &str, _media_sec: f64) -> Option<String> {
    None
}

struct ClipZeroShotState {
    vision_path: std::path::PathBuf,
    text_embeds: Vec<(&'static str, Vec<f32>)>,
}

impl ClipZeroShotState {
    fn load(_prog: Option<&Progress>) -> Option<Self> {
        vod_debug_log("clip_load: checking ClipVision, ClipText, and CLIP BPE tokenizer on disk");
        let vision_path = crate::ai_models::detect_model(crate::ai_models::AiModelKind::ClipVision, None)?;
        let text_path = crate::ai_models::detect_model(crate::ai_models::AiModelKind::ClipText, None)?;
        let tok_path = crate::ai_models::ensure_clip_tokenizer_downloaded(Some(&text_path));
        vod_debug_log(&format!(
            "clip_load: vision={} text={} tokenizer={}",
            vision_path.display(),
            text_path.display(),
            tok_path.as_ref().map_or_else(|| "<missing>".into(), |p| p.display().to_string())
        ));
        let mut flat_prompts: Vec<&str> = Vec::new();
        for &(_, prompts) in VOD_CATEGORY_ENSEMBLES {
            flat_prompts.extend_from_slice(prompts);
        }
        vod_debug_log(&format!(
            "clip_text_embed: running {} ensemble prompts across {} categories on CPUExecutionProvider",
            flat_prompts.len(),
            VOD_CATEGORY_ENSEMBLES.len()
        ));
        let all_embeds = crate::ai_models::infer_clip_text_embeddings_onnx(&text_path, &flat_prompts)?;
        if all_embeds.len() != flat_prompts.len() || all_embeds.iter().any(|e| e.len() < 512) {
            vod_debug_log(&format!("clip_text_embed: invalid embeddings count={}", all_embeds.len()));
            return None;
        }
        let mut text_embeds = Vec::with_capacity(VOD_CATEGORY_ENSEMBLES.len());
        let mut offset = 0usize;
        for &(title, prompts) in VOD_CATEGORY_ENSEMBLES {
            let slice = &all_embeds[offset..offset + prompts.len()];
            offset += prompts.len();
            let avg = average_l2_embeddings(slice)?;
            text_embeds.push((title, avg));
        }
        vod_debug_log(&format!(
            "clip_text_embed: ok categories={} dim={}",
            text_embeds.len(),
            text_embeds.first().map_or(0, |(_, e)| e.len())
        ));
        Some(Self { vision_path, text_embeds })
    }

    fn classify_rgba(
        &self,
        rgba: &[u8],
        w: usize,
        h: usize,
        transcript_hint: &str,
        ocr_source: Option<(&str, f64)>,
        fallback_layout: VisualLayoutKind,
    ) -> Option<String> {
        let expected = w.checked_mul(h)?.checked_mul(4)?;
        if w == 0 || h == 0 || rgba.len() != expected {
            vod_debug_log(&format!("clip_img_embed: skipped mismatched rgba len={} expected={expected} ({w}x{h})", rgba.len()));
            return None;
        }
        vod_debug_log(&format!("clip_img_embed: running {w}x{h} frame on CPUExecutionProvider"));
        let img_emb = crate::ai_models::infer_clip_image_embedding_onnx(&self.vision_path, rgba, w, h)?;
        if img_emb.len() < 512 {
            vod_debug_log(&format!("clip_img_embed: invalid embedding len={}", img_emb.len()));
            return None;
        }
        let mut scores: Vec<(&'static str, f32)> = self
            .text_embeds
            .iter()
            .map(|(title, txt_emb)| (*title, crate::ai_models::cosine_similarity(&img_emb, txt_emb)))
            .collect();

        // Apply strong source-filename game hint boost when the replay file names a known game.
        if let Some((path, _)) = ocr_source
            && let Some((fname_title, boost)) = filename_game_hint(path)
        {
            vod_debug_log(&format!("clip_filename_hint: matched={fname_title} (+{boost:.2})"));
            for (title, score) in &mut scores {
                if *title == fname_title {
                    *score += boost;
                }
            }
        }

        // Apply fast Whisper transcript game-keyword cue boost when present.
        if let Some((cue_title, boost)) = hud_text_cue_boost(transcript_hint) {
            for (title, score) in &mut scores {
                if *title == cue_title {
                    *score += boost * 0.75;
                }
            }
        }

        scores.sort_by(|a, b| b.1.total_cmp(&a.1));

        // When top-2 CLIP scores are close, run fast Windows native OCR on the sampled frame for HUD cues.
        let top1_top2_gap = scores.first().map_or(0.0, |x| x.1) - scores.get(1).map_or(0.0, |x| x.1);
        if top1_top2_gap < 0.035
            && let Some((path, media_sec)) = ocr_source
            && let Some(ocr_text) = try_windows_ocr_frame(path, media_sec)
            && let Some((ocr_title, boost)) = hud_text_cue_boost(&ocr_text)
        {
            vod_debug_log(&format!("clip_hud_ocr: matched={ocr_title} (+{boost:.2})"));
            for (title, score) in &mut scores {
                if *title == ocr_title {
                    *score += boost;
                }
            }
            scores.sort_by(|a, b| b.1.total_cmp(&a.1));
        }

        let top3: Vec<String> = scores.iter().take(3).map(|(t, s)| format!("{t}={s:.4}")).collect();
        let mean = if scores.is_empty() { 0.0 } else { scores.iter().map(|(_, s)| *s).sum::<f32>() / scores.len() as f32 };
        let margin = scores.first().map_or(0.0, |x| x.1) - mean;
        vod_debug_log(&format!("clip_img_embed: top3=[{}] mean={mean:.4} margin={margin:.4}", top3.join(", ")));

        if let Some((title, _, _)) = select_clip_category_with_margin(&scores, 0.16, 0.020) {
            Some(title.to_string())
        } else {
            // Never let the generic DesktopReact ("Reacting") layout fallback override a frame when
            // a game category ranked #1 in CLIP with positive margin over the mean.
            let fallback = if let Some(&(top_title, top_score)) = scores.first()
                && is_game_category(top_title)
                && top_score >= 0.16
                && (top_score - mean) > 0.005
            {
                top_title.to_string()
            } else if fallback_layout == VisualLayoutKind::DesktopReact {
                "Gameplay".to_string()
            } else {
                fallback_layout.default_title().to_string()
            };
            vod_debug_log(&format!("clip_img_embed: flat confidence (margin={margin:.4}), fallback={fallback}"));
            Some(fallback)
        }
    }
}

fn sample_clip_rgba_at(c: &SampleSourceClip, t: f64) -> Option<(Vec<u8>, usize, usize)> {
    let speed = if c.speed.is_finite() { c.speed.abs().max(0.01) } else { 1.0 };
    let source_in = if c.source_in.is_finite() { c.source_in.max(0.0) } else { 0.0 };
    let media_sec = (source_in + (t - c.timeline_start).max(0.0) * speed).max(0.0);

    if let Some(ref path) = c.file_path
        && let Some(frame) = sample_frame_ffmpeg_rgba(path, media_sec)
    {
        return Some(frame);
    }
    let src = c.src.as_ref()?;
    let max_side = c.src_w.max(c.src_h).max(1) as f64;
    let min_side = c.src_w.min(c.src_h).max(1) as f64;
    let scale = (ANALYSIS_MAX_DIM / max_side).max(8.0 / min_side).clamp(0.04, 1.0) as f32;
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let frame = src.video_frame(FrameRequest { time: Tick::from_seconds_f64(media_sec), scale }).ok()?;
        if frame.width == 0 || frame.height == 0 {
            return None;
        }
        Some((frame.to_rgba8(), frame.width as usize, frame.height as usize))
    }))
    .ok()
    .flatten()
}

fn analyze_vod_chapters(
    tracks: Vec<Vec<SampleSourceClip>>,
    total_duration_sec: f64,
    transcript: Vec<(f64, f64, String)>,
    sample_interval_sec: f64,
    min_chapter_sec: f64,
    ollama_url: String,
    prog: Option<&Progress>,
) -> Result<(Vec<ChapterMarker>, bool)> {
    check_cancelled(prog)?;
    if !total_duration_sec.is_finite() || total_duration_sec <= 0.1 || tracks.iter().all(Vec::is_empty) {
        return Err(bad("ai.vodChapters", "Add a video clip to the timeline before chapterizing"));
    }

    let max_seg_dur = transcript.iter().map(|(s, e, _)| (e - s).max(0.0)).fold(0.0_f64, f64::max);
    let explicit_interval = (sample_interval_sec.is_finite() && sample_interval_sec >= 0.5).then_some(sample_interval_sec);
    let adaptive_min_chapter = if total_duration_sec <= 120.0 {
        5.0
    } else if total_duration_sec <= 900.0 {
        15.0
    } else {
        DEFAULT_MIN_CHAPTER_SEC
    };
    let safe_min_chapter = if min_chapter_sec.is_finite() && min_chapter_sec >= 1.0 { min_chapter_sec } else { adaptive_min_chapter };

    let clip_spans: Vec<(f64, f64)> = tracks.iter().flat_map(|tr| tr.iter()).map(|c| (c.timeline_start, c.timeline_end)).collect();
    let mut clip_boundaries_sec: Vec<f64> =
        tracks.iter().flat_map(|tr| tr.iter()).map(|c| c.timeline_start).filter(|&s| s > 0.5 && s < total_duration_sec - 0.5).collect();
    clip_boundaries_sec.sort_by(f64::total_cmp);
    clip_boundaries_sec.dedup_by(|a, b| (*a - *b).abs() < 0.5);

    let planned_times = build_adaptive_sample_timestamps(total_duration_sec, &clip_spans, explicit_interval);
    let total_steps = planned_times.len().max(1);
    let step = explicit_interval.unwrap_or_else(|| adaptive_sample_interval_sec(total_duration_sec));
    let mut signatures = Vec::with_capacity(total_steps);
    let mut sample_times = Vec::with_capacity(total_steps);
    let mut vision_preds: Vec<Option<String>> = Vec::with_capacity(total_steps);

    let clip_state = ClipZeroShotState::load(prog);
    let use_ollama_vision = clip_state.is_none() && !ollama_url.trim().is_empty();
    let mut ollama_vision_hits = 0usize;

    for (idx, t) in planned_times.into_iter().enumerate() {
        check_cancelled(prog)?;
        let active_clip = find_active_clip(&tracks, t);
        let clip_file_path = active_clip.and_then(|c| c.file_path.as_deref());
        let sampled_frame = active_clip.and_then(|c| sample_clip_rgba_at(c, t));
        let mut sig = match sampled_frame {
            Some((ref rgba, fw, fh)) => classify_frame_rgba(rgba, fw, fh, t),
            None => neutral_signature(t),
        };
        let win_snippet = if transcript.is_empty() {
            String::new()
        } else {
            let s = snippet_for_window(&transcript, max_seg_dur, (t - step * 0.5).max(0.0), step.max(6.0));
            let win_words = s.split_whitespace().count();
            if win_words >= 18 && sig.edge_hud_energy < 0.08 && sig.center_skin_ratio >= 0.08 {
                sig.layout = VisualLayoutKind::TalkingHead;
            } else if win_words <= 4 && (sig.edge_hud_energy >= 0.05 || sig.center_action_energy >= 0.06) {
                sig.layout = VisualLayoutKind::GamingHud;
            }
            s
        };
        let ocr_source = active_clip.and_then(|c| {
            let path = c.file_path.as_deref()?;
            let speed = if c.speed.is_finite() { c.speed.abs().max(0.01) } else { 1.0 };
            let source_in = if c.source_in.is_finite() { c.source_in.max(0.0) } else { 0.0 };
            let media_sec = (source_in + (t - c.timeline_start).max(0.0) * speed).max(0.0);
            Some((path, media_sec))
        });
        let vision_label = if let Some((ref rgba, fw, fh)) = sampled_frame {
            if let Some(ref clip) = clip_state {
                clip.classify_rgba(rgba, fw, fh, &win_snippet, ocr_source, sig.layout)
            } else if use_ollama_vision {
                let hit = try_classify_frame_ollama_vision(&ollama_url, rgba, fw, fh);
                if hit.is_some() {
                    ollama_vision_hits += 1;
                }
                hit.or_else(|| clip_file_path.and_then(filename_game_hint).map(|(g, _)| g.to_string()))
            } else {
                clip_file_path
                    .and_then(filename_game_hint)
                    .or_else(|| hud_text_cue_boost(&win_snippet))
                    .map(|(g, _)| g.to_string())
            }
        } else {
            clip_file_path
                .and_then(filename_game_hint)
                .or_else(|| hud_text_cue_boost(&win_snippet))
                .map(|(g, _)| g.to_string())
        };
        signatures.push(sig);
        sample_times.push(t);
        vision_preds.push(vision_label);
        if let Some(p) = prog {
            let pct = (((idx + 1) as f64 / total_steps as f64) * 85.0) as u64;
            p.done.store(pct.min(85), Ordering::Relaxed);
            *lock(&p.status) = format!("Scanning VOD vision ({}/{total_steps})…", idx + 1);
        }
    }

    vod_debug_log(&format!(
        "chapter_merge: samples={} vision_hits={} clip_boundaries={:?}",
        sample_times.len(),
        vision_preds.iter().filter(|p| p.is_some()).count(),
        clip_boundaries_sec
    ));
    if vision_preds.iter().any(Option::is_some) {
        let smoothed = smooth_category_predictions_with_boundaries(&sample_times, &vision_preds, &clip_boundaries_sec);
        let vision_chapters = chapters_from_vision_predictions_with_boundaries(
            &sample_times,
            &smoothed,
            total_duration_sec,
            safe_min_chapter,
            &clip_boundaries_sec,
        );
        if !vision_chapters.is_empty() {
            vod_debug_log(&format!("chapter_merge: vision chapters={}", vision_chapters.len()));
            if let Some(p) = prog {
                p.done.store(100, Ordering::Relaxed);
            }
            return Ok((vision_chapters, ollama_vision_hits > 0));
        }
    }

    let raw_chapters = detect_sustained_chapters_with_hints(&signatures, total_duration_sec, safe_min_chapter, &clip_boundaries_sec);
    let total_duration_ms = (total_duration_sec.max(0.0) * 1000.0).round() as u64;
    let visual_boundaries_ms: Vec<u64> = raw_chapters.iter().map(|(s, _, _)| (s.max(0.0) * 1000.0).round() as u64).collect();

    if let Some(p) = prog {
        p.done.store(90, Ordering::Relaxed);
        *lock(&p.status) = "Classifying stream chapters…".into();
    }

    if let Some(llm_chapters) = try_detect_chapters_with_ollama(&ollama_url, &transcript, &visual_boundaries_ms, total_duration_ms) {
        if let Some(p) = prog {
            p.done.store(100, Ordering::Relaxed);
        }
        return Ok((llm_chapters, true));
    }

    let mut drafts: Vec<(f64, f64, VisualLayoutKind, String, String)> = raw_chapters
        .into_iter()
        .map(|(s, e, layout)| {
            let snip = snippet_for_window(&transcript, max_seg_dur, s, 45.0);
            let title = classify_chapter_title(layout, &snip);
            (s, e, layout, title, snip)
        })
        .collect();

    let used_ollama = try_refine_titles_with_ollama(&ollama_url, &mut drafts);

    let chapters = drafts
        .into_iter()
        .enumerate()
        .map(|(i, (s, e, _, title, _))| {
            let color = CHAPTER_COLORS[i % CHAPTER_COLORS.len()];
            ChapterMarker { start_ms: (s.max(0.0) * 1000.0).round() as u64, end_ms: (e.max(s) * 1000.0).round() as u64, title, color: color.name().to_string() }
        })
        .collect();

    if let Some(p) = prog {
        p.done.store(100, Ordering::Relaxed);
    }
    Ok((chapters, used_ollama))
}

fn apply_vod_chapters(s: &mut Session, seq_id: ItemId, split_clips: bool, chapters: Vec<ChapterMarker>, used_ollama: bool) -> Result<VodChapterReport> {
    // Bound and clamp whatever the detector (or an LLM) returned: chapters starting past the end
    // of the sequence are dropped, ends are clamped, and the count is capped.
    let dur_ms = s.project.sequence(seq_id).map(|q| (q.duration().seconds().max(0.0) * 1000.0).round() as u64).ok_or(EngineError::NoSequence)?;
    let mut chapters: Vec<ChapterMarker> = chapters
        .into_iter()
        .filter(|c| dur_ms == 0 || c.start_ms < dur_ms)
        .map(|mut c| {
            if dur_ms > 0 {
                c.end_ms = c.end_ms.min(dur_ms);
            }
            c.end_ms = c.end_ms.max(c.start_ms);
            c
        })
        .collect();
    chapters.sort_by_key(|c| c.start_ms);
    chapters.truncate(MAX_CHAPTERS);
    if chapters.is_empty() {
        return Err(bad("ai.vodChapters", "No stream chapters were detected"));
    }

    let splits_applied = s.edit_group("Stream VOD Chapterizer", |s| {
        s.edit_sequence("Stream VOD Chapterizer", |seq, ctx, _| {
            let rate = seq.settings.frame_rate;

            // Replace prior Chapter markers while keeping manual user Comment/WebLink markers intact.
            seq.markers.retain(|m| m.kind != MarkerKind::Chapter);

            let mut split_count = 0usize;
            if split_clips {
                for ch in chapters.iter().skip(1) {
                    let t = rate.snap_nearest(Tick::from_seconds_f64(ch.start_ms as f64 / 1000.0));
                    if t <= Tick::ZERO {
                        continue;
                    }
                    let splittable_tracks: Vec<filmcraft_project::TrackId> = seq
                        .all_tracks()
                        .filter(|tr| {
                            !tr.locked
                                && tr.items.iter().any(|it| {
                                    it.duration > Tick::ZERO && t > it.start && t < it.end() && (t - it.start) > Tick::ZERO && (it.end() - t) > Tick::ZERO
                                })
                        })
                        .map(|tr| tr.id)
                        .collect();
                    if !splittable_tracks.is_empty() {
                        split_count += filmcraft_edit::razor(seq, &splittable_tracks, t, ctx).len();
                    }
                }
            }

            for (idx, ch) in chapters.iter().enumerate() {
                let start_t = rate.snap_nearest(Tick::from_seconds_f64(ch.start_ms as f64 / 1000.0));
                let end_t = rate.snap_nearest(Tick::from_seconds_f64(ch.end_ms as f64 / 1000.0)).max(start_t);
                let color = CHAPTER_COLORS[idx % CHAPTER_COLORS.len()];
                seq.markers.push(Marker {
                    url: String::new(),
                    author: String::new(),
                    custom_color: None,
                    id: MarkerId(ctx.alloc()),
                    start: start_t,
                    duration: end_t - start_t,
                    name: ch.title.clone(),
                    comment: format!("{} - {}", format_hms_ms(ch.start_ms), format_hms_ms(ch.end_ms)),
                    kind: MarkerKind::Chapter,
                    color,
                });
            }
            seq.markers.sort_by_key(|m| m.start);
            Ok(split_count)
        })
    })?;

    let rep = VodChapterReport { seq: seq_id, chapters_created: chapters.len(), splits_applied, used_ollama, chapters };
    s.toast(format!("Chapterized {} stream segments ({splits_applied} clip splits)", rep.chapters_created));
    Ok(rep)
}

fn vod_chapters_cmd(s: &mut Session, p: &Value) -> Result<Value> {
    let seq_id = s.state.active_sequence.ok_or(EngineError::NoSequence)?;
    let seq = s.project.sequence(seq_id).ok_or(EngineError::NoSequence)?;
    let total_dur = seq.duration().seconds();
    if total_dur <= 0.1 {
        return Err(bad("ai.vodChapters", "Add a video clip to the timeline before chapterizing"));
    }

    let split_clips = bool_p(p, "splitClips").unwrap_or(true);
    // 0.0 signals adaptive sampling cadence & adaptive min-chapter duration based on timeline length.
    let sample_interval_sec = p.get("sampleIntervalSeconds").and_then(Value::as_f64).unwrap_or(0.0);
    let min_chapter_sec = p.get("minChapterSeconds").and_then(Value::as_f64).unwrap_or(0.0);
    let ollama_url = str_p(p, "ollamaUrl").unwrap_or("").to_string();
    let wait = bool_p(p, "wait").unwrap_or(false);

    let provider = s.media.provider(s.project.clone(), s.services.clone()).own_sources();
    let mut track_clips: Vec<Vec<SampleSourceClip>> = Vec::new();
    for tr in seq.video_tracks.iter().rev() {
        if tr.kind != TrackKind::Video || tr.locked {
            continue;
        }
        let mut tr_items = Vec::new();
        for it in &tr.items {
            if !it.enabled || it.duration <= Tick::ZERO {
                continue;
            }
            let src = filmcraft_render::SourceProvider::source(&provider, it.item);
            let (src_w, src_h) = src
                .as_ref()
                .and_then(|s| s.info().video.as_ref().map(|v| (v.width.max(1), v.height.max(1))))
                .unwrap_or((seq.settings.width.max(1), seq.settings.height.max(1)));
            let file_path = s.project.item(it.item).and_then(|pi| {
                if let filmcraft_project::ItemKind::Media(mc) = &pi.kind
                    && let filmcraft_project::MediaRef::File { path } = &mc.media
                {
                    s.media.follow(path).ok()
                } else {
                    None
                }
            });
            tr_items.push(SampleSourceClip {
                timeline_start: it.start.seconds(),
                timeline_end: it.end().seconds(),
                source_in: it.source_in.seconds(),
                speed: it.speed,
                src_w,
                src_h,
                file_path,
                src,
            });
        }
        if !tr_items.is_empty() {
            tr_items.sort_by(|a, b| a.timeline_start.total_cmp(&b.timeline_start));
            track_clips.push(tr_items);
        }
    }
    if track_clips.is_empty() {
        return Err(bad("ai.vodChapters", "No unlocked video clips found on the timeline"));
    }
    let mut transcript = collect_transcript_snippets(seq);
    // Transcribing a long VOD blocks, so only a synchronous (`wait`) call does it; the UI path
    // uses the captions already on the timeline and never freezes the session thread.
    if wait
        && transcript.is_empty()
        && {
            let st = crate::subtitles::status();
            st.cli_found && st.models.iter().any(|m| m.installed)
        }
        && s.execute("ai.generateSubtitles", json!({"wait": true})).is_ok()
        && let Some(updated_seq) = s.project.sequence(seq_id)
    {
        transcript = collect_transcript_snippets(updated_seq);
    }

    if wait {
        let (chapters, used_ollama) = analyze_vod_chapters(track_clips, total_dur, transcript, sample_interval_sec, min_chapter_sec, ollama_url, None)?;
        let rep = apply_vod_chapters(s, seq_id, split_clips, chapters, used_ollama)?;
        return Ok(serde_json::to_value(rep).unwrap_or(Value::Null));
    }

    let id = next_job_id(s);
    let prog = Arc::new(Progress::default());
    prog.total.store(100, Ordering::Relaxed);
    *lock(&prog.status) = "Scanning stream VOD chapters…".into();
    let result: Arc<Mutex<Option<std::result::Result<Report, String>>>> = Arc::default();
    let slot: Arc<Mutex<Option<(Vec<ChapterMarker>, bool)>>> = Arc::new(Mutex::new(None));

    // The job is registered only once its worker thread exists: a failed spawn must not leave a
    // never-finishing job (and a stuck spinner) behind.
    let epoch = s.document_epoch;
    let (reg_prog, reg_result, reg_slot) = (prog.clone(), result.clone(), slot.clone());
    let register = move |s: &mut Session| {
        s.jobs.push(Job { id, label: "Stream VOD Chapterizer".into(), progress: reg_prog, result: reg_result });
        s.vod_chapters_jobs.push(PendingVodChapterJob { job: id, seq: seq_id, split_clips, epoch, result: reg_slot });
    };

    let prog_bg = prog.clone();
    let result_bg = result.clone();
    let run = crate::export_tools::guard_job(prog_bg.clone(), result_bg.clone(), move || {
        let t0 = web_time::Instant::now();
        let rep = match analyze_vod_chapters(track_clips, total_dur, transcript, sample_interval_sec, min_chapter_sec, ollama_url, Some(&prog_bg)) {
            Ok((chapters, used_ollama)) => {
                let n = chapters.len() as u64;
                *lock(&slot) = Some((chapters, used_ollama));
                Ok(Report { frames: n, seconds: t0.elapsed().as_secs_f64(), ..Default::default() })
            }
            Err(e) => {
                let msg = e.to_string();
                *lock(&prog_bg.error) = Some(msg.clone());
                *lock(&prog_bg.status) = msg.clone();
                Err(msg)
            }
        };
        *lock(&result_bg) = Some(rep);
        prog_bg.finished.store(true, Ordering::Relaxed);
    });

    if cfg!(target_arch = "wasm32") {
        register(s);
        run();
        poll(s);
        return Ok(json!({ "job": id }));
    }

    std::thread::Builder::new()
        .name(format!("orpheus-vod-chapters-{id}"))
        .spawn(run)
        .map_err(|e| EngineError::Other(format!("failed to start VOD chapterizer thread: {e}")))?;
    register(s);

    Ok(json!({ "job": id }))
}

/// Apply completed background VOD chapterizer jobs on the session thread.
pub fn poll(s: &mut Session) {
    let mut i = 0usize;
    while i < s.vod_chapters_jobs.len() {
        let job = s.jobs.iter().find(|j| j.id == s.vod_chapters_jobs[i].job);
        let finished = job.is_none_or(|j| j.progress.finished.load(Ordering::Relaxed));
        let cancelled = job.is_some_and(|j| j.progress.cancel.load(Ordering::Relaxed));
        if !finished {
            i += 1;
            continue;
        }
        let pj = s.vod_chapters_jobs.remove(i);
        let Some((chapters, used_ollama)) = lock(&pj.result).take().filter(|_| !cancelled) else { continue };
        if pj.epoch != s.document_epoch {
            s.error_toast("ai.vodChapters", "Stream VOD Chapterizer: the project was replaced; nothing was changed");
            continue;
        }
        if let Err(e) = apply_vod_chapters(s, pj.seq, pj.split_clips, chapters, used_ollama) {
            s.error_toast("ai.vodChapters", e.to_string());
        }
    }
}

pub(crate) fn commands() -> Vec<CommandSpec> {
    vec![
        CommandSpec {
            id: "ai.vodChapters",
            label: "Stream VOD Chapterizer",
            menu: &[],
            shortcut: None,
            params: r#"{"splitClips":bool?,"sampleIntervalSeconds":f64?,"minChapterSeconds":f64?,"ollamaUrl":str?,"wait":bool?}"#,
            enabled: has_seq,
            run: vod_chapters_cmd,
            journal: false,
            named: NamedKeys::NONE,
        },
        CommandSpec {
            id: "ai.vodChapters.youtubeText",
            label: "Copy YouTube Chapters",
            menu: &[],
            shortcut: None,
            params: r#"{}"#,
            enabled: always,
            run: |s, _| {
                let seq = s.active_sequence().ok_or(EngineError::NoSequence)?;
                let text = format_youtube_chapters(seq);
                Ok(json!({ "text": text, "count": text.lines().filter(|l| !l.is_empty()).count() }))
            },
            journal: false,
            named: NamedKeys::NONE,
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use filmcraft_project::{Caption, CaptionTrack};
    use filmcraft_time::TimeRange;

    fn solid_sig(time_sec: f64, layout: VisualLayoutKind, base_luma: f32) -> FrameSignature {
        FrameSignature {
            time_sec,
            layout,
            luma_grid: [base_luma; 16],
            color_hist: [base_luma; 12],
            center_skin_ratio: if layout == VisualLayoutKind::TalkingHead { 0.28 } else { 0.02 },
            edge_hud_energy: if layout == VisualLayoutKind::GamingHud { 0.14 } else { 0.03 },
            center_action_energy: if layout == VisualLayoutKind::GamingHud { 0.12 } else { 0.02 },
        }
    }

    #[test]
    fn sustained_hysteresis_ignores_brief_alt_tab_and_splits_real_transitions() {
        let mut sigs = Vec::new();
        for step in 0..30 {
            let t = step as f64 * 10.0;
            let sig = if (60.0..=70.0).contains(&t) {
                // Brief 20s Alt+Tab to desktop must NOT trigger a chapter split.
                solid_sig(t, VisualLayoutKind::DesktopReact, 0.85)
            } else if t < 120.0 {
                solid_sig(t, VisualLayoutKind::TalkingHead, 0.35)
            } else {
                // Sustained 180s gaming segment >= 45s MUST create a chapter boundary at 120s.
                solid_sig(t, VisualLayoutKind::GamingHud, 0.25)
            };
            sigs.push(sig);
        }

        let chapters = detect_sustained_chapters(&sigs, 300.0, 45.0);
        assert_eq!(chapters.len(), 2, "brief alt-tab must be ignored, leaving 2 chapters: {chapters:?}");
        assert_eq!(chapters[0].2, VisualLayoutKind::TalkingHead);
        assert_eq!(chapters[1].2, VisualLayoutKind::GamingHud);
        assert!((chapters[1].0 - 120.0).abs() < 1e-6);
    }

    #[test]
    fn transcript_keywords_classify_games_and_topics() {
        assert_eq!(classify_chapter_title(VisualLayoutKind::GamingHud, "let's drop into escape from tarkov labs"), "Escape from Tarkov");
        assert_eq!(classify_chapter_title(VisualLayoutKind::GamingHud, "playing counter-strike 2 mirage"), "Counter-Strike 2");
        assert_eq!(classify_chapter_title(VisualLayoutKind::GamingHud, "building a redstone farm in minecraft"), "Minecraft");
        assert_eq!(classify_chapter_title(VisualLayoutKind::TalkingHead, "welcome to just chatting q&a"), "Just Chatting");
        assert_eq!(classify_chapter_title(VisualLayoutKind::DesktopReact, "today we are reacting to trailers"), "Reacting");
        // Non-game transcript extracts real topic keywords instead of falling back to "Just Chatting".
        let topic = classify_chapter_title(VisualLayoutKind::TalkingHead, "Building a custom mechanical keyboard with tactile switches and custom keycaps");
        assert_ne!(topic, "Just Chatting");
        assert!(topic.contains("Custom"), "expected extracted keyword in `{topic}`");
    }

    #[test]
    fn vod_chapters_splits_tracks_attaches_markers_formats_youtube_and_undoes() {
        let mut s = Session::default();
        s.execute("file.newSequence", json!({"name": "StreamVOD", "video": 1, "audio": 1})).unwrap();
        let seq_id = s.state.active_sequence.unwrap();

        let item_val = s.execute("file.newBarsAndTone", json!({"seconds": 180.0})).unwrap();
        let item_id = ItemId(item_val["item"].as_u64().unwrap());

        s.edit("Place VOD on timeline", |pr, _| {
            let seq = pr.sequence_mut(seq_id).unwrap();
            let rate = seq.settings.frame_rate;
            let dur = Tick::from_seconds_f64(180.0);
            let v = pr.make_track_item(item_id, TrackKind::Video, Tick::ZERO, TimeRange::new(Tick::ZERO, dur), rate).unwrap();
            let a = pr.make_track_item(item_id, TrackKind::Audio, Tick::ZERO, TimeRange::new(Tick::ZERO, dur), rate).unwrap();
            let mut ct = CaptionTrack::new(filmcraft_project::TrackId(pr.alloc_id()), "C1".into(), filmcraft_project::CaptionFormat::Subtitle);
            ct.captions.push(Caption {
                id: filmcraft_project::ClipId(pr.alloc_id()),
                start: Tick::from_seconds_f64(5.0),
                duration: Tick::from_seconds_f64(10.0),
                text: "Welcome to Just Chatting!".into(),
                speaker: None,
                cue_id: None,
                settings: String::new(),
            });
            ct.captions.push(Caption {
                id: filmcraft_project::ClipId(pr.alloc_id()),
                start: Tick::from_seconds_f64(70.0),
                duration: Tick::from_seconds_f64(10.0),
                text: "Booting up Minecraft survival now".into(),
                speaker: None,
                cue_id: None,
                settings: String::new(),
            });
            let seq_mut = pr.sequence_mut(seq_id).unwrap();
            seq_mut.video_tracks[0].items.push(v);
            seq_mut.audio_tracks[0].items.push(a);
            seq_mut.caption_tracks.push(ct);
            Ok(())
        })
        .unwrap();

        let chapters = vec![
            ChapterMarker { start_ms: 0, end_ms: 65_000, title: "Just Chatting".into(), color: "Cerulean".into() },
            ChapterMarker { start_ms: 65_000, end_ms: 180_000, title: "Minecraft".into(), color: "Emerald".into() },
        ];
        let rep = apply_vod_chapters(&mut s, seq_id, true, chapters, false).unwrap();
        assert_eq!(rep.chapters_created, 2);
        assert_eq!(rep.splits_applied, 2);

        let seq = s.project.sequence(seq_id).unwrap();
        assert_eq!(seq.video_tracks[0].items.len(), 2);
        assert_eq!(seq.audio_tracks[0].items.len(), 2);
        assert_eq!(seq.markers.len(), 2);
        assert_eq!(seq.markers[0].kind, MarkerKind::Chapter);

        let yt = format_youtube_chapters(seq);
        assert_eq!(yt, "00:00:00 Just Chatting\n00:01:05 Minecraft");

        s.execute("edit.undo", json!({})).unwrap();
        let seq_after = s.project.sequence(seq_id).unwrap();
        assert_eq!(seq_after.video_tracks[0].items.len(), 1);
        assert_eq!(seq_after.markers.len(), 0);
    }

    #[test]
    fn llm_topic_boundaries_snap_to_nearby_visual_cuts_and_keep_just_chatting_splits() {
        let llm = vec![(0, "Stream Intro & News".into()), (95_000, "Tier List Debate".into()), (236_000, "Counter-Strike 2 Ranked".into())];
        // Visual boundary at 240s is within 15s of 236s -> snaps to 240_000ms.
        // 95_000ms has no nearby visual cut -> preserved as an in-segment Just Chatting topic split.
        let chapters = parse_and_snap_llm_chapters(llm, &[0, 240_000], 420_000, 20_000);
        assert_eq!(chapters.len(), 3);
        assert_eq!(chapters[0].start_ms, 0);
        assert_eq!(chapters[1].start_ms, 95_000);
        assert_eq!(chapters[1].title, "Tier List Debate");
        assert_eq!(chapters[2].start_ms, 240_000);
        assert_eq!(chapters[2].end_ms, 420_000);
    }

    fn chapter_marker(id: u64, start_s: f64, dur_s: f64, name: &str) -> Marker {
        Marker {
            url: String::new(),
            author: String::new(),
            custom_color: None,
            id: MarkerId(id),
            start: Tick::from_seconds_f64(start_s),
            duration: Tick::from_seconds_f64(dur_s),
            name: name.into(),
            comment: String::new(),
            kind: MarkerKind::Chapter,
            color: Label::Green,
        }
    }

    #[test]
    fn batch_export_file_names_are_unique_windows_safe_and_keep_unicode() {
        // Two chapters with the same title never overwrite each other: the running number differs.
        let a = chapter_export_filename(0, 3, "Just Chatting", "mp4");
        let b = chapter_export_filename(2, 3, "Just Chatting", "mp4");
        assert_eq!((a.as_str(), b.as_str()), ("01_Just_Chatting.mp4", "03_Just_Chatting.mp4"));
        // Every Windows-invalid character is replaced.
        assert_eq!(chapter_export_filename(0, 1, r#"a<b>c:d"e/f\g|h?i*j"#, "mp4"), "01_a_b_c_d_e_f_g_h_i_j.mp4");
        // Blank titles, Cyrillic titles, reserved device names and trailing dots.
        assert_eq!(chapter_export_filename(3, 5, "   ", "mov"), "04_Chapter_4.mov");
        assert_eq!(chapter_export_filename(0, 2, "Игра: Тарков", "mp4"), "01_Игра_Тарков.mp4");
        assert_eq!(chapter_export_filename(0, 2, "CON.", "mp4"), "01_CON.mp4");
        // More than 99 chapters widen the number so names still sort.
        assert_eq!(chapter_export_filename(4, 120, "x", "mp4"), "005_x.mp4");
        // A hostile extension and a huge title stay bounded and path-free.
        let f = chapter_export_filename(0, 1, &"я".repeat(500), "m/p4");
        assert_eq!(f.chars().count(), "01_".len() + 40 + ".mp4".len());
        assert!(f.ends_with(".mp4") && !f.contains('/'));
        // Hostile index/total never overflow.
        let _ = chapter_export_filename(usize::MAX, usize::MAX, "x", "mp4");
    }

    #[test]
    fn export_ranges_clamp_skip_and_fill_handmade_chapters() {
        let mut other = chapter_marker(9, 5.0, 0.0, "just a comment");
        other.kind = MarkerKind::Comment;
        let markers = vec![
            chapter_marker(1, 0.0, 0.0, "Intro"),           // hand-made: runs to the next chapter
            chapter_marker(2, 60.0, 0.0, "Chat"),           // runs to the next chapter (100 s)
            chapter_marker(3, 100.0, 500.0, "Game"),        // longer than the sequence: clamped to 180 s
            chapter_marker(5, 179.95, 0.0, "Sliver"),       // shorter than 0.1 s: dropped
            chapter_marker(4, 400.0, 10.0, "Past the end"), // starts past the end: dropped
            other,
        ];
        let ranges = chapter_export_ranges(&markers, Tick::from_seconds_f64(180.0));
        let names: Vec<&str> = ranges.iter().map(|r| r.0.as_str()).collect();
        assert_eq!(names, ["Intro", "Chat", "Game"]);
        assert_eq!((ranges[0].1, ranges[0].2), (0.0, 60.0));
        assert_eq!((ranges[1].1, ranges[1].2), (60.0, 100.0));
        assert_eq!((ranges[2].1, ranges[2].2), (100.0, 180.0));
        // An empty list or a zero-length sequence has nothing to export.
        assert!(chapter_export_ranges(&[], Tick::from_seconds_f64(180.0)).is_empty());
        assert!(chapter_export_ranges(&markers, Tick::ZERO).is_empty());
    }

    #[test]
    fn hostile_llm_boundaries_are_bounded_and_never_overflow() {
        let hostile = parse_and_snap_llm_chapters(vec![(u64::MAX, "x".into()), (0, String::new())], &[], 10_000, u64::MAX);
        assert_eq!(hostile.len(), 1);
        assert_eq!(hostile[0].title, "Chapter 1");
        assert!(hostile[0].end_ms <= 10_000);
        assert!(parse_and_snap_llm_chapters(vec![(0, "x".into())], &[], 0, 20_000).is_empty());
        // A 100-hour VOD with 2000 proposed chapters is capped, with no overflow in the ms math.
        let many: Vec<(u64, String)> = (0..2000u64).map(|i| (i * 30_000, format!("Topic {i}"))).collect();
        let capped = parse_and_snap_llm_chapters(many, &[u64::MAX], 360_000_000, 20_000);
        assert_eq!(capped.len(), MAX_CHAPTERS);
        assert!(capped.windows(2).all(|w| w[0].end_ms <= w[1].start_ms));
    }

    fn vod_session() -> (Session, ItemId) {
        let mut s = Session::default();
        s.execute("file.newSequence", json!({"name": "StreamVOD", "video": 1, "audio": 1})).unwrap();
        let seq_id = s.state.active_sequence.unwrap();
        let item_val = s.execute("file.newBarsAndTone", json!({"seconds": 180.0})).unwrap();
        let item_id = ItemId(item_val["item"].as_u64().unwrap());
        s.edit("Place VOD on timeline", |pr, _| {
            let rate = pr.sequence_mut(seq_id).unwrap().settings.frame_rate;
            let dur = Tick::from_seconds_f64(180.0);
            let v = pr.make_track_item(item_id, TrackKind::Video, Tick::ZERO, TimeRange::new(Tick::ZERO, dur), rate).unwrap();
            let a = pr.make_track_item(item_id, TrackKind::Audio, Tick::ZERO, TimeRange::new(Tick::ZERO, dur), rate).unwrap();
            let seq = pr.sequence_mut(seq_id).unwrap();
            seq.video_tracks[0].items.push(v);
            seq.audio_tracks[0].items.push(a);
            Ok(())
        })
        .unwrap();
        (s, seq_id)
    }

    fn chapter(start_ms: u64, end_ms: u64, title: &str) -> ChapterMarker {
        ChapterMarker { start_ms, end_ms, title: title.into(), color: "Green".into() }
    }

    #[test]
    fn out_of_range_chapters_are_dropped_and_an_empty_result_changes_nothing() {
        let (mut s, seq_id) = vod_session();
        let rep = apply_vod_chapters(
            &mut s,
            seq_id,
            true,
            vec![chapter(65_000, 600_000_000, "Late"), chapter(0, 65_000, "Early"), chapter(500_000_000, 600_000_000, "Past the end")],
            false,
        )
        .unwrap();
        assert_eq!(rep.chapters_created, 2, "the chapter past the end is dropped");
        assert_eq!(rep.chapters[0].title, "Early", "chapters are sorted by start");
        let seq = s.project.sequence(seq_id).unwrap();
        let seq_dur_ms = (seq.duration().seconds() * 1000.0).round() as u64;
        assert_eq!(rep.chapters[1].end_ms, seq_dur_ms, "an end past the sequence is clamped");
        assert_eq!(seq.markers.len(), 2);
        assert_eq!(seq.video_tracks[0].items.len(), 2, "one split at 65 s");

        let (mut s, seq_id) = vod_session();
        assert!(apply_vod_chapters(&mut s, seq_id, true, vec![chapter(900_000_000, 950_000_000, "Nowhere")], false).is_err());
        assert!(apply_vod_chapters(&mut s, seq_id, true, Vec::new(), false).is_err());
        let seq = s.project.sequence(seq_id).unwrap();
        assert_eq!((seq.markers.len(), seq.video_tracks[0].items.len()), (0, 1));
    }

    #[test]
    fn an_empty_timeline_is_a_clean_error_and_leaves_no_job_behind() {
        let mut s = Session::default();
        s.execute("file.newSequence", json!({"name": "Empty", "video": 1, "audio": 1})).unwrap();
        assert!(s.execute("ai.vodChapters", json!({"wait": true})).is_err());
        assert!(s.execute("ai.vodChapters", json!({})).is_err());
        assert!(s.vod_chapters_jobs.is_empty());
        assert!(s.jobs.is_empty());
    }

    #[test]
    fn multiple_distinct_clips_with_gaps_do_not_panic() {
        // 1. Variable-resolution, zero-dimension, truncated, and overflowing frames never panic.
        let _ = classify_frame_rgba(&[], 0, 0, f64::NAN);
        let _ = classify_frame_rgba(&[255; 16], 0, 100, -5.0);
        let _ = classify_frame_rgba(&[255; 16], 100, 0, f64::INFINITY);
        let _ = classify_frame_rgba(&[255; 16], usize::MAX, 4, 1.0);
        let _ = classify_frame_rgba(&[128; 10], 160, 90, 2.0);
        let sig_16_9 = classify_frame_rgba(&vec![180u8; 160 * 90 * 4], 160, 90, 10.0);
        let sig_9_16 = classify_frame_rgba(&vec![40u8; 90 * 160 * 4], 90, 160, 20.0);
        assert_eq!(sig_16_9.time_sec, 10.0);
        assert_eq!(sig_9_16.time_sec, 20.0);

        // 2. Multi-clip analysis with mixed dimensions, speeds, and gaps succeeds cleanly.
        let clips = vec![
            SampleSourceClip { timeline_start: 0.0, timeline_end: 60.0, source_in: 0.0, speed: 1.0, src_w: 1920, src_h: 1080, file_path: None, src: None },
            // Gap: 60.0..80.0
            SampleSourceClip { timeline_start: 80.0, timeline_end: 150.0, source_in: 0.0, speed: f64::NAN, src_w: 1080, src_h: 1920, file_path: None, src: None },
            // Gap: 150.0..170.0
            SampleSourceClip { timeline_start: 170.0, timeline_end: 240.0, source_in: 0.0, speed: 0.0, src_w: 0, src_h: 0, file_path: None, src: None },
        ];
        let (detected, used_ollama) = analyze_vod_chapters(vec![clips], 240.0, Vec::new(), 10.0, 45.0, String::new(), None).unwrap();
        assert!(!used_ollama);
        assert!(!detected.is_empty());

        // 3. Applying chapter boundaries on clip edges, gaps, and interior only splits strictly inside clips.
        let mut s = Session::default();
        s.execute("file.newSequence", json!({"name": "MultiClipGaps", "video": 1, "audio": 1})).unwrap();
        let seq_id = s.state.active_sequence.unwrap();
        let item_a = ItemId(s.execute("file.newBarsAndTone", json!({"seconds": 60.0})).unwrap()["item"].as_u64().unwrap());
        let item_b = ItemId(s.execute("file.newColorMatte", json!({"seconds": 100.0, "color": [30, 120, 200]})).unwrap()["item"].as_u64().unwrap());

        s.edit("Place distinct clips with gap", |pr, _| {
            let rate = pr.sequence_mut(seq_id).unwrap().settings.frame_rate;
            let d1 = Tick::from_seconds_f64(60.0);
            let d2 = Tick::from_seconds_f64(100.0);
            let g2 = Tick::from_seconds_f64(80.0);
            let v1 = pr.make_track_item(item_a, TrackKind::Video, Tick::ZERO, TimeRange::new(Tick::ZERO, d1), rate).unwrap();
            let a1 = pr.make_track_item(item_a, TrackKind::Audio, Tick::ZERO, TimeRange::new(Tick::ZERO, d1), rate).unwrap();
            let v2 = pr.make_track_item(item_b, TrackKind::Video, g2, TimeRange::new(Tick::ZERO, d2), rate).unwrap();
            let a2 = pr.make_track_item(item_a, TrackKind::Audio, g2, TimeRange::new(Tick::ZERO, d2), rate).unwrap();
            let seq = pr.sequence_mut(seq_id).unwrap();
            seq.video_tracks[0].items.extend([v1, v2]);
            seq.audio_tracks[0].items.extend([a1, a2]);
            Ok(())
        })
        .unwrap();

        let chapters = vec![
            chapter(0, 60_000, "Clip 1"),
            chapter(60_000, 70_000, "Exact End Edge"),
            chapter(70_000, 80_000, "Inside Gap"),
            chapter(80_000, 130_000, "Exact Start Edge"),
            chapter(130_000, 180_000, "Interior Split"),
        ];
        let rep = apply_vod_chapters(&mut s, seq_id, true, chapters, false).unwrap();
        assert_eq!(rep.chapters_created, 5);
        assert_eq!(rep.splits_applied, 2, "only the 130s interior cut should split V1 and A1");

        let seq = s.project.sequence(seq_id).unwrap();
        assert_eq!(seq.video_tracks[0].items.len(), 3);
        assert_eq!(seq.audio_tracks[0].items.len(), 3);
        for tr in seq.all_tracks() {
            for it in &tr.items {
                assert!(it.duration > Tick::ZERO, "no empty clips after chapter splitting");
            }
        }
    }

    #[test]
    fn clip_vision_majority_vote_smooths_glitches_and_builds_game_chapters() {
        let times = vec![0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0];
        let raw = vec![
            Some("GTA V".to_string()),
            Some("GTA V".to_string()),
            Some("Just Chatting".to_string()), // brief 1-sample Alt+Tab glitch inside GTA V
            Some("GTA V".to_string()),
            Some("Counter-Strike 2".to_string()),
            Some("Counter-Strike 2".to_string()),
            Some("Counter-Strike 2".to_string()),
        ];
        let smoothed = smooth_category_predictions(&raw, 1);
        assert_eq!(smoothed[2].as_deref(), Some("GTA V"), "single-sample Alt+Tab must be smoothed out");
        let chapters = chapters_from_vision_predictions(&times, &smoothed, 315.0, 45.0);
        assert_eq!(chapters.len(), 2);
        assert_eq!(chapters[0].title, "GTA V");
        assert_eq!(chapters[1].title, "Counter-Strike 2");
        assert_eq!(chapters[1].start_ms, 180_000);
    }

    #[test]
    fn clip_ensembles_margin_threshold_and_hud_ocr_cues_distinguish_games() {
        // 1. Multi-prompt ensembles average and L2-normalize cleanly with distinct non-collapsed similarities.
        assert!(VOD_CATEGORY_ENSEMBLES.iter().all(|(_, prompts)| prompts.len() >= 3));
        let mut gta_a = vec![0.0_f32; 16];
        gta_a[0] = 0.9;
        gta_a[1] = 0.2;
        let mut gta_b = vec![0.0_f32; 16];
        gta_b[0] = 0.8;
        gta_b[2] = 0.2;
        let gta_ens = average_l2_embeddings(&[gta_a, gta_b]).expect("gta ensemble");

        let mut cs2_a = vec![0.0_f32; 16];
        cs2_a[5] = 0.9;
        let mut cs2_b = vec![0.0_f32; 16];
        cs2_b[5] = 0.85;
        cs2_b[6] = 0.1;
        let cs2_ens = average_l2_embeddings(&[cs2_a, cs2_b]).expect("cs2 ensemble");

        let mut lol_a = vec![0.0_f32; 16];
        lol_a[10] = 1.0;
        let lol_ens = average_l2_embeddings(&[lol_a]).expect("lol ensemble");

        let mut probe_gta = vec![0.0_f32; 16];
        probe_gta[0] = 1.0;
        let sim_gta = crate::ai_models::cosine_similarity(&probe_gta, &gta_ens);
        let sim_cs2 = crate::ai_models::cosine_similarity(&probe_gta, &cs2_ens);
        let sim_lol = crate::ai_models::cosine_similarity(&probe_gta, &lol_ens);
        assert!(sim_gta > 0.90 && sim_cs2 < 0.05 && sim_lol < 0.05, "expected non-collapsed similarities, got gta={sim_gta} cs2={sim_cs2} lol={sim_lol}");

        // 2. Margin threshold accepts strong winners and rejects flat/collapsed distributions.
        let strong = [("GTA V", 0.31_f32), ("Counter-Strike 2", 0.19), ("Apex Legends", 0.18)];
        let picked = select_clip_category_with_margin(&strong, 0.16, 0.020);
        assert_eq!(picked.map(|(t, _, _)| t), Some("GTA V"));

        let flat = [("Apex Legends", 0.215_f32), ("GTA V", 0.212), ("Counter-Strike 2", 0.210)];
        assert!(select_clip_category_with_margin(&flat, 0.16, 0.020).is_none(), "flat scores must fall back instead of guessing Apex Legends");

        // 3. HUD OCR / transcript keywords detect iconic game strings.
        assert_eq!(hud_text_cue_boost("Round 8 Counter-Terrorists Win").map(|(t, _)| t), Some("Counter-Strike 2"));
        assert_eq!(hud_text_cue_boost("WASTED - Los Santos Customs").map(|(t, _)| t), Some("GTA V"));
        assert_eq!(hud_text_cue_boost("Minions have spawned on Summoner's Rift").map(|(t, _)| t), Some("League of Legends"));
    }

    #[test]
    fn adaptive_sampling_and_filename_hints_split_30s_gta_and_cs2_clips() {
        // 1. Adaptive cadence tiers: <= 2m -> 3s, <= 15m -> 10s, > 15m -> 20s.
        assert!((adaptive_sample_interval_sec(30.0) - 3.0).abs() < 1e-6);
        assert!((adaptive_sample_interval_sec(600.0) - 10.0).abs() < 1e-6);
        assert!((adaptive_sample_interval_sec(3600.0) - 20.0).abs() < 1e-6);

        // 2. Mandatory per-clip start+1s and midpoint timestamps are always included.
        let spans = [(0.0, 15.0), (15.0, 30.0)];
        let pts = build_adaptive_sample_timestamps(30.0, &spans, None);
        assert!(pts.len() >= 10, "expected dense adaptive samples on 30s timeline, got {}", pts.len());
        assert!(pts.iter().any(|&t| (t - 7.5).abs() < 0.3), "missing midpoint of clip 1");
        assert!(pts.iter().any(|&t| (t - 22.5).abs() < 0.3), "missing midpoint of clip 2");

        // 3. Filename game hints boost explicit game filenames and leave generic replays neutral.
        assert_eq!(filename_game_hint("C:\\Captures\\Replay_2024_08_12.mp4"), None);
        assert_eq!(
            filename_game_hint("C:\\Captures\\Counter-Strike 2_replay_2026.mp4").map(|(g, _)| g),
            Some("Counter-Strike 2")
        );
        assert_eq!(filename_game_hint("Grand Theft Auto V_2026_01.mp4").map(|(g, _)| g), Some("GTA V"));

        // 4. End-to-end 30s multi-clip timeline: 15s generic Replay (GTA V) + 15s Counter-Strike 2_replay.
        let clips = vec![
            SampleSourceClip {
                timeline_start: 0.0,
                timeline_end: 15.0,
                source_in: 0.0,
                speed: 1.0,
                src_w: 1920,
                src_h: 1080,
                file_path: Some("C:\\Captures\\Replay_2024_08_12.mp4".into()),
                src: None,
            },
            SampleSourceClip {
                timeline_start: 15.0,
                timeline_end: 30.0,
                source_in: 0.0,
                speed: 1.0,
                src_w: 1920,
                src_h: 1080,
                file_path: Some("C:\\Captures\\Counter-Strike 2_replay_2026.mp4".into()),
                src: None,
            },
        ];
        // Transcript cue identifies clip 1 (generic Replay filename) as GTA V; clip 2 is identified by filename hint.
        let transcript = vec![(1.0, 14.0, "Driving through Los Santos in GTA 5".to_string())];
        let (chapters, _) = analyze_vod_chapters(vec![clips], 30.0, transcript, 0.0, 0.0, String::new(), None).unwrap();
        assert_eq!(chapters.len(), 2, "expected 2 distinct chapters, got {chapters:?}");
        assert_eq!(chapters[0].title, "GTA V");
        assert_eq!(chapters[0].start_ms, 0);
        assert_eq!(chapters[0].end_ms, 15_000);
        assert_eq!(chapters[1].title, "Counter-Strike 2");
        assert_eq!(chapters[1].start_ms, 15_000);
        assert_eq!(chapters[1].end_ms, 30_000);
    }

    #[test]
    fn three_clip_gta_cs2_lol_timeline_never_misclassifies_lol_as_reacting() {
        // 1. Filename hints recognize all common League of Legends capture formats.
        for name in [
            "League of Legends (TM) Client_2025.11.05.mp4",
            "LeagueClient_highlight.mp4",
            "lol_pentakill.mp4",
            "clip_lol.mp4",
            "lol ranked.mp4",
        ] {
            assert_eq!(filename_game_hint(name).map(|(g, _)| g), Some("League of Legends"), "failed for {name}");
        }

        // 2. Real-world close CLIP scores where Reacting barely edges LoL must pick League of Legends.
        let close_lol = [
            ("Reacting", 0.2811_f32),
            ("League of Legends", 0.2778),
            ("Just Chatting", 0.2745),
            ("GTA V", 0.2350),
            ("Counter-Strike 2", 0.2310),
            ("Valorant", 0.2290),
            ("Minecraft", 0.2200),
        ];
        assert_eq!(
            select_clip_category_with_margin(&close_lol, 0.16, 0.020).map(|(t, _, _)| t),
            Some("League of Legends"),
            "Reacting must not override a strong League of Legends detection on a razor-thin gap"
        );

        // True Reacting (clear lead >= 0.025 over top game) still classifies as Reacting.
        let true_reacting = [("Reacting", 0.335_f32), ("Just Chatting", 0.260), ("GTA V", 0.225), ("League of Legends", 0.220)];
        assert_eq!(
            select_clip_category_with_margin(&true_reacting, 0.16, 0.020).map(|(t, _, _)| t),
            Some("Reacting")
        );

        // 3. Expanded LoL HUD OCR / transcript keywords.
        for cue in ["Turret destroyed", "Dragon soul", "Baron Nashor", "First Blood", "Nexus"] {
            assert_eq!(hud_text_cue_boost(cue).map(|(g, _)| g), Some("League of Legends"), "missing LoL cue for {cue}");
        }

        // 4. End-to-end 3-clip timeline: GTA V (0..15s) -> Counter-Strike 2 (15..30s) -> League of Legends (30..45s).
        let clips = vec![
            SampleSourceClip {
                timeline_start: 0.0,
                timeline_end: 15.0,
                source_in: 0.0,
                speed: 1.0,
                src_w: 1920,
                src_h: 1080,
                file_path: Some("C:\\Captures\\Replay_2024.05.01-22.06.mp4".into()),
                src: None,
            },
            SampleSourceClip {
                timeline_start: 15.0,
                timeline_end: 30.0,
                source_in: 0.0,
                speed: 1.0,
                src_w: 1920,
                src_h: 1080,
                file_path: Some("C:\\Captures\\Counter-Strike 2_replay_2024.mp4".into()),
                src: None,
            },
            SampleSourceClip {
                timeline_start: 30.0,
                timeline_end: 45.0,
                source_in: 0.0,
                speed: 1.0,
                src_w: 1920,
                src_h: 1080,
                file_path: Some("C:\\Captures\\League of Legends (TM) Client_2025-11-05.mp4".into()),
                src: None,
            },
        ];
        let transcript = vec![(1.0, 14.0, "Driving around Los Santos in GTA 5".to_string())];
        let (chapters, _) = analyze_vod_chapters(vec![clips], 45.0, transcript, 0.0, 0.0, String::new(), None).unwrap();
        assert_eq!(chapters.len(), 3, "expected 3 distinct chapters, got {chapters:?}");
        assert_eq!(chapters[0].title, "GTA V");
        assert_eq!((chapters[0].start_ms, chapters[0].end_ms), (0, 15_000));
        assert_eq!(chapters[1].title, "Counter-Strike 2");
        assert_eq!((chapters[1].start_ms, chapters[1].end_ms), (15_000, 30_000));
        assert_eq!(chapters[2].title, "League of Legends");
        assert_eq!((chapters[2].start_ms, chapters[2].end_ms), (30_000, 45_000));
    }
}

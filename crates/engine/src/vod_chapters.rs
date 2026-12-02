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
/// Minimum sustained duration in seconds required to confirm a new chapter boundary on medium VODs.
pub const DEFAULT_MIN_CHAPTER_SEC: f64 = 45.0;

/// Scale minimum chapter duration dynamically with total VOD length:
/// - `<= 2 min`: `5.0s` (preserves short multi-clip timelines)
/// - `< 30 min`: `30.0s`
/// - `30 min ..= 2 hours`: `180.0s` (3 min)
/// - `> 2 hours`: `420.0s` (7 min)
pub fn adaptive_min_chapter_sec(total_duration_sec: f64) -> f64 {
    if !total_duration_sec.is_finite() || total_duration_sec <= 120.0 {
        5.0
    } else if total_duration_sec < 1_800.0 {
        30.0
    } else if total_duration_sec <= 7_200.0 {
        180.0
    } else {
        420.0
    }
}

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

// -------------------------------------------------------------------------------------------------
// Embedding-space classification + HMM / Viterbi temporal decoding
// -------------------------------------------------------------------------------------------------
//
// Each sampled frame yields CLIP cosine similarities against every category's averaged text
// embedding. Those are turned into calibrated log-posteriors with CLIP's own logit scale, combined
// with frame-derived text cues (OCR) and weaker transcript cues, and decoded jointly over time by a
// Viterbi pass over a sticky HMM whose switch probability follows the sampling interval and the
// expected chapter length. Filename and custom-game hints only (a) admit a category into the state
// set and (b) add a tiny bounded log-prior: they break exact ties but never outvote pixels.

/// The category that describes a person on camera. A corner webcam over gameplay must not turn
/// gameplay into this category, so it is also scored on the centre crop ([`fuse_webcam_scores`]).
pub const CAMERA_CATEGORY: &str = "Just Chatting";
/// CLIP's learned logit scale (`exp(4.6052) = 100`): a 0.01 cosine gap is a 1-nat log-odds gap,
/// matching how the image and text towers were trained.
pub const CLIP_LOGIT_SCALE: f32 = 100.0;
/// Sampled frames are strongly correlated in time, so each counts as half an independent observation.
const FRAME_EVIDENCE_WEIGHT: f32 = 0.5;
/// Log-evidence (nats) of a full-confidence on-screen OCR cue. OCR reads the frame itself.
const OCR_CUE_NATS: f32 = 2.5;
/// Log-evidence (nats) of a full-confidence transcript cue (speech mentions are weaker than pixels).
const TRANSCRIPT_CUE_NATS: f32 = 1.0;
/// Log-evidence (nats) of a label from a non-embedding source: Ollama vision, or a short clip's
/// filename when no frame could be decoded at all.
const FALLBACK_LABEL_NATS: f32 = 2.0;
/// Per-frame filename / custom-hint log-prior at full confidence. At [`CLIP_LOGIT_SCALE`] and
/// [`FRAME_EVIDENCE_WEIGHT`] this equals a 0.003 cosine gap: it breaks ties between categories the
/// pixels cannot separate, but any frame whose pixels prefer another category by more wins.
pub const HINT_FRAME_PRIOR_NATS: f32 = 0.15;
/// Initial-state hint prior, applied once at the first sample.
const HINT_INITIAL_PRIOR_NATS: f32 = 1.0;
/// When the camera category is within this cosine gap of the best content category on the full
/// frame, the centre crop is embedded as well so a corner webcam is told apart from a full-screen camera.
pub const CAMERA_CROP_MARGIN: f32 = 0.03;
/// Upper bound on HMM states (candidate categories) per VOD.
const MAX_HMM_STATES: usize = 16;
/// A category enters the state set once its summed posterior reaches this fraction of observed frames.
const STATE_MIN_MASS_FRACTION: f64 = 0.02;
/// Upper bound on the per-step switch probability away from clip cuts.
const MAX_SWITCH_PROB: f64 = 0.2;
/// Switch probability across an explicit clip cut on the timeline.
const CUT_SWITCH_PROB: f64 = 0.5;
/// Frames beyond this are not decoded (bounds the `frames x states` backpointer table).
const MAX_DECODE_FRAMES: usize = 200_000;

/// Per-sample evidence for the temporal decoder. No raw pixels are kept.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FrameEvidence {
    pub time_sec: f64,
    /// Raw cosine similarities of the full-frame CLIP embedding against each category.
    pub full_scores: Vec<(String, f32)>,
    /// Cosine similarities of the centre crop (webcam corners excluded), when it was embedded.
    pub center_scores: Option<Vec<(String, f32)>>,
    /// On-screen OCR cue `(category, confidence 0..=1)`.
    pub ocr_cue: Option<(String, f32)>,
    /// Transcript cue `(category, confidence 0..=1)`.
    pub transcript_cue: Option<(String, f32)>,
    /// Label from a non-embedding source (Ollama vision / short-clip filename with no frame).
    pub fallback_label: Option<String>,
    /// Filename / custom-game prior hints for the clip under this sample `(category, confidence)`.
    pub prior_hints: Vec<(String, f32)>,
}

impl FrameEvidence {
    fn has_observation(&self) -> bool {
        self.full_scores.iter().any(|(_, s)| s.is_finite()) || self.ocr_cue.is_some() || self.transcript_cue.is_some() || self.fallback_label.is_some()
    }
}

/// Combine full-frame and centre-crop CLIP scores so a corner webcam cannot claim a gameplay frame.
///
/// The camera category keeps the *lower* of its two scores: a full-screen camera fills the centre
/// crop too, while a corner webcam disappears from it. Content categories keep the *higher* score,
/// because gameplay, browsers and editors dominate the centre of the screen.
pub fn fuse_webcam_scores(full: &[(String, f32)], center: Option<&[(String, f32)]>) -> Vec<(String, f32)> {
    let Some(center) = center.filter(|c| !c.is_empty()) else {
        return full.to_vec();
    };
    full.iter()
        .map(|(title, full_score)| {
            let crop = center.iter().find(|(t, _)| t == title).map(|(_, s)| *s).filter(|s| s.is_finite());
            let fused = match crop {
                Some(c) if !full_score.is_finite() => c,
                Some(c) if title == CAMERA_CATEGORY => full_score.min(c),
                Some(c) => full_score.max(c),
                None => *full_score,
            };
            (title.clone(), fused)
        })
        .collect()
}

/// Whether the camera category is close enough to the best content category on the full frame
/// that the centre crop must be embedded to separate a corner webcam from a full-screen camera.
pub fn camera_is_competitive(full: &[(String, f32)]) -> bool {
    let Some(cam) = full.iter().find(|(t, _)| t == CAMERA_CATEGORY).map(|(_, s)| *s).filter(|s| s.is_finite()) else {
        return false;
    };
    let best_content = full
        .iter()
        .filter(|(t, s)| t != CAMERA_CATEGORY && s.is_finite())
        .map(|(_, s)| *s)
        .fold(f32::NEG_INFINITY, f32::max);
    !best_content.is_finite() || cam >= best_content - CAMERA_CROP_MARGIN
}

/// Crop the central region of an RGBA8 frame (22..78 % wide, 20..80 % high), where corner webcams,
/// chat boxes and alerts do not reach. Returns `None` for malformed or tiny buffers.
pub fn center_crop_rgba(rgba: &[u8], width: usize, height: usize) -> Option<(Vec<u8>, usize, usize)> {
    let expected = width.checked_mul(height)?.checked_mul(4)?;
    if width < 16 || height < 16 || rgba.len() < expected {
        return None;
    }
    let x0 = width.checked_mul(22)? / 100;
    let x1 = width.checked_mul(78)? / 100;
    let y0 = height.checked_mul(20)? / 100;
    let y1 = height.checked_mul(80)? / 100;
    let crop_w = x1.checked_sub(x0)?;
    let crop_h = y1.checked_sub(y0)?;
    if crop_w < 8 || crop_h < 8 {
        return None;
    }
    let row_bytes = crop_w.checked_mul(4)?;
    let mut out = Vec::with_capacity(row_bytes.checked_mul(crop_h)?);
    for y in y0..y1 {
        let start = y.checked_mul(width)?.checked_add(x0)?.checked_mul(4)?;
        out.extend_from_slice(rgba.get(start..start.checked_add(row_bytes)?)?);
    }
    Some((out, crop_w, crop_h))
}

/// Calibrated zero-shot posteriors `p(category | frame) = softmax(CLIP_LOGIT_SCALE * cosine)`,
/// in input order. Non-finite scores get probability zero; an empty or all-invalid input yields `[]`.
pub fn clip_posteriors(scores: &[(String, f32)]) -> Vec<(String, f32)> {
    let max = scores.iter().map(|(_, s)| *s).filter(|s| s.is_finite()).fold(f32::NEG_INFINITY, f32::max);
    if !max.is_finite() {
        return Vec::new();
    }
    let exps: Vec<f64> = scores
        .iter()
        .map(|(_, s)| if s.is_finite() { f64::from(CLIP_LOGIT_SCALE * (s - max)).exp() } else { 0.0 })
        .collect();
    let sum: f64 = exps.iter().sum();
    if !(sum.is_finite() && sum > 0.0) {
        return Vec::new();
    }
    scores.iter().zip(exps).map(|((t, _), e)| (t.clone(), (e / sum) as f32)).collect()
}

fn clamp_confidence(c: f32) -> f32 {
    if c.is_finite() { c.clamp(0.0, 1.0) } else { 0.0 }
}

/// Choose the HMM state set: categories whose summed posterior (plus explicit cue / label mass)
/// reaches [`STATE_MIN_MASS_FRACTION`] of observed frames, then hinted categories. Rare one-frame
/// misfires never become states. Hints alone never create states: without any observation the
/// result is empty.
fn candidate_states(evidence: &[FrameEvidence], fused: &[Vec<(String, f32)>], session_hints: &[String]) -> Vec<String> {
    let mut mass: std::collections::HashMap<&str, f64> = std::collections::HashMap::new();
    let mut observed = 0usize;
    for (ev, scores) in evidence.iter().zip(fused) {
        if !ev.has_observation() {
            continue;
        }
        observed += 1;
        // `clip_posteriors` keeps input order (or is empty), so zipping pairs each title with its posterior.
        for ((title, _), (_, p)) in scores.iter().zip(clip_posteriors(scores)) {
            *mass.entry(title.as_str()).or_insert(0.0) += f64::from(p);
        }
        for (title, conf) in ev.ocr_cue.iter().chain(ev.transcript_cue.iter()) {
            *mass.entry(title.as_str()).or_insert(0.0) += f64::from(clamp_confidence(*conf));
        }
        if let Some(label) = ev.fallback_label.as_deref() {
            *mass.entry(label).or_insert(0.0) += 1.0;
        }
    }
    if observed == 0 {
        return Vec::new();
    }
    let min_mass = (observed as f64 * STATE_MIN_MASS_FRACTION).max(1.0);
    let mut ranked: Vec<(&str, f64)> = mass.into_iter().filter(|(t, m)| !t.trim().is_empty() && *m >= min_mass).collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(b.0)));
    let mut states: Vec<String> = Vec::with_capacity(MAX_HMM_STATES);
    for (title, _) in ranked {
        if states.len() >= MAX_HMM_STATES {
            break;
        }
        states.push(title.to_string());
    }
    if states.is_empty() {
        return states;
    }
    let hinted = session_hints.iter().map(String::as_str).chain(evidence.iter().flat_map(|e| e.prior_hints.iter().map(|(t, _)| t.as_str())));
    for title in hinted {
        if states.len() >= MAX_HMM_STATES {
            break;
        }
        let trimmed = title.trim();
        if !trimmed.is_empty() && !states.iter().any(|s| s.eq_ignore_ascii_case(trimmed)) {
            states.push(trimmed.to_string());
        }
    }
    states
}

/// Fill `out` (one slot per state) with the frame's log-evidence.
fn frame_log_evidence(ev: &FrameEvidence, fused: &[(String, f32)], states: &[String], out: &mut [f32]) {
    out.fill(0.0);
    let frame_min = fused.iter().map(|(_, s)| *s).filter(|s| s.is_finite()).fold(f32::INFINITY, f32::min);
    if frame_min.is_finite() {
        // Categorical log-posterior restricted to the state set; categories the frame was not
        // scored against get the frame's weakest score.
        let logits: Vec<f32> = states
            .iter()
            .map(|st| {
                let cos = fused.iter().find(|(t, _)| t.eq_ignore_ascii_case(st)).map(|(_, s)| *s).filter(|s| s.is_finite()).unwrap_or(frame_min);
                CLIP_LOGIT_SCALE * cos
            })
            .collect();
        let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let lse = max + logits.iter().map(|l| (l - max).exp()).sum::<f32>().ln();
        for (slot, l) in out.iter_mut().zip(&logits) {
            *slot = FRAME_EVIDENCE_WEIGHT * (l - lse);
        }
    }
    let mut add = |title: &str, nats: f32| {
        if let Some(idx) = states.iter().position(|s| s.eq_ignore_ascii_case(title))
            && let Some(slot) = out.get_mut(idx)
        {
            *slot += nats;
        }
    };
    if let Some((title, conf)) = &ev.ocr_cue {
        add(title, OCR_CUE_NATS * clamp_confidence(*conf));
    }
    if let Some((title, conf)) = &ev.transcript_cue {
        add(title, TRANSCRIPT_CUE_NATS * clamp_confidence(*conf));
    }
    if let Some(label) = &ev.fallback_label {
        add(label, FALLBACK_LABEL_NATS);
    }
    for (title, conf) in &ev.prior_hints {
        add(title, HINT_FRAME_PRIOR_NATS * clamp_confidence(*conf));
    }
    for slot in out.iter_mut() {
        if !slot.is_finite() {
            *slot = 0.0;
        }
    }
}

/// Decode the most likely category per sample with a sticky HMM (Viterbi).
///
/// - Emissions: [`clip_posteriors`] over the state set from webcam-fused CLIP scores
///   ([`fuse_webcam_scores`]), plus OCR / transcript / fallback-label evidence and the bounded
///   [`HINT_FRAME_PRIOR_NATS`] filename prior.
/// - Transitions: switch probability `dt / expected_chapter_sec` (capped at [`MAX_SWITCH_PROB`]),
///   raised to [`CUT_SWITCH_PROB`] when a clip cut lies between two samples.
///
/// Returns one entry per input sample; all `None` when no sample carries any observation.
/// Runs in `O(frames x states)` time and memory.
pub fn decode_category_path(
    evidence: &[FrameEvidence],
    session_hints: &[String],
    clip_boundaries_sec: &[f64],
    expected_chapter_sec: f64,
) -> Vec<Option<String>> {
    let n = evidence.len();
    if n == 0 || n > MAX_DECODE_FRAMES {
        return vec![None; n];
    }
    let fused: Vec<Vec<(String, f32)>> = evidence.iter().map(|e| fuse_webcam_scores(&e.full_scores, e.center_scores.as_deref())).collect();
    let states = candidate_states(evidence, &fused, session_hints);
    let k = states.len();
    if k == 0 {
        return vec![None; n];
    }
    let Some(cells) = n.checked_mul(k) else {
        return vec![None; n];
    };

    let mut emis = vec![0.0_f32; cells];
    for (row, (ev, scores)) in emis.chunks_exact_mut(k).zip(evidence.iter().zip(&fused)) {
        frame_log_evidence(ev, scores, &states, row);
    }

    let mut cuts: Vec<f64> = clip_boundaries_sec.iter().copied().filter(|b| b.is_finite()).collect();
    cuts.sort_by(f64::total_cmp);
    let expected = if expected_chapter_sec.is_finite() && expected_chapter_sec >= 1.0 { expected_chapter_sec } else { 60.0 };
    let others = (k.saturating_sub(1)).max(1) as f64;
    let transition = |prev_t: f64, t: f64| -> (f64, f64) {
        let crossed_cut = prev_t.is_finite() && t.is_finite() && {
            let idx = cuts.partition_point(|&b| b <= prev_t);
            cuts.get(idx).is_some_and(|&b| b <= t)
        };
        let dt = if prev_t.is_finite() && t.is_finite() { (t - prev_t).max(0.0) } else { 0.0 };
        let p = if crossed_cut { CUT_SWITCH_PROB } else { (dt / expected).clamp(1e-6, MAX_SWITCH_PROB) };
        ((1.0 - p).ln(), (p / others).ln())
    };

    // Initial distribution: uniform plus the first clip's hint prior.
    let mut delta: Vec<f64> = vec![0.0; k];
    for (title, conf) in &evidence[0].prior_hints {
        if let Some(idx) = states.iter().position(|s| s.eq_ignore_ascii_case(title)) {
            delta[idx] += f64::from(HINT_INITIAL_PRIOR_NATS * clamp_confidence(*conf));
        }
    }
    for (d, e) in delta.iter_mut().zip(&emis[..k]) {
        *d += f64::from(*e);
    }

    // `k <= MAX_HMM_STATES (16)`, so a state index always fits in a byte.
    let mut back = vec![0_u8; cells];
    let mut next = vec![0.0_f64; k];
    for i in 1..n {
        let (ln_stay, ln_switch) = transition(evidence[i - 1].time_sec, evidence[i].time_sec);
        let mut best = 0usize;
        let mut second: Option<usize> = None;
        for j in 1..k {
            if delta[j] > delta[best] {
                second = Some(best);
                best = j;
            } else if second.is_none_or(|s| delta[j] > delta[s]) {
                second = Some(j);
            }
        }
        let row = i * k;
        for j in 0..k {
            let mut score = delta[j] + ln_stay;
            let mut arg = j;
            let from = if j == best { second } else { Some(best) };
            if k > 1
                && let Some(o) = from
                && delta[o] + ln_switch > score
            {
                score = delta[o] + ln_switch;
                arg = o;
            }
            next[j] = score + f64::from(emis[row + j]);
            back[row + j] = u8::try_from(arg).unwrap_or(0);
        }
        std::mem::swap(&mut delta, &mut next);
    }

    let mut state = (0..k).max_by(|&a, &b| delta[a].total_cmp(&delta[b]).then_with(|| b.cmp(&a))).unwrap_or(0);
    let mut path = vec![0usize; n];
    for i in (0..n).rev() {
        path[i] = state;
        if i > 0 {
            state = usize::from(back[i * k + state]).min(k - 1);
        }
    }
    vod_debug_log(&format!("viterbi_decode: frames={n} states={states:?} expected_chapter={expected:.0}s"));
    path.into_iter().map(|j| states.get(j).cloned()).collect()
}

/// Expected chapter length for the HMM switch prior: four minimum chapters, at least two minutes.
pub fn expected_chapter_sec(min_chapter_sec: f64) -> f64 {
    if min_chapter_sec.is_finite() { (min_chapter_sec * 4.0).max(120.0) } else { 120.0 }
}

/// Smooth a sequence of per-sample vision category predictions with a sliding majority-vote window.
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

/// Smooth per-sample vision predictions using a dynamic majority-vote window without bleeding across
/// explicit clip cut boundaries in `clip_boundaries_sec`.
pub fn smooth_category_predictions_with_boundaries(
    sample_times: &[f64],
    raw: &[Option<String>],
    clip_boundaries_sec: &[f64],
) -> Vec<Option<String>> {
    let n = raw.len();
    if n < 6 || sample_times.len() != n {
        return raw.to_vec();
    }
    let span_sec = (sample_times.last().copied().unwrap_or(0.0) - sample_times.first().copied().unwrap_or(0.0)).max(0.0);
    let radius = if span_sec > 7_200.0 {
        3usize
    } else if span_sec > 1_800.0 {
        2usize
    } else {
        1usize
    };
    let seg_of = |t: f64| -> usize { clip_boundaries_sec.partition_point(|&b| b <= t + 1e-4) };
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let my_seg = seg_of(sample_times[i]);
        let lo = i.saturating_sub(radius);
        let hi = (i + radius + 1).min(n);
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
/// snapping category transitions onto nearby clip cut boundaries when present and collapsing short
/// `A -> B -> A` sandwiches (`B < 5 min`) on long VODs (`> 1 hour`).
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
    let mut merged: Vec<(f64, f64, String, bool)> = Vec::new();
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
        merged.push((s, e, title, on_clip_cut));
    }

    // Absorb a tiny leading fragment into the following chapter if it wasn't an explicit clip cut.
    if merged.len() >= 2 && !merged[1].3 && (merged[0].1 - merged[0].0) < min_chapter_sec {
        let start0 = merged[0].0;
        merged.remove(0);
        merged[0].0 = start0;
    }

    // Collapse `A -> B -> A` sandwiches where `B` is shorter than 5 minutes on long VODs (> 1 hour).
    if total_duration_sec > 3_600.0 {
        let sandwich_max_sec = 300.0_f64.max(min_chapter_sec);
        let mut changed = true;
        while changed && merged.len() >= 3 {
            changed = false;
            let mut i = 1usize;
            while i + 1 < merged.len() {
                let b_dur = merged[i].1 - merged[i].0;
                let b_on_cut = merged[i].3;
                if !b_on_cut && b_dur < sandwich_max_sec && merged[i - 1].2 == merged[i + 1].2 {
                    merged[i - 1].1 = merged[i + 1].1;
                    merged.drain(i..=i + 1);
                    changed = true;
                    break;
                }
                i += 1;
            }
        }
    }

    // Final deduplication of any adjacent identical chapters.
    let mut final_chapters: Vec<(f64, f64, String)> = Vec::with_capacity(merged.len());
    for (s, e, title, _) in merged {
        if let Some(prev) = final_chapters.last_mut()
            && prev.2 == title
        {
            prev.1 = e;
        } else {
            final_chapters.push((s, e, title));
        }
    }
    final_chapters.truncate(MAX_CHAPTERS);
    final_chapters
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
        let ts = chrono::DateTime::<chrono::Utc>::from(std::time::SystemTime::now()).to_rfc3339();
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

/// Stream `224x224` RGBA8 frames from a local video clip using a single `ffmpeg` process
/// (`-vf "fps=1/<step>,scale=224:224:flags=bicubic"`, `rawvideo` `rgb24` piped to stdout).
///
/// Reuses a single `224x224` buffer so multi-hour VODs scan in seconds with constant RAM.
/// Calls `on_frame(frame_index, rgba, 224, 224)` for each frame and returns the count streamed.
#[cfg(not(target_arch = "wasm32"))]
fn stream_clip_frames_ffmpeg_rgba<F>(
    path: &str,
    start_media_sec: f64,
    media_duration_sec: f64,
    media_step_sec: f64,
    max_frames: usize,
    prog: Option<&Progress>,
    mut on_frame: F,
) -> Result<usize>
where
    F: FnMut(usize, &[u8], usize, usize) -> Result<()>,
{
    use std::process::Stdio;

    const DIM: usize = 224;
    const RGB_BYTES: usize = DIM * DIM * 3;
    const RGBA_BYTES: usize = DIM * DIM * 4;
    if path.trim().is_empty()
        || !std::path::Path::new(path).is_file()
        || !start_media_sec.is_finite()
        || !media_duration_sec.is_finite()
        || media_duration_sec <= 0.1
        || !media_step_sec.is_finite()
        || media_step_sec < 0.25
        || max_frames == 0
    {
        return Ok(0);
    }

    let vf = format!("fps=1/{media_step_sec:.4},scale={DIM}:{DIM}:flags=bicubic");
    vod_debug_log(&format!(
        "ffmpeg_stream: start media_in={start_media_sec:.3} dur={media_duration_sec:.3} vf={vf} path={path}"
    ));
    let mut cmd = std::process::Command::new("ffmpeg");
    cmd.args([
        "-v",
        "error",
        "-ss",
        &format!("{:.3}", start_media_sec.max(0.0)),
        "-t",
        &format!("{:.3}", media_duration_sec.max(0.1)),
        "-i",
        path,
        "-vf",
        &vf,
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ])
    .stdin(Stdio::null())
    .stdout(Stdio::piped())
    .stderr(Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt as _;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    let Ok(mut child) = cmd.spawn() else {
        vod_debug_log("ffmpeg_stream: failed to spawn ffmpeg");
        return Ok(0);
    };
    let Some(mut stdout) = child.stdout.take() else {
        let _ = child.kill();
        let _ = child.wait();
        return Ok(0);
    };

    let mut rgb_buf = vec![0u8; RGB_BYTES];
    let mut rgba_buf = vec![255u8; RGBA_BYTES];
    let mut count = 0usize;
    let mut cb_err: Option<EngineError> = None;

    while count < max_frames {
        if let Err(e) = check_cancelled(prog) {
            cb_err = Some(e);
            break;
        }
        if stdout.read_exact(&mut rgb_buf).is_err() {
            break;
        }
        let (rgb_px, _) = rgb_buf.as_chunks::<3>();
        let (rgba_px, _) = rgba_buf.as_chunks_mut::<4>();
        for (src, dst) in rgb_px.iter().zip(rgba_px.iter_mut()) {
            dst[0] = src[0];
            dst[1] = src[1];
            dst[2] = src[2];
            dst[3] = 255;
        }
        if let Err(e) = on_frame(count, &rgba_buf, DIM, DIM) {
            cb_err = Some(e);
            break;
        }
        count += 1;
    }

    drop(stdout);
    let _ = child.kill();
    let _ = child.wait();
    vod_debug_log(&format!("ffmpeg_stream: finished frames={count}"));
    if let Some(e) = cb_err {
        return Err(e);
    }
    Ok(count)
}

#[cfg(target_arch = "wasm32")]
fn stream_clip_frames_ffmpeg_rgba<F>(
    _path: &str,
    _start_media_sec: f64,
    _media_duration_sec: f64,
    _media_step_sec: f64,
    _max_frames: usize,
    _prog: Option<&Progress>,
    _on_frame: F,
) -> Result<usize>
where
    F: FnMut(usize, &[u8], usize, usize) -> Result<()>,
{
    Ok(0)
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

/// Configuration for the 4-step VOD segmentation pipeline (Saerens EM + Viterbi + Online Prototype Adaptation).
#[derive(Clone, Debug, PartialEq)]
pub struct SegmentVodConfig {
    pub logit_scale: f32,
    pub em_iters: usize,
    pub margin_nats: f32,
    pub proto_iters: usize,
    pub alpha: f32,
}

impl Default for SegmentVodConfig {
    fn default() -> Self {
        Self {
            logit_scale: 100.0,
            em_iters: 50,
            margin_nats: 0.4,
            proto_iters: 2,
            alpha: 2.0,
        }
    }
}

/// A contiguous VOD chapter segment returned by [`segment_vod`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VodSegment {
    pub start_frame: usize,
    pub end_frame: usize,
    pub class_idx: usize,
}

fn l2_norm_in_place(v: &mut [f32]) {
    let sq: f64 = v.iter().filter(|x| x.is_finite()).map(|&x| f64::from(x) * f64::from(x)).sum();
    let norm = sq.sqrt() as f32;
    if norm.is_finite() && norm > 1e-12 {
        for x in v.iter_mut() {
            *x = if x.is_finite() { *x / norm } else { 0.0 };
        }
    }
}

/// Compute flat `T × C` scaled cosine-similarity logits (`logit_scale * dot(img_i, proto_j)`).
pub fn cosine_logits(imgs: &[f32], protos: &[f32], t: usize, c: usize, d: usize, logit_scale: f32) -> Vec<f32> {
    if t == 0 || c == 0 || d == 0 || imgs.len() < t.saturating_mul(d) || protos.len() < c.saturating_mul(d) {
        return Vec::new();
    }
    let mut out = vec![0.0_f32; t * c];
    for i in 0..t {
        let img = &imgs[i * d..(i + 1) * d];
        for j in 0..c {
            let proto = &protos[j * d..(j + 1) * d];
            let mut dot = 0.0_f32;
            for k in 0..d {
                dot += img[k] * proto[k];
            }
            out[i * c + j] = if dot.is_finite() { dot * logit_scale } else { 0.0 };
        }
    }
    out
}

/// Row-wise numerically stable `log_softmax` over a flat `T × C` logit matrix.
pub fn log_softmax_rows(logits: &[f32], t: usize, c: usize) -> Vec<f32> {
    if t == 0 || c == 0 || logits.len() < t.saturating_mul(c) {
        return Vec::new();
    }
    let mut out = vec![0.0_f32; t * c];
    for i in 0..t {
        let mut m = f32::NEG_INFINITY;
        for a in 0..c {
            let v = logits[i * c + a];
            if v.is_finite() && v > m {
                m = v;
            }
        }
        if !m.is_finite() {
            m = 0.0;
        }
        let mut sum_exp = 0.0_f64;
        for a in 0..c {
            let v = logits[i * c + a];
            if v.is_finite() {
                sum_exp += f64::from(v - m).exp();
            }
        }
        let lse = f64::from(m) + sum_exp.max(1e-30).ln();
        for a in 0..c {
            let v = logits[i * c + a];
            out[i * c + a] = if v.is_finite() { (f64::from(v) - lse) as f32 } else { -100.0 };
        }
    }
    out
}

/// **Step 1 (Saerens Prior-Shift EM):**
/// Estimate whole-VOD class priors `π_c` via iterative EM (`em_iters = 50`) and return
/// `(surviving_class_indices, estimated_priors)` pruning classes with `π_c < min_prior`.
pub fn discover_active(logits: &[f32], t: usize, c: usize, em_iters: usize, min_prior: f32) -> (Vec<usize>, Vec<f32>) {
    if t == 0 || c == 0 || logits.len() < t.saturating_mul(c) {
        return (Vec::new(), Vec::new());
    }
    let log_q = log_softmax_rows(logits, t, c);
    let mut pi = vec![1.0_f64 / (c as f64); c];
    let mut log_pi = vec![0.0_f64; c];
    let mut next_pi = vec![0.0_f64; c];

    for _ in 0..em_iters {
        for j in 0..c {
            log_pi[j] = if pi[j] > 1e-15 { pi[j].ln() } else { -100.0 };
            next_pi[j] = 0.0;
        }
        for i in 0..t {
            let mut m = f64::NEG_INFINITY;
            for j in 0..c {
                let v = f64::from(log_q[i * c + j]) + log_pi[j];
                if v > m {
                    m = v;
                }
            }
            if !m.is_finite() {
                continue;
            }
            let mut denom = 0.0_f64;
            for j in 0..c {
                let v = f64::from(log_q[i * c + j]) + log_pi[j];
                denom += (v - m).exp();
            }
            if denom > 1e-30 {
                for j in 0..c {
                    let v = f64::from(log_q[i * c + j]) + log_pi[j];
                    next_pi[j] += (v - m).exp() / denom;
                }
            }
        }
        let inv_t = 1.0 / (t as f64);
        for j in 0..c {
            pi[j] = next_pi[j] * inv_t;
        }
    }

    let pi_f32: Vec<f32> = pi.iter().map(|&p| p as f32).collect();
    let thresh = f64::from(min_prior.max(0.0));
    let mut active: Vec<usize> = (0..c).filter(|&j| pi[j] >= thresh).collect();
    if active.is_empty()
        && let Some((best_j, _)) = pi.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1))
    {
        active.push(best_j);
    }
    (active, pi_f32)
}

/// **Viterbi Decoding (`O(T * K)`):**
/// Find the globally optimal state sequence over `log_probs` (`T × K`) with symmetric switch
/// penalty `switch_penalty` (in nats). Returns `(labels, mean_ln_p)`.
pub fn viterbi(log_probs: &[f32], t: usize, k: usize, switch_penalty: f32) -> (Vec<usize>, f32) {
    if t == 0 || k == 0 || log_probs.len() < t.saturating_mul(k) {
        return (Vec::new(), 0.0);
    }
    let mut dp = vec![0.0_f32; k];
    dp.copy_from_slice(&log_probs[0..k]);
    let mut next_dp = vec![0.0_f32; k];
    let mut backptr = vec![0usize; t * k];
    let pen = switch_penalty.max(0.0);

    for i in 1..t {
        let mut best_idx = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        let mut second_idx = 0usize;
        let mut second_val = f32::NEG_INFINITY;
        for (s, &v) in dp.iter().enumerate() {
            if v > best_val {
                second_val = best_val;
                second_idx = best_idx;
                best_val = v;
                best_idx = s;
            } else if v > second_val {
                second_val = v;
                second_idx = s;
            }
        }
        for a in 0..k {
            let stay = dp[a];
            let (sw_state, sw_val) = if best_idx != a {
                (best_idx, best_val - pen)
            } else if k > 1 {
                (second_idx, second_val - pen)
            } else {
                (a, f32::NEG_INFINITY)
            };
            let (prev_s, prev_v) = if sw_val > stay { (sw_state, sw_val) } else { (a, stay) };
            next_dp[a] = prev_v + log_probs[i * k + a];
            backptr[i * k + a] = prev_s;
        }
        std::mem::swap(&mut dp, &mut next_dp);
    }

    let mut path = vec![0usize; t];
    let mut cur = dp
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map_or(0, |(idx, _)| idx);
    path[t - 1] = cur;
    for i in (1..t).rev() {
        cur = backptr[i * k + cur];
        path[i - 1] = cur;
    }

    let sum_ln_p: f64 = (0..t).map(|i| f64::from(log_probs[i * k + path[i]])).sum();
    (path, (sum_ln_p / (t as f64)) as f32)
}

fn refine_boundaries_one_step(labels: &mut [usize], log_probs: &[f32], k: usize) {
    let t = labels.len();
    if t < 4 || k == 0 || log_probs.len() < t.saturating_mul(k) {
        return;
    }
    let mut i = 1usize;
    while i < t {
        if labels[i] != labels[i - 1] {
            let left_cls = labels[i - 1];
            let right_cls = labels[i];
            let can_left = i >= 2 && labels[i - 2] == left_cls;
            let can_right = i + 1 < t && labels[i + 1] == right_cls;
            let mut best_shift = 0i32;
            let mut best_gain = 0.0_f32;
            if can_left {
                let gain = log_probs[(i - 1) * k + right_cls] - log_probs[(i - 1) * k + left_cls];
                if gain > best_gain {
                    best_gain = gain;
                    best_shift = -1;
                }
            }
            if can_right {
                let gain = log_probs[i * k + left_cls] - log_probs[i * k + right_cls];
                if gain > best_gain {
                    best_shift = 1;
                }
            }
            if best_shift == -1 {
                labels[i - 1] = right_cls;
            } else if best_shift == 1 {
                labels[i] = left_cls;
                i += 1;
            }
        }
        i += 1;
    }
}

fn labels_to_segments(labels: &[usize], active_ids: &[usize]) -> Vec<VodSegment> {
    if labels.is_empty() || active_ids.is_empty() {
        return Vec::new();
    }
    let mut segs: Vec<VodSegment> = Vec::new();
    let mut start = 0usize;
    let mut cur = labels[0];
    for (i, &lbl) in labels.iter().enumerate().skip(1) {
        if lbl != cur {
            if let Some(&cls_idx) = active_ids.get(cur) {
                segs.push(VodSegment { start_frame: start, end_frame: i, class_idx: cls_idx });
            }
            start = i;
            cur = lbl;
        }
    }
    if let Some(&cls_idx) = active_ids.get(cur) {
        segs.push(VodSegment { start_frame: start, end_frame: labels.len(), class_idx: cls_idx });
    }
    segs
}

/// **4-Step VOD Segmentation Pipeline:**
/// 1. Saerens Prior-Shift EM (`discover_active`, 50 iters) estimates whole-VOD class priors `π_c`
///    and prunes inactive classes (`π_c < min_prior`).
/// 2. Viterbi decoding (`viterbi`) over `log_softmax` with symmetric switch penalty
///    `penalty = min_frames * margin_nats`.
/// 3. Online VOD Prototype Adaptation (`proto_iters = 2`): updates each surviving prototype via
///    `l2norm(text_active[j] + alpha * l2norm(mean(img | label == j)))` (`alpha = 2.0`), filtering
///    BOTH `protos` and `text_active` by `alive` indices whenever a class drops to 0 frames.
/// 4. Final Viterbi decoding + `±1` frame boundary refinement.
#[allow(clippy::too_many_arguments)]
pub fn segment_vod(
    img_embs: &[f32],
    text_protos: &[f32],
    class_names: &[String],
    t: usize,
    c: usize,
    d: usize,
    step_sec: f64,
    total_vod_secs: f64,
    cfg: &SegmentVodConfig,
) -> Vec<VodSegment> {
    if t == 0 || c == 0 || d == 0 || img_embs.len() < t.saturating_mul(d) || text_protos.len() < c.saturating_mul(d) {
        return Vec::new();
    }
    let min_chapter_secs = (total_vod_secs * 0.12).clamp(5.0, 300.0);
    let min_frames = (min_chapter_secs / step_sec.max(0.1)).max(1.0);
    let min_prior = (min_frames / (t as f64)).max(0.005) as f32;
    let switch_penalty = (min_frames as f32) * cfg.margin_nats;

    // Step 1: Saerens Prior-Shift EM over all C classes.
    let full_logits = cosine_logits(img_embs, text_protos, t, c, d, cfg.logit_scale);
    let (mut active_ids, priors) = discover_active(&full_logits, t, c, cfg.em_iters, min_prior);
    if active_ids.is_empty() {
        return Vec::new();
    }

    let surviving_summary: Vec<String> = active_ids
        .iter()
        .map(|&idx| {
            let name = class_names.get(idx).map_or("?", String::as_str);
            let p = priors.get(idx).copied().unwrap_or(0.0);
            format!("{name}={p:.4}")
        })
        .collect();
    vod_debug_log(&format!(
        "segment_vod_em: T={t} C={c} min_chapter={min_chapter_secs:.1}s min_frames={min_frames:.1} min_prior={min_prior:.4} penalty={switch_penalty:.2} active=[{}]",
        surviving_summary.join(", ")
    ));

    let mut k = active_ids.len();
    let mut text_active = Vec::with_capacity(k * d);
    for &idx in &active_ids {
        text_active.extend_from_slice(&text_protos[idx * d..(idx + 1) * d]);
    }
    let mut protos = text_active.clone();

    // Step 2: Initial Viterbi on active text prototypes.
    let active_logits = cosine_logits(img_embs, &protos, t, k, d, cfg.logit_scale);
    let mut log_probs = log_softmax_rows(&active_logits, t, k);
    let (mut labels, mut mean_ln_p) = viterbi(&log_probs, t, k, switch_penalty);
    let seg_count_0 = labels_to_segments(&labels, &active_ids).len();
    vod_debug_log(&format!(
        "segment_vod_iter[0]: active_k={k} segments={seg_count_0} mean_ln_p={mean_ln_p:.4}"
    ));

    // Step 3: Online VOD Prototype Adaptation (`proto_iters = 2`, `alpha = 2.0`).
    for iter in 0..cfg.proto_iters {
        let mut counts = vec![0usize; k];
        let mut mean_imgs = vec![0.0_f32; k * d];
        for i in 0..t {
            let cls = labels[i];
            if cls < k {
                counts[cls] += 1;
                let img = &img_embs[i * d..(i + 1) * d];
                let dst = &mut mean_imgs[cls * d..(cls + 1) * d];
                for q in 0..d {
                    dst[q] += img[q];
                }
            }
        }
        let alive: Vec<usize> = (0..k).filter(|&j| counts[j] > 0).collect();
        if alive.is_empty() {
            break;
        }
        // Filter BOTH `active_ids`, `text_active`, AND `protos` by `alive`.
        let new_k = alive.len();
        let mut new_active_ids = Vec::with_capacity(new_k);
        let mut new_text_active = Vec::with_capacity(new_k * d);
        let mut new_protos = Vec::with_capacity(new_k * d);
        for &old_j in &alive {
            new_active_ids.push(active_ids[old_j]);
            let txt = &text_active[old_j * d..(old_j + 1) * d];
            new_text_active.extend_from_slice(txt);

            let mut mu = mean_imgs[old_j * d..(old_j + 1) * d].to_vec();
            let inv_n = 1.0 / (counts[old_j] as f32);
            for x in &mut mu {
                *x *= inv_n;
            }
            l2_norm_in_place(&mut mu);

            let mut adapted = vec![0.0_f32; d];
            for q in 0..d {
                adapted[q] = txt[q] + cfg.alpha * mu[q];
            }
            l2_norm_in_place(&mut adapted);
            new_protos.extend_from_slice(&adapted);
        }
        active_ids = new_active_ids;
        text_active = new_text_active;
        protos = new_protos;
        k = new_k;

        let iter_logits = cosine_logits(img_embs, &protos, t, k, d, cfg.logit_scale);
        log_probs = log_softmax_rows(&iter_logits, t, k);
        let (next_labels, next_mean_ln_p) = viterbi(&log_probs, t, k, switch_penalty);
        labels = next_labels;
        mean_ln_p = next_mean_ln_p;
        let seg_count = labels_to_segments(&labels, &active_ids).len();
        vod_debug_log(&format!(
            "segment_vod_iter[{}]: active_k={k} segments={seg_count} mean_ln_p={mean_ln_p:.4}",
            iter + 1
        ));
    }

    // Step 4: ±1 frame boundary refinement and segment extraction.
    refine_boundaries_one_step(&mut labels, &log_probs, k);
    let segs = labels_to_segments(&labels, &active_ids);
    let final_summary: Vec<String> = segs
        .iter()
        .map(|s| {
            let name = class_names.get(s.class_idx).map_or("?", String::as_str);
            format!("{name}[{}..{}]", s.start_frame, s.end_frame)
        })
        .collect();
    vod_debug_log(&format!("segment_vod_final: segments={} [{}]", segs.len(), final_summary.join(", ")));
    segs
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

/// Structured options for Stream VOD Chapterizer (`ai.vodChapters`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VodChaptersArgs {
    pub split_clips: bool,
    pub split_sub_chapters: bool,
    pub sample_interval_sec: f64,
    pub min_chapter_sec: f64,
    pub min_match_sec: f64,
    pub min_react_video_sec: f64,
    pub ollama_url: String,
    pub custom_games: Vec<String>,
    #[serde(default)]
    pub compute_device: crate::ai_models::AiExecutionMode,
}

impl Default for VodChaptersArgs {
    fn default() -> Self {
        Self {
            split_clips: true,
            split_sub_chapters: false,
            sample_interval_sec: 0.0,
            min_chapter_sec: 0.0,
            min_match_sec: 90.0,
            min_react_video_sec: 45.0,
            ollama_url: String::new(),
            custom_games: Vec::new(),
            compute_device: crate::ai_models::AiExecutionMode::Auto,
        }
    }
}

/// Per-sample cue collected during VOD scanning to subdivide long gaming/reacting chapters
/// into individual matches (`Match 1`, `Match 2`) or reaction videos (`Video 1`, `Video 2`).
#[derive(Clone, Debug, PartialEq)]
pub struct SampleSubCue {
    pub time_sec: f64,
    pub is_match_boundary_cue: bool,
    pub react_title: Option<String>,
    pub visual_jump: f32,
}

const LOBBY_MENU_PROMPTS: &[&str] = &[
    "game main menu lobby matchmaking screen searching for match",
    "victory defeat match end scoreboard post-game summary screen",
    "game loading screen champion select warmup deploy screen",
];

/// Return `true` when OCR or transcript text contains a match/lobby/scoreboard boundary keyword.
pub fn is_match_boundary_text(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    if lower.trim().is_empty() {
        return false;
    }
    const CUES: &[&str] = &[
        "victory",
        "defeat",
        "match found",
        "searching for",
        "loading",
        "scoreboard",
        "round 1",
        "warmup",
        "deploy",
        "extraction",
        "match complete",
        "play again",
        "champion select",
    ];
    CUES.iter().any(|kw| lower.contains(kw))
}

/// Extract a concise video/page title from Windows WinRT OCR text on a Reacting/browser frame,
/// filtering out common browser UI chrome strings.
pub fn extract_react_video_title_from_ocr(ocr_text: &str) -> Option<String> {
    const NOISE: &[&str] = &[
        "http",
        "www.",
        ".com",
        "subscribe",
        "subscribed",
        "share",
        "download",
        "comments",
        "recommended",
        "shorts",
        "home",
        "library",
        "history",
        "sign in",
        "search",
        "skip ad",
        "up next",
        "autoplay",
        "views",
    ];
    for line in ocr_text.lines() {
        let cleaned: String = line.split_whitespace().collect::<Vec<_>>().join(" ");
        let len = cleaned.chars().count();
        if !(8..=90).contains(&len) {
            continue;
        }
        let low = cleaned.to_ascii_lowercase();
        if NOISE.iter().any(|n| low.contains(n)) {
            continue;
        }
        let alpha_cnt = cleaned.chars().filter(|c| c.is_alphabetic()).count();
        if alpha_cnt < 5 {
            continue;
        }
        let short: String = cleaned.chars().take(32).collect();
        return Some(short.trim().to_string());
    }
    None
}

/// Subdivide broad gaming and reacting chapters into numbered sub-chapters (`Match 1`, `Match 2`
/// or `Video 1`, `Video 2`) while preserving single-match or short chapters untouched.
pub fn subdivide_chapters_into_matches_and_reacts(
    chapters: Vec<ChapterMarker>,
    cues: &[SampleSubCue],
    min_match_sec: f64,
    min_react_video_sec: f64,
) -> Vec<ChapterMarker> {
    if chapters.is_empty() || cues.is_empty() {
        return chapters;
    }
    let min_match = if min_match_sec.is_finite() { min_match_sec.max(30.0) } else { 90.0 };
    let min_react = if min_react_video_sec.is_finite() { min_react_video_sec.max(20.0) } else { 45.0 };

    let mut out = Vec::with_capacity(chapters.len());
    for ch in chapters {
        let s_sec = ch.start_ms as f64 / 1000.0;
        let e_sec = ch.end_ms as f64 / 1000.0;
        let dur = e_sec - s_sec;

        if is_game_category(&ch.title) && dur >= min_match * 1.5 {
            let mut splits = Vec::new();
            let mut last_split = s_sec;
            for cue in cues {
                if cue.time_sec < s_sec + min_match || cue.time_sec > e_sec - min_match * 0.5 {
                    continue;
                }
                if cue.is_match_boundary_cue && (cue.time_sec - last_split) >= min_match {
                    splits.push(cue.time_sec);
                    last_split = cue.time_sec;
                }
            }
            if !splits.is_empty() {
                let mut bounds = Vec::with_capacity(splits.len() + 2);
                bounds.push(s_sec);
                bounds.extend(splits);
                bounds.push(e_sec);
                for (m_idx, w) in bounds.windows(2).enumerate() {
                    out.push(ChapterMarker {
                        start_ms: (w[0].max(0.0) * 1000.0).round() as u64,
                        end_ms: (w[1].max(w[0]) * 1000.0).round() as u64,
                        title: format!("{} — Match {}", ch.title, m_idx + 1),
                        color: String::new(),
                    });
                }
                continue;
            }
        } else if matches!(ch.title.as_str(), "Reacting" | "Just Chatting") && dur >= min_react * 1.5 {
            let mut splits: Vec<(f64, Option<String>)> = Vec::new();
            let mut last_split = s_sec;
            let mut first_title: Option<String> = cues
                .iter()
                .find(|c| c.time_sec >= s_sec && c.time_sec < s_sec + min_react && c.react_title.is_some())
                .and_then(|c| c.react_title.clone());
            let mut last_title = first_title.clone();

            for cue in cues {
                if cue.time_sec < s_sec + min_react || cue.time_sec > e_sec - min_react * 0.5 {
                    continue;
                }
                let title_changed = match (&cue.react_title, &last_title) {
                    (Some(cur), Some(prev)) => !cur.eq_ignore_ascii_case(prev),
                    (Some(_), None) => true,
                    _ => false,
                };
                if (title_changed || cue.visual_jump >= 0.18) && (cue.time_sec - last_split) >= min_react {
                    if first_title.is_none() && cue.react_title.is_some() {
                        first_title = None;
                    }
                    splits.push((cue.time_sec, cue.react_title.clone()));
                    last_split = cue.time_sec;
                    if cue.react_title.is_some() {
                        last_title = cue.react_title.clone();
                    }
                }
            }
            if !splits.is_empty() {
                let mut segs: Vec<(f64, f64, Option<String>)> = Vec::with_capacity(splits.len() + 1);
                let mut prev_t = s_sec;
                let mut prev_lbl = first_title;
                for (t_cut, next_lbl) in splits {
                    segs.push((prev_t, t_cut, prev_lbl));
                    prev_t = t_cut;
                    prev_lbl = next_lbl;
                }
                segs.push((prev_t, e_sec, prev_lbl));
                for (v_idx, (seg_s, seg_e, opt_title)) in segs.into_iter().enumerate() {
                    let name = match opt_title {
                        Some(t) if !t.trim().is_empty() => format!("{} — Video {} ({})", ch.title, v_idx + 1, t.trim()),
                        _ => format!("{} — Video {}", ch.title, v_idx + 1),
                    };
                    out.push(ChapterMarker {
                        start_ms: (seg_s.max(0.0) * 1000.0).round() as u64,
                        end_ms: (seg_e.max(seg_s) * 1000.0).round() as u64,
                        title: name,
                        color: String::new(),
                    });
                }
                continue;
            }
        }

        out.push(ch);
    }

    out.truncate(MAX_CHAPTERS);
    for (idx, ch) in out.iter_mut().enumerate() {
        ch.color = CHAPTER_COLORS[idx % CHAPTER_COLORS.len()].name().to_string();
    }
    out
}

/// Raw per-frame CLIP observation for the 4-step [`segment_vod`] pipeline.
#[derive(Default)]
struct ClipSampleOutcome {
    img_emb: Option<Vec<f32>>,
    is_match_boundary_cue: bool,
    react_title: Option<String>,
    used_ocr: bool,
}

struct ClipZeroShotState {
    vision_path: std::path::PathBuf,
    compute_mode: crate::ai_models::AiExecutionMode,
    text_embeds: Vec<(String, Vec<f32>)>,
    lobby_embed: Option<Vec<f32>>,
}

impl ClipZeroShotState {
    fn load(
        matcher: crate::vod_game_catalog::GameTitleMatcher,
        include_lobby: bool,
        compute_mode: crate::ai_models::AiExecutionMode,
        prog: Option<&Progress>,
    ) -> Result<Option<Self>> {
        vod_debug_log(&format!(
            "clip_load: checking ClipVision, ClipText, and CLIP BPE tokenizer on disk (compute={})",
            compute_mode.as_id()
        ));
        let Some(vision_path) = crate::ai_models::detect_model(crate::ai_models::AiModelKind::ClipVision, None) else {
            return Ok(None);
        };
        let Some(text_path) = crate::ai_models::detect_model(crate::ai_models::AiModelKind::ClipText, None) else {
            return Ok(None);
        };
        let tok_path = crate::ai_models::ensure_clip_tokenizer_downloaded(Some(&text_path));
        vod_debug_log(&format!(
            "clip_load: vision={} text={} tokenizer={} dict_titles={}",
            vision_path.display(),
            text_path.display(),
            tok_path.as_ref().map_or_else(|| "<missing>".into(), |p| p.display().to_string()),
            matcher.dictionary_title_count
        ));

        if let Some(p) = prog {
            *lock(&p.status) = format!("Warming up CLIP ({})…", compute_mode.label());
        }
        match crate::ai_models::prepare_clip_vision_session_for_mode(&vision_path, compute_mode) {
            Ok(active_ep) => {
                vod_debug_log(&format!("clip_load: vision session ready on {}", active_ep.as_id()));
            }
            Err(err) => {
                vod_debug_log(&format!("clip_load: vision warmup failed ({err})"));
                if compute_mode == crate::ai_models::AiExecutionMode::GpuDirectMl {
                    return Err(bad("ai.vodChapters", err));
                }
                return Ok(None);
            }
        }

        let mut flat_prompts: Vec<&str> = Vec::new();
        for g in &matcher.visual_games {
            for p in &g.prompts {
                flat_prompts.push(p.as_str());
            }
        }
        if include_lobby {
            flat_prompts.extend_from_slice(LOBBY_MENU_PROMPTS);
        }
        vod_debug_log(&format!(
            "clip_text_embed: running {} ensemble prompts across {} visual games on CPUExecutionProvider",
            flat_prompts.len(),
            matcher.visual_games.len(),
        ));
        let Some(all_embeds) = crate::ai_models::infer_clip_text_embeddings_onnx(&text_path, &flat_prompts) else {
            return Ok(None);
        };
        if all_embeds.len() != flat_prompts.len() || all_embeds.iter().any(|e| e.len() < 512) {
            vod_debug_log(&format!("clip_text_embed: invalid embeddings count={}", all_embeds.len()));
            return Ok(None);
        }
        let mut text_embeds = Vec::with_capacity(matcher.visual_games.len());
        let mut offset = 0usize;
        for g in &matcher.visual_games {
            if g.prompts.is_empty() {
                continue;
            }
            let slice = &all_embeds[offset..offset + g.prompts.len()];
            offset += g.prompts.len();
            let Some(avg) = average_l2_embeddings(slice) else {
                return Ok(None);
            };
            text_embeds.push((g.title.clone(), avg));
        }
        let lobby_embed = if include_lobby {
            let slice = &all_embeds[offset..offset + LOBBY_MENU_PROMPTS.len()];
            average_l2_embeddings(slice)
        } else {
            None
        };
        vod_debug_log(&format!(
            "clip_text_embed: ok categories={} dim={}",
            text_embeds.len(),
            text_embeds.first().map_or(0, |(_, e)| e.len())
        ));
        Ok(Some(Self { vision_path, compute_mode, text_embeds, lobby_embed }))
    }

    /// Embed an RGBA frame and score it against every category's text embedding.
    fn embed_and_score(&self, rgba: &[u8], w: usize, h: usize) -> Option<(Vec<f32>, Vec<(String, f32)>)> {
        let expected = w.checked_mul(h).and_then(|n| n.checked_mul(4))?;
        if w == 0 || h == 0 || rgba.len() != expected {
            vod_debug_log(&format!("clip_img_embed: skipped mismatched rgba len={} expected={expected} ({w}x{h})", rgba.len()));
            return None;
        }
        let img_emb = crate::ai_models::infer_clip_image_embedding_onnx_with_mode(&self.vision_path, rgba, w, h, self.compute_mode).ok()?;
        if img_emb.len() < 512 {
            vod_debug_log(&format!("clip_img_embed: invalid embedding len={}", img_emb.len()));
            return None;
        }
        let scores = self
            .text_embeds
            .iter()
            .map(|(title, txt_emb)| (title.clone(), crate::ai_models::cosine_similarity(&img_emb, txt_emb)))
            .collect();
        Some((img_emb, scores))
    }

    /// Flatten L2-normalized prompt-ensembled text prototypes into `(protos_flat, class_names, dim)`.
    fn flat_text_protos(&self) -> (Vec<f32>, Vec<String>, usize) {
        let Some(dim) = self.text_embeds.first().map(|(_, e)| e.len()).filter(|&d| d > 0) else {
            return (Vec::new(), Vec::new(), 0);
        };
        let mut protos = Vec::with_capacity(self.text_embeds.len() * dim);
        let mut names = Vec::with_capacity(self.text_embeds.len());
        for (title, emb) in &self.text_embeds {
            if emb.len() == dim {
                protos.extend_from_slice(emb);
                names.push(title.clone());
            }
        }
        (protos, names, dim)
    }

    /// Observe one sampled frame: L2-normalized CLIP image embedding (for whole-VOD [`segment_vod`])
    /// plus optional sub-chapter cues (`lobby_embed` / throttled OCR). Zero filename score bonuses.
    fn classify_rgba(&self, rgba: &[u8], w: usize, h: usize, transcript_hint: &str, ocr_source: Option<(&str, f64, bool)>, allow_ocr: bool) -> ClipSampleOutcome {
        let mut out = ClipSampleOutcome {
            is_match_boundary_cue: is_match_boundary_text(transcript_hint),
            ..ClipSampleOutcome::default()
        };
        let Some((img_emb, full_scores)) = self.embed_and_score(rgba, w, h) else {
            return out;
        };

        if let Some(ref lobby_emb) = self.lobby_embed {
            let lobby_sim = crate::ai_models::cosine_similarity(&img_emb, lobby_emb);
            let best_raw = full_scores.iter().map(|(_, s)| *s).fold(0.0_f32, f32::max);
            if lobby_sim > best_raw + 0.015 {
                out.is_match_boundary_cue = true;
            }
        }

        // Sub-chapter OCR (only when `split_sub_chapters` is enabled & allowed by cooldown).
        let want_sub_ocr = self.lobby_embed.is_some();
        if allow_ocr
            && want_sub_ocr
            && let Some((path, media_sec, _)) = ocr_source
        {
            out.used_ocr = true;
            if let Some(ocr_text) = try_windows_ocr_frame(path, media_sec) {
                if is_match_boundary_text(&ocr_text) {
                    out.is_match_boundary_cue = true;
                }
                out.react_title = extract_react_video_title_from_ocr(&ocr_text);
            }
        }

        out.img_emb = Some(img_emb);
        out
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

#[cfg(test)]
fn analyze_vod_chapters(
    tracks: Vec<Vec<SampleSourceClip>>,
    total_duration_sec: f64,
    transcript: Vec<(f64, f64, String)>,
    sample_interval_sec: f64,
    min_chapter_sec: f64,
    ollama_url: String,
    prog: Option<&Progress>,
) -> Result<(Vec<ChapterMarker>, bool)> {
    let args = VodChaptersArgs {
        sample_interval_sec,
        min_chapter_sec,
        ollama_url,
        ..Default::default()
    };
    analyze_vod_chapters_with_args(tracks, total_duration_sec, transcript, args, prog)
}

fn analyze_vod_chapters_with_args(
    tracks: Vec<Vec<SampleSourceClip>>,
    total_duration_sec: f64,
    transcript: Vec<(f64, f64, String)>,
    args: VodChaptersArgs,
    prog: Option<&Progress>,
) -> Result<(Vec<ChapterMarker>, bool)> {
    check_cancelled(prog)?;
    if !total_duration_sec.is_finite() || total_duration_sec <= 0.1 || tracks.iter().all(Vec::is_empty) {
        return Err(bad("ai.vodChapters", "Add a video clip to the timeline before chapterizing"));
    }

    let max_seg_dur = transcript.iter().map(|(s, e, _)| (e - s).max(0.0)).fold(0.0_f64, f64::max);
    let explicit_interval = (args.sample_interval_sec.is_finite() && args.sample_interval_sec >= 0.5).then_some(args.sample_interval_sec);
    let adaptive_min_chapter = adaptive_min_chapter_sec(total_duration_sec);
    let safe_min_chapter = if args.min_chapter_sec.is_finite() && args.min_chapter_sec >= 1.0 { args.min_chapter_sec } else { adaptive_min_chapter };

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
    let mut fallback_preds: Vec<Option<String>> = Vec::with_capacity(total_steps);
    let mut clip_img_embs: Vec<f32> = Vec::new();
    let mut clip_emb_times: Vec<f64> = Vec::with_capacity(total_steps);
    let mut clip_emb_dim: usize = 0;
    let mut sub_cues: Vec<SampleSubCue> = Vec::with_capacity(total_steps);

    // Use filename keywords strictly to ensure candidate titles exist in the evaluation catalog
    // (zero numeric per-frame score bonuses!).
    let base_matcher = crate::vod_game_catalog::GameTitleMatcher::load_default(&args.custom_games);
    let mut catalog_candidates: Vec<String> = args.custom_games.clone();
    for tr in &tracks {
        for c in tr {
            if let Some(ref path) = c.file_path {
                for title in base_matcher.filename_candidate_titles(path) {
                    if !catalog_candidates.iter().any(|g| g.eq_ignore_ascii_case(&title)) {
                        catalog_candidates.push(title);
                    }
                }
            }
        }
    }
    let matcher = if catalog_candidates.len() == args.custom_games.len() {
        base_matcher
    } else {
        crate::vod_game_catalog::GameTitleMatcher::load_default(&catalog_candidates)
    };
    let clip_state = ClipZeroShotState::load(matcher.clone(), args.split_sub_chapters, args.compute_device, prog)?;
    let use_ollama_vision = clip_state.is_none() && !args.ollama_url.trim().is_empty();
    let mut ollama_vision_hits = 0usize;
    let is_long_vod = total_duration_sec > 900.0;
    let ocr_cooldown_sec = if args.split_sub_chapters { 90.0 } else { 300.0 };
    let mut last_ocr_sec = f64::NEG_INFINITY;
    let mut ocr_probes_used = 0usize;
    let mut processed_steps = 0usize;

    let mut process_sample = |t: f64, active_clip: Option<&SampleSourceClip>, sampled_frame: Option<(&[u8], usize, usize)>| {
        let clip_file_path = active_clip.and_then(|c| c.file_path.as_deref());
        let mut sig = match sampled_frame {
            Some((rgba, fw, fh)) => classify_frame_rgba(rgba, fw, fh, t),
            None => neutral_signature(t),
        };
        let visual_jump = signatures.last().map_or(0.0, |prev| signature_l1_distance(prev, &sig));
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
        let clip_dur_sec = active_clip.map_or(0.0, |c| (c.timeline_end - c.timeline_start).max(0.0));
        let is_short_clip_for_filename = clip_dur_sec <= 900.0;
        let ocr_source = active_clip.and_then(|c| {
            let path = c.file_path.as_deref()?;
            let speed = if c.speed.is_finite() { c.speed.abs().max(0.01) } else { 1.0 };
            let source_in = if c.source_in.is_finite() { c.source_in.max(0.0) } else { 0.0 };
            let offset_in_clip = (t - c.timeline_start).max(0.0);
            let media_sec = (source_in + offset_in_clip * speed).max(0.0);
            let is_clip_start = offset_in_clip <= 1.5;
            Some((path, media_sec, is_clip_start))
        });
        let allow_ocr = if !is_long_vod {
            true
        } else {
            let is_start = ocr_source.is_some_and(|(_, _, s)| s);
            ocr_probes_used < 24 && (is_start || (t - last_ocr_sec) >= ocr_cooldown_sec)
        };
        let mut fallback_label: Option<String> = None;
        let mut is_match_cue = is_match_boundary_text(&win_snippet);
        let mut react_title = None;
        match (sampled_frame, clip_state.as_ref()) {
            (Some((rgba, fw, fh)), Some(clip)) => {
                let outcome = clip.classify_rgba(rgba, fw, fh, &win_snippet, ocr_source, allow_ocr);
                if outcome.used_ocr {
                    last_ocr_sec = t;
                    ocr_probes_used += 1;
                }
                if let Some(emb) = outcome.img_emb {
                    if clip_emb_dim == 0 {
                        clip_emb_dim = emb.len();
                    }
                    if emb.len() == clip_emb_dim {
                        clip_img_embs.extend_from_slice(&emb);
                        clip_emb_times.push(t);
                    }
                }
                is_match_cue = outcome.is_match_boundary_cue;
                react_title = outcome.react_title;
            }
            (Some((rgba, fw, fh)), None) if use_ollama_vision => {
                let hit = try_classify_frame_ollama_vision(&args.ollama_url, rgba, fw, fh);
                if hit.is_some() {
                    ollama_vision_hits += 1;
                }
                fallback_label = hit.or_else(|| {
                    is_short_clip_for_filename
                        .then(|| clip_file_path.and_then(|p| matcher.match_filename(p)).map(|(g, _)| g))
                        .flatten()
                });
            }
            _ => {
                fallback_label = is_short_clip_for_filename
                    .then(|| clip_file_path.and_then(|p| matcher.match_filename(p)))
                    .flatten()
                    .or_else(|| matcher.match_ocr_or_transcript(&win_snippet))
                    .map(|(g, _)| g);
            }
        }
        signatures.push(sig);
        sample_times.push(t);
        fallback_preds.push(fallback_label);
        sub_cues.push(SampleSubCue { time_sec: t, is_match_boundary_cue: is_match_cue, react_title, visual_jump });
        processed_steps += 1;
        if let Some(p) = prog {
            let pct = ((processed_steps as f64 / total_steps as f64) * 85.0) as u64;
            p.done.store(pct.min(85), Ordering::Relaxed);
            *lock(&p.status) = format!("Scanning VOD vision ({processed_steps}/{total_steps})…");
        }
    };

    // Group consecutive planned timestamps belonging to the same long file-backed clip so each
    // multi-minute/multi-hour clip streams through a SINGLE `ffmpeg fps=1/<step>` pipe instead of
    // spawning hundreds of per-timestamp `ffmpeg -ss` processes.
    let mut cursor = 0usize;
    while cursor < planned_times.len() {
        check_cancelled(prog)?;
        let t0 = planned_times[cursor];
        let first_clip = find_active_clip(&tracks, t0);
        let first_ptr = first_clip.map(std::ptr::from_ref);
        let mut run_end = cursor + 1;
        while run_end < planned_times.len() && find_active_clip(&tracks, planned_times[run_end]).map(std::ptr::from_ref) == first_ptr {
            run_end += 1;
        }
        let run_len = run_end - cursor;

        let mut streamed_ok = false;
        if run_len >= 4
            && let Some(clip) = first_clip
            && let Some(ref path) = clip.file_path
            && std::path::Path::new(path).is_file()
        {
            let speed = if clip.speed.is_finite() { clip.speed.abs().max(0.01) } else { 1.0 };
            let source_in = if clip.source_in.is_finite() { clip.source_in.max(0.0) } else { 0.0 };
            let span_start = planned_times[cursor];
            let span_end = clip.timeline_end.min(total_duration_sec);
            let span_dur = (span_end - span_start).max(0.1);
            let start_media_sec = (source_in + (span_start - clip.timeline_start).max(0.0) * speed).max(0.0);
            let media_dur_sec = (span_dur * speed).max(0.1);
            let media_step_sec = (step * speed).max(0.25);
            let max_frames = ((span_dur / step).ceil() as usize + 2).min(MAX_SAMPLES);
            let streamed = stream_clip_frames_ffmpeg_rgba(path, start_media_sec, media_dur_sec, media_step_sec, max_frames, prog, |frame_idx, rgba, fw, fh| {
                let t = (span_start + (frame_idx as f64) * step).min(span_end);
                process_sample(t, Some(clip), Some((rgba, fw, fh)));
                Ok(())
            })?;
            streamed_ok = streamed > 0;
        }

        if !streamed_ok {
            for &t in &planned_times[cursor..run_end] {
                check_cancelled(prog)?;
                let sampled_frame = first_clip.and_then(|c| sample_clip_rgba_at(c, t));
                process_sample(
                    t,
                    first_clip,
                    sampled_frame.as_ref().map(|(buf, fw, fh)| (buf.as_slice(), *fw, *fh)),
                );
            }
        }
        cursor = run_end;
    }

    // 4-Step VOD Segmentation Pipeline (Saerens EM + Viterbi + Online Prototype Adaptation).
    if let Some(ref clip) = clip_state
        && !clip_emb_times.is_empty()
        && clip_emb_dim > 0
    {
        let (text_protos, class_names, proto_dim) = clip.flat_text_protos();
        if proto_dim == clip_emb_dim && !class_names.is_empty() {
            let t_emb = clip_emb_times.len();
            let c_cnt = class_names.len();
            let segs = segment_vod(
                &clip_img_embs,
                &text_protos,
                &class_names,
                t_emb,
                c_cnt,
                proto_dim,
                step,
                total_duration_sec,
                &SegmentVodConfig::default(),
            );
            let mut vision_chapters: Vec<ChapterMarker> = segs
                .into_iter()
                .take(MAX_CHAPTERS)
                .enumerate()
                .filter_map(|(idx, seg)| {
                    let title = class_names.get(seg.class_idx)?.clone();
                    let raw_start = if idx == 0 {
                        0.0
                    } else {
                        let t_cur = clip_emb_times.get(seg.start_frame).copied().unwrap_or(0.0);
                        let t_prev = seg.start_frame.checked_sub(1).and_then(|p| clip_emb_times.get(p).copied()).unwrap_or(0.0);
                        clip_boundaries_sec
                            .iter()
                            .copied()
                            .find(|&b| b > t_prev + 1e-4 && b <= t_cur + 0.5)
                            .unwrap_or(t_cur)
                    };
                    let color = CHAPTER_COLORS[idx % CHAPTER_COLORS.len()];
                    Some(ChapterMarker {
                        start_ms: (raw_start.max(0.0) * 1000.0).round() as u64,
                        end_ms: (total_duration_sec.max(raw_start) * 1000.0).round() as u64,
                        title,
                        color: color.name().to_string(),
                    })
                })
                .collect();
            for i in 0..vision_chapters.len().saturating_sub(1) {
                vision_chapters[i].end_ms = vision_chapters[i + 1].start_ms;
            }
            if args.split_sub_chapters {
                vision_chapters = subdivide_chapters_into_matches_and_reacts(vision_chapters, &sub_cues, args.min_match_sec, args.min_react_video_sec);
            }
            if !vision_chapters.is_empty() {
                vod_debug_log(&format!("chapter_merge: segment_vod chapters={}", vision_chapters.len()));
                if let Some(p) = prog {
                    p.done.store(100, Ordering::Relaxed);
                }
                return Ok((vision_chapters, false));
            }
        }
    }

    vod_debug_log(&format!(
        "chapter_merge: samples={} fallback_hits={} clip_boundaries={:?}",
        sample_times.len(),
        fallback_preds.iter().filter(|p| p.is_some()).count(),
        clip_boundaries_sec
    ));
    if fallback_preds.iter().any(Option::is_some) {
        let smoothed = smooth_category_predictions_with_boundaries(&sample_times, &fallback_preds, &clip_boundaries_sec);
        let mut vision_chapters = chapters_from_vision_predictions_with_boundaries(
            &sample_times,
            &smoothed,
            total_duration_sec,
            safe_min_chapter,
            &clip_boundaries_sec,
        );
        if args.split_sub_chapters {
            vision_chapters = subdivide_chapters_into_matches_and_reacts(vision_chapters, &sub_cues, args.min_match_sec, args.min_react_video_sec);
        }
        if !vision_chapters.is_empty() {
            vod_debug_log(&format!("chapter_merge: fallback chapters={}", vision_chapters.len()));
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

    if let Some(llm_chapters) = try_detect_chapters_with_ollama(&args.ollama_url, &transcript, &visual_boundaries_ms, total_duration_ms) {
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

    let used_ollama = try_refine_titles_with_ollama(&args.ollama_url, &mut drafts);

    let mut chapters: Vec<ChapterMarker> = drafts
        .into_iter()
        .enumerate()
        .map(|(i, (s, e, _, title, _))| {
            let color = CHAPTER_COLORS[i % CHAPTER_COLORS.len()];
            ChapterMarker { start_ms: (s.max(0.0) * 1000.0).round() as u64, end_ms: (e.max(s) * 1000.0).round() as u64, title, color: color.name().to_string() }
        })
        .collect();
    if args.split_sub_chapters {
        chapters = subdivide_chapters_into_matches_and_reacts(chapters, &sub_cues, args.min_match_sec, args.min_react_video_sec);
    }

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
    let compute_device = match str_p(p, "computeDevice") {
        Some(raw) if !raw.trim().is_empty() => crate::ai_models::AiExecutionMode::from_str_param(raw)
            .ok_or_else(|| bad("ai.vodChapters", format!("Invalid computeDevice '{raw}'; expected 'auto', 'gpu', or 'cpu'")))?,
        _ => crate::ai_models::AiExecutionMode::Auto,
    };
    let args = VodChaptersArgs {
        split_clips,
        split_sub_chapters: bool_p(p, "splitSubChapters").unwrap_or(false),
        // 0.0 signals adaptive sampling cadence & adaptive min-chapter duration based on timeline length.
        sample_interval_sec: p.get("sampleIntervalSeconds").and_then(Value::as_f64).unwrap_or(0.0),
        min_chapter_sec: p.get("minChapterSeconds").and_then(Value::as_f64).unwrap_or(0.0),
        min_match_sec: p.get("minMatchSeconds").and_then(Value::as_f64).unwrap_or(90.0),
        min_react_video_sec: p.get("minReactVideoSeconds").and_then(Value::as_f64).unwrap_or(45.0),
        ollama_url: str_p(p, "ollamaUrl").unwrap_or("").to_string(),
        custom_games: crate::vod_game_catalog::parse_custom_game_hints(str_p(p, "customGames").unwrap_or("")),
        compute_device,
    };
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
        let (chapters, used_ollama) = analyze_vod_chapters_with_args(track_clips, total_dur, transcript, args, None)?;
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
        let rep = match analyze_vod_chapters_with_args(track_clips, total_dur, transcript, args, Some(&prog_bg)) {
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

/// Default output folder for batch chapter exports (`<first_source_clip_dir>/Orpheus_Chapters/`).
pub fn default_chapter_export_dir(s: &Session) -> std::path::PathBuf {
    if let Some(seq) = s.active_sequence() {
        for tr in &seq.video_tracks {
            for it in &tr.items {
                if let Some(pi) = s.project.item(it.item)
                    && let filmcraft_project::ItemKind::Media(mc) = &pi.kind
                    && let filmcraft_project::MediaRef::File { path } = &mc.media
                    && let Ok(resolved) = s.media.follow(path)
                    && let Some(parent) = std::path::Path::new(&resolved).parent()
                {
                    return parent.join("Orpheus_Chapters");
                }
            }
        }
    }
    crate::autosave::default_data_dir()
        .unwrap_or_else(std::env::temp_dir)
        .join("Orpheus_Chapters")
}

/// Clone `project` and trim `seq_id` to `[start_sec, end_sec]` shifted to `00:00:00` for per-chapter
/// Premiere / DaVinci Resolve XML export.
pub fn build_trimmed_chapter_project(
    project: &filmcraft_project::Project,
    seq_id: ItemId,
    chapter_title: &str,
    start_sec: f64,
    end_sec: f64,
) -> Option<filmcraft_project::Project> {
    if !start_sec.is_finite() || !end_sec.is_finite() || end_sec <= start_sec + 0.05 {
        return None;
    }
    let mut cloned = project.clone();
    if !chapter_title.trim().is_empty()
        && let Some(pi) = cloned.item_mut(seq_id)
    {
        pi.name = chapter_title.trim().chars().take(80).collect();
    }
    let seq = cloned.sequence_mut(seq_id)?;
    let start_t = Tick::from_seconds_f64(start_sec.max(0.0));
    let end_t = Tick::from_seconds_f64(end_sec.max(start_sec));
    let trim_track = |tr: &mut filmcraft_project::Track| {
        let mut kept = Vec::new();
        for mut it in std::mem::take(&mut tr.items) {
            let it_end = it.end();
            if it_end <= start_t || it.start >= end_t {
                continue;
            }
            let clip_s = it.start.max(start_t);
            let clip_e = it_end.min(end_t);
            if clip_e <= clip_s {
                continue;
            }
            let trim_head = Tick(clip_s.0.saturating_sub(it.start.0));
            if trim_head > Tick::ZERO {
                let speed = if it.speed.is_finite() { it.speed.abs().max(0.01) } else { 1.0 };
                let src_advance = Tick::from_seconds_f64(trim_head.seconds() * speed);
                it.source_in = Tick(it.source_in.0.saturating_add(src_advance.0));
            }
            it.start = Tick(clip_s.0.saturating_sub(start_t.0));
            it.duration = Tick(clip_e.0.saturating_sub(clip_s.0));
            kept.push(it);
        }
        tr.items = kept;
    };
    for tr in &mut seq.video_tracks {
        trim_track(tr);
    }
    for tr in &mut seq.audio_tracks {
        trim_track(tr);
    }
    seq.markers.retain_mut(|m| {
        if m.start < start_t || m.start >= end_t {
            return false;
        }
        m.start = Tick(m.start.0.saturating_sub(start_t.0));
        let max_dur = Tick(end_t.0.saturating_sub(start_t.0).saturating_sub(m.start.0));
        if m.duration > max_dur {
            m.duration = max_dur;
        }
        true
    });
    for ct in &mut seq.caption_tracks {
        ct.captions.retain_mut(|cap| {
            let cap_end = cap.end();
            if cap_end <= start_t || cap.start >= end_t {
                return false;
            }
            let cs = cap.start.max(start_t);
            let ce = cap_end.min(end_t);
            cap.start = Tick(cs.0.saturating_sub(start_t.0));
            cap.duration = Tick(ce.0.saturating_sub(cs.0));
            true
        });
    }
    Some(cloned)
}

#[cfg(not(target_arch = "wasm32"))]
fn run_ffmpeg_silent(args: &[String]) -> std::result::Result<(), String> {
    let mut cmd = std::process::Command::new("ffmpeg");
    cmd.args(args);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt as _;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    let out = cmd.output().map_err(|e| format!("ffmpeg failed to launch: {e}"))?;
    if out.status.success() {
        Ok(())
    } else {
        let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
        Err(if stderr.is_empty() { format!("ffmpeg exited with {}", out.status) } else { stderr })
    }
}

/// Export a single chapter's media segments to `out_path` via lossless FFmpeg stream copy (`-c copy`)
/// for single-clip chapters, or fast re-encode fallback when spanning multiple stitched clips.
#[cfg(not(target_arch = "wasm32"))]
pub fn export_chapter_lossless_mp4(segments: &[(String, f64, f64)], out_path: &std::path::Path) -> std::result::Result<(), String> {
    if segments.is_empty() {
        return Err("No source video media overlaps this chapter".into());
    }
    let out_str = out_path.to_string_lossy().into_owned();
    if segments.len() == 1 {
        let (ref src, s_in, s_out) = segments[0];
        let args = vec![
            "-v".into(),
            "error".into(),
            "-y".into(),
            "-ss".into(),
            format!("{:.3}", s_in.max(0.0)),
            "-to".into(),
            format!("{:.3}", s_out.max(s_in + 0.05)),
            "-i".into(),
            src.clone(),
            "-c".into(),
            "copy".into(),
            "-avoid_negative_ts".into(),
            "make_zero".into(),
            "-movflags".into(),
            "+faststart".into(),
            out_str,
        ];
        return run_ffmpeg_silent(&args);
    }

    // Multi-clip chapter: trim each segment into temp files, then try lossless concat with fast libx264 fallback.
    let tmp_dir = std::env::temp_dir().join(format!("orpheus_ch_export_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&tmp_dir);
    let mut part_paths = Vec::with_capacity(segments.len());
    let mut list_body = String::new();
    for (idx, (src, s_in, s_out)) in segments.iter().enumerate() {
        let part = tmp_dir.join(format!("part_{idx:03}.mp4"));
        let part_str = part.to_string_lossy().into_owned();
        let args = vec![
            "-v".into(),
            "error".into(),
            "-y".into(),
            "-ss".into(),
            format!("{:.3}", s_in.max(0.0)),
            "-to".into(),
            format!("{:.3}", s_out.max(*s_in + 0.05)),
            "-i".into(),
            src.clone(),
            "-c".into(),
            "copy".into(),
            "-avoid_negative_ts".into(),
            "make_zero".into(),
            part_str.clone(),
        ];
        if run_ffmpeg_silent(&args).is_ok() && part.is_file() {
            let escaped = part_str.replace('\\', "/").replace('\'', "'\\''");
            list_body.push_str(&format!("file '{escaped}'\n"));
            part_paths.push(part);
        }
    }
    let list_path = tmp_dir.join("concat.txt");
    let _ = std::fs::write(&list_path, list_body);
    let list_str = list_path.to_string_lossy().into_owned();

    let copy_args = vec![
        "-v".into(),
        "error".into(),
        "-y".into(),
        "-f".into(),
        "concat".into(),
        "-safe".into(),
        "0".into(),
        "-i".into(),
        list_str.clone(),
        "-c".into(),
        "copy".into(),
        "-movflags".into(),
        "+faststart".into(),
        out_str.clone(),
    ];
    let res = run_ffmpeg_silent(&copy_args).or_else(|_| {
        let encode_args = vec![
            "-v".into(),
            "error".into(),
            "-y".into(),
            "-f".into(),
            "concat".into(),
            "-safe".into(),
            "0".into(),
            "-i".into(),
            list_str,
            "-c:v".into(),
            "libx264".into(),
            "-preset".into(),
            "veryfast".into(),
            "-crf".into(),
            "18".into(),
            "-c:a".into(),
            "aac".into(),
            "-b:a".into(),
            "192k".into(),
            "-movflags".into(),
            "+faststart".into(),
            out_str,
        ];
        run_ffmpeg_silent(&encode_args)
    });
    for p in part_paths {
        let _ = std::fs::remove_file(p);
    }
    let _ = std::fs::remove_file(list_path);
    let _ = std::fs::remove_dir(&tmp_dir);
    res
}

#[cfg(target_arch = "wasm32")]
pub fn export_chapter_lossless_mp4(_segments: &[(String, f64, f64)], _out_path: &std::path::Path) -> std::result::Result<(), String> {
    Err("Lossless MP4 batch export is not supported in wasm32".into())
}

struct BatchExportItem {
    title: String,
    start_sec: f64,
    end_sec: f64,
    file_name: String,
    segments: Vec<(String, f64, f64)>,
}

fn collect_chapter_source_segments(s: &Session, seq: &Sequence, start_sec: f64, end_sec: f64) -> Vec<(String, f64, f64)> {
    let mut out = Vec::new();
    let Some(tr) = seq.video_tracks.iter().find(|t| t.kind == TrackKind::Video && !t.locked && !t.items.is_empty()) else {
        return out;
    };
    let mut items: Vec<&filmcraft_project::TrackItem> = tr.items.iter().filter(|it| it.enabled && it.duration > Tick::ZERO).collect();
    items.sort_by_key(|it| it.start);
    for it in items {
        let cs = it.start.seconds();
        let ce = it.end().seconds();
        if ce <= start_sec + 0.01 || cs >= end_sec - 0.01 {
            continue;
        }
        let Some(path) = s.project.item(it.item).and_then(|pi| {
            if let filmcraft_project::ItemKind::Media(mc) = &pi.kind
                && let filmcraft_project::MediaRef::File { path } = &mc.media
            {
                s.media.follow(path).ok()
            } else {
                None
            }
        }) else {
            continue;
        };
        let speed = if it.speed.is_finite() { it.speed.abs().max(0.01) } else { 1.0 };
        let ov_s = cs.max(start_sec);
        let ov_e = ce.min(end_sec);
        let src_in = it.source_in.seconds() + (ov_s - cs).max(0.0) * speed;
        let src_out = it.source_in.seconds() + (ov_e - cs).max(0.0) * speed;
        if src_out > src_in + 0.05 {
            out.push((path, src_in, src_out));
        }
    }
    out
}

fn batch_export_chapters_cmd(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "ai.vodChapters.batchExport";
    let seq_id = s.state.active_sequence.ok_or(EngineError::NoSequence)?;
    let seq = s.project.sequence(seq_id).ok_or(EngineError::NoSequence)?;
    let ranges = chapter_export_ranges(&seq.markers, seq.duration());
    if ranges.is_empty() {
        return Err(bad(cmd, "No chapter markers found on the timeline — run Stream VOD Chapterizer first"));
    }

    let mode = str_p(p, "mode").unwrap_or("mp4").trim().to_ascii_lowercase();
    let is_xml = matches!(mode.as_str(), "xml" | "premiere" | "resolve" | "nle");
    let ext = if is_xml { "xml" } else { "mp4" };
    let out_dir = match str_p(p, "outputDir").map(str::trim).filter(|d| !d.is_empty()) {
        Some(d) => std::path::PathBuf::from(d),
        None => default_chapter_export_dir(s),
    };
    std::fs::create_dir_all(&out_dir).map_err(|e| EngineError::Other(format!("Could not create output folder {}: {e}", out_dir.display())))?;

    let total = ranges.len();
    let items: Vec<BatchExportItem> = ranges
        .into_iter()
        .enumerate()
        .map(|(idx, (title, start_sec, end_sec))| {
            let file_name = chapter_export_filename(idx, total, &title, ext);
            let segments = if is_xml { Vec::new() } else { collect_chapter_source_segments(s, seq, start_sec, end_sec) };
            BatchExportItem { title, start_sec, end_sec, file_name, segments }
        })
        .collect();
    let project_snapshot = if is_xml { Some(s.project.clone()) } else { None };
    let wait = bool_p(p, "wait").unwrap_or(false);

    let id = next_job_id(s);
    let prog = Arc::new(Progress::default());
    prog.total.store(total as u64, Ordering::Relaxed);
    *lock(&prog.status) = format!("Exporting 1/{total}: {}…", items[0].file_name);
    let result: Arc<Mutex<Option<std::result::Result<Report, String>>>> = Arc::default();
    s.jobs.push(Job { id, label: "Batch Export Chapters".into(), progress: prog.clone(), result: result.clone() });

    let out_dir_bg = out_dir.clone();
    let prog_bg = prog.clone();
    let result_bg = result.clone();
    let exported_files = Arc::new(Mutex::new(Vec::<String>::new()));
    let exported_bg = exported_files.clone();

    let run = crate::export_tools::guard_job(prog_bg.clone(), result_bg.clone(), move || {
        let t0 = web_time::Instant::now();
        let mut ok_count = 0u64;
        let mut total_bytes = 0u64;
        let mut last_err: Option<String> = None;

        for (idx, item) in items.iter().enumerate() {
            if prog_bg.cancel.load(Ordering::Relaxed) {
                let msg = "Cancelled".to_string();
                *lock(&prog_bg.error) = Some(msg.clone());
                *lock(&result_bg) = Some(Err(msg));
                prog_bg.finished.store(true, Ordering::Relaxed);
                return;
            }
            *lock(&prog_bg.status) = format!("Exporting {}/{total}: {}…", idx + 1, item.file_name);
            let dest = out_dir_bg.join(&item.file_name);
            let res = if is_xml {
                if let Some(ref proj) = project_snapshot
                    && let Some(trimmed) = build_trimmed_chapter_project(proj, seq_id, &item.title, item.start_sec, item.end_sec)
                {
                    filmcraft_export::nle_export::write_premiere_xml(&trimmed, seq_id, &dest).map(|_| ()).map_err(|e| e.to_string())
                } else {
                    Err("Failed to build trimmed chapter sequence".into())
                }
            } else {
                export_chapter_lossless_mp4(&item.segments, &dest)
            };
            match res {
                Ok(()) => {
                    ok_count += 1;
                    total_bytes += std::fs::metadata(&dest).map_or(0, |m| m.len());
                    lock(&exported_bg).push(dest.to_string_lossy().into_owned());
                }
                Err(e) => {
                    last_err = Some(format!("{}: {e}", item.file_name));
                }
            }
            prog_bg.done.store((idx + 1) as u64, Ordering::Relaxed);
        }

        if ok_count == 0 {
            let msg = last_err.unwrap_or_else(|| "No chapter files could be exported".into());
            *lock(&prog_bg.error) = Some(msg.clone());
            *lock(&prog_bg.status) = msg.clone();
            *lock(&result_bg) = Some(Err(msg));
        } else {
            *lock(&prog_bg.status) = format!("Exported {ok_count}/{total} chapter file(s) to {}", out_dir_bg.display());
            *lock(&result_bg) = Some(Ok(Report { frames: ok_count, bytes: total_bytes, seconds: t0.elapsed().as_secs_f64(), ..Default::default() }));
        }
        prog_bg.finished.store(true, Ordering::Relaxed);
    });

    if wait || cfg!(target_arch = "wasm32") {
        run();
        if let Some(Err(e)) = lock(&result).clone() {
            return Err(EngineError::Other(e));
        }
        let files = lock(&exported_files).clone();
        return Ok(json!({
            "job": id,
            "outputDir": out_dir.to_string_lossy(),
            "count": files.len(),
            "files": files,
        }));
    }

    std::thread::Builder::new()
        .name(format!("orpheus-vod-export-{id}"))
        .spawn(run)
        .map_err(|e| EngineError::Other(format!("failed to start batch chapter export thread: {e}")))?;

    Ok(json!({
        "job": id,
        "outputDir": out_dir.to_string_lossy(),
        "count": total,
    }))
}

pub(crate) fn commands() -> Vec<CommandSpec> {
    vec![
        CommandSpec {
            id: "ai.vodChapters",
            label: "Stream VOD Chapterizer",
            menu: &[],
            shortcut: None,
            params: r#"{"splitClips":bool?,"splitSubChapters":bool?,"computeDevice":"auto"|"gpu"|"cpu"?,"sampleIntervalSeconds":f64?,"minChapterSeconds":f64?,"minMatchSeconds":f64?,"minReactVideoSeconds":f64?,"ollamaUrl":str?,"customGames":str?,"wait":bool?}"#,
            enabled: has_seq,
            run: vod_chapters_cmd,
            journal: false,
            named: NamedKeys::NONE,
        },
        CommandSpec {
            id: "ai.vodChapters.batchExport",
            label: "Batch Export Stream Chapters",
            menu: &[],
            shortcut: None,
            params: r#"{"outputDir":str?,"mode":"mp4"|"xml"?,"wait":bool?}"#,
            enabled: has_seq,
            run: batch_export_chapters_cmd,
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

        // 2. Saerens EM discovers the active strong class cleanly from scaled cosine logits.
        let logits_strong = [31.0_f32, 19.0, 18.0, 31.5, 19.0, 18.0, 30.8, 19.2, 18.1];
        let (active_ids, priors) = discover_active(&logits_strong, 3, 3, 50, 0.20);
        assert_eq!(active_ids, vec![0]);
        assert!(priors[0] > 0.90);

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

        // 2. Expanded LoL HUD OCR / transcript keywords.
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

    #[test]
    fn catalog_1000_titles_custom_hints_ocr_and_genre_fallback_work_cleanly() {
        use crate::vod_game_catalog::{
            GameTitleMatcher, default_game_catalog_file, ensure_games_catalog_file, load_catalog_from_path, parse_custom_game_hints,
        };

        // 1. Default catalog has 80+ visual games and 1,000+ Steam/Twitch dictionary titles,
        //    and round-trips cleanly through games_catalog.json.
        let tmp = tempfile::tempdir().unwrap();
        let cat_path = tmp.path().join("games_catalog.json");
        ensure_games_catalog_file(&cat_path).unwrap();
        assert!(cat_path.is_file());
        let loaded = load_catalog_from_path(&cat_path).expect("reload games_catalog.json");
        assert!(loaded.visual_games.len() >= 80, "expected >=80 visual games, got {}", loaded.visual_games.len());
        assert!(loaded.title_dictionary.len() >= 1000, "expected >=1000 titles, got {}", loaded.title_dictionary.len());

        // 2. Filename & OCR matching resolves 1,000+ dictionary titles & user Custom Game Hints.
        let custom = parse_custom_game_hints("Arc Raiders, Bodycam, Assetto Corsa, My Unreleased Indie");
        let matcher = GameTitleMatcher::from_catalog(default_game_catalog_file(), &custom);
        assert!(matcher.dictionary_title_count >= 1000);
        assert_eq!(matcher.match_filename("C:\\Captures\\Rust_2026.12.02-15.30.mp4").map(|(t, _)| t), Some("Rust".to_string()));
        assert_eq!(
            matcher.match_filename("C:\\Captures\\Cyberpunk 2077_2026.12.02.mp4").map(|(t, _)| t),
            Some("Cyberpunk 2077".to_string())
        );
        assert_eq!(
            matcher.match_ocr_or_transcript("PLAYING ROCKET LEAGUE - OVERTIME 0:42").map(|(t, _)| t),
            Some("Rocket League".to_string())
        );
        assert_eq!(
            matcher.match_ocr_or_transcript("CYBERPUNK 2077 - NIGHT CITY").map(|(t, _)| t),
            Some("Cyberpunk 2077".to_string())
        );
        assert_eq!(
            matcher.match_ocr_or_transcript("Welcome to My Unreleased Indie Lobby").map(|(t, _)| t),
            Some("My Unreleased Indie".to_string())
        );
        assert!(matcher.visual_games.iter().any(|g| g.title == "My Unreleased Indie"));

        // 3. Minecraft & Just Chatting carry strengthened voxel/webcam prompt ensembles, and
        //    "РП" / "RP" adds Minecraft + GTA V strictly as zero-bias catalog candidates.
        let mc = matcher.visual_games.iter().find(|g| g.title == "Minecraft").expect("Minecraft entry");
        assert!(mc.prompts.iter().any(|p| p == "a screenshot of Minecraft"));
        assert!(mc.prompts.iter().any(|p| p == "blocky voxel game screenshot"));
        let jc = matcher.visual_games.iter().find(|g| g.title == "Just Chatting").expect("Just Chatting entry");
        assert!(jc.prompts.iter().any(|p| p == "streamer webcam full screen"));
        let rp_candidates = matcher.filename_candidate_titles("19.08.2024_2 Първо ЛИГИ, после РП.mp4");
        assert!(rp_candidates.iter().any(|t| t == "League of Legends"));
        assert!(rp_candidates.iter().any(|t| t == "Minecraft"));
        assert!(rp_candidates.iter().any(|t| t == "GTA V"));
    }

    #[test]
    fn match_react_subchapters_and_batch_export_work_cleanly() {
        // 1. Sub-chapter splitting subdivides long gaming & reacting chapters into Match 1/2 and Video 1/2
        //    while leaving short/single-match top-level game chapters intact.
        let base_chapters = vec![
            chapter(0, 60_000, "GTA V"),
            chapter(60_000, 660_000, "League of Legends"), // 10 min -> 2 matches
            chapter(660_000, 960_000, "Reacting"),         // 5 min -> 2 reaction videos
        ];
        let cues = vec![
            SampleSubCue { time_sec: 30.0, is_match_boundary_cue: false, react_title: None, visual_jump: 0.02 },
            SampleSubCue { time_sec: 360.0, is_match_boundary_cue: true, react_title: None, visual_jump: 0.12 },
            SampleSubCue {
                time_sec: 670.0,
                is_match_boundary_cue: false,
                react_title: Some("GTA 6 Trailer Breakdown".into()),
                visual_jump: 0.05,
            },
            SampleSubCue {
                time_sec: 810.0,
                is_match_boundary_cue: false,
                react_title: Some("Insane CS2 Clutch".into()),
                visual_jump: 0.24,
            },
        ];
        let sub = subdivide_chapters_into_matches_and_reacts(base_chapters, &cues, 90.0, 45.0);
        assert_eq!(sub.len(), 5, "expected 5 chapters (GTA V + 2 LoL matches + 2 React videos), got {sub:?}");
        assert_eq!(sub[0].title, "GTA V");
        assert_eq!(sub[1].title, "League of Legends — Match 1");
        assert_eq!(sub[2].title, "League of Legends — Match 2");
        assert_eq!(sub[3].title, "Reacting — Video 1 (GTA 6 Trailer Breakdown)");
        assert_eq!(sub[4].title, "Reacting — Video 2 (Insane CS2 Clutch)");

        // 2. Match boundary keywords & React OCR title extraction helpers.
        assert!(is_match_boundary_text("VICTORY - Scoreboard"));
        assert!(is_match_boundary_text("Match Found - Champion Select"));
        assert!(!is_match_boundary_text("Pushing mid lane"));
        assert_eq!(
            extract_react_video_title_from_ocr("https://youtube.com\nSubscribe\nWhy CS2 Movement Changed\n120K views").as_deref(),
            Some("Why CS2 Movement Changed")
        );

        // 3. Sanitized batch export filenames.
        assert_eq!(chapter_export_filename(0, 3, "GTA V", "mp4"), "01_GTA_V.mp4");
        assert_eq!(chapter_export_filename(1, 3, "Counter-Strike 2", "mp4"), "02_Counter_Strike_2.mp4");
        assert_eq!(
            chapter_export_filename(2, 3, "League of Legends — Match 1", "mp4"),
            "03_League_of_Legends_Match_1.mp4"
        );

        // 4. Batch NLE XML export produces one valid Premiere/Resolve .xml file per chapter.
        let mut s = Session::default();
        s.execute("file.newSequence", json!({"name": "BatchXmlVod", "video": 1, "audio": 1})).unwrap();
        let seq_id = s.state.active_sequence.unwrap();
        let item_a = ItemId(s.execute("file.newBarsAndTone", json!({"seconds": 30.0})).unwrap()["item"].as_u64().unwrap());
        s.edit("Place 30s clip", |pr, _| {
            let rate = pr.sequence_mut(seq_id).unwrap().settings.frame_rate;
            let dur = Tick::from_seconds_f64(30.0);
            let v1 = pr.make_track_item(item_a, TrackKind::Video, Tick::ZERO, TimeRange::new(Tick::ZERO, dur), rate).unwrap();
            pr.sequence_mut(seq_id).unwrap().video_tracks[0].items.push(v1);
            Ok(())
        })
        .unwrap();
        apply_vod_chapters(&mut s, seq_id, false, vec![chapter(0, 15_000, "GTA V"), chapter(15_000, 30_000, "Counter-Strike 2")], false).unwrap();

        let tmp = tempfile::tempdir().unwrap();
        let xml_dir = tmp.path().join("xml_out");
        let rep = s
            .execute("ai.vodChapters.batchExport", json!({"outputDir": xml_dir.to_string_lossy(), "mode": "xml", "wait": true}))
            .unwrap();
        assert_eq!(rep["count"].as_u64(), Some(2));
        assert!(xml_dir.join("01_GTA_V.xml").is_file());
        assert!(xml_dir.join("02_Counter_Strike_2.xml").is_file());
        let xml_body = std::fs::read_to_string(xml_dir.join("01_GTA_V.xml")).unwrap();
        assert!(xml_body.contains("<xmeml") && xml_body.contains("GTA V"));

        // 5. Lossless MP4 split (`-c copy`) executes cleanly on a tiny synthetic test MP4 when ffmpeg is available.
        let src_mp4 = tmp.path().join("test_vod.mp4");
        let gen_ok = std::process::Command::new("ffmpeg")
            .args(["-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=duration=4:size=160x90:rate=25", "-c:v", "libx264", "-pix_fmt", "yuv420p"])
            .arg(&src_mp4)
            .status()
            .is_ok_and(|st| st.success());
        if gen_ok && src_mp4.is_file() {
            let mp4_out = tmp.path().join("01_GTA_V.mp4");
            export_chapter_lossless_mp4(&[(src_mp4.to_string_lossy().into_owned(), 0.0, 2.0)], &mp4_out).unwrap();
            assert!(std::fs::metadata(&mp4_out).is_ok_and(|m| m.is_file() && m.len() > 512));
        }
    }

    #[test]
    fn five_hour_vod_consolidates_alt_tabs_queues_and_sandwiches() {
        // 5-hour VOD (18,000s) sampled every 20s -> 900 samples:
        // 0..1800s     (0:00-0:30): Just Chatting
        // 1800..9000s  (0:30-2:30): League of Legends, with brief alt-tabs, 2-min queues,
        //                           and a 4-min Just Chatting sandwich inside LoL
        // 9000..13500s (2:30-3:45): Minecraft, with uncertain (`None`) frames & brief 1-min Palworld spikes
        // 13500..18000s(3:45-5:00): The Binding of Isaac, with brief 2-min Just Chatting break
        let total_sec = 18_000.0_f64;
        let step = 20.0_f64;
        let n = (total_sec / step) as usize;
        let mut times = Vec::with_capacity(n);
        let mut raw: Vec<Option<String>> = Vec::with_capacity(n);
        for i in 0..n {
            let t = i as f64 * step;
            times.push(t);
            let lbl = if t < 1_800.0 {
                Some("Just Chatting".to_string())
            } else if t < 9_000.0 {
                // Inject 40s alt-tabs, a 2-min queue, and a 4-min Just Chatting sandwich.
                if (2_400.0..2_440.0).contains(&t)
                    || (4_200.0..4_320.0).contains(&t)
                    || (6_000.0..6_240.0).contains(&t)
                {
                    Some("Just Chatting".to_string())
                } else {
                    Some("League of Legends".to_string())
                }
            } else if t < 13_500.0 {
                // Inject uncertain frames (`None`) and 60s false-positive Palworld / Fortnite spikes.
                if (10_000.0..10_060.0).contains(&t) {
                    Some("Palworld".to_string())
                } else if (11_500.0..11_540.0).contains(&t) {
                    None
                } else if (12_200.0..12_260.0).contains(&t) {
                    Some("Fortnite".to_string())
                } else {
                    Some("Minecraft".to_string())
                }
            } else if (15_600.0..15_720.0).contains(&t) {
                Some("Just Chatting".to_string())
            } else {
                Some("The Binding of Isaac".to_string())
            };
            raw.push(lbl);
        }

        assert_eq!(adaptive_min_chapter_sec(total_sec), 420.0);
        assert_eq!(adaptive_min_chapter_sec(3_600.0), 180.0);
        assert_eq!(adaptive_min_chapter_sec(900.0), 30.0);
        assert_eq!(adaptive_min_chapter_sec(60.0), 5.0);

        let smoothed = smooth_category_predictions_with_boundaries(&times, &raw, &[]);
        let chapters = chapters_from_vision_predictions_with_boundaries(
            &times,
            &smoothed,
            total_sec,
            adaptive_min_chapter_sec(total_sec),
            &[],
        );
        let titles: Vec<&str> = chapters.iter().map(|c| c.title.as_str()).collect();
        assert_eq!(
            titles,
            vec!["Just Chatting", "League of Legends", "Minecraft", "The Binding of Isaac"],
            "5-hour VOD must consolidate brief alt-tabs/queues/sandwiches into 4 clean chapters, got: {chapters:?}"
        );
    }

    #[test]
    fn strict_clip_margin_and_multilingual_filename_hints_work() {
        use crate::vod_game_catalog::{GameTitleMatcher, builtin_visual_games, strip_capture_suffixes};

        // 1. "The Binding of Isaac" is present in builtin visual games.
        let visual = builtin_visual_games();
        assert!(visual.iter().any(|g| g.title == "The Binding of Isaac"));

        // 2. Leading date prefixes & Bulgarian stream keywords map cleanly.
        assert_eq!(strip_capture_suffixes("19.08.2024_2 ЛИГИ"), "ЛИГИ");
        assert_eq!(strip_capture_suffixes("2024-08-19 МАЙНКРАФТ"), "МАЙНКРАФТ");
        assert_eq!(strip_capture_suffixes("19.08.2024_2 АЙЗАК"), "АЙЗАК");

        let matcher = GameTitleMatcher::from_catalog(crate::vod_game_catalog::default_game_catalog_file(), &[]);
        assert_eq!(matcher.match_filename("19.08.2024_2 ЛИГИ.mp4").map(|(t, _)| t).as_deref(), Some("League of Legends"));
        assert_eq!(matcher.match_filename("2024-08-19 ЛИГА.mp4").map(|(t, _)| t).as_deref(), Some("League of Legends"));
        assert_eq!(matcher.match_filename("2024-08-19 МАЙНКРАФТ.mp4").map(|(t, _)| t).as_deref(), Some("Minecraft"));
        assert_eq!(matcher.match_filename("19.08.2024_2 АЙЗАК.mp4").map(|(t, _)| t).as_deref(), Some("The Binding of Isaac"));

        // Multi-game VOD filename extracts all named candidates with zero per-frame bias.
        let multi = matcher.filename_candidate_titles("19.08.2024_2 ЛИГИ МАЙНКРАФТ АЙЗАК.mp4");
        assert!(multi.iter().any(|t| t == "League of Legends"));
        assert!(multi.iter().any(|t| t == "Minecraft"));
        assert!(multi.iter().any(|t| t == "The Binding of Isaac"));
    }

    #[test]
    fn vod_compute_device_selector_and_directml_level1_warmup_are_safe() {
        use crate::ai_models::{
            AiExecutionMode, AiModelKind, ResolvedExecutionProvider, detect_model,
            prepare_clip_vision_session_for_mode, resolve_clip_execution_provider,
        };
        use crate::subtitles::GpuAdapterInfo;

        let rx6700xt = GpuAdapterInfo {
            name: "AMD Radeon RX 6700 XT".into(),
            dedicated_vram_mb: 12_288,
            is_discrete: true,
        };
        let igpu = GpuAdapterInfo {
            name: "AMD Radeon Graphics".into(),
            dedicated_vram_mb: 512,
            is_discrete: false,
        };

        if cfg!(target_os = "windows") {
            assert_eq!(resolve_clip_execution_provider(AiExecutionMode::Auto, Some(&rx6700xt)), ResolvedExecutionProvider::DirectML);
        }
        assert_eq!(resolve_clip_execution_provider(AiExecutionMode::Auto, Some(&igpu)), ResolvedExecutionProvider::Cpu);
        assert_eq!(resolve_clip_execution_provider(AiExecutionMode::Auto, None), ResolvedExecutionProvider::Cpu);
        assert_eq!(resolve_clip_execution_provider(AiExecutionMode::GpuDirectMl, Some(&rx6700xt)), ResolvedExecutionProvider::DirectML);
        assert_eq!(resolve_clip_execution_provider(AiExecutionMode::Cpu, Some(&rx6700xt)), ResolvedExecutionProvider::Cpu);

        // Corrupt / tiny model path returns an actionable Err rather than crashing when GPU is forced.
        let tmp = tempfile::tempdir().unwrap();
        let fake_onnx = tmp.path().join("corrupt_clip_vision.onnx");
        std::fs::write(&fake_onnx, vec![0u8; 128]).unwrap();
        let forced_err = prepare_clip_vision_session_for_mode(&fake_onnx, AiExecutionMode::GpuDirectMl);
        assert!(forced_err.is_err());

        // Hostile `computeDevice` parameter is rejected cleanly before spawning any job.
        let mut s = Session::default();
        s.execute("file.newSequence", json!({"name": "ComputeParamTest", "video": 1, "audio": 1})).unwrap();
        let seq_id = s.state.active_sequence.unwrap();
        let item = ItemId(s.execute("file.newBarsAndTone", json!({"seconds": 5.0})).unwrap()["item"].as_u64().unwrap());
        s.edit("Place clip", |pr, _| {
            let rate = pr.sequence_mut(seq_id).unwrap().settings.frame_rate;
            let dur = Tick::from_seconds_f64(5.0);
            let v1 = pr.make_track_item(item, TrackKind::Video, Tick::ZERO, TimeRange::new(Tick::ZERO, dur), rate).unwrap();
            pr.sequence_mut(seq_id).unwrap().video_tracks[0].items.push(v1);
            Ok(())
        })
        .unwrap();
        assert!(s.execute("ai.vodChapters", json!({"computeDevice": "quantum"})).is_err());

        // Live hardware verification when CLIP Vision model is installed locally:
        // exercises `GraphOptimizationLevel::Level1` + dummy 224x224 warmup on DirectML + CPU.
        if let Some(vision_path) = detect_model(AiModelKind::ClipVision, None) {
            #[cfg(target_os = "windows")]
            {
                let dml_res = prepare_clip_vision_session_for_mode(&vision_path, AiExecutionMode::GpuDirectMl);
                println!("DirectML Level1 CLIP Vision warmup result: {dml_res:?}");
                if dml_res.is_ok() {
                    let dummy = vec![128u8; 224 * 224 * 4];
                    let emb_dml = crate::ai_models::infer_clip_image_embedding_onnx_with_mode(
                        &vision_path,
                        &dummy,
                        224,
                        224,
                        AiExecutionMode::GpuDirectMl,
                    )
                    .expect("DirectML CLIP Vision inference must return a valid normalized embedding");
                    assert!(emb_dml.len() >= 512 && emb_dml.iter().all(|v| v.is_finite()));
                }
            }
            let cpu_ep = prepare_clip_vision_session_for_mode(&vision_path, AiExecutionMode::Cpu)
                .expect("CPU mode warmup must succeed on installed CLIP Vision model");
            assert_eq!(cpu_ep, ResolvedExecutionProvider::Cpu);
            let dummy = vec![128u8; 224 * 224 * 4];
            let emb = crate::ai_models::infer_clip_image_embedding_onnx_with_mode(&vision_path, &dummy, 224, 224, AiExecutionMode::Cpu)
                .expect("CLIP Vision inference must return a valid normalized embedding");
            assert!(emb.len() >= 512 && emb.iter().all(|v| v.is_finite()));
        }
    }

    #[test]
    fn four_scenes_with_outliers() {
        // Synthetic 4-scene VOD (T = 400 frames at 20s = 8000s, C = 24 classes, D = 32 dims)
        // with:
        // - 4 true scenes: class 0 (0..100), class 1 (100..200), class 2 (200..300), class 3 (300..400)
        // - Systematic domain shift (low-res 360p / corner webcam offset) that Online Prototype
        //   Adaptation (`alpha = 2.0`, `proto_iters = 2`) adapts to cleanly
        // - Sporadic outlier frames pointing at class 4 (`4 * d + q`) and distractors that Saerens
        //   EM + Viterbi must prune/ignore completely!
        let d = 32usize;
        let c = 24usize;
        let t = 400usize;
        let step_sec = 20.0_f64;
        let total_vod_secs = (t as f64) * step_sec;

        let class_names: Vec<String> = (0..c)
            .map(|j| match j {
                0 => "League of Legends".into(),
                1 => "Minecraft".into(),
                2 => "Just Chatting".into(),
                3 => "The Binding of Isaac".into(),
                4 => "Palworld".into(),
                _ => format!("DistractorGame{j}"),
            })
            .collect();

        // Build deterministic L2-normalized class text prototypes (`C × D`).
        let mut text_protos = vec![0.0_f32; c * d];
        for j in 0..c {
            // Orthogonal primary basis for the first 4 scenes + distractor 4, plus slight cross-talk.
            let base = j % d;
            text_protos[j * d + base] = 1.0;
            text_protos[j * d + ((base + 7) % d)] = 0.25;
            l2_norm_in_place(&mut text_protos[j * d..(j + 1) * d]);
        }

        // Build 400 L2-normalized image embeddings (`T × D`) across 4 scenes + 1-2 frame outliers.
        let mut img_embs = vec![0.0_f32; t * d];
        for i in 0..t {
            let true_cls = i / 100; // 0, 1, 2, 3
            let is_outlier = (i % 37 == 13) || (i == 150) || (i == 151);
            let row = &mut img_embs[i * d..(i + 1) * d];
            if is_outlier {
                // Outlier frame strongly resembles distractor class 4 (`4 * d + q`).
                for q in 0..d {
                    row[q] = text_protos[4 * d + q];
                }
            } else {
                // True scene + slight shared webcam/compression direction in dim `d - 1`.
                for q in 0..d {
                    row[q] = text_protos[true_cls * d + q] * 0.85;
                }
                row[d - 1] += 0.20;
                // Deterministic micro-jitter per frame.
                row[(i * 3) % d] += 0.04;
            }
            l2_norm_in_place(row);
        }

        let segs = segment_vod(
            &img_embs,
            &text_protos,
            &class_names,
            t,
            c,
            d,
            step_sec,
            total_vod_secs,
            &SegmentVodConfig::default(),
        );
        let seg_classes: Vec<usize> = segs.iter().map(|s| s.class_idx).collect();
        assert_eq!(
            seg_classes,
            vec![0, 1, 2, 3],
            "Saerens EM + Viterbi + Prototype Adaptation must recover exact 4 scenes despite outliers, got: {segs:?}"
        );
        assert_eq!(segs[0].start_frame, 0);
        assert_eq!(segs[3].end_frame, t);
        assert!((segs[0].end_frame as isize - 100).abs() <= 2);
        assert!((segs[1].end_frame as isize - 200).abs() <= 2);
        assert!((segs[2].end_frame as isize - 300).abs() <= 2);
    }
}

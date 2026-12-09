//! Orpheus All-In-One Timeline & Video Editing Command Executor
//! (`ai.allInOne`, `ai.allInOneStatus`).
//!
//! Parses natural-language editing instructions in both English and Bulgarian (with optional
//! local Ollama planning and deterministic offline fallback) and chains real, undoable timeline
//! operations on the active sequence:
//! - Subtitles & transcription (`ai.generateSubtitles`)
//! - Native text / title overlays (`graphics.addText`)
//! - Cuts, splits, silence removal, and clip speed (`timeline.razor`, `ai.removePauses`, `clip.speedDuration`)
//! - Transitions, color grading, B&W, blur, and zoom (`timeline.addTransition`, `effects.apply`, `effects.setParam`)
//! - Audio mute, gain/volume, normalization, and AI audio enhance (`effects.apply`, `clip.audioGain`, `ai.enhanceAudio`)
//! - AI reframe, Game Stream split-screen, background removal, viral clips, smart triggers, and VOD chapters

use std::io::Read;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use filmcraft_export::{Progress, Report};
use filmcraft_project::{ClipId, ItemId};
use filmcraft_time::Tick;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::commands::{CommandSpec, NamedKeys, always, bad, bool_p, str_p, u64_p};
use crate::subtitles::next_job_id;
use crate::{EngineError, Job, Result, Session};

const MAX_ATTACHMENTS: usize = 16;
const MAX_ATTACHMENT_BYTES: u64 = 64 * 1024 * 1024;
const MAX_CUSTOM_SKILL_FILES: usize = 64;
const MAX_CUSTOM_SKILL_BYTES: u64 = 256 * 1024;

/// Deterministic, repeatable Editing Skill Recipe that configures silence-cut thresholds,
/// zoom-punch cadence, audio loudness/EQ targets, subtitle style presets, and aspect ratio / reframe rules.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EditingSkillRecipe {
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub tagline: String,
    #[serde(default)]
    pub is_custom: bool,
    #[serde(default)]
    pub source_path: Option<String>,
    #[serde(default)]
    pub remove_pauses: bool,
    #[serde(default = "default_silence_threshold_db")]
    pub silence_threshold_db: f64,
    #[serde(default = "default_min_pause_ms")]
    pub min_pause_ms: f64,
    #[serde(default = "default_pause_padding_ms")]
    pub pause_padding_ms: f64,
    #[serde(default)]
    pub zoom_punch_scale: Option<f64>,
    #[serde(default)]
    pub zoom_punch_interval_sec: Option<f64>,
    #[serde(default)]
    pub enhance_audio: bool,
    #[serde(default)]
    pub audio_normalize: bool,
    #[serde(default)]
    pub audio_target_lufs: Option<f64>,
    #[serde(default = "default_audio_peak_db")]
    pub audio_peak_db: f64,
    #[serde(default)]
    pub generate_subtitles: bool,
    #[serde(default = "default_subtitle_style")]
    pub subtitle_style: String,
    #[serde(default)]
    pub subtitle_summary: String,
    #[serde(default = "default_aspect_ratio")]
    pub aspect_ratio: String,
    #[serde(default)]
    pub auto_reframe: bool,
    #[serde(default = "default_reframe_mode")]
    pub reframe_mode: String,
    #[serde(default)]
    pub reframe_split_screen: bool,
}

fn default_silence_threshold_db() -> f64 {
    -38.0
}
fn default_min_pause_ms() -> f64 {
    400.0
}
fn default_pause_padding_ms() -> f64 {
    80.0
}
fn default_audio_peak_db() -> f64 {
    -3.0
}
fn default_subtitle_style() -> String {
    "sentences".into()
}
fn default_aspect_ratio() -> String {
    "16:9".into()
}
fn default_reframe_mode() -> String {
    "smartGameplayCenter".into()
}

impl EditingSkillRecipe {
    /// Clamp untrusted numeric fields loaded from custom `.json` / `.md` skill files.
    pub fn sanitized(mut self) -> Self {
        self.id = self.id.trim().chars().take(64).collect();
        self.name = self.name.trim().chars().take(80).collect();
        self.tagline = self.tagline.trim().chars().take(80).collect();
        self.silence_threshold_db = if self.silence_threshold_db.is_finite() { self.silence_threshold_db.clamp(-60.0, -15.0) } else { -38.0 };
        self.min_pause_ms = if self.min_pause_ms.is_finite() { self.min_pause_ms.clamp(150.0, 2000.0) } else { 400.0 };
        self.pause_padding_ms = if self.pause_padding_ms.is_finite() { self.pause_padding_ms.clamp(0.0, 1000.0) } else { 80.0 };
        self.zoom_punch_scale = self.zoom_punch_scale.filter(|v| v.is_finite() && *v > 100.0).map(|v| v.clamp(101.0, 150.0));
        self.zoom_punch_interval_sec = self.zoom_punch_interval_sec.filter(|v| v.is_finite() && *v >= 2.0).map(|v| v.clamp(2.0, 120.0));
        self.audio_target_lufs = self.audio_target_lufs.filter(|v| v.is_finite()).map(|v| v.clamp(-24.0, -6.0));
        self.audio_peak_db = if self.audio_peak_db.is_finite() { self.audio_peak_db.clamp(-12.0, 0.0) } else { -3.0 };
        if self.subtitle_style.trim().is_empty() {
            self.subtitle_style = "sentences".into();
        }
        if self.subtitle_summary.trim().is_empty() {
            self.subtitle_summary = match self.subtitle_style.to_ascii_lowercase().as_str() {
                "tiktok" | "tiktokcenterpop" | "center_pop" => "High-contrast centered kinetic".into(),
                "reels" | "reelsshort" => "Bold lower-middle gaming".into(),
                _ => "Clean lower-third subtitles".into(),
            };
        }
        if self.aspect_ratio.trim().is_empty() {
            self.aspect_ratio = if self.auto_reframe { "9:16".into() } else { "16:9".into() };
        }
        if self.reframe_mode.trim().is_empty() {
            self.reframe_mode = "smartGameplayCenter".into();
        }
        self
    }

    /// Compact human-readable guardrail strings for UI summary cards.
    pub fn guardrail_lines(&self) -> Vec<(String, String)> {
        let cut = if self.remove_pauses {
            format!("{:.0} dB · min {:.2}s", self.silence_threshold_db, self.min_pause_ms / 1000.0)
        } else {
            "Off".into()
        };
        let zoom = match (self.zoom_punch_scale, self.zoom_punch_interval_sec) {
            (Some(sc), Some(sec)) => format!("{sc:.0}% punch every {sec:.0}s"),
            (Some(sc), None) => format!("{sc:.0}% static"),
            _ => "None (0 keyframes)".into(),
        };
        let audio = match (self.enhance_audio, self.audio_target_lufs, self.audio_normalize) {
            (true, Some(lufs), true) => format!("Vocal EQ + {lufs:.0} LUFS / {:.0} dB", self.audio_peak_db),
            (true, Some(lufs), false) => format!("Vocal EQ + {lufs:.0} LUFS"),
            (true, None, true) => format!("Vocal Enhance + {:.0} dB peak", self.audio_peak_db),
            (false, _, true) => format!("{:.0} dB peak leveling", self.audio_peak_db),
            (true, None, false) => "Vocal Enhance".into(),
            (false, _, false) => "Unchanged".into(),
        };
        let captions = if self.generate_subtitles { self.subtitle_summary.clone() } else { "Off".into() };
        let aspect = if self.auto_reframe {
            let mode_lbl = match self.reframe_mode.as_str() {
                "smartGameplayCenter" => "Smart Gameplay Center",
                "speakerFaceFollow" => "Speaker / Face Follow",
                "streamSplitCamTopGameBottom" => "Stream Split 35/65",
                other => other,
            };
            format!("{} ({mode_lbl})", self.aspect_ratio)
        } else {
            format!("{} (native)", self.aspect_ratio)
        };
        vec![
            ("Cut Cadence".into(), cut),
            ("Zoom Rule".into(), zoom),
            ("Audio Target".into(), audio),
            ("Caption Style".into(), captions),
            ("Aspect Ratio".into(), aspect),
        ]
    }
}

/// Built-in deterministic Orpheus Editing Skill Recipes.
pub fn builtin_skill_recipes() -> Vec<EditingSkillRecipe> {
    vec![
        EditingSkillRecipe {
            id: "dynamic-talking-head".into(),
            name: "Dynamic Talking Head".into(),
            tagline: "Editor V1 Style".into(),
            is_custom: false,
            source_path: None,
            remove_pauses: true,
            silence_threshold_db: -38.0,
            min_pause_ms: 350.0,
            pause_padding_ms: 70.0,
            zoom_punch_scale: Some(106.0),
            zoom_punch_interval_sec: Some(7.0),
            enhance_audio: true,
            audio_normalize: true,
            audio_target_lufs: Some(-14.0),
            audio_peak_db: -3.0,
            generate_subtitles: true,
            subtitle_style: "tiktok".into(),
            subtitle_summary: "High-contrast centered kinetic".into(),
            aspect_ratio: "16:9".into(),
            auto_reframe: false,
            reframe_mode: "speakerFaceFollow".into(),
            reframe_split_screen: false,
        },
        EditingSkillRecipe {
            id: "gaming-highlight-9x16".into(),
            name: "Gaming Highlight 9:16".into(),
            tagline: "Shorts / TikTok".into(),
            is_custom: false,
            source_path: None,
            remove_pauses: true,
            silence_threshold_db: -34.0,
            min_pause_ms: 400.0,
            pause_padding_ms: 60.0,
            zoom_punch_scale: None,
            zoom_punch_interval_sec: None,
            enhance_audio: false,
            audio_normalize: true,
            audio_target_lufs: None,
            audio_peak_db: -3.0,
            generate_subtitles: true,
            subtitle_style: "reels".into(),
            subtitle_summary: "Bold gaming (safe lower-mid)".into(),
            aspect_ratio: "9:16".into(),
            auto_reframe: true,
            reframe_mode: "smartGameplayCenter".into(),
            reframe_split_screen: false,
        },
        EditingSkillRecipe {
            id: "clean-podcast".into(),
            name: "Clean Podcast / Commentary".into(),
            tagline: "Natural breath pacing".into(),
            is_custom: false,
            source_path: None,
            remove_pauses: true,
            silence_threshold_db: -40.0,
            min_pause_ms: 650.0,
            pause_padding_ms: 120.0,
            zoom_punch_scale: None,
            zoom_punch_interval_sec: None,
            enhance_audio: true,
            audio_normalize: true,
            audio_target_lufs: Some(-16.0),
            audio_peak_db: -3.0,
            generate_subtitles: true,
            subtitle_style: "sentences".into(),
            subtitle_summary: "Clean lower-third subtitles".into(),
            aspect_ratio: "16:9".into(),
            auto_reframe: false,
            reframe_mode: "speakerFaceFollow".into(),
            reframe_split_screen: false,
        },
        EditingSkillRecipe {
            id: "fast-tutorial".into(),
            name: "Fast Tutorial / Screen-Share".into(),
            tagline: "Tight pauses + 108% focus".into(),
            is_custom: false,
            source_path: None,
            remove_pauses: true,
            silence_threshold_db: -38.0,
            min_pause_ms: 400.0,
            pause_padding_ms: 80.0,
            zoom_punch_scale: Some(108.0),
            zoom_punch_interval_sec: Some(12.0),
            enhance_audio: true,
            audio_normalize: true,
            audio_target_lufs: Some(-16.0),
            audio_peak_db: -3.0,
            generate_subtitles: true,
            subtitle_style: "sentences".into(),
            subtitle_summary: "Clean readable subtitles".into(),
            aspect_ratio: "16:9".into(),
            auto_reframe: false,
            reframe_mode: "smartGameplayCenter".into(),
            reframe_split_screen: false,
        },
    ]
}

/// Default directory for user-defined `.json` and `.md` editing skill recipes (`%AppData%\Orpheus\skills\`).
pub fn skills_dir() -> Option<std::path::PathBuf> {
    crate::autosave::default_data_dir().map(|d| d.join("skills"))
}

const SKILLS_README_TEMPLATE: &str = r#"# Orpheus Custom Editing Skill Recipes

Drop `.json` or `.md` recipe files into this folder, then click **Reload Skills** in the Orpheus All-In-One panel.

## Example JSON Recipe (`my_short_form.json`)

```json
{
  "id": "my-short-form",
  "name": "My Short Form",
  "tagline": "Custom 9:16 punchy edit",
  "removePauses": true,
  "silenceThresholdDb": -36.0,
  "minPauseMs": 350.0,
  "pausePaddingMs": 70.0,
  "zoomPunchScale": 106.0,
  "zoomPunchIntervalSec": 8.0,
  "enhanceAudio": true,
  "audioNormalize": true,
  "audioTargetLufs": -14.0,
  "audioPeakDb": -3.0,
  "generateSubtitles": true,
  "subtitleStyle": "tiktok",
  "subtitleSummary": "High-contrast kinetic",
  "aspectRatio": "9:16",
  "autoReframe": true,
  "reframeMode": "smartGameplayCenter",
  "reframeSplitScreen": false
}
```

## Example Markdown Recipe (`my_vlog.md`)

```markdown
---
name: Fast Vlog Cut
tagline: Punchy 16:9 vlog
remove_pauses: true
silence_threshold_db: -37
min_pause_ms: 380
zoom_punch_scale: 105
zoom_punch_interval_sec: 9
enhance_audio: true
audio_normalize: true
audio_target_lufs: -14
audio_peak_db: -3
generate_subtitles: true
subtitle_style: sentences
aspect_ratio: 16:9
auto_reframe: false
---
```
"#;

/// Create `dir` and write an example `README.md` template if absent.
pub fn ensure_skills_dir_with_template(dir: &std::path::Path) -> std::io::Result<()> {
    std::fs::create_dir_all(dir)?;
    let readme = dir.join("README.md");
    if !readme.exists() {
        std::fs::write(readme, SKILLS_README_TEMPLATE)?;
    }
    Ok(())
}

fn parse_bool_val(v: &str) -> Option<bool> {
    match v.trim().to_ascii_lowercase().as_str() {
        "true" | "yes" | "1" | "on" => Some(true),
        "false" | "no" | "0" | "off" => Some(false),
        _ => None,
    }
}

/// Parse a custom Markdown skill recipe (YAML frontmatter `--- ... ---` or `key: value` lines).
pub fn parse_markdown_skill_recipe(stem: &str, raw: &str) -> Option<EditingSkillRecipe> {
    let mut recipe = EditingSkillRecipe {
        id: stem.to_ascii_lowercase().replace(' ', "-"),
        name: stem.replace(['_', '-'], " "),
        tagline: "Custom Markdown Skill".into(),
        is_custom: true,
        source_path: None,
        remove_pauses: false,
        silence_threshold_db: -38.0,
        min_pause_ms: 400.0,
        pause_padding_ms: 80.0,
        zoom_punch_scale: None,
        zoom_punch_interval_sec: None,
        enhance_audio: false,
        audio_normalize: false,
        audio_target_lufs: None,
        audio_peak_db: -3.0,
        generate_subtitles: false,
        subtitle_style: "sentences".into(),
        subtitle_summary: String::new(),
        aspect_ratio: "16:9".into(),
        auto_reframe: false,
        reframe_mode: "smartGameplayCenter".into(),
        reframe_split_screen: false,
    };
    let mut found_any_field = false;
    for line in raw.lines().take(200) {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed == "---" || trimmed.starts_with('#') || trimmed.starts_with("```") {
            continue;
        }
        let Some((raw_k, raw_v)) = trimmed.split_once(':') else { continue };
        let key: String = raw_k.trim().to_ascii_lowercase().chars().filter(|c| c.is_ascii_alphanumeric() || *c == '_').collect();
        let val = raw_v.trim().trim_matches('"').trim_matches('\'');
        if val.is_empty() {
            continue;
        }
        match key.as_str() {
            "id" => recipe.id = val.to_string(),
            "name" | "title" => recipe.name = val.to_string(),
            "tagline" | "description" => recipe.tagline = val.to_string(),
            "remove_pauses" | "removepauses" | "remove_silences" => {
                if let Some(b) = parse_bool_val(val) {
                    recipe.remove_pauses = b;
                }
            }
            "silence_threshold_db" | "silencethresholddb" | "threshold_db" => {
                if let Ok(v) = val.parse::<f64>() {
                    recipe.silence_threshold_db = v;
                }
            }
            "min_pause_ms" | "minpausems" => {
                if let Ok(v) = val.parse::<f64>() {
                    recipe.min_pause_ms = v;
                }
            }
            "pause_padding_ms" | "pausepaddingms" => {
                if let Ok(v) = val.parse::<f64>() {
                    recipe.pause_padding_ms = v;
                }
            }
            "zoom_punch_scale" | "zoompunchscale" | "zoom_scale" => {
                if let Ok(v) = val.parse::<f64>() {
                    recipe.zoom_punch_scale = Some(v);
                }
            }
            "zoom_punch_interval_sec" | "zoompunchintervalsec" | "zoom_interval_sec" => {
                if let Ok(v) = val.parse::<f64>() {
                    recipe.zoom_punch_interval_sec = Some(v);
                }
            }
            "enhance_audio" | "enhanceaudio" => {
                if let Some(b) = parse_bool_val(val) {
                    recipe.enhance_audio = b;
                }
            }
            "audio_normalize" | "audionormalize" => {
                if let Some(b) = parse_bool_val(val) {
                    recipe.audio_normalize = b;
                }
            }
            "audio_target_lufs" | "audiotargetlufs" | "lufs" => {
                if let Ok(v) = val.parse::<f64>() {
                    recipe.audio_target_lufs = Some(v);
                }
            }
            "audio_peak_db" | "audiopeakdb" => {
                if let Ok(v) = val.parse::<f64>() {
                    recipe.audio_peak_db = v;
                }
            }
            "generate_subtitles" | "generatesubtitles" | "subtitles" => {
                if let Some(b) = parse_bool_val(val) {
                    recipe.generate_subtitles = b;
                }
            }
            "subtitle_style" | "subtitlestyle" => recipe.subtitle_style = val.to_string(),
            "subtitle_summary" | "subtitlesummary" => recipe.subtitle_summary = val.to_string(),
            "aspect_ratio" | "aspectratio" | "aspect" => recipe.aspect_ratio = val.to_string(),
            "auto_reframe" | "autoreframe" => {
                if let Some(b) = parse_bool_val(val) {
                    recipe.auto_reframe = b;
                }
            }
            "reframe_mode" | "reframemode" => recipe.reframe_mode = val.to_string(),
            "reframe_split_screen" | "reframesplitscreen" => {
                if let Some(b) = parse_bool_val(val) {
                    recipe.reframe_split_screen = b;
                }
            }
            _ => continue,
        }
        found_any_field = true;
    }
    if !found_any_field || recipe.name.trim().is_empty() {
        return None;
    }
    Some(recipe.sanitized())
}

/// Load custom `.json` and `.md` editing skill recipes from `dir` (skipping `README.md`).
pub fn load_custom_recipes_from_dir(dir: &std::path::Path) -> Vec<EditingSkillRecipe> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut paths: Vec<std::path::PathBuf> = entries.filter_map(|e| e.ok()).map(|e| e.path()).collect();
    paths.sort();

    let mut out = Vec::new();
    for path in paths.into_iter().take(MAX_CUSTOM_SKILL_FILES) {
        let Ok(meta) = std::fs::metadata(&path) else { continue };
        if !meta.is_file() || meta.len() == 0 || meta.len() > MAX_CUSTOM_SKILL_BYTES {
            continue;
        }
        let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
        if fname.eq_ignore_ascii_case("README.md") {
            continue;
        }
        let ext = path.extension().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
        let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("custom-skill");
        let Ok(raw) = std::fs::read_to_string(&path) else { continue };
        let parsed = match ext.as_str() {
            "json" => serde_json::from_str::<EditingSkillRecipe>(&raw).ok().map(EditingSkillRecipe::sanitized),
            "md" => parse_markdown_skill_recipe(stem, &raw),
            _ => None,
        };
        if let Some(mut r) = parsed {
            if r.id.is_empty() {
                r.id = stem.to_ascii_lowercase().replace(' ', "-");
            }
            if r.name.is_empty() {
                r.name = stem.to_string();
            }
            r.is_custom = true;
            r.source_path = Some(path.to_string_lossy().into_owned());
            out.push(r);
        }
    }
    out
}

/// Load all built-in recipes plus any custom recipes in `%AppData%\Orpheus\skills\`,
/// auto-creating the skills folder and `README.md` template on first access.
pub fn load_all_skill_recipes() -> Vec<EditingSkillRecipe> {
    let mut all = builtin_skill_recipes();
    #[cfg(not(target_arch = "wasm32"))]
    if let Some(dir) = skills_dir() {
        let _ = ensure_skills_dir_with_template(&dir);
        let existing_ids: std::collections::HashSet<String> = all.iter().map(|r| r.id.clone()).collect();
        for mut custom in load_custom_recipes_from_dir(&dir) {
            if existing_ids.contains(&custom.id) {
                custom.id = format!("custom-{}", custom.id);
            }
            all.push(custom);
        }
    }
    all
}

/// Find a skill recipe by `id` among built-in and custom `%AppData%\Orpheus\skills\` recipes.
pub fn find_skill_recipe(id: &str) -> Option<EditingSkillRecipe> {
    load_all_skill_recipes().into_iter().find(|r| r.id.eq_ignore_ascii_case(id.trim()))
}

/// Structured multi-step timeline execution plan derived from a natural-language prompt
/// and/or a deterministic [`EditingSkillRecipe`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct AllInOnePlan {
    pub prompt_summary: String,
    #[serde(default)]
    pub recipe_id: Option<String>,
    #[serde(default)]
    pub recipe_name: Option<String>,
    pub run_subtitles: bool,
    pub subtitle_language: Option<String>,
    #[serde(default)]
    pub subtitle_style: Option<String>,
    pub run_text_overlay: bool,
    pub text_overlay_content: Option<String>,
    pub run_remove_pauses: bool,
    #[serde(default)]
    pub silence_threshold_db: Option<f64>,
    #[serde(default)]
    pub min_pause_ms: Option<f64>,
    #[serde(default)]
    pub pause_padding_ms: Option<f64>,
    pub run_split_at_playhead: bool,
    pub speed_percent: Option<f64>,
    pub transition_effect: Option<String>,
    pub apply_bw: bool,
    pub apply_blur: bool,
    pub apply_color_grade: bool,
    pub zoom_scale: Option<f64>,
    #[serde(default)]
    pub zoom_punch_scale: Option<f64>,
    #[serde(default)]
    pub zoom_punch_interval_sec: Option<f64>,
    pub audio_mute: bool,
    pub audio_normalize: bool,
    #[serde(default)]
    pub audio_peak_db: Option<f64>,
    #[serde(default)]
    pub audio_target_lufs: Option<f64>,
    pub audio_gain_db: Option<f64>,
    pub run_audio_enhance: bool,
    pub run_auto_reframe: bool,
    #[serde(default)]
    pub reframe_mode: Option<String>,
    pub reframe_split_screen: bool,
    pub run_bg_removal: bool,
    pub run_viral_clips: bool,
    pub run_smart_triggers: bool,
    pub run_vod_chapters: bool,
    pub used_ollama: bool,
}

/// Result summary stored on `Session` after an All-In-One job completes.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct AllInOneReport {
    pub seq: Option<ItemId>,
    pub steps_applied: Vec<String>,
    pub generated_layers: usize,
    pub attachments_imported: usize,
    pub wikimedia_fetched: usize,
    pub used_ollama: bool,
}

#[derive(Clone)]
struct PreparedAttachment {
    orig_path: String,
    bytes: Arc<[u8]>,
}

struct PreparedAllInOneOutput {
    plan: AllInOnePlan,
    attachments: Vec<PreparedAttachment>,
}

/// Snapshot of an All-In-One pipeline paused waiting for (or downloading) the offline Whisper AI model.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WhisperModelPromptState {
    pub job_id: u64,
    pub model_id: String,
    pub approx_mb: u64,
    pub requested_features: Vec<String>,
    pub downloading: bool,
    pub download_job_id: Option<u64>,
    pub download_progress: f32,
    pub download_status: String,
    pub download_error: Option<String>,
}

/// Sequential execution stage for an async multi-step Orpheus All-In-One prompt pipeline.
///
/// Guarantees that timeline-mutating background jobs (`PendingSilenceJob` -> `PendingAudioEnhanceJob`
/// -> `PendingAutoReframeJob` -> `PendingBgRemovalJob` -> `PendingSubtitle` -> `PendingVodChapterJob`
/// -> `PendingViralJob` -> `PendingSmartTriggerJob`) execute and commit to the sequence one at a
/// time in strict dependency order, preventing timestamp drift on 12-hour VODs while keeping the
/// UI thread 100% non-blocking.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum PipelineStage {
    #[default]
    Planning,
    AttachmentsAndPreCuts,
    RemovePauses,
    AudioOps,
    AutoReframe,
    BgRemoval,
    AwaitingWhisperModel,
    DownloadingWhisperModel,
    Subtitles,
    VodChapters,
    ViralClips,
    SmartTriggers,
    FinalVisualsAndText,
    Done,
}

pub struct PendingAllInOneJob {
    pub(crate) job: u64,
    pub(crate) epoch: u64,
    pub(crate) prompt: String,
    plan_ready: Arc<AtomicBool>,
    output: Arc<Mutex<Option<PreparedAllInOneOutput>>>,
    plan: Option<AllInOnePlan>,
    attachments: Vec<PreparedAttachment>,
    seq_id: Option<ItemId>,
    stage: PipelineStage,
    waiting_on_job: Option<u64>,
    waiting_step_success: Option<String>,
    waiting_step_fail_prefix: Option<String>,
    preferred_whisper_model: Option<String>,
    resolved_whisper_model: Option<String>,
    models_dir_override: Option<std::path::PathBuf>,
    resume_stage: Option<PipelineStage>,
    skip_speech_ai: bool,
    user_requested_whisper_download: bool,
    whisper_download_model: String,
    whisper_download_error: Option<String>,
    steps_applied: Vec<String>,
    attachments_imported: usize,
    started_at: web_time::Instant,
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

fn contains_any(haystack: &str, needles: &[&str]) -> bool {
    needles.iter().any(|n| haystack.contains(n))
}

fn extract_quoted_text(prompt: &str) -> Option<String> {
    const PAIRS: [(char, char); 4] = [('"', '"'), ('\'', '\''), ('„', '“'), ('«', '»')];
    for (open, close) in PAIRS {
        if let Some(start) = prompt.find(open) {
            let rest = &prompt[start + open.len_utf8()..];
            if let Some(end) = rest.find(close) {
                let candidate = rest[..end].trim();
                if !candidate.is_empty() {
                    return Some(candidate.chars().take(120).collect());
                }
            }
        }
    }
    None
}

fn extract_overlay_text(prompt: &str) -> String {
    if let Some(quoted) = extract_quoted_text(prompt) {
        return quoted;
    }
    let lower = prompt.to_lowercase();
    for kw in ["заглавие", "надпис", "текст", "title", "headline", "text", "intro", "outro"] {
        if let Some(byte_pos) = lower.find(kw) {
            // Map byte offset safely via char count fallback if lengths differ, or slice if valid char boundary.
            let after_kw = if prompt.is_char_boundary(byte_pos + kw.len()) { &prompt[byte_pos + kw.len()..] } else { "" };
            let trimmed = after_kw.trim_start_matches(|c: char| c == ':' || c == '-' || c.is_whitespace());
            let mut cut = trimmed;
            for sep in [" и ", " and ", ",", ".", ";"] {
                if let Some(idx) = cut.to_lowercase().find(sep)
                    && cut.is_char_boundary(idx)
                {
                    cut = &cut[..idx];
                }
            }
            let cleaned = cut.trim();
            if !cleaned.is_empty() && cleaned.chars().count() <= 80 {
                return cleaned.to_string();
            }
        }
    }
    "Title".to_string()
}

fn detect_subtitle_language(lower: &str) -> Option<String> {
    if contains_any(lower, &["български", "bulgarian"]) {
        Some("bg".to_string())
    } else if contains_any(lower, &["английски", "english"]) {
        Some("en".to_string())
    } else if contains_any(lower, &["немски", "german"]) {
        Some("de".to_string())
    } else if contains_any(lower, &["френски", "french"]) {
        Some("fr".to_string())
    } else if contains_any(lower, &["испански", "spanish"]) {
        Some("es".to_string())
    } else {
        None
    }
}

fn parse_speed_percent(lower: &str) -> Option<f64> {
    for token in lower.split_whitespace() {
        let clean = token.trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != '.' && c != '%');
        if let Some(pct_str) = clean.strip_suffix('%')
            && let Ok(pct) = pct_str.parse::<f64>()
            && pct.is_finite()
            && (10.0..=1000.0).contains(&pct)
        {
            return Some(pct);
        }
        if let Some(mult_str) = clean.strip_suffix('x')
            && let Ok(mult) = mult_str.parse::<f64>()
            && mult.is_finite()
            && (0.1..=10.0).contains(&mult)
        {
            return Some(mult * 100.0);
        }
    }
    if contains_any(lower, &["ускори", "по-бързо", "faster", "speed up"]) {
        Some(150.0)
    } else if contains_any(lower, &["забави", "по-бавно", "slower", "slow down", "slow motion"]) {
        Some(50.0)
    } else if contains_any(lower, &["скорост", "speed"]) {
        Some(150.0)
    } else {
        None
    }
}

/// Deterministic offline English + Bulgarian natural-language prompt planner.
pub fn plan_from_prompt(prompt: &str, _attachment_count: usize) -> AllInOnePlan {
    let trimmed = prompt.trim();
    let lower = trimmed.to_lowercase();

    let run_subtitles = contains_any(&lower, &["субтитри", "captions", "subtitles", "subtitle", "transcribe", "транскрибирай"])
        || (lower.contains("надписи") && !contains_any(&lower, &["заглавие", "текст", "title"]));
    let subtitle_language = if run_subtitles { detect_subtitle_language(&lower) } else { None };

    let run_text_overlay = contains_any(&lower, &["текст", "заглавие", "интро", "аутро", "title", "text", "intro", "outro", "lower third", "headline"])
        || (lower.contains("надпис") && !lower.contains("надписи"));
    let text_overlay_content = if run_text_overlay { Some(extract_overlay_text(trimmed)) } else { None };

    let run_remove_pauses =
        contains_any(&lower, &["silence", "silences", "pause", "pauses", "dead air", "паузи", "паузите", "тишина", "тишината", "празни места"]);
    let wants_vertical =
        contains_any(&lower, &["9:16", "vertical", "tiktok", "reels", "shorts", "шортс", "reframe", "вертикално", "вертикален", "тикток", "рийлс"]);
    let mentions_facecam = contains_any(&lower, &["фейскам", "facecam", "face cam", "webcam", "камера", "game stream", "стрийм"]);
    let explicit_split_screen = contains_any(&lower, &["split screen", "split-screen", "gaming split", "game stream"]);
    let reframe_split_screen = explicit_split_screen || (wants_vertical && mentions_facecam);
    let run_auto_reframe = reframe_split_screen || wants_vertical;
    let run_bg_removal = contains_any(&lower, &["remove background", "transparent", "green screen", "премахни фон"]);
    let run_viral_clips = contains_any(&lower, &["viral", "highlight", "вайръл", "акценти", "най-добри моменти"]);
    let run_smart_triggers = contains_any(&lower, &["smart trigger", "auto b-roll", "смарт тригери", "тригери"]);
    let run_vod_chapters = contains_any(
        &lower,
        &[
            "vod",
            "chapter",
            "chapters",
            "глави",
            "глава",
            "секции",
            "секция",
            "раздели по теми",
            "раздели на глави",
            "split into chapters",
            "split by topic",
            "split into sections",
        ],
    );
    let explicit_playhead_cut = contains_any(&lower, &["playhead", "плейхед", "razor"]);
    let run_split_at_playhead = explicit_playhead_cut
        || (contains_any(&lower, &["изрежи", "срежи", "раздели", "отрежи", "cut", "trim", "split"])
            && !run_remove_pauses
            && !run_vod_chapters
            && !explicit_split_screen);
    let speed_percent = parse_speed_percent(&lower);

    let transition_effect = if contains_any(&lower, &["затъмняване", "dip to black", "fade to black", "fade out", "fade in"]) {
        Some("Dip to Black".to_string())
    } else if contains_any(&lower, &["преход", "преходи", "появяване", "transition", "fade", "dissolve"]) {
        Some("Cross Dissolve".to_string())
    } else {
        None
    };

    let apply_bw = contains_any(&lower, &["черно-бял", "черно бял", "чернобял", "black and white", "black & white", "b&w", "monochrome", "grayscale"]);
    let apply_blur = contains_any(&lower, &["замъгли", "замъгляване", "блъър", "blur"]);
    let apply_color_grade =
        !apply_bw && contains_any(&lower, &["цвят", "цветове", "контраст", "наситеност", "color", "grade", "lumetri", "contrast", "cinematic"]);
    let zoom_scale = if contains_any(&lower, &["приближи", "увеличение", "зуум", "zoom in", "zoom"]) { Some(125.0) } else { None };

    let audio_mute = contains_any(&lower, &["заглуши", "без звук", "mute"]);
    let audio_normalize = contains_any(&lower, &["нормализирай", "normalize"]);
    let run_audio_enhance = contains_any(&lower, &["изчисти звук", "изчисти аудио", "clean audio", "enhance audio", "denoise", "podcast"]);
    let audio_gain_db = if contains_any(&lower, &["усили", "по-силно", "boost", "louder", "volume up"]) {
        Some(6.0)
    } else if contains_any(&lower, &["намали звук", "по-тихо", "quieter", "volume down", "lower volume"])
        || (lower.contains("намали") && !lower.contains("скорост"))
    {
        Some(-6.0)
    } else {
        None
    };

    AllInOnePlan {
        prompt_summary: trimmed.chars().take(120).collect(),
        recipe_id: None,
        recipe_name: None,
        run_subtitles,
        subtitle_language,
        subtitle_style: None,
        run_text_overlay,
        text_overlay_content,
        run_remove_pauses,
        silence_threshold_db: None,
        min_pause_ms: None,
        pause_padding_ms: None,
        run_split_at_playhead,
        speed_percent,
        transition_effect,
        apply_bw,
        apply_blur,
        apply_color_grade,
        zoom_scale,
        zoom_punch_scale: None,
        zoom_punch_interval_sec: None,
        audio_mute,
        audio_normalize,
        audio_peak_db: None,
        audio_target_lufs: None,
        audio_gain_db,
        run_audio_enhance,
        run_auto_reframe,
        reframe_mode: None,
        reframe_split_screen,
        run_bg_removal,
        run_viral_clips,
        run_smart_triggers,
        run_vod_chapters,
        used_ollama: false,
    }
}

/// Build a deterministic [`AllInOnePlan`] from an optional [`EditingSkillRecipe`] merged with
/// optional natural-language prompt overrides.
pub fn plan_from_recipe_and_prompt(recipe: Option<&EditingSkillRecipe>, prompt: &str, attachment_count: usize) -> AllInOnePlan {
    let prompt_plan = plan_from_prompt(prompt, attachment_count);
    let Some(r) = recipe else {
        return prompt_plan;
    };
    let mut plan = AllInOnePlan {
        prompt_summary: if prompt_plan.prompt_summary.is_empty() {
            format!("Skill: {}", r.name)
        } else {
            format!("Skill: {} + {}", r.name, prompt_plan.prompt_summary)
        },
        recipe_id: Some(r.id.clone()),
        recipe_name: Some(r.name.clone()),
        run_subtitles: r.generate_subtitles || prompt_plan.run_subtitles,
        subtitle_language: prompt_plan.subtitle_language,
        subtitle_style: if r.generate_subtitles { Some(r.subtitle_style.clone()) } else { None },
        run_text_overlay: prompt_plan.run_text_overlay,
        text_overlay_content: prompt_plan.text_overlay_content,
        run_remove_pauses: r.remove_pauses || prompt_plan.run_remove_pauses,
        silence_threshold_db: r.remove_pauses.then_some(r.silence_threshold_db),
        min_pause_ms: r.remove_pauses.then_some(r.min_pause_ms),
        pause_padding_ms: r.remove_pauses.then_some(r.pause_padding_ms),
        run_split_at_playhead: prompt_plan.run_split_at_playhead,
        speed_percent: prompt_plan.speed_percent,
        transition_effect: prompt_plan.transition_effect,
        apply_bw: prompt_plan.apply_bw,
        apply_blur: prompt_plan.apply_blur,
        apply_color_grade: prompt_plan.apply_color_grade,
        zoom_scale: prompt_plan.zoom_scale,
        zoom_punch_scale: r.zoom_punch_scale,
        zoom_punch_interval_sec: r.zoom_punch_interval_sec,
        audio_mute: prompt_plan.audio_mute,
        audio_normalize: r.audio_normalize || prompt_plan.audio_normalize,
        audio_peak_db: r.audio_normalize.then_some(r.audio_peak_db),
        audio_target_lufs: r.audio_target_lufs,
        audio_gain_db: prompt_plan.audio_gain_db,
        run_audio_enhance: r.enhance_audio || prompt_plan.run_audio_enhance,
        run_auto_reframe: r.auto_reframe || prompt_plan.run_auto_reframe,
        reframe_mode: if r.auto_reframe { Some(r.reframe_mode.clone()) } else { None },
        reframe_split_screen: r.reframe_split_screen || prompt_plan.reframe_split_screen,
        run_bg_removal: prompt_plan.run_bg_removal,
        run_viral_clips: prompt_plan.run_viral_clips,
        run_smart_triggers: prompt_plan.run_smart_triggers,
        run_vod_chapters: prompt_plan.run_vod_chapters,
        used_ollama: false,
    };
    if prompt_plan.reframe_split_screen {
        plan.reframe_mode = Some("streamSplitCamTopGameBottom".into());
    }
    plan
}

fn try_plan_with_ollama(endpoint: &str, prompt: &str, base: &mut AllInOnePlan) -> bool {
    #[cfg(target_arch = "wasm32")]
    {
        let _ = (endpoint, prompt, base);
        return false;
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
    let url = format!("{}/api/generate", endpoint.trim_end_matches('/'));
    let sys = "You are a video editing command planner. Return ONLY compact JSON with boolean keys: run_subtitles, run_text_overlay, run_remove_pauses, run_split_at_playhead, apply_bw, apply_blur, apply_color_grade, audio_mute, audio_normalize, run_audio_enhance, run_auto_reframe, reframe_split_screen, run_bg_removal, run_viral_clips, run_smart_triggers, run_vod_chapters, plus optional string text_overlay_content.";
    let body = json!({
        "model": "llama3.2",
        "prompt": format!("{sys}\nUser request: {prompt}"),
        "stream": false,
        "format": "json"
    });
    let agent = ureq::Agent::new_with_config(ureq::config::Config::builder().timeout_global(Some(Duration::from_secs(6))).build());
    let Ok(resp) = agent.post(&url).header("Content-Type", "application/json").send(body.to_string().as_bytes()) else {
        return false;
    };
    let mut text = String::new();
    if resp.into_body().into_reader().take(64 * 1024).read_to_string(&mut text).is_err() {
        return false;
    }
    let Ok(outer) = serde_json::from_str::<Value>(&text) else {
        return false;
    };
    let raw_inner = outer.get("response").and_then(Value::as_str).unwrap_or("");
    let Ok(parsed) = serde_json::from_str::<Value>(raw_inner) else {
        return false;
    };
    if parsed.get("run_subtitles").and_then(Value::as_bool) == Some(true) {
        base.run_subtitles = true;
    }
    if parsed.get("run_text_overlay").and_then(Value::as_bool) == Some(true) {
        base.run_text_overlay = true;
    }
    if let Some(txt) = parsed.get("text_overlay_content").and_then(Value::as_str)
        && !txt.trim().is_empty()
    {
        base.text_overlay_content = Some(txt.trim().to_string());
    }
    if parsed.get("run_remove_pauses").and_then(Value::as_bool) == Some(true) {
        base.run_remove_pauses = true;
    }
    if parsed.get("run_split_at_playhead").and_then(Value::as_bool) == Some(true) {
        base.run_split_at_playhead = true;
    }
    if parsed.get("apply_bw").and_then(Value::as_bool) == Some(true) {
        base.apply_bw = true;
    }
    if parsed.get("apply_blur").and_then(Value::as_bool) == Some(true) {
        base.apply_blur = true;
    }
    if parsed.get("apply_color_grade").and_then(Value::as_bool) == Some(true) {
        base.apply_color_grade = true;
    }
    if parsed.get("audio_mute").and_then(Value::as_bool) == Some(true) {
        base.audio_mute = true;
    }
    if parsed.get("audio_normalize").and_then(Value::as_bool) == Some(true) {
        base.audio_normalize = true;
    }
    if parsed.get("run_audio_enhance").and_then(Value::as_bool) == Some(true) {
        base.run_audio_enhance = true;
    }
    if parsed.get("run_auto_reframe").and_then(Value::as_bool) == Some(true) {
        base.run_auto_reframe = true;
    }
    if parsed.get("reframe_split_screen").and_then(Value::as_bool) == Some(true) {
        base.reframe_split_screen = true;
        base.run_auto_reframe = true;
    }
    if parsed.get("run_bg_removal").and_then(Value::as_bool) == Some(true) {
        base.run_bg_removal = true;
    }
    if parsed.get("run_viral_clips").and_then(Value::as_bool) == Some(true) {
        base.run_viral_clips = true;
    }
    if parsed.get("run_smart_triggers").and_then(Value::as_bool) == Some(true) {
        base.run_smart_triggers = true;
    }
    if parsed.get("run_vod_chapters").and_then(Value::as_bool) == Some(true) {
        base.run_vod_chapters = true;
    }
    base.used_ollama = true;
    true
    }
}

fn check_cancelled(prog: Option<&Progress>) -> std::result::Result<(), String> {
    if prog.is_some_and(|p| p.cancel.load(Ordering::Relaxed)) {
        return Err("cancelled".to_string());
    }
    Ok(())
}

fn target_video_clips(s: &Session, sid: ItemId) -> Vec<ClipId> {
    let Some(seq) = s.project.sequence(sid) else {
        return Vec::new();
    };
    let selected: Vec<ClipId> =
        s.state.selection.iter().copied().filter(|cid| seq.video_tracks.iter().any(|tr| !tr.locked && tr.items.iter().any(|it| it.id == *cid))).collect();
    if !selected.is_empty() {
        return selected;
    }
    seq.video_tracks.iter().filter(|tr| !tr.locked).flat_map(|tr| tr.items.iter().map(|it| it.id)).collect()
}

fn target_audio_clips(s: &Session, sid: ItemId) -> Vec<ClipId> {
    let Some(seq) = s.project.sequence(sid) else {
        return Vec::new();
    };
    let selected: Vec<ClipId> =
        s.state.selection.iter().copied().filter(|cid| seq.audio_tracks.iter().any(|tr| !tr.locked && tr.items.iter().any(|it| it.id == *cid))).collect();
    if !selected.is_empty() {
        return selected;
    }
    seq.audio_tracks.iter().filter(|tr| !tr.locked).flat_map(|tr| tr.items.iter().map(|it| it.id)).collect()
}

fn target_all_clips(s: &Session, sid: ItemId) -> Vec<ClipId> {
    if !s.state.selection.is_empty() {
        return s.state.selection.clone();
    }
    let Some(seq) = s.project.sequence(sid) else {
        return Vec::new();
    };
    seq.video_tracks
        .iter()
        .filter(|tr| !tr.locked)
        .flat_map(|tr| tr.items.iter().map(|it| it.id))
        .chain(seq.audio_tracks.iter().filter(|tr| !tr.locked).flat_map(|tr| tr.items.iter().map(|it| it.id)))
        .collect()
}

fn build_remove_pauses_params(plan: &AllInOnePlan, async_mode: bool) -> Value {
    let mut params = if async_mode { json!({"async": true}) } else { json!({"wait": true}) };
    if let Some(db) = plan.silence_threshold_db {
        params["thresholdDb"] = json!(db);
    }
    if let Some(ms) = plan.min_pause_ms {
        params["minPauseMs"] = json!(ms);
    }
    if let Some(pad) = plan.pause_padding_ms {
        params["paddingMs"] = json!(pad);
    }
    params
}

fn build_auto_reframe_params(plan: &AllInOnePlan, wait: bool) -> Value {
    let mut params = json!({
        "aspect": "9:16",
        "resizeSequence": true,
        "splitScreen": plan.reframe_split_screen,
        "wait": wait
    });
    if let Some(ref mode) = plan.reframe_mode {
        params["mode"] = json!(mode);
    }
    if plan.reframe_split_screen {
        params["facecamPlacement"] = json!("bottom");
        params["facecamRegion"] = json!("auto");
    }
    params
}

fn apply_zoom_punch_keyframes(s: &mut Session, sid: ItemId, vclips: &[ClipId], punch_scale: f64, interval_sec: f64, steps_applied: &mut Vec<String>) {
    if !punch_scale.is_finite() || punch_scale <= 100.0 || !interval_sec.is_finite() || interval_sec < 2.0 || vclips.is_empty() {
        return;
    }
    let clip_spans: Vec<(ClipId, Tick, Tick)> = s
        .project
        .sequence(sid)
        .map(|q| {
            vclips
                .iter()
                .filter_map(|&cid| q.find_item(cid).map(|(_, it)| (cid, it.start, it.end())))
                .collect()
        })
        .unwrap_or_default();

    let mut total_kfs = 0usize;
    let mut clips_hit = 0usize;
    let hold_sec = (interval_sec * 0.45).clamp(1.0, 4.0);
    for (cid, start, end) in clip_spans {
        let start_s = start.seconds();
        let end_s = end.seconds();
        if end_s - start_s < 1.0 {
            continue;
        }
        let mut t = start_s;
        let mut punched = false;
        let mut clip_kfs = 0usize;
        while t < end_s - 0.15 && clip_kfs < 120 {
            let val = if punched { punch_scale } else { 100.0 };
            let tk = Tick::from_seconds_f64(t);
            if s.execute("effects.setParam", json!({"clip": cid.0, "effect": "motion", "param": "scale", "value": val, "time": tk.0, "keyframe": true})).is_ok() {
                clip_kfs += 1;
            }
            if punched {
                t += hold_sec;
            } else {
                t += (interval_sec - hold_sec).max(1.0);
            }
            punched = !punched;
        }
        if clip_kfs > 0 {
            clips_hit += 1;
            total_kfs += clip_kfs;
        }
    }
    if total_kfs > 0 {
        steps_applied.push(format!("Added {total_kfs} rhythmic {punch_scale:.0}% zoom-punch keyframe(s) (every {interval_sec:.0}s) on {clips_hit} clip(s)"));
    }
}

fn apply_timing_and_audio_steps(s: &mut Session, sid: ItemId, plan: &AllInOnePlan, steps_applied: &mut Vec<String>) {
    // 2. Cuts, splits, and speed.
    if plan.run_split_at_playhead {
        let t = s.playhead();
        match s.execute("timeline.razor", json!({"time": t.0})) {
            Ok(v) => {
                let cuts = v.get("cuts").and_then(Value::as_u64).unwrap_or(0);
                steps_applied.push(if cuts > 0 { format!("Split {cuts} clip(s) at playhead") } else { "No clip under playhead to split".into() });
            }
            Err(e) => steps_applied.push(format!("Split failed: {e}")),
        }
    }

    if let Some(speed) = plan.speed_percent {
        let clips: Vec<u64> = target_all_clips(s, sid).into_iter().map(|c| c.0).collect();
        if clips.is_empty() {
            steps_applied.push("Speed change skipped (no unlocked clips on timeline)".into());
        } else if s.execute("clip.speedDuration", json!({"clips": clips, "speed": speed})).is_ok() {
            steps_applied.push(format!("Set clip speed to {speed:.0}%"));
        }
    }

    if plan.run_remove_pauses {
        match s.execute("ai.removePauses", build_remove_pauses_params(plan, false)) {
            Ok(_) => steps_applied.push("Removed silences".into()),
            Err(e) => steps_applied.push(format!("Remove silences skipped: {e}")),
        }
    }

    // 3. Audio operations.
    if plan.run_audio_enhance && s.execute("ai.enhanceAudio", json!({"wait": true})).is_ok() {
        steps_applied.push("AI Audio Enhance".into());
    }

    if plan.audio_mute {
        let aclips = target_audio_clips(s, sid);
        let mut muted = 0usize;
        for cid in aclips {
            if s.execute("effects.apply", json!({"clips": [cid.0], "effect": "Mute"})).is_ok()
                && s.execute("effects.setParam", json!({"clip": cid.0, "effect": "mute", "param": "mute", "value": true})).is_ok()
            {
                muted += 1;
            }
        }
        if muted > 0 {
            steps_applied.push(format!("Muted {muted} audio clip(s)"));
        } else {
            steps_applied.push("Mute skipped (no unlocked audio clips)".into());
        }
    }

    if plan.audio_normalize {
        let aclips: Vec<u64> = target_audio_clips(s, sid).into_iter().map(|c| c.0).collect();
        let peak_db = plan.audio_peak_db.unwrap_or(-3.0);
        if !aclips.is_empty() && s.execute("clip.audioGain", json!({"clips": aclips, "mode": "normalizeAll", "db": peak_db})).is_ok() {
            let lbl = match plan.audio_target_lufs {
                Some(lufs) => format!("Normalized audio ({lufs:.0} LUFS / {peak_db:.0} dB peak)"),
                None => format!("Normalized audio peaks to {peak_db:.0} dB"),
            };
            steps_applied.push(lbl);
        }
    }

    if let Some(db) = plan.audio_gain_db {
        let aclips: Vec<u64> = target_audio_clips(s, sid).into_iter().map(|c| c.0).collect();
        if !aclips.is_empty() && s.execute("clip.audioGain", json!({"clips": aclips, "mode": "adjust", "db": db})).is_ok() {
            steps_applied.push(format!("Adjusted audio gain by {db:+.1} dB"));
        }
    }
}

fn apply_ai_and_subtitle_steps(s: &mut Session, plan: &AllInOnePlan, steps_applied: &mut Vec<String>) {
    // 4. AI framing & visual timeline tools.
    // Ordering invariant: `ai.autoReframe` MUST execute BEFORE `ai.generateSubtitles` (step 5)
    // and text overlays (step 8) so any Game Stream ` (FaceCam)` split clip already exists on
    // the sequence when `generate_subtitles` runs `detect_game_stream_split_y` (`split_y = 0.55`).
    if plan.run_auto_reframe {
        let params = build_auto_reframe_params(plan, true);
        if s.execute("ai.autoReframe", params).is_ok() {
            steps_applied.push(if plan.reframe_split_screen { "Gaming Split-Screen (9:16)" } else { "AI Auto-Reframe (9:16)" }.into());
        }
    }
    if plan.run_bg_removal && s.execute("ai.removeBackground", json!({"mode": "transparentAlpha", "wait": true})).is_ok() {
        steps_applied.push("AI Background Removal".into());
    }

    // 5. Subtitles (always after `ai.removePauses` and `ai.autoReframe` so timestamps match the
    // post-cut timeline and Game Stream captions anchor above FaceCam, and BEFORE `ai.vodChapters` /
    // `ai.findViralClips` / `ai.applySmartTriggers` so downstream tools reuse the generated captions).
    if plan.run_subtitles {
        let mut params = json!({"wait": true});
        if let Some(lang) = &plan.subtitle_language {
            params["language"] = json!(lang);
        }
        if let Some(style) = &plan.subtitle_style {
            params["style"] = json!(style);
        }
        match s.execute("ai.generateSubtitles", params) {
            Ok(_) => steps_applied.push(match &plan.subtitle_language {
                Some(lang) => format!("Generated AI Subtitles ({lang})"),
                None => "Generated AI Subtitles".into(),
            }),
            Err(e) => steps_applied.push(format!("AI Subtitles failed: {e}")),
        }
    }

    if plan.run_vod_chapters && s.execute("ai.vodChapters", json!({"wait": true})).is_ok() {
        steps_applied.push("Stream VOD Chapterizer".into());
    }
    if plan.run_viral_clips && s.execute("ai.findViralClips", json!({"wait": true})).is_ok() {
        steps_applied.push("AI Viral Clip Finder".into());
    }
    if plan.run_smart_triggers && s.execute("ai.applySmartTriggers", json!({"wait": true})).is_ok() {
        steps_applied.push("AI Smart Triggers".into());
    }
}

fn apply_visual_and_text_steps(s: &mut Session, sid: ItemId, plan: &AllInOnePlan, steps_applied: &mut Vec<String>) {
    // 6. Transitions.
    if let Some(effect_name) = &plan.transition_effect {
        let cuts: Vec<(filmcraft_project::TrackId, Tick)> = s
            .project
            .sequence(sid)
            .map(|q| {
                q.video_tracks
                    .iter()
                    .filter(|tr| !tr.locked)
                    .flat_map(|tr| tr.items.windows(2).filter(|w| w[0].end() == w[1].start).map(move |w| (tr.id, w[1].start)))
                    .collect()
            })
            .unwrap_or_default();
        let mut added = 0usize;
        for (tid, at) in cuts {
            if s.execute("timeline.addTransition", json!({"track": tid.0, "at": at.0, "effect": effect_name})).is_ok() {
                added += 1;
            }
        }
        if added > 0 {
            steps_applied.push(format!("Added {added} {effect_name} transition(s)"));
        } else {
            steps_applied.push(format!("No adjacent clip edit points found for {effect_name}"));
        }
    }

    // 7. Visual effects, color grading, and zoom.
    let vclips = target_video_clips(s, sid);
    if plan.apply_bw {
        let applied = vclips.iter().filter(|cid| s.execute("effects.apply", json!({"clips": [cid.0], "effect": "black_white"})).is_ok()).count();
        if applied > 0 {
            steps_applied.push(format!("Applied Black & White to {applied} clip(s)"));
        }
    }
    if plan.apply_blur {
        let applied = vclips.iter().filter(|cid| s.execute("effects.apply", json!({"clips": [cid.0], "effect": "gaussian_blur"})).is_ok()).count();
        if applied > 0 {
            steps_applied.push(format!("Applied Gaussian Blur to {applied} clip(s)"));
        }
    }
    if plan.apply_color_grade {
        let applied = vclips.iter().filter(|cid| s.execute("effects.apply", json!({"clips": [cid.0], "effect": "lumetri"})).is_ok()).count();
        if applied > 0 {
            steps_applied.push(format!("Applied Lumetri Color to {applied} clip(s)"));
        }
    }
    if let Some(scale) = plan.zoom_scale {
        let zoomed = vclips
            .iter()
            .filter(|cid| s.execute("effects.setParam", json!({"clip": cid.0, "effect": "motion", "param": "scale", "value": scale})).is_ok())
            .count();
        if zoomed > 0 {
            steps_applied.push(format!("Set zoom scale to {scale:.0}% on {zoomed} clip(s)"));
        }
    } else if let (Some(punch_scale), Some(interval_sec)) = (plan.zoom_punch_scale, plan.zoom_punch_interval_sec) {
        apply_zoom_punch_keyframes(s, sid, &vclips, punch_scale, interval_sec, steps_applied);
    }

    // 8. Native text / title overlay on the timeline (after autoReframe so Game Stream split is respected).
    if plan.run_text_overlay {
        let text = plan.text_overlay_content.clone().unwrap_or_else(|| "Title".to_string());
        let mut params = json!({"text": text, "newClip": true});
        if let Some(seq) = s.project.sequence(sid)
            && let Some(split_y) = crate::subtitles::detect_game_stream_split_y(seq)
        {
            let cx = f64::from(seq.settings.width.max(1)) * 0.5;
            let cy = (f64::from(seq.settings.height.max(1)) * (split_y - 0.03).clamp(0.45, 0.70)).round();
            params["position"] = json!([cx, cy]);
        }
        if s.execute("graphics.newText", params).is_ok() {
            steps_applied.push(format!("Added Text Overlay: \"{text}\""));
        }
    }
}

fn apply_all_in_one_to_session(s: &mut Session, out: PreparedAllInOneOutput) -> Result<AllInOneReport> {
    let seq_id = s.state.active_sequence.or_else(|| s.project.sequences().next().map(|q| q.id));
    let mut steps_applied = Vec::new();
    let mut attachments_imported = 0usize;

    let report_res: Result<()> = s.edit_group("Orpheus All-In-One", |s| {
        // 1. Import user-attached local media files into the Project bin.
        let mut attachments_skipped = 0usize;
        for att in &out.attachments {
            match crate::commands::import_bytes(s, &att.orig_path, att.bytes.clone(), None) {
                Ok(_) => attachments_imported += 1,
                Err(_) => attachments_skipped += 1,
            }
        }
        if attachments_imported > 0 {
            steps_applied.push(format!("Imported {attachments_imported} attachment(s)"));
        }
        if attachments_skipped > 0 {
            steps_applied.push(format!("Skipped {attachments_skipped} unreadable attachment(s)"));
        }

        let Some(sid) = seq_id else {
            steps_applied.push("No active sequence open — open or create a sequence first".into());
            return Ok(());
        };

        apply_timing_and_audio_steps(s, sid, &out.plan, &mut steps_applied);
        apply_ai_and_subtitle_steps(s, &out.plan, &mut steps_applied);
        apply_visual_and_text_steps(s, sid, &out.plan, &mut steps_applied);
        Ok(())
    });
    report_res?;

    if steps_applied.is_empty() {
        steps_applied.push("No matching timeline editing actions recognized in prompt".into());
    }

    let rep = AllInOneReport { seq: seq_id, steps_applied, generated_layers: 0, attachments_imported, wikimedia_fetched: 0, used_ollama: out.plan.used_ollama };
    s.all_in_one_report = Some(rep.clone());
    s.toast(format!("Orpheus All-In-One: {}", rep.steps_applied.join(" · ")));
    Ok(rep)
}

fn poll_child_queues(s: &mut Session) {
    crate::silence::poll(s);
    crate::audio_enhance::poll(s);
    crate::auto_reframe::poll(s);
    crate::bg_removal::poll(s);
    crate::subtitles::poll(s);
    crate::vod_chapters::poll(s);
    crate::viral_clips::poll(s);
    crate::smart_triggers::poll(s);
}

fn seq_has_subtitles(s: &Session, seq_id: Option<ItemId>) -> bool {
    seq_id.and_then(|id| s.project.sequence(id)).is_some_and(|q| crate::viral_clips::sequence_has_subtitles(&s.project, q))
}

fn requested_speech_features(plan: &AllInOnePlan) -> Vec<String> {
    let mut out = Vec::new();
    if plan.run_subtitles {
        out.push("Subtitles".to_string());
    }
    if plan.run_vod_chapters {
        out.push("VOD Chapters".to_string());
    }
    if plan.run_viral_clips {
        out.push("Viral Clips".to_string());
    }
    out
}

/// Return the currently active All-In-One Whisper model choice/download prompt, if any.
pub fn active_whisper_prompt(s: &Session) -> Option<WhisperModelPromptState> {
    let pj = s.all_in_one_jobs.iter().find(|j| matches!(j.stage, PipelineStage::AwaitingWhisperModel | PipelineStage::DownloadingWhisperModel))?;
    let downloading = pj.stage == PipelineStage::DownloadingWhisperModel;
    let download_job_id = if downloading { pj.waiting_on_job } else { None };
    let (download_progress, download_status) = download_job_id
        .and_then(|id| s.jobs.iter().find(|j| j.id == id))
        .map_or_else(|| (0.0, String::new()), |j| (j.progress.fraction().clamp(0.0, 1.0), lock(&j.progress.status).clone()));
    let requested_features = pj.plan.as_ref().map_or_else(Vec::new, requested_speech_features);
    let model_id = pj.whisper_download_model.clone();
    let approx_mb = crate::ai_models::whisper_model_prompt_mb(&model_id);
    Some(WhisperModelPromptState {
        job_id: pj.job,
        model_id,
        approx_mb,
        requested_features,
        downloading,
        download_job_id,
        download_progress,
        download_status,
        download_error: pj.whisper_download_error.clone(),
    })
}

fn ensure_whisper_or_pause(s: &mut Session, pj: &mut PendingAllInOneJob, resume_at: PipelineStage) -> Option<String> {
    if let Some((installed_id, _)) = crate::ai_models::detect_whisper_model(pj.preferred_whisper_model.as_deref(), pj.models_dir_override.as_deref()) {
        let id = installed_id.to_string();
        pj.resolved_whisper_model = Some(id.clone());
        return Some(id);
    }
    pj.resume_stage = Some(resume_at);
    pj.stage = PipelineStage::AwaitingWhisperModel;
    if let Some(mj) = s.jobs.iter().find(|j| j.id == pj.job) {
        let mb = crate::ai_models::whisper_model_prompt_mb(&pj.whisper_download_model);
        *lock(&mj.progress.status) = format!("Whisper AI model (~{mb} MB) needed — choose Download or Skip");
    }
    None
}

fn step_subtitles(s: &mut Session, pj: &mut PendingAllInOneJob, plan: &AllInOnePlan) -> bool {
    if !plan.run_subtitles {
        pj.stage = PipelineStage::VodChapters;
        return false;
    }
    if pj.skip_speech_ai {
        pj.steps_applied.push("Skipped AI Subtitles (continued without Speech AI)".into());
        pj.stage = PipelineStage::VodChapters;
        return false;
    }
    let Some(model_id) = ensure_whisper_or_pause(s, pj, PipelineStage::Subtitles) else {
        return true;
    };
    pj.user_requested_whisper_download = false;
    pj.stage = PipelineStage::VodChapters;
    let mut params = json!({"wait": false, "model": model_id});
    if let Some(lang) = &plan.subtitle_language {
        params["language"] = json!(lang);
    }
    if let Some(style) = &plan.subtitle_style {
        params["style"] = json!(style);
    }
    let ok_label = match &plan.subtitle_language {
        Some(lang) => format!("Generated AI Subtitles ({lang})"),
        None => "Generated AI Subtitles".into(),
    };
    match s.execute("ai.generateSubtitles", params) {
        Ok(v) => {
            if let Some(child_id) = v.get("job").and_then(Value::as_u64) {
                pj.waiting_on_job = Some(child_id);
                pj.waiting_step_success = Some(ok_label);
                pj.waiting_step_fail_prefix = Some("AI Subtitles failed".into());
                return true;
            }
            pj.steps_applied.push(ok_label);
        }
        Err(e) => pj.steps_applied.push(format!("AI Subtitles failed: {e}")),
    }
    false
}

fn step_vod_chapters(s: &mut Session, pj: &mut PendingAllInOneJob, plan: &AllInOnePlan) -> bool {
    if !plan.run_vod_chapters {
        pj.stage = PipelineStage::ViralClips;
        return false;
    }
    let has_subs = seq_has_subtitles(s, pj.seq_id);
    if !pj.skip_speech_ai && !has_subs {
        let Some(model_id) = ensure_whisper_or_pause(s, pj, PipelineStage::VodChapters) else {
            return true;
        };
        if pj.user_requested_whisper_download {
            pj.user_requested_whisper_download = false;
            let mut sub_params = json!({"wait": false, "model": model_id});
            if let Some(lang) = &plan.subtitle_language {
                sub_params["language"] = json!(lang);
            }
            if let Ok(v) = s.execute("ai.generateSubtitles", sub_params)
                && let Some(child_id) = v.get("job").and_then(Value::as_u64)
            {
                pj.waiting_on_job = Some(child_id);
                pj.waiting_step_success = Some("Transcribed speech for VOD chapters".into());
                pj.waiting_step_fail_prefix = Some("Speech transcription skipped".into());
                return true;
            }
        }
    }
    pj.stage = PipelineStage::ViralClips;
    let label = if pj.skip_speech_ai && !has_subs { "Stream VOD Chapterizer (visual-only)" } else { "Stream VOD Chapterizer" };
    if let Ok(v) = s.execute("ai.vodChapters", json!({"wait": false})) {
        if let Some(child_id) = v.get("job").and_then(Value::as_u64) {
            pj.waiting_on_job = Some(child_id);
            pj.waiting_step_success = Some(label.into());
            pj.waiting_step_fail_prefix = None;
            return true;
        }
        pj.steps_applied.push(label.into());
    }
    false
}

fn step_viral_clips(s: &mut Session, pj: &mut PendingAllInOneJob, plan: &AllInOnePlan) -> bool {
    if !plan.run_viral_clips {
        pj.stage = PipelineStage::SmartTriggers;
        return false;
    }
    let has_subs = seq_has_subtitles(s, pj.seq_id);
    if pj.skip_speech_ai && !has_subs {
        pj.steps_applied.push("Skipped AI Viral Clip Finder (continued without Speech AI)".into());
        pj.stage = PipelineStage::SmartTriggers;
        return false;
    }
    let mut params = json!({"wait": false});
    if pj.skip_speech_ai {
        params["autoTranscribe"] = json!(false);
    } else if !has_subs {
        let Some(model_id) = ensure_whisper_or_pause(s, pj, PipelineStage::ViralClips) else {
            return true;
        };
        params["model"] = json!(model_id);
    }
    pj.stage = PipelineStage::SmartTriggers;
    if let Ok(v) = s.execute("ai.findViralClips", params) {
        if let Some(child_id) = v.get("job").and_then(Value::as_u64) {
            pj.waiting_on_job = Some(child_id);
            pj.waiting_step_success = Some("AI Viral Clip Finder".into());
            pj.waiting_step_fail_prefix = None;
            return true;
        }
        pj.steps_applied.push("AI Viral Clip Finder".into());
    }
    false
}

fn step_smart_triggers(s: &mut Session, pj: &mut PendingAllInOneJob, plan: &AllInOnePlan) -> bool {
    pj.stage = PipelineStage::FinalVisualsAndText;
    if !plan.run_smart_triggers {
        return false;
    }
    if pj.skip_speech_ai && !seq_has_subtitles(s, pj.seq_id) {
        pj.steps_applied.push("Skipped AI Smart Triggers (continued without Speech AI)".into());
        return false;
    }
    let mut params = json!({"wait": false});
    if let Some(ref model_id) = pj.resolved_whisper_model {
        params["model"] = json!(model_id);
    }
    if let Ok(v) = s.execute("ai.applySmartTriggers", params) {
        if let Some(child_id) = v.get("job").and_then(Value::as_u64) {
            pj.waiting_on_job = Some(child_id);
            pj.waiting_step_success = Some("AI Smart Triggers".into());
            pj.waiting_step_fail_prefix = None;
            return true;
        }
        pj.steps_applied.push("AI Smart Triggers".into());
    }
    false
}

fn handle_paused_or_waiting(s: &mut Session, i: usize, master_id: u64) -> bool {
    // 1. Paused awaiting user choice (Download vs. Skip): automatically resume if the Whisper
    //    model file becomes available on disk in the meantime.
    if s.all_in_one_jobs[i].stage == PipelineStage::AwaitingWhisperModel {
        let pref = s.all_in_one_jobs[i].preferred_whisper_model.clone();
        let ov = s.all_in_one_jobs[i].models_dir_override.clone();
        if let Some((installed_id, _)) = crate::ai_models::detect_whisper_model(pref.as_deref(), ov.as_deref()) {
            let pj = &mut s.all_in_one_jobs[i];
            pj.resolved_whisper_model = Some(installed_id.to_string());
            pj.whisper_download_error = None;
            pj.stage = pj.resume_stage.unwrap_or(PipelineStage::Subtitles);
            if let Some(mj) = s.jobs.iter().find(|j| j.id == master_id) {
                *lock(&mj.progress.status) = "Whisper AI ready — resuming pipeline…".into();
            }
            return false;
        }
        return true;
    }

    // 2. Waiting on an active child background job (including Whisper download).
    let Some(child_id) = s.all_in_one_jobs[i].waiting_on_job else {
        return false;
    };
    if is_child_job_active(s, child_id) {
        let child_info = s.jobs.iter().find(|j| j.id == child_id).map(|j| (lock(&j.progress.status).clone(), j.progress.fraction()));
        if let Some((child_status, child_frac)) = child_info
            && let Some(mj) = s.jobs.iter().find(|j| j.id == master_id)
        {
            if !child_status.is_empty() {
                *lock(&mj.progress.status) = child_status;
            }
            let done_pct = (15.0 + child_frac.clamp(0.0, 1.0) * 80.0).round() as u64;
            mj.progress.done.store(done_pct.min(95), Ordering::Relaxed);
        }
        return true;
    }

    let cancelled = s.jobs.iter().find(|j| j.id == child_id).is_some_and(|j| j.progress.cancel.load(Ordering::Relaxed));
    let err = child_job_error(s, child_id).or_else(|| cancelled.then(|| "Download cancelled".to_string()));
    if s.all_in_one_jobs[i].stage == PipelineStage::DownloadingWhisperModel {
        s.all_in_one_jobs[i].waiting_on_job = None;
        if let Some(e) = err {
            s.all_in_one_jobs[i].whisper_download_error = Some(e.clone());
            s.all_in_one_jobs[i].stage = PipelineStage::AwaitingWhisperModel;
            if let Some(mj) = s.jobs.iter().find(|j| j.id == master_id) {
                *lock(&mj.progress.status) = format!("Whisper download failed: {e}");
            }
            return true;
        }
        let target_model = s.all_in_one_jobs[i].whisper_download_model.clone();
        let ov = s.all_in_one_jobs[i].models_dir_override.clone();
        if let Some((installed_id, _)) = crate::ai_models::detect_whisper_model(Some(&target_model), ov.as_deref()) {
            let pj = &mut s.all_in_one_jobs[i];
            pj.resolved_whisper_model = Some(installed_id.to_string());
            pj.whisper_download_error = None;
            pj.stage = pj.resume_stage.unwrap_or(PipelineStage::Subtitles);
            if let Some(mj) = s.jobs.iter().find(|j| j.id == master_id) {
                *lock(&mj.progress.status) = "Whisper AI downloaded — resuming pipeline…".into();
            }
            return false;
        }
        // Engine downloaded first; now start the GGML model file download automatically.
        match s.execute("ai.downloadSubtitleModel", json!({"model": target_model})) {
            Ok(v) => {
                if let Some(next_dl) = v.get("job").and_then(Value::as_u64) {
                    s.all_in_one_jobs[i].waiting_on_job = Some(next_dl);
                    return true;
                }
                let pj = &mut s.all_in_one_jobs[i];
                pj.resolved_whisper_model = Some(target_model);
                pj.whisper_download_error = None;
                pj.stage = pj.resume_stage.unwrap_or(PipelineStage::Subtitles);
                return false;
            }
            Err(e) => {
                let msg = e.to_string();
                s.all_in_one_jobs[i].whisper_download_error = Some(msg.clone());
                s.all_in_one_jobs[i].stage = PipelineStage::AwaitingWhisperModel;
                if let Some(mj) = s.jobs.iter().find(|j| j.id == master_id) {
                    *lock(&mj.progress.status) = format!("Whisper download failed: {msg}");
                }
                return true;
            }
        }
    }

    let pj = &mut s.all_in_one_jobs[i];
    pj.waiting_on_job = None;
    let ok_label = pj.waiting_step_success.take();
    let fail_prefix = pj.waiting_step_fail_prefix.take();
    match (err, ok_label, fail_prefix) {
        (None, Some(lbl), _) => pj.steps_applied.push(lbl),
        (Some(e), _, Some(prefix)) => pj.steps_applied.push(format!("{prefix}: {e}")),
        _ => {}
    }
    false
}

fn is_child_job_active(s: &Session, child_id: u64) -> bool {
    let job_running = s.jobs.iter().find(|j| j.id == child_id).is_some_and(|j| !j.progress.finished.load(Ordering::Relaxed));
    if job_running {
        return true;
    }
    s.silence_jobs.iter().any(|j| j.job == child_id)
        || s.audio_enhance_jobs.iter().any(|j| j.job == child_id)
        || s.auto_reframe_jobs.iter().any(|j| j.job == child_id)
        || s.bg_removal_jobs.iter().any(|j| j.job == child_id)
        || s.subtitle_jobs.iter().any(|j| j.job == child_id)
        || s.vod_chapters_jobs.iter().any(|j| j.job == child_id)
        || s.viral_jobs.iter().any(|j| j.job == child_id)
        || s.smart_trigger_jobs.iter().any(|j| j.job == child_id)
}

fn child_job_error(s: &Session, child_id: u64) -> Option<String> {
    let job = s.jobs.iter().find(|j| j.id == child_id)?;
    if let Some(Err(e)) = lock(&job.result).clone() {
        return Some(e);
    }
    lock(&job.progress.error).clone()
}

fn apply_audio_instant_ops(s: &mut Session, sid: ItemId, plan: &AllInOnePlan, steps_applied: &mut Vec<String>) {
    if plan.audio_mute {
        let aclips = target_audio_clips(s, sid);
        let mut muted = 0usize;
        for cid in aclips {
            if s.execute("effects.apply", json!({"clips": [cid.0], "effect": "Mute"})).is_ok()
                && s.execute("effects.setParam", json!({"clip": cid.0, "effect": "mute", "param": "mute", "value": true})).is_ok()
            {
                muted += 1;
            }
        }
        if muted > 0 {
            steps_applied.push(format!("Muted {muted} audio clip(s)"));
        } else {
            steps_applied.push("Mute skipped (no unlocked audio clips)".into());
        }
    }
    if plan.audio_normalize {
        let aclips: Vec<u64> = target_audio_clips(s, sid).into_iter().map(|c| c.0).collect();
        let peak_db = plan.audio_peak_db.unwrap_or(-3.0);
        if !aclips.is_empty() && s.execute("clip.audioGain", json!({"clips": aclips, "mode": "normalizeAll", "db": peak_db})).is_ok() {
            let lbl = match plan.audio_target_lufs {
                Some(lufs) => format!("Normalized audio ({lufs:.0} LUFS / {peak_db:.0} dB peak)"),
                None => format!("Normalized audio peaks to {peak_db:.0} dB"),
            };
            steps_applied.push(lbl);
        }
    }
    if let Some(db) = plan.audio_gain_db {
        let aclips: Vec<u64> = target_audio_clips(s, sid).into_iter().map(|c| c.0).collect();
        if !aclips.is_empty() && s.execute("clip.audioGain", json!({"clips": aclips, "mode": "adjust", "db": db})).is_ok() {
            steps_applied.push(format!("Adjusted audio gain by {db:+.1} dB"));
        }
    }
}

fn apply_attachments_and_precuts(s: &mut Session, pj: &mut PendingAllInOneJob, plan: &AllInOnePlan) -> bool {
    let mut attachments_skipped = 0usize;
    for att in &pj.attachments {
        match crate::commands::import_bytes(s, &att.orig_path, att.bytes.clone(), None) {
            Ok(_) => pj.attachments_imported += 1,
            Err(_) => attachments_skipped += 1,
        }
    }
    if pj.attachments_imported > 0 {
        pj.steps_applied.push(format!("Imported {} attachment(s)", pj.attachments_imported));
    }
    if attachments_skipped > 0 {
        pj.steps_applied.push(format!("Skipped {attachments_skipped} unreadable attachment(s)"));
    }
    let seq_id = s.state.active_sequence.or_else(|| s.project.sequences().next().map(|q| q.id));
    pj.seq_id = seq_id;
    let Some(sid) = seq_id else {
        pj.steps_applied.push("No active sequence open — open or create a sequence first".into());
        return false;
    };
    if plan.run_split_at_playhead {
        let t = s.playhead();
        match s.execute("timeline.razor", json!({"time": t.0})) {
            Ok(v) => {
                let cuts = v.get("cuts").and_then(Value::as_u64).unwrap_or(0);
                pj.steps_applied.push(if cuts > 0 { format!("Split {cuts} clip(s) at playhead") } else { "No clip under playhead to split".into() });
            }
            Err(e) => pj.steps_applied.push(format!("Split failed: {e}")),
        }
    }
    if let Some(speed) = plan.speed_percent {
        let clips: Vec<u64> = target_all_clips(s, sid).into_iter().map(|c| c.0).collect();
        if clips.is_empty() {
            pj.steps_applied.push("Speed change skipped (no unlocked clips on timeline)".into());
        } else if s.execute("clip.speedDuration", json!({"clips": clips, "speed": speed})).is_ok() {
            pj.steps_applied.push(format!("Set clip speed to {speed:.0}%"));
        }
    }
    true
}

fn advance_pipeline_step(s: &mut Session, pj: &mut PendingAllInOneJob) {
    let Some(plan) = pj.plan.clone() else { return };

    loop {
        match pj.stage {
            PipelineStage::Planning => {
                pj.stage = PipelineStage::AttachmentsAndPreCuts;
            }
            PipelineStage::AttachmentsAndPreCuts => {
                if !apply_attachments_and_precuts(s, pj, &plan) {
                    pj.stage = PipelineStage::Done;
                    continue;
                }
                pj.stage = PipelineStage::RemovePauses;
            }
            PipelineStage::RemovePauses => {
                pj.stage = PipelineStage::AudioOps;
                if plan.run_remove_pauses {
                    match s.execute("ai.removePauses", build_remove_pauses_params(&plan, true)) {
                        Ok(v) => {
                            if let Some(child_id) = v.get("job").and_then(Value::as_u64) {
                                pj.waiting_on_job = Some(child_id);
                                pj.waiting_step_success = Some("Removed silences".into());
                                pj.waiting_step_fail_prefix = Some("Remove silences skipped".into());
                                return;
                            }
                            pj.steps_applied.push("Removed silences".into());
                        }
                        Err(e) => pj.steps_applied.push(format!("Remove silences skipped: {e}")),
                    }
                }
            }
            PipelineStage::AudioOps => {
                pj.stage = PipelineStage::AutoReframe;
                if let Some(sid) = pj.seq_id {
                    apply_audio_instant_ops(s, sid, &plan, &mut pj.steps_applied);
                }
                if plan.run_audio_enhance
                    && let Ok(v) = s.execute("ai.enhanceAudio", json!({"wait": false}))
                {
                    if let Some(child_id) = v.get("job").and_then(Value::as_u64) {
                        pj.waiting_on_job = Some(child_id);
                        pj.waiting_step_success = Some("AI Audio Enhance".into());
                        pj.waiting_step_fail_prefix = None;
                        return;
                    }
                    pj.steps_applied.push("AI Audio Enhance".into());
                }
            }
            PipelineStage::AutoReframe => {
                pj.stage = PipelineStage::BgRemoval;
                if plan.run_auto_reframe {
                    let params = build_auto_reframe_params(&plan, false);
                    let label = if plan.reframe_split_screen { "Gaming Split-Screen (9:16)" } else { "AI Auto-Reframe (9:16)" };
                    if let Ok(v) = s.execute("ai.autoReframe", params) {
                        if let Some(child_id) = v.get("job").and_then(Value::as_u64) {
                            pj.waiting_on_job = Some(child_id);
                            pj.waiting_step_success = Some(label.into());
                            pj.waiting_step_fail_prefix = None;
                            return;
                        }
                        pj.steps_applied.push(label.into());
                    }
                }
            }
            PipelineStage::BgRemoval => {
                pj.stage = PipelineStage::Subtitles;
                if plan.run_bg_removal
                    && let Ok(v) = s.execute("ai.removeBackground", json!({"mode": "transparentAlpha", "wait": false}))
                {
                    if let Some(child_id) = v.get("job").and_then(Value::as_u64) {
                        pj.waiting_on_job = Some(child_id);
                        pj.waiting_step_success = Some("AI Background Removal".into());
                        pj.waiting_step_fail_prefix = None;
                        return;
                    }
                    pj.steps_applied.push("AI Background Removal".into());
                }
            }
            PipelineStage::AwaitingWhisperModel | PipelineStage::DownloadingWhisperModel => return,
            PipelineStage::Subtitles => {
                if step_subtitles(s, pj, &plan) {
                    return;
                }
            }
            PipelineStage::VodChapters => {
                if step_vod_chapters(s, pj, &plan) {
                    return;
                }
            }
            PipelineStage::ViralClips => {
                if step_viral_clips(s, pj, &plan) {
                    return;
                }
            }
            PipelineStage::SmartTriggers => {
                if step_smart_triggers(s, pj, &plan) {
                    return;
                }
            }
            PipelineStage::FinalVisualsAndText => {
                if let Some(sid) = pj.seq_id {
                    apply_visual_and_text_steps(s, sid, &plan, &mut pj.steps_applied);
                }
                pj.stage = PipelineStage::Done;
            }
            PipelineStage::Done => break,
        }
    }
}

/// Advance active multi-step Orpheus All-In-One pipelines on the session thread.
///
/// Ensures child background jobs (`PendingSilenceJob`, `PendingSubtitle`, `PendingVodChapterJob`,
/// etc.) finish and commit their timeline edits one stage at a time before the next stage begins.
pub fn poll(s: &mut Session) {
    if s.all_in_one_jobs.is_empty() {
        return;
    }
    poll_child_queues(s);

    let mut i = 0usize;
    while i < s.all_in_one_jobs.len() {
        let master_id = s.all_in_one_jobs[i].job;
        let master_cancelled = s.jobs.iter().find(|j| j.id == master_id).is_some_and(|j| j.progress.cancel.load(Ordering::Relaxed));
        let master_failed_early = s
            .jobs
            .iter()
            .find(|j| j.id == master_id)
            .is_some_and(|j| j.progress.finished.load(Ordering::Relaxed) && lock(&j.result).as_ref().is_some_and(std::result::Result::is_err));

        if master_failed_early {
            s.all_in_one_jobs.remove(i);
            continue;
        }

        if master_cancelled {
            if let Some(child_id) = s.all_in_one_jobs[i].waiting_on_job
                && let Some(cj) = s.jobs.iter().find(|j| j.id == child_id)
            {
                cj.progress.cancel.store(true, Ordering::Relaxed);
            }
            if let Some(mj) = s.jobs.iter().find(|j| j.id == master_id) {
                *lock(&mj.progress.status) = "Cancelled".into();
                *lock(&mj.progress.error) = Some("Cancelled".into());
                *lock(&mj.result) = Some(Err("Cancelled".into()));
                mj.progress.finished.store(true, Ordering::Relaxed);
            }
            s.all_in_one_jobs.remove(i);
            continue;
        }

        if s.all_in_one_jobs[i].epoch != s.document_epoch {
            if let Some(child_id) = s.all_in_one_jobs[i].waiting_on_job
                && let Some(cj) = s.jobs.iter().find(|j| j.id == child_id)
            {
                cj.progress.cancel.store(true, Ordering::Relaxed);
            }
            if let Some(mj) = s.jobs.iter().find(|j| j.id == master_id) {
                mj.progress.finished.store(true, Ordering::Relaxed);
            }
            s.all_in_one_jobs.remove(i);
            s.error_toast("ai.allInOne", "Orpheus All-In-One: the project was replaced; nothing was changed");
            continue;
        }

        // Wait for the background planning worker to finish building `PreparedAllInOneOutput`.
        if s.all_in_one_jobs[i].plan.is_none() {
            if !s.all_in_one_jobs[i].plan_ready.load(Ordering::Acquire) {
                i += 1;
                continue;
            }
            let Some(prep) = lock(&s.all_in_one_jobs[i].output).take() else {
                s.all_in_one_jobs.remove(i);
                continue;
            };
            s.all_in_one_jobs[i].plan = Some(prep.plan);
            s.all_in_one_jobs[i].attachments = prep.attachments;
            s.all_in_one_jobs[i].stage = PipelineStage::AttachmentsAndPreCuts;
        }

        // Handle AwaitingWhisperModel pause, Whisper download progress, or active child job wait.
        if handle_paused_or_waiting(s, i, master_id) {
            i += 1;
            continue;
        }

        // Temporarily take `pj` out of `s.all_in_one_jobs` so `advance_pipeline_step` can mutate `s`.
        let mut pj = s.all_in_one_jobs.remove(i);
        advance_pipeline_step(s, &mut pj);

        if (pj.waiting_on_job.is_some() || matches!(pj.stage, PipelineStage::AwaitingWhisperModel | PipelineStage::DownloadingWhisperModel))
            && pj.stage != PipelineStage::Done
        {
            s.all_in_one_jobs.insert(i, pj);
            i += 1;
            continue;
        }

        // Pipeline completed all stages!
        if pj.steps_applied.is_empty() {
            pj.steps_applied.push("No matching timeline editing actions recognized in prompt".into());
        }
        let used_ollama = pj.plan.as_ref().is_some_and(|pl| pl.used_ollama);
        let rep = AllInOneReport {
            seq: pj.seq_id,
            steps_applied: pj.steps_applied,
            generated_layers: 0,
            attachments_imported: pj.attachments_imported,
            wikimedia_fetched: 0,
            used_ollama,
        };
        s.all_in_one_report = Some(rep.clone());
        s.toast(format!("Orpheus All-In-One: {}", rep.steps_applied.join(" · ")));

        if let Some(mj) = s.jobs.iter().find(|j| j.id == master_id) {
            *lock(&mj.progress.status) = rep.steps_applied.join(" · ");
            mj.progress.done.store(100, Ordering::Relaxed);
            *lock(&mj.result) =
                Some(Ok(Report { frames: rep.steps_applied.len() as u64, seconds: pj.started_at.elapsed().as_secs_f64(), ..Default::default() }));
            mj.progress.finished.store(true, Ordering::Relaxed);
        }
    }
}

fn all_in_one_cmd(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "ai.allInOne";
    let prompt = str_p(p, "prompt").unwrap_or("").trim().to_string();
    let attachment_paths: Vec<String> = p
        .get("attachments")
        .and_then(Value::as_array)
        .map(|arr| arr.iter().filter_map(Value::as_str).map(str::to_string).take(MAX_ATTACHMENTS).collect())
        .unwrap_or_default();
    let inline_recipe: Option<EditingSkillRecipe> = p.get("recipe").and_then(|v| serde_json::from_value::<EditingSkillRecipe>(v.clone()).ok()).map(EditingSkillRecipe::sanitized);
    let recipe = inline_recipe.or_else(|| str_p(p, "recipeId").and_then(find_skill_recipe));

    if prompt.is_empty() && attachment_paths.is_empty() && recipe.is_none() {
        return Err(bad(cmd, "Select an Editing Skill Recipe, enter a prompt, or attach local files first"));
    }

    let ollama_url = str_p(p, "ollamaUrl").unwrap_or("").to_string();
    let preferred_whisper_model = str_p(p, "subtitleModel").map(str::to_string);
    let skip_speech_ai = bool_p(p, "skipSpeechAi").unwrap_or(false);

    let id = next_job_id(s);
    let prog = Arc::new(Progress::default());
    prog.total.store(100, Ordering::Relaxed);
    *lock(&prog.status) = match &recipe {
        Some(r) => format!("Applying Skill Recipe: {}…", r.name),
        None => "Planning Orpheus All-In-One…".into(),
    };
    let result: Arc<Mutex<Option<std::result::Result<Report, String>>>> = Arc::default();
    s.jobs.push(Job { id, label: "Orpheus All-In-One".into(), progress: prog.clone(), result: result.clone() });

    let output_slot: Arc<Mutex<Option<PreparedAllInOneOutput>>> = Arc::default();
    let plan_ready = Arc::new(AtomicBool::new(false));
    s.all_in_one_jobs.push(PendingAllInOneJob {
        job: id,
        epoch: s.document_epoch,
        prompt: prompt.clone(),
        plan_ready: plan_ready.clone(),
        output: output_slot.clone(),
        plan: None,
        attachments: Vec::new(),
        seq_id: None,
        stage: PipelineStage::Planning,
        waiting_on_job: None,
        waiting_step_success: None,
        waiting_step_fail_prefix: None,
        preferred_whisper_model,
        resolved_whisper_model: None,
        models_dir_override: None,
        resume_stage: None,
        skip_speech_ai,
        user_requested_whisper_download: false,
        whisper_download_model: crate::ai_models::COMPACT_WHISPER_MODEL_ID.to_string(),
        whisper_download_error: None,
        steps_applied: Vec::new(),
        attachments_imported: 0,
        started_at: web_time::Instant::now(),
    });

    let wait = bool_p(p, "wait").unwrap_or(false);
    let plan_ready_bg = plan_ready.clone();
    let prog_bg = prog.clone();
    let result_bg = result.clone();
    let run = move || {
        let outcome = (|| -> std::result::Result<PreparedAllInOneOutput, String> {
            check_cancelled(Some(&prog_bg))?;
            let mut plan = plan_from_recipe_and_prompt(recipe.as_ref(), &prompt, attachment_paths.len());
            if !prompt.is_empty() && !ollama_url.trim().is_empty() {
                *lock(&prog_bg.status) = "Consulting local Ollama planner…".into();
                let _ = try_plan_with_ollama(&ollama_url, &prompt, &mut plan);
            }
            prog_bg.done.store(15, Ordering::Relaxed);

            let mut attachments = Vec::new();
            for path in &attachment_paths {
                check_cancelled(Some(&prog_bg))?;
                if let Ok(meta) = std::fs::metadata(path)
                    && meta.is_file()
                    && meta.len() <= MAX_ATTACHMENT_BYTES
                    && let Ok(bytes) = std::fs::read(path)
                {
                    attachments.push(PreparedAttachment { orig_path: path.clone(), bytes: Arc::from(bytes) });
                }
            }
            if attachments.is_empty() && !attachment_paths.is_empty() && prompt.trim().is_empty() {
                return Err("None of the attached files could be read".to_string());
            }
            Ok(PreparedAllInOneOutput { plan, attachments })
        })();

        match outcome {
            Ok(prep) => {
                *lock(&output_slot) = Some(prep);
                plan_ready_bg.store(true, Ordering::Release);
            }
            Err(e) => {
                *lock(&prog_bg.error) = Some(e.clone());
                *lock(&prog_bg.status) = e.clone();
                *lock(&result_bg) = Some(Err(e));
                prog_bg.finished.store(true, Ordering::Relaxed);
            }
        }
    };

    if wait || cfg!(target_arch = "wasm32") {
        run();
        if let Some(idx) = s.all_in_one_jobs.iter().position(|j| j.job == id) {
            let pj = s.all_in_one_jobs.remove(idx);
            if let Some(prep) = lock(&pj.output).take() {
                let t0 = pj.started_at;
                match apply_all_in_one_to_session(s, prep) {
                    Ok(rep) => {
                        *lock(&prog.status) = rep.steps_applied.join(" · ");
                        prog.done.store(100, Ordering::Relaxed);
                        *lock(&result) = Some(Ok(Report { frames: rep.steps_applied.len() as u64, seconds: t0.elapsed().as_secs_f64(), ..Default::default() }));
                        prog.finished.store(true, Ordering::Relaxed);
                    }
                    Err(e) => {
                        let msg = e.to_string();
                        *lock(&prog.error) = Some(msg.clone());
                        *lock(&prog.status) = msg.clone();
                        *lock(&result) = Some(Err(msg));
                        prog.finished.store(true, Ordering::Relaxed);
                    }
                }
            }
        }
    } else {
        std::thread::Builder::new().name("orpheus-all-in-one".into()).spawn(run).map_err(|e| EngineError::Other(e.to_string()))?;
    }

    if let Some(Err(e)) = s.jobs.iter().find(|j| j.id == id).and_then(|j| lock(&j.result).clone()) {
        return Err(EngineError::Other(e));
    }

    let mut out = json!({ "job": id });
    if wait && let Some(rep) = &s.all_in_one_report {
        out["stepsApplied"] = json!(rep.steps_applied);
        out["generatedLayers"] = json!(rep.generated_layers);
        out["attachmentsImported"] = json!(rep.attachments_imported);
        out["wikimediaFetched"] = json!(rep.wikimedia_fetched);
        out["usedOllama"] = json!(rep.used_ollama);
    }
    Ok(out)
}

fn status_cmd(s: &mut Session, p: &Value) -> Result<Value> {
    let job_id = u64_p(p, "job");
    let job_state = job_id.and_then(|jid| {
        s.jobs.iter().find(|j| j.id == jid).map(|j| {
            let running = !j.progress.finished.load(Ordering::Relaxed);
            let done = j.progress.done.load(Ordering::Relaxed);
            let total = j.progress.total.load(Ordering::Relaxed).max(1);
            let status = lock(&j.progress.status).clone();
            let error = lock(&j.progress.error).clone();
            json!({
                "job": j.id,
                "running": running,
                "progress": (done as f64) / (total as f64),
                "status": status,
                "error": error,
            })
        })
    });
    let report = s.all_in_one_report.as_ref().map(|r| {
        json!({
            "stepsApplied": r.steps_applied,
            "generatedLayers": r.generated_layers,
            "attachmentsImported": r.attachments_imported,
            "wikimediaFetched": r.wikimedia_fetched,
            "usedOllama": r.used_ollama,
        })
    });
    let pending_prompts: Vec<String> = s.all_in_one_jobs.iter().map(|j| j.prompt.clone()).collect();
    let whisper_prompt = active_whisper_prompt(s);
    Ok(json!({
        "jobState": job_state,
        "report": report,
        "pendingPrompts": pending_prompts,
        "whisperPrompt": whisper_prompt,
    }))
}

fn choice_cmd(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "ai.allInOneChoice";
    let choice = str_p(p, "choice").ok_or_else(|| bad(cmd, "missing `choice` (`download` or `skip`)"))?.trim().to_ascii_lowercase();
    let target_job = u64_p(p, "job");
    let idx = s
        .all_in_one_jobs
        .iter()
        .position(|j| j.stage == PipelineStage::AwaitingWhisperModel && target_job.is_none_or(|id| j.job == id))
        .ok_or_else(|| bad(cmd, "no All-In-One job is awaiting a Whisper model choice"))?;
    let master_id = s.all_in_one_jobs[idx].job;

    match choice.as_str() {
        "skip" | "continue_without_speech" | "without_speech" => {
            let pj = &mut s.all_in_one_jobs[idx];
            pj.skip_speech_ai = true;
            pj.whisper_download_error = None;
            pj.stage = pj.resume_stage.unwrap_or(PipelineStage::Subtitles);
            if let Some(mj) = s.jobs.iter().find(|j| j.id == master_id) {
                *lock(&mj.progress.status) = "Continuing without Speech AI…".into();
            }
            poll(s);
            Ok(json!({ "job": master_id, "choice": "skip", "resumed": true }))
        }
        "download" | "download_and_continue" => {
            let model_id = str_p(p, "model").map(str::trim).filter(|m| !m.is_empty()).unwrap_or(crate::ai_models::COMPACT_WHISPER_MODEL_ID).to_string();
            let ov = s.all_in_one_jobs[idx].models_dir_override.clone();
            {
                let pj = &mut s.all_in_one_jobs[idx];
                pj.whisper_download_model = model_id.clone();
                pj.user_requested_whisper_download = true;
                pj.whisper_download_error = None;
            }
            if let Some((installed_id, _)) = crate::ai_models::detect_whisper_model(Some(&model_id), ov.as_deref()) {
                let pj = &mut s.all_in_one_jobs[idx];
                pj.resolved_whisper_model = Some(installed_id.to_string());
                pj.stage = pj.resume_stage.unwrap_or(PipelineStage::Subtitles);
                poll(s);
                return Ok(json!({ "job": master_id, "choice": "download", "installed": true, "model": installed_id, "resumed": true }));
            }
            match crate::ai_models::start_whisper_download(s, &model_id) {
                Ok(v) => {
                    if let Some(dl_id) = v.get("job").and_then(Value::as_u64) {
                        let pj = &mut s.all_in_one_jobs[idx];
                        pj.waiting_on_job = Some(dl_id);
                        pj.stage = PipelineStage::DownloadingWhisperModel;
                        if let Some(mj) = s.jobs.iter().find(|j| j.id == master_id) {
                            *lock(&mj.progress.status) = format!("Downloading Whisper AI ({model_id})…");
                        }
                        Ok(json!({ "job": master_id, "choice": "download", "downloadJob": dl_id, "model": model_id }))
                    } else {
                        let pj = &mut s.all_in_one_jobs[idx];
                        pj.resolved_whisper_model = Some(model_id.clone());
                        pj.stage = pj.resume_stage.unwrap_or(PipelineStage::Subtitles);
                        poll(s);
                        Ok(json!({ "job": master_id, "choice": "download", "installed": true, "model": model_id, "resumed": true }))
                    }
                }
                Err(e) => {
                    let msg = e.to_string();
                    s.all_in_one_jobs[idx].whisper_download_error = Some(msg.clone());
                    Err(e)
                }
            }
        }
        _ => Err(bad(cmd, format!("unknown choice `{choice}` (expected `download` or `skip`)"))),
    }
}

pub(crate) fn commands() -> Vec<CommandSpec> {
    vec![
        CommandSpec {
            id: "ai.allInOne",
            label: "Orpheus All-In-One…",
            menu: &[],
            shortcut: None,
            params: r#"{"prompt":str?,"attachments":[str]?,"ollamaUrl":str?,"subtitleModel":str?,"skipSpeechAi":bool?,"wait":bool?}"#,
            enabled: always,
            run: all_in_one_cmd,
            journal: false,
            named: NamedKeys::NONE,
        },
        CommandSpec {
            id: "ai.allInOneStatus",
            label: "Orpheus All-In-One Status",
            menu: &[],
            shortcut: None,
            params: r#"{"job":u64?}"#,
            enabled: always,
            run: status_cmd,
            journal: false,
            named: NamedKeys::NONE,
        },
        CommandSpec {
            id: "ai.allInOneChoice",
            label: "Orpheus All-In-One Speech Model Choice",
            menu: &[],
            shortcut: None,
            params: r#"{"job":u64?,"choice":"download|skip","model":str?}"#,
            enabled: always,
            run: choice_cmd,
            journal: false,
            named: NamedKeys::NONE,
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_session_with_demo() -> Session {
        let mut s = Session::default();
        s.execute("file.openDemoProject", json!({})).unwrap();
        s
    }

    #[test]
    fn planner_recognizes_english_and_bulgarian_timeline_ops() {
        let bg = plan_from_prompt("Добави субтитри на български, заглавие \"Новини\", преход и черно-бял ефект", 0);
        assert!(bg.run_subtitles);
        assert_eq!(bg.subtitle_language.as_deref(), Some("bg"));
        assert!(bg.run_text_overlay);
        assert_eq!(bg.text_overlay_content.as_deref(), Some("Новини"));
        assert_eq!(bg.transition_effect.as_deref(), Some("Cross Dissolve"));
        assert!(bg.apply_bw);

        let en = plan_from_prompt("Cut at playhead, speed up 200%, zoom in, normalize audio and add blur", 0);
        assert!(en.run_split_at_playhead);
        assert_eq!(en.speed_percent, Some(200.0));
        assert_eq!(en.zoom_scale, Some(125.0));
        assert!(en.audio_normalize);
        assert!(en.apply_blur);
    }

    #[test]
    fn executes_chained_timeline_edits_without_corkboard() {
        let mut s = make_session_with_demo();
        let res = s
            .execute(
                "ai.allInOne",
                json!({
                    "prompt": "Добави заглавие \"Епизод 1\", преход, черно-бял ефект и приближи",
                    "wait": true
                }),
            )
            .unwrap();
        let steps = res["stepsApplied"].as_array().unwrap();
        assert!(!steps.is_empty());
        assert_eq!(res["generatedLayers"].as_u64(), Some(0));

        let sid = s.state.active_sequence.unwrap();
        let seq = s.project.sequence(sid).unwrap();
        // Text overlay added on a video track, B&W + zoom applied on V1 clips.
        assert!(seq.video_tracks.iter().any(|tr| tr.items.iter().any(|it| it.name.contains("Епизод 1"))));
        assert!(seq.video_tracks[0].items[0].effects.iter().any(|e| e.effect == "black_white"));
        assert_eq!(seq.video_tracks[0].items[0].effect("motion").and_then(|e| e.param("scale")).and_then(|p| p.value.as_f64()), Some(125.0));
    }

    #[test]
    fn split_and_speed_execute_on_active_sequence() {
        let mut s = make_session_with_demo();
        let sid = s.state.active_sequence.unwrap();
        let before_count = s.project.sequence(sid).unwrap().video_tracks[0].items.len();
        let first_item = &s.project.sequence(sid).unwrap().video_tracks[0].items[0];
        let first_mid = first_item.start + Tick(first_item.duration.0 / 2);
        s.state.playheads.insert(sid, first_mid);
        let res = s.execute("ai.allInOne", json!({"prompt": "Split at playhead and set speed 200%", "wait": true})).unwrap();
        let steps = res["stepsApplied"].as_array().unwrap();
        assert!(steps.iter().any(|v| v.as_str().is_some_and(|st| st.contains("Split"))));
        assert!(steps.iter().any(|v| v.as_str().is_some_and(|st| st.contains("200%"))));
        let after_count = s.project.sequence(sid).unwrap().video_tracks[0].items.len();
        assert!(after_count > before_count);
    }

    #[test]
    fn planner_recognizes_shorts_facecam_bottom_and_subtitles_in_order() {
        let prompt = "направи формата на видеото за шортс като фейскама отиде долу и добави субтитри";
        let plan = plan_from_prompt(prompt, 0);
        assert!(plan.run_auto_reframe, "must plan ai.autoReframe for Bulgarian Shorts prompt");
        assert!(plan.reframe_split_screen, "must enable Game Stream / FaceCam split mode");
        assert!(plan.run_subtitles, "must plan ai.generateSubtitles");

        // English equivalent should plan the same Game Stream + Subtitles pipeline.
        let en = plan_from_prompt("Make a 9:16 shorts video with facecam at the bottom and add subtitles", 0);
        assert!(en.run_auto_reframe);
        assert!(en.reframe_split_screen);
        assert!(en.run_subtitles);

        // Execute on demo sequence and verify `ai.autoReframe` (Game Stream Mode) runs BEFORE text/subtitle overlays.
        let mut s = make_session_with_demo();
        let res = s
            .execute(
                "ai.allInOne",
                json!({
                    "prompt": "направи формата на видеото за шортс като фейскама отиде долу и добави заглавие \"Шортс\"",
                    "wait": true
                }),
            )
            .unwrap();
        let steps: Vec<&str> = res["stepsApplied"].as_array().unwrap().iter().filter_map(Value::as_str).collect();
        let reframe_idx = steps.iter().position(|st| st.contains("Gaming Split-Screen (9:16)"));
        let txt_idx = steps.iter().position(|st| st.contains("Added Text Overlay"));
        assert!(reframe_idx.is_some(), "expected Gaming Split-Screen step in {steps:?}");
        assert!(txt_idx.is_some(), "expected Added Text Overlay step in {steps:?}");
        assert!(reframe_idx.unwrap() < txt_idx.unwrap(), "ai.autoReframe must execute before text/subtitle overlay: {steps:?}");

        // Sequence canvas must have been resized to 9:16 (1080x1920) by autoReframe.
        let sid = s.state.active_sequence.unwrap();
        let seq = s.project.sequence(sid).unwrap();
        assert_eq!((seq.settings.width, seq.settings.height), (1080, 1920));

        // Beat Sync command is completely removed.
        assert!(crate::find_command("ai.addBeatMarkers").is_none());
    }

    #[test]
    fn async_multi_step_pipeline_sequences_silence_subtitles_and_chapters_without_drift() {
        use filmcraft_project::MarkerKind;
        use std::f32::consts::TAU;

        // Verify prompt planner parses both English and Bulgarian multi-step streamer prompts
        // WITHOUT falsely triggering `run_split_at_playhead` on "split into chapters".
        let en_plan = plan_from_prompt("cut silences, add subtitles, split into chapters, and reframe to 9:16", 0);
        assert!(en_plan.run_remove_pauses);
        assert!(en_plan.run_subtitles);
        assert!(en_plan.run_vod_chapters);
        assert!(en_plan.run_auto_reframe);
        assert!(!en_plan.run_split_at_playhead, "'split into chapters' must not trigger a playhead razor cut");

        let bg_plan = plan_from_prompt("изрежи паузите, добави субтитри, раздели на глави и направи вертикално 9:16", 0);
        assert!(bg_plan.run_remove_pauses);
        assert!(bg_plan.run_subtitles);
        assert!(bg_plan.run_vod_chapters);
        assert!(bg_plan.run_auto_reframe);
        assert!(!bg_plan.run_split_at_playhead, "'раздели на глави' must not trigger a playhead razor cut");

        // Build a 3-second sequence with a 1-second silent pause in the middle [1.0s .. 2.0s].
        let sr = 16_000u32;
        let mut samples = Vec::with_capacity(sr as usize * 3);
        for i in 0..sr {
            samples.push(((i as f32 / sr as f32) * 440.0 * TAU).sin() * 0.5);
        }
        samples.extend(std::iter::repeat_n(0.0_f32, sr as usize));
        for i in 0..sr {
            samples.push(((i as f32 / sr as f32) * 440.0 * TAU).sin() * 0.5);
        }
        let wav = filmcraft_media::wav::write_wav16(&samples, 1, sr);

        let mut s = Session::default();
        let audio_item = crate::commands::import_bytes(&mut s, "vod_pause.wav", wav.into(), None).unwrap();
        s.state.project_selection = vec![audio_item];
        s.execute("file.newSequenceFromClip", json!({"items": [audio_item.0]})).unwrap();
        let bars = s.execute("file.newBarsAndTone", json!({"duration": 3.0})).unwrap()["item"].as_u64().unwrap();
        let seq_id = s.state.active_sequence.unwrap();
        let a_clip = s.active_sequence().unwrap().audio_tracks[0].items[0].id;
        s.edit_sequence("Link Video", |q, ctx, _| {
            let v_id = ClipId(ctx.alloc());
            let mut v_item = q.audio_tracks[0].items[0].clone();
            v_item.id = v_id;
            v_item.item = ItemId(bars);
            v_item.link = Some(a_clip.0);
            q.video_tracks[0].items.push(v_item);
            q.audio_tracks[0].items[0].link = Some(a_clip.0);
            Ok(())
        })
        .unwrap();

        let dur_before = s.project.sequence(seq_id).unwrap().duration();
        assert!((dur_before.seconds() - 3.0).abs() < 0.05);

        // Dispatch `ai.allInOne` in async UI mode (`wait: false`) and drive the state machine via `poll(&mut s)`.
        let out = s
            .execute(
                "ai.allInOne",
                json!({
                    "prompt": "cut silences, split into chapters, and reframe to 9:16",
                    "wait": false
                }),
            )
            .unwrap();
        let master_job_id = out["job"].as_u64().unwrap();

        let deadline = web_time::Instant::now() + Duration::from_secs(10);
        while s.all_in_one_jobs.iter().any(|j| j.job == master_job_id) {
            assert!(web_time::Instant::now() < deadline, "async multi-step pipeline timed out");
            // When `silence_jobs` is active, downstream `vod_chapters_jobs` and `auto_reframe_jobs` must NOT have started yet!
            if !s.silence_jobs.is_empty() {
                assert!(s.auto_reframe_jobs.is_empty(), "autoReframe must wait for silence removal to finish");
                assert!(s.vod_chapters_jobs.is_empty(), "vodChapters must wait for silence removal to finish");
            }
            // When `auto_reframe_jobs` is active, `vod_chapters_jobs` must NOT have started yet!
            if !s.auto_reframe_jobs.is_empty() {
                assert!(s.vod_chapters_jobs.is_empty(), "vodChapters must wait for autoReframe to finish");
            }
            if active_whisper_prompt(&s).is_some() {
                s.execute("ai.allInOneChoice", json!({"job": master_job_id, "choice": "skip"})).unwrap();
            }
            poll(&mut s);
            std::thread::sleep(Duration::from_millis(2));
        }

        let rep = s.all_in_one_report.as_ref().expect("AllInOneReport must be populated");
        let steps = &rep.steps_applied;
        let silence_pos = steps.iter().position(|st| st.contains("Removed silences")).expect("Removed silences step");
        let reframe_pos = steps.iter().position(|st| st.contains("Auto-Reframe (9:16)")).expect("Auto-Reframe step");
        let chap_pos = steps.iter().position(|st| st.contains("Stream VOD Chapterizer")).expect("VOD Chapterizer step");

        // Verify strict execution order: RemovePauses -> AutoReframe -> VodChapters
        assert!(silence_pos < reframe_pos, "RemovePauses must finish before AutoReframe: {steps:?}");
        assert!(reframe_pos < chap_pos, "AutoReframe must finish before VodChapters: {steps:?}");

        // Verify timeline was rippled (~2.16s after removing ~0.84s pause), reframed to 9:16 (1080x1920),
        // and chapter markers end at the post-ripple duration (NOT the old 3.0s duration!).
        let seq_after = s.project.sequence(seq_id).unwrap();
        let dur_after = seq_after.duration();
        assert!(dur_after < dur_before, "sequence must be shortened by silence removal");
        assert_eq!((seq_after.settings.width, seq_after.settings.height), (1080, 1920));
        let chapter_markers: Vec<_> = seq_after.markers.iter().filter(|m| m.kind == MarkerKind::Chapter).collect();
        assert!(!chapter_markers.is_empty(), "VOD chapterizer must attach chapter markers");
        for m in chapter_markers {
            assert!(
                (m.start + m.duration) <= dur_after + Tick::from_seconds_f64(0.05),
                "chapter marker end ({:.2}s) must match post-ripple duration ({:.2}s) with zero drift",
                (m.start + m.duration).seconds(),
                dur_after.seconds()
            );
        }
    }

    #[test]
    fn awaiting_whisper_model_pauses_and_resumes_on_model_present_or_skip() {
        use filmcraft_project::MarkerKind;

        let temp_models = tempfile::tempdir().unwrap();
        let models_dir = temp_models.path().to_path_buf();

        // --- Case A: Missing Whisper model -> pauses in AwaitingWhisperModel -> user chooses "skip" ---
        let mut s = make_session_with_demo();
        let out = s
            .execute(
                "ai.allInOne",
                json!({
                    "prompt": "add subtitles, split into chapters, find viral clips, and add title \"Demo\"",
                    "wait": false
                }),
            )
            .unwrap();
        let master_id = out["job"].as_u64().unwrap();
        s.all_in_one_jobs.iter_mut().find(|j| j.job == master_id).unwrap().models_dir_override = Some(models_dir.clone());

        let deadline = web_time::Instant::now() + Duration::from_secs(10);
        let prompt = loop {
            assert!(web_time::Instant::now() < deadline, "timed out waiting for AwaitingWhisperModel pause");
            poll(&mut s);
            if let Some(wp) = active_whisper_prompt(&s) {
                break wp;
            }
            std::thread::sleep(Duration::from_millis(2));
        };

        assert_eq!(prompt.job_id, master_id);
        assert!(!prompt.downloading);
        assert_eq!(prompt.model_id, crate::ai_models::COMPACT_WHISPER_MODEL_ID);
        assert_eq!(prompt.approx_mb, 142);
        assert_eq!(prompt.requested_features, vec!["Subtitles", "VOD Chapters", "Viral Clips"]);
        assert!(s.all_in_one_report.is_none(), "pipeline must stay paused until user chooses");

        let status = s.execute("ai.allInOneStatus", json!({"job": master_id})).unwrap();
        assert_eq!(status["whisperPrompt"]["modelId"].as_str(), Some("base"));
        assert_eq!(status["whisperPrompt"]["approxMb"].as_u64(), Some(142));

        let choice_res = s.execute("ai.allInOneChoice", json!({"job": master_id, "choice": "skip"})).unwrap();
        assert_eq!(choice_res["choice"].as_str(), Some("skip"));
        assert_eq!(choice_res["resumed"].as_bool(), Some(true));

        let deadline = web_time::Instant::now() + Duration::from_secs(10);
        while s.all_in_one_jobs.iter().any(|j| j.job == master_id) {
            assert!(web_time::Instant::now() < deadline, "timed out waiting for skipped-speech pipeline to finish");
            poll(&mut s);
            std::thread::sleep(Duration::from_millis(2));
        }

        assert!(active_whisper_prompt(&s).is_none());
        let rep = s.all_in_one_report.as_ref().expect("AllInOneReport must be populated after skip");
        assert!(rep.steps_applied.iter().any(|st| st.contains("Skipped AI Subtitles")), "expected skipped subtitles in {:?}", rep.steps_applied);
        assert!(
            rep.steps_applied.iter().any(|st| st.contains("Stream VOD Chapterizer (visual-only)")),
            "expected visual-only VOD chapters in {:?}",
            rep.steps_applied
        );
        assert!(rep.steps_applied.iter().any(|st| st.contains("Skipped AI Viral Clip Finder")), "expected skipped viral clips in {:?}", rep.steps_applied);
        assert!(rep.steps_applied.iter().any(|st| st.contains("Added Text Overlay: \"Demo\"")), "expected final text overlay in {:?}", rep.steps_applied);

        // --- Case B: Missing Whisper model -> pauses -> resumes automatically once model appears on disk ---
        let mut s2 = make_session_with_demo();
        let seq_id = s2.state.active_sequence.unwrap();
        let out2 = s2
            .execute(
                "ai.allInOne",
                json!({
                    "prompt": "split into chapters and add title \"AfterDownload\"",
                    "wait": false
                }),
            )
            .unwrap();
        let master_id2 = out2["job"].as_u64().unwrap();
        s2.all_in_one_jobs.iter_mut().find(|j| j.job == master_id2).unwrap().models_dir_override = Some(models_dir.clone());

        let deadline = web_time::Instant::now() + Duration::from_secs(10);
        loop {
            assert!(web_time::Instant::now() < deadline, "timed out waiting for VOD chapter AwaitingWhisperModel pause");
            poll(&mut s2);
            if active_whisper_prompt(&s2).is_some() {
                break;
            }
            std::thread::sleep(Duration::from_millis(2));
        }

        assert!(
            s2.project.sequence(seq_id).unwrap().markers.iter().all(|m| m.kind != MarkerKind::Chapter),
            "chapters must not be created while paused awaiting Whisper model"
        );

        // Simulate the local Whisper `base` model finishing download into `models_dir`.
        std::fs::write(models_dir.join("ggml-base.bin"), b"ggml-base-test-weights").unwrap();

        let deadline = web_time::Instant::now() + Duration::from_secs(10);
        while s2.all_in_one_jobs.iter().any(|j| j.job == master_id2) {
            assert!(web_time::Instant::now() < deadline, "timed out waiting for resumed pipeline to finish");
            poll(&mut s2);
            std::thread::sleep(Duration::from_millis(2));
        }

        assert!(active_whisper_prompt(&s2).is_none());
        let rep2 = s2.all_in_one_report.as_ref().expect("AllInOneReport must be populated after resume");
        assert!(
            rep2.steps_applied.iter().any(|st| st == "Stream VOD Chapterizer"),
            "expected normal VOD chapterizer after model appeared: {:?}",
            rep2.steps_applied
        );
        assert!(
            rep2.steps_applied.iter().any(|st| st.contains("Added Text Overlay: \"AfterDownload\"")),
            "expected final text overlay after resume: {:?}",
            rep2.steps_applied
        );
        assert!(
            s2.project.sequence(seq_id).unwrap().markers.iter().any(|m| m.kind == MarkerKind::Chapter),
            "resumed VOD chapterizer must create chapter markers"
        );
    }

    #[test]
    fn editing_skill_recipes_map_deterministically_and_load_custom_skills() {
        let builtins = builtin_skill_recipes();
        assert_eq!(builtins.len(), 4);

        // 1. Dynamic Talking Head (Editor V1 Style)
        let talking = builtins.iter().find(|r| r.id == "dynamic-talking-head").unwrap();
        let p_talk = plan_from_recipe_and_prompt(Some(talking), "", 0);
        assert!(p_talk.run_remove_pauses);
        assert_eq!(p_talk.silence_threshold_db, Some(-38.0));
        assert_eq!(p_talk.min_pause_ms, Some(350.0));
        assert_eq!(p_talk.zoom_punch_scale, Some(106.0));
        assert_eq!(p_talk.zoom_punch_interval_sec, Some(7.0));
        assert!(p_talk.run_audio_enhance && p_talk.audio_normalize);
        assert_eq!(p_talk.audio_target_lufs, Some(-14.0));
        assert_eq!(p_talk.audio_peak_db, Some(-3.0));
        assert!(p_talk.run_subtitles);
        assert_eq!(p_talk.subtitle_style.as_deref(), Some("tiktok"));
        assert!(!p_talk.run_auto_reframe);

        // 2. Gaming Highlight 9:16 (Shorts / TikTok)
        let gaming = builtins.iter().find(|r| r.id == "gaming-highlight-9x16").unwrap();
        let p_game = plan_from_recipe_and_prompt(Some(gaming), "add title \"Clutch\"", 0);
        assert!(p_game.run_remove_pauses);
        assert_eq!(p_game.silence_threshold_db, Some(-34.0));
        assert_eq!(p_game.min_pause_ms, Some(400.0));
        assert!(p_game.run_auto_reframe);
        assert_eq!(p_game.reframe_mode.as_deref(), Some("smartGameplayCenter"));
        assert_eq!(p_game.subtitle_style.as_deref(), Some("reels"));
        assert_eq!(p_game.audio_peak_db, Some(-3.0));
        assert!(p_game.run_text_overlay);
        assert_eq!(p_game.text_overlay_content.as_deref(), Some("Clutch"));

        // 3. Clean Podcast / Commentary (zero zoom keyframes)
        let podcast = builtins.iter().find(|r| r.id == "clean-podcast").unwrap();
        let p_pod = plan_from_recipe_and_prompt(Some(podcast), "", 0);
        assert_eq!(p_pod.min_pause_ms, Some(650.0));
        assert_eq!(p_pod.audio_target_lufs, Some(-16.0));
        assert_eq!(p_pod.zoom_punch_scale, None);
        assert_eq!(p_pod.subtitle_style.as_deref(), Some("sentences"));

        // 4. Fast Tutorial / Screen-Share (108% every 12s)
        let tutorial = builtins.iter().find(|r| r.id == "fast-tutorial").unwrap();
        let p_tut = plan_from_recipe_and_prompt(Some(tutorial), "", 0);
        assert_eq!(p_tut.min_pause_ms, Some(400.0));
        assert_eq!(p_tut.zoom_punch_scale, Some(108.0));
        assert_eq!(p_tut.zoom_punch_interval_sec, Some(12.0));
        assert_eq!(p_tut.audio_target_lufs, Some(-16.0));

        // 5. Rhythmic zoom-punch keyframes execute on a real timeline for Dynamic Talking Head,
        //    and produce 0 keyframes for Clean Podcast.
        let mut s_talk = make_session_with_demo();
        let seq_id = s_talk.state.active_sequence.unwrap();
        let mut talk_no_sub = talking.clone();
        talk_no_sub.generate_subtitles = false;
        talk_no_sub.remove_pauses = false;
        talk_no_sub.enhance_audio = false;
        s_talk.execute("ai.allInOne", json!({"recipe": talk_no_sub, "wait": true})).unwrap();
        let clip_kfs: usize = s_talk
            .project
            .sequence(seq_id)
            .unwrap()
            .video_tracks
            .iter()
            .flat_map(|tr| tr.items.iter())
            .filter_map(|it| it.effect("motion").and_then(|e| e.params.get("scale")).map(|p| p.keyframes.len()))
            .sum();
        assert!(clip_kfs >= 2, "expected rhythmic 106% zoom-punch keyframes on demo sequence, got {clip_kfs}");

        let mut s_pod = make_session_with_demo();
        let seq_id2 = s_pod.state.active_sequence.unwrap();
        let mut pod_no_sub = podcast.clone();
        pod_no_sub.generate_subtitles = false;
        pod_no_sub.remove_pauses = false;
        pod_no_sub.enhance_audio = false;
        s_pod.execute("ai.allInOne", json!({"recipe": pod_no_sub, "wait": true})).unwrap();
        let pod_kfs: usize = s_pod
            .project
            .sequence(seq_id2)
            .unwrap()
            .video_tracks
            .iter()
            .flat_map(|tr| tr.items.iter())
            .filter_map(|it| it.effect("motion").and_then(|e| e.params.get("scale")).map(|p| p.keyframes.len()))
            .sum();
        assert_eq!(pod_kfs, 0, "Clean Podcast must place 0 zoom keyframes");

        // 6. Custom skills directory auto-creates README.md and loads both .json and .md recipes cleanly.
        let tmp = tempfile::tempdir().unwrap();
        let skills_path = tmp.path().join("skills");
        ensure_skills_dir_with_template(&skills_path).unwrap();
        assert!(skills_path.join("README.md").is_file());

        std::fs::write(
            skills_path.join("my_custom.json"),
            r#"{"id":"my-custom","name":"My Custom Edit","removePauses":true,"silenceThresholdDb":-35.0,"minPauseMs":320.0,"zoomPunchScale":110.0,"zoomPunchIntervalSec":6.0,"audioNormalize":true,"audioPeakDb":-2.0,"generateSubtitles":true,"subtitleStyle":"tiktok","aspectRatio":"9:16","autoReframe":true,"reframeMode":"smartGameplayCenter"}"#,
        )
        .unwrap();
        std::fs::write(
            skills_path.join("vlog_skill.md"),
            "---\nname: Fast Vlog\ntagline: Custom MD\nremove_pauses: true\nsilence_threshold_db: -37\nmin_pause_ms: 360\nzoom_punch_scale: 105\nzoom_punch_interval_sec: 9\naudio_target_lufs: -14\ngenerate_subtitles: true\nsubtitle_style: sentences\n---\n",
        )
        .unwrap();

        let loaded = load_custom_recipes_from_dir(&skills_path);
        assert_eq!(loaded.len(), 2, "expected 2 custom recipes (README.md skipped), got {loaded:?}");
        let json_r = loaded.iter().find(|r| r.id == "my-custom").unwrap();
        assert!(json_r.is_custom && json_r.auto_reframe && json_r.zoom_punch_scale == Some(110.0));
        let md_r = loaded.iter().find(|r| r.name == "Fast Vlog").unwrap();
        assert!(md_r.is_custom && md_r.remove_pauses && md_r.audio_target_lufs == Some(-14.0) && md_r.zoom_punch_scale == Some(105.0));
    }
}

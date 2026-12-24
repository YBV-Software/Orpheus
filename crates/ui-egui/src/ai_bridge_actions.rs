//! Unified Action Registry for the Orpheus Multi-Agent AI Bridge.
//!
//! Exposes a JSON-serializable catalog (`list_actions`) and single execution path
//! (`execute_action`) covering inspection, media/SFX, timeline editing, audio, captions/visuals,
//! transport, and export — routing every mutation through `Session::execute` so Undo/Redo and
//! Ghost Cursors stay 100% consistent with the native UI.

use filmcraft_engine::Session;
use filmcraft_engine::sfx_pack::CreatorSfx;
use filmcraft_project::{ClipId, ItemKind, MediaRef};
use filmcraft_time::{TICKS_PER_SECOND, Tick};
use serde_json::{Value, json};

use crate::FilmcraftApp;
use crate::ai_bridge::{ActionCategory, build_timeline_state, run_add_caption, run_cut_dead_air, run_trim_clip};

/// Static descriptor for one action in the unified AI Bridge registry.
pub struct ActionSpec {
    pub name: &'static str,
    pub category: ActionCategory,
    pub read_only: bool,
    pub description: &'static str,
    pub params: &'static str,
}

/// Complete catalog of actions exposed via `list_actions` and `execute_action`.
pub const ACTIONS: &[ActionSpec] = &[
    // Inspection (read-only)
    ActionSpec { name: "get_timeline_state", category: ActionCategory::Timeline, read_only: true, description: "Read active sequence, tracks, clips, captions, and playhead.", params: "{}" },
    ActionSpec { name: "list_media", category: ActionCategory::Timeline, read_only: true, description: "List all media/sequence items in the project bin.", params: "{}" },
    ActionSpec { name: "get_clip_properties", category: ActionCategory::Timeline, read_only: true, description: "Inspect a clip's timing, speed, enabled state, and effects.", params: r#"{"clip_id": u64}"# },
    ActionSpec { name: "get_export_settings", category: ActionCategory::Export, read_only: true, description: "Read current Export Mode preset, format, resolution, and output path.", params: "{}" },
    ActionSpec { name: "list_sfx", category: ActionCategory::Audio, read_only: true, description: "List built-in procedural Creator SFX IDs (pop, whoosh, bass_hit, bell_ding, shutter, sub_riser).", params: "{}" },
    // Media & SFX
    ActionSpec { name: "import_media", category: ActionCategory::Timeline, read_only: false, description: "Import one or more local media files into the project bin.", params: r#"{"path": str} | {"paths": [str]}"# },
    ActionSpec { name: "add_clip", category: ActionCategory::Timeline, read_only: false, description: "Place a project bin item onto the active timeline.", params: r#"{"item_id": u64, "seconds": f64?, "track": str?}"# },
    ActionSpec { name: "add_sfx", category: ActionCategory::Audio, read_only: false, description: "Synthesize and insert a Creator SFX onto the timeline.", params: r#"{"sfx": "pop|whoosh|bass_hit|bell_ding|shutter|sub_riser", "seconds": f64?}"# },
    // Timeline Editing
    ActionSpec { name: "split_clip", category: ActionCategory::Timeline, read_only: false, description: "Split/razor a clip (or targeted tracks) at a given time in seconds.", params: r#"{"seconds": f64, "clip_id": u64?, "track": str?}"# },
    ActionSpec { name: "trim_clip", category: ActionCategory::Timeline, read_only: false, description: "Trim a clip's start and/or end time (seconds).", params: r#"{"clip_id": u64, "start": f64?, "end": f64?}"# },
    ActionSpec { name: "move_clip", category: ActionCategory::Timeline, read_only: false, description: "Move a clip to a destination track and time (seconds).", params: r#"{"clip_id": u64, "track": str|u64, "seconds": f64, "insert": bool?}"# },
    ActionSpec { name: "delete_clip", category: ActionCategory::Timeline, read_only: false, description: "Delete (or ripple-delete) a clip from the timeline.", params: r#"{"clip_id": u64, "ripple": bool?}"# },
    ActionSpec { name: "cut_dead_air", category: ActionCategory::Audio, read_only: false, description: "Detect and ripple-remove silent pauses longer than threshold_sec.", params: r#"{"threshold_sec": f64?, "threshold_db": f64?, "padding_ms": f64?}"# },
    // Audio
    ActionSpec { name: "set_volume", category: ActionCategory::Audio, read_only: false, description: "Set an audio clip's gain in dB.", params: r#"{"clip_id": u64, "db": f64}"# },
    ActionSpec { name: "add_audio_fade", category: ActionCategory::Audio, read_only: false, description: "Apply the default audio crossfade/fade transition.", params: r#"{"clip_id": u64?, "seconds": f64?}"# },
    ActionSpec { name: "mute_track", category: ActionCategory::Audio, read_only: false, description: "Mute or unmute an audio track strip (e.g. 'A1').", params: r#"{"track": str|u64, "muted": bool}"# },
    ActionSpec { name: "normalize_audio", category: ActionCategory::Audio, read_only: false, description: "Normalize audio clip peak to target_db (default -1.0 dB).", params: r#"{"clip_id": u64?, "target_db": f64?}"# },
    // Captions & Visuals
    ActionSpec { name: "add_caption", category: ActionCategory::Captions, read_only: false, description: "Add a caption cue from start to end seconds.", params: r#"{"text": str, "start": f64, "end": f64, "color": str?}"# },
    ActionSpec {name: "generate_subtitles",category: ActionCategory::Captions,read_only: false,description: "Generate subtitles using Orpheus's built-in offline Whisper engine. Always pass explicit `language` (e.g. 'bg' for Bulgarian, 'en' for English, or 'auto').",params: r#"{"language": "bg|en|auto"?, "style": "reels|tiktok|sentences"?, "model": "tiny|base|small|medium|large-v3-turbo"?}"#,
},

    ActionSpec { name: "edit_caption", category: ActionCategory::Captions, read_only: false, description: "Edit an existing caption's text or speaker.", params: r#"{"caption_id": u64, "text": str?, "speaker": str?}"# },
    ActionSpec { name: "apply_transition", category: ActionCategory::Timeline, read_only: false, description: "Apply the default video transition (e.g. Cross Dissolve).", params: r#"{"clip_id": u64?, "seconds": f64?}"# },
    ActionSpec { name: "set_aspect_ratio", category: ActionCategory::Timeline, read_only: false, description: "Change active sequence aspect ratio ('16:9', '9:16', '1:1', '4:5') or explicit width/height.", params: r#"{"aspect": str?} | {"width": u32, "height": u32}"# },
    // Transport & Export
    ActionSpec { name: "set_playhead", category: ActionCategory::Timeline, read_only: false, description: "Move the timeline playhead to a time in seconds.", params: r#"{"seconds": f64}"# },
    ActionSpec { name: "undo", category: ActionCategory::Timeline, read_only: false, description: "Undo the last edit step.", params: "{}" },
    ActionSpec { name: "redo", category: ActionCategory::Timeline, read_only: false, description: "Redo the last undone edit step.", params: "{}" },
    ActionSpec { name: "export_video", category: ActionCategory::Export, read_only: false, description: "Export the active sequence to a video file.", params: r#"{"path": str, "preset": str?, "wait": bool?}"# },
];

/// Whether `name` is a read-only inspection action (executes immediately without cursor travel).
pub fn is_read_only(name: &str) -> bool {
    matches!(name, "list_actions" | "get_timeline_state" | "list_media" | "get_clip_properties" | "get_export_settings" | "list_sfx" | "ping")
}

/// Whether `name` manages undo history itself (`undo` / `redo` must not be collapsed into a new undo step).
pub fn bypasses_undo_grouping(name: &str) -> bool {
    matches!(name, "undo" | "redo" | "set_playhead")
}

/// Serialize the full action catalog for MCP `list_actions()`.
pub fn build_action_catalog() -> Value {
    let list: Vec<Value> = ACTIONS
        .iter()
        .map(|a| {
            json!({
                "name": a.name,
                "category": a.category.label(),
                "readOnly": a.read_only,
                "description": a.description,
                "params": a.params,
            })
        })
        .collect();
    json!({ "count": list.len(), "actions": list })
}

/// Execute any read-only inspection action against `app`.
pub fn execute_read_only(app: &FilmcraftApp, name: &str, params: &Value) -> Result<Value, String> {
    match name {
        "list_actions" => Ok(build_action_catalog()),
        "get_timeline_state" => build_timeline_state(&app.session),
        "list_media" => Ok(build_media_list(&app.session)),
        "get_clip_properties" => build_clip_properties(&app.session, params),
        "get_export_settings" => Ok(build_export_settings(app)),
        "list_sfx" => Ok(build_sfx_list()),
        other => Err(format!("unknown read-only action `{other}`")),
    }
}

/// Execute any mutating or session action (ungrouped; caller handles undo grouping when needed).
pub fn execute_session_action(session: &mut Session, method: &str, params: &Value) -> Result<Value, String> {
    match method {
        // Inspection fallback when called inside batch_actions
        "list_actions" => Ok(build_action_catalog()),
        "get_timeline_state" => build_timeline_state(session),
        "list_media" => Ok(build_media_list(session)),
        "get_clip_properties" => build_clip_properties(session, params),
        "list_sfx" => Ok(build_sfx_list()),
        // Media & SFX
        "import_media" => run_import_media(session, params),
        "add_clip" => run_add_clip(session, params),
        "add_sfx" => run_add_sfx(session, params),
        // Timeline Editing
        "split_clip" => run_split_clip(session, params),
        "trim_clip" => run_trim_clip(session, params),
        "move_clip" => run_move_clip(session, params),
        "delete_clip" => run_delete_clip(session, params),
        "cut_dead_air" => run_cut_dead_air(session, params),
        // Audio
        "set_volume" => run_set_volume(session, params),
        "add_audio_fade" => run_add_audio_fade(session, params),
        "mute_track" => run_mute_track(session, params),
        "normalize_audio" => run_normalize_audio(session, params),
        // Captions & Visuals
        "add_caption" => run_add_caption(session, params),
        "generate_subtitles" => run_generate_subtitles(session, params),
        "edit_caption" => run_edit_caption(session, params),
        "apply_transition" => run_apply_transition(session, params),
        "set_aspect_ratio" => run_set_aspect_ratio(session, params),
        // Transport & Export
        "set_playhead" => run_set_playhead(session, params),
        "undo" => Ok(json!({ "undone": session.undo() })),
        "redo" => Ok(json!({ "redone": session.redo() })),
        "export_video" => run_export_video(session, params),
        other => Err(format!("unknown AI Bridge action `{other}` — call `list_actions` to inspect available actions")),
    }
}

// ------------------------------------------------------------------ Inspection Builders

fn build_media_list(session: &Session) -> Value {
    let to_sec = |t: Tick| t.0 as f64 / TICKS_PER_SECOND as f64;
    let items: Vec<Value> = session
        .project
        .items
        .iter()
        .map(|(&id, item)| {
            let (kind, path, dur) = match &item.kind {
                ItemKind::Media(m) => {
                    let p = match &m.media {
                        MediaRef::File { path } => Some(path.clone()),
                        MediaRef::Generator(_) => None,
                    };
                    ("media", p, to_sec(m.info.duration))
                }
                ItemKind::Sequence(q) => ("sequence", None, to_sec(q.duration())),
                ItemKind::Subclip { range, .. } => ("subclip", None, to_sec(range.duration)),
                ItemKind::AdjustmentLayer { duration, .. } => ("adjustment", None, to_sec(*duration)),
                ItemKind::Graphic { .. } => ("graphic", None, 0.0),
            };
            json!({
                "item_id": id.0,
                "name": item.name,
                "kind": kind,
                "duration_sec": dur,
                "path": path,
            })
        })
        .collect();
    json!({ "count": items.len(), "items": items })
}

fn build_clip_properties(session: &Session, params: &Value) -> Result<Value, String> {
    let clip_id = params.get("clip_id").or_else(|| params.get("clip")).and_then(Value::as_u64).ok_or_else(|| "get_clip_properties requires `clip_id`".to_string())?;
    let seq = session.active_sequence().ok_or_else(|| "no active sequence".to_string())?;
    let (track_id, it) = seq.find_item(ClipId(clip_id)).ok_or_else(|| format!("clip {clip_id} not found"))?;
    let to_sec = |t: Tick| t.0 as f64 / TICKS_PER_SECOND as f64;
    let effects: Vec<Value> = it.effects.iter().map(|e| json!({ "id": e.effect, "enabled": e.enabled })).collect();
    Ok(json!({
        "clip_id": it.id.0,
        "item_id": it.item.0,
        "track_id": track_id.0,
        "name": it.name,
        "start": to_sec(it.start),
        "end": to_sec(it.end()),
        "duration": to_sec(it.duration),
        "source_in": to_sec(it.source_in),
        "speed": it.speed,
        "reverse": it.reverse,
        "enabled": it.enabled,
        "effects": effects,
    }))
}

fn build_export_settings(app: &FilmcraftApp) -> Value {
    let ex = &app.ui.export;
    let presets: Vec<String> = app.session.export_presets.all().iter().map(|p| p.name.clone()).collect();
    json!({
        "preset": ex.preset,
        "fileName": ex.file_name,
        "location": ex.location,
        "range": ex.range,
        "settings": serde_json::to_value(&ex.settings).unwrap_or_default(),
        "availablePresets": presets,
    })
}

fn build_sfx_list() -> Value {
    let list: Vec<Value> = CreatorSfx::ALL.iter().map(|s| json!({ "id": s.as_id(), "label": s.label() })).collect();
    json!({ "count": list.len(), "sfx": list })
}

// ------------------------------------------------------------------ Action Runners

fn run_import_media(session: &mut Session, params: &Value) -> Result<Value, String> {
    let paths: Vec<Value> = if let Some(arr) = params.get("paths").and_then(Value::as_array) {
        arr.clone()
    } else if let Some(p) = params.get("path").and_then(Value::as_str) {
        vec![json!(p)]
    } else {
        return Err("import_media requires `path` (string) or `paths` (array of strings)".into());
    };
    session.execute("file.import", json!({ "paths": paths })).map_err(|e| e.to_string())
}

fn run_add_clip(session: &mut Session, params: &Value) -> Result<Value, String> {
    let item_id = params.get("item_id").or_else(|| params.get("item")).and_then(Value::as_u64).ok_or_else(|| "add_clip requires integer `item_id`".to_string())?;
    let mut p = json!({ "item": item_id });
    if let Some(sec) = params.get("seconds").or_else(|| params.get("time")).and_then(Value::as_f64) {
        p["seconds"] = json!(sec);
    }
    if let Some(tr) = params.get("track") {
        p["track"] = tr.clone();
    }
    session.execute("timeline.place", p).map_err(|e| e.to_string())
}

fn run_add_sfx(session: &mut Session, params: &Value) -> Result<Value, String> {
    let sfx = params.get("sfx").and_then(Value::as_str).ok_or_else(|| "add_sfx requires `sfx` id (call `list_sfx`)".to_string())?;
    if let Some(sec) = params.get("seconds").or_else(|| params.get("time")).and_then(Value::as_f64)
        && sec.is_finite()
        && sec >= 0.0
    {
        let _ = session.execute("playhead.set", json!({ "seconds": sec }));
    }
    session.execute("ai.insertCreatorSfx", json!({ "sfx": sfx })).map_err(|e| e.to_string())
}

fn run_split_clip(session: &mut Session, params: &Value) -> Result<Value, String> {
    let sec = params
        .get("seconds")
        .or_else(|| params.get("time"))
        .and_then(Value::as_f64)
        .ok_or_else(|| "split_clip requires `seconds` (number)".to_string())?;
    if !sec.is_finite() || sec < 0.0 {
        return Err("`seconds` must be a non-negative finite number".into());
    }
    let tick = Tick::from_seconds_f64(sec);
    if let Some(cid) = params.get("clip_id").or_else(|| params.get("clip")).and_then(Value::as_u64) {
        let mut p = json!({ "time": tick.0, "clip": cid });
        if let Some(tr) = params.get("track") {
            p["track"] = tr.clone();
        }
        session.execute("timeline.razor", p).map_err(|e| e.to_string())
    } else {
        session.execute("sequence.addEdit", json!({ "seconds": sec })).map_err(|e| e.to_string())
    }
}

fn run_move_clip(session: &mut Session, params: &Value) -> Result<Value, String> {
    let cid = params.get("clip_id").or_else(|| params.get("clip")).and_then(Value::as_u64).ok_or_else(|| "move_clip requires `clip_id`".to_string())?;
    let sec = params.get("seconds").or_else(|| params.get("time")).and_then(Value::as_f64).ok_or_else(|| "move_clip requires `seconds`".to_string())?;
    if !sec.is_finite() || sec < 0.0 {
        return Err("`seconds` must be a non-negative finite number".into());
    }
    let track = params.get("track").cloned().unwrap_or_else(|| json!("V1"));
    let insert = params.get("insert").and_then(Value::as_bool).unwrap_or(false);
    session
        .execute("timeline.move", json!({ "moves": [{ "clip": cid, "track": track, "time": { "seconds": sec } }], "insert": insert }))
        .map_err(|e| e.to_string())
}

fn run_delete_clip(session: &mut Session, params: &Value) -> Result<Value, String> {
    let cid = params.get("clip_id").or_else(|| params.get("clip")).and_then(Value::as_u64).ok_or_else(|| "delete_clip requires `clip_id`".to_string())?;
    let ripple = params.get("ripple").and_then(Value::as_bool).unwrap_or(false);
    let cmd = if ripple { "edit.rippleDelete" } else { "edit.clear" };
    session.execute(cmd, json!({ "clips": [cid] })).map_err(|e| e.to_string())
}

fn run_set_volume(session: &mut Session, params: &Value) -> Result<Value, String> {
    let cid = params.get("clip_id").or_else(|| params.get("clip")).and_then(Value::as_u64).ok_or_else(|| "set_volume requires `clip_id`".to_string())?;
    let db = params.get("db").and_then(Value::as_f64).ok_or_else(|| "set_volume requires numeric `db`".to_string())?;
    if !db.is_finite() {
        return Err("`db` must be a finite number".into());
    }
    session.execute("clip.audioGain", json!({ "clips": [cid], "mode": "set", "db": db })).map_err(|e| e.to_string())
}

fn run_add_audio_fade(session: &mut Session, params: &Value) -> Result<Value, String> {
    if let Some(sec) = params.get("seconds").and_then(Value::as_f64)
        && sec.is_finite()
        && sec >= 0.0
    {
        let _ = session.execute("playhead.set", json!({ "seconds": sec }));
    }
    let mut p = json!({});
    if let Some(cid) = params.get("clip_id").or_else(|| params.get("clip")).and_then(Value::as_u64) {
        p["clips"] = json!([cid]);
    }
    session.execute("sequence.applyAudioTransition", p).map_err(|e| e.to_string())
}

fn run_mute_track(session: &mut Session, params: &Value) -> Result<Value, String> {
    let track = params.get("track").cloned().ok_or_else(|| "mute_track requires `track` (e.g. 'A1')".to_string())?;
    let muted = params.get("muted").and_then(Value::as_bool).ok_or_else(|| "mute_track requires boolean `muted`".to_string())?;
    session.execute("mixer.setStrip", json!({ "strip": track, "mute": muted })).map_err(|e| e.to_string())
}

fn run_normalize_audio(session: &mut Session, params: &Value) -> Result<Value, String> {
    let target_db = params.get("target_db").or_else(|| params.get("db")).and_then(Value::as_f64).unwrap_or(-1.0);
    if !target_db.is_finite() {
        return Err("`target_db` must be a finite number".into());
    }
    let mut p = json!({ "mode": "normalizeMax", "db": target_db });
    if let Some(cid) = params.get("clip_id").or_else(|| params.get("clip")).and_then(Value::as_u64) {
        p["clips"] = json!([cid]);
    }
    session.execute("clip.audioGain", p).map_err(|e| e.to_string())
}

fn run_generate_subtitles(session: &mut Session, params: &Value) -> Result<Value, String> {
    let mut p = json!({});
    if let Some(lang) = params.get("language").and_then(Value::as_str) {
        p["language"] = json!(lang);
    }
    if let Some(style) = params.get("style").or_else(|| params.get("mode")).and_then(Value::as_str) {
        p["mode"] = json!(style);
    }
    if let Some(model) = params.get("model").and_then(Value::as_str) {
        p["model"] = json!(model);
    }
    session.execute("ai.generateSubtitles", p).map_err(|e| {
        let msg = e.to_string();
        if msg.to_lowercase().contains("model") && msg.to_lowercase().contains("not found")
            || msg.to_lowercase().contains("missing")
        {
            format!("whisper_model_missing: {msg} — open Orpheus Captions settings to download a local Whisper model first.")
        } else {
            msg
        }
    })
}




fn run_edit_caption(session: &mut Session, params: &Value) -> Result<Value, String> {
    let cid = params.get("caption_id").or_else(|| params.get("caption")).and_then(Value::as_u64).ok_or_else(|| "edit_caption requires `caption_id`".to_string())?;
    let mut p = json!({ "caption": cid });
    if let Some(text) = params.get("text").and_then(Value::as_str) {
        p["text"] = json!(text);
    }
    if let Some(sp) = params.get("speaker") {
        p["speaker"] = sp.clone();
    }
    session.execute("captions.setText", p).map_err(|e| e.to_string())
}

fn run_apply_transition(session: &mut Session, params: &Value) -> Result<Value, String> {
    if let Some(sec) = params.get("seconds").and_then(Value::as_f64)
        && sec.is_finite()
        && sec >= 0.0
    {
        let _ = session.execute("playhead.set", json!({ "seconds": sec }));
    }
    let mut p = json!({});
    if let Some(cid) = params.get("clip_id").or_else(|| params.get("clip")).and_then(Value::as_u64) {
        p["clips"] = json!([cid]);
    }
    session.execute("sequence.applyVideoTransition", p).map_err(|e| e.to_string())
}

fn run_set_aspect_ratio(session: &mut Session, params: &Value) -> Result<Value, String> {
    let (w, h) = if let Some(aspect) = params.get("aspect").and_then(Value::as_str) {
        match aspect.trim() {
            "16:9" | "widescreen" | "landscape" => (1920u32, 1080u32),
            "9:16" | "vertical" | "shorts" | "reels" | "tiktok" => (1080u32, 1920u32),
            "1:1" | "square" => (1080u32, 1080u32),
            "4:5" | "portrait" => (1080u32, 1350u32),
            other => return Err(format!("unknown aspect `{other}` (use '16:9', '9:16', '1:1', '4:5' or explicit width/height)")),
        }
    } else if let (Some(w), Some(h)) = (params.get("width").and_then(Value::as_u64), params.get("height").and_then(Value::as_u64)) {
        (u32::try_from(w).unwrap_or(1920).clamp(64, 7680), u32::try_from(h).unwrap_or(1080).clamp(64, 4320))
    } else {
        return Err("set_aspect_ratio requires `aspect` (e.g. '9:16') or `width` + `height`".into());
    };
    session.execute("sequence.settings", json!({ "width": w, "height": h, "scaleMotion": true })).map_err(|e| e.to_string())?;
    Ok(json!({ "ok": true, "width": w, "height": h }))
}

fn run_set_playhead(session: &mut Session, params: &Value) -> Result<Value, String> {
    let sec = params.get("seconds").or_else(|| params.get("time")).and_then(Value::as_f64).ok_or_else(|| "set_playhead requires `seconds`".to_string())?;
    if !sec.is_finite() || sec < 0.0 {
        return Err("`seconds` must be a non-negative finite number".into());
    }
    session.execute("playhead.set", json!({ "seconds": sec })).map_err(|e| e.to_string())
}

fn run_export_video(session: &mut Session, params: &Value) -> Result<Value, String> {
    let path = params.get("path").and_then(Value::as_str).filter(|s| !s.trim().is_empty()).ok_or_else(|| "export_video requires non-empty `path`".to_string())?;
    let mut p = json!({ "path": path, "wait": params.get("wait").and_then(Value::as_bool).unwrap_or(false) });
    if let Some(preset) = params.get("preset").and_then(Value::as_str) {
        p["preset"] = json!(preset);
    }
    session.execute("file.exportMedia", p).map_err(|e| e.to_string())
}

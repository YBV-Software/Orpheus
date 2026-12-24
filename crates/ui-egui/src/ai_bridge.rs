//! Multi-Agent AI Bridge (MCP) request dispatch, visual Ghost Cursor scheduling, and setup snippets.
//!
//! Every timeline mutation routed through the bridge executes against [`filmcraft_engine::Session`]
//! and collapses its undo history via [`filmcraft_engine::Session::collapse_undo_since`] so a single
//! `Ctrl+Z` cleanly reverts an AI action or `batch_actions` call.

use std::sync::mpsc::{Receiver, Sender};
use std::sync::{Arc, Mutex, PoisonError};

use egui::{Color32, Pos2, Rect, pos2, vec2};
use filmcraft_project::ClipId;
use filmcraft_time::{TICKS_PER_SECOND, Tick};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::FilmcraftApp;
use crate::ghost_cursors::{format_hex_color, resolve_agent_color};

/// A connected MCP client / agent tracked by the local bridge server.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AiBridgeAgent {
    pub agent_id: String,
    pub agent_name: String,
    pub color: String,
}

/// Live status of the local `127.0.0.1` AI Bridge server.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AiBridgeStatus {
    pub running: bool,
    pub port: u16,
    pub error: Option<String>,
}

/// Handle returned by the desktop host when starting/restarting the local AI Bridge TCP server.
pub struct AiBridgeServerHandle {
    pub rx: Receiver<AiBridgeRequest>,
    pub agents: Arc<Mutex<Vec<AiBridgeAgent>>>,
    pub port: u16,
}

/// A single request delivered from a connected bridge client to the UI thread.
pub struct AiBridgeRequest {
    pub agent_id: String,
    pub agent_name: String,
    pub color: Option<String>,
    pub method: String,
    pub params: Value,
    pub reply: Sender<Result<Value, String>>,
}

/// Maximum number of recent external MCP actions retained in the Live Activity Log.
const MAX_ACTIVITY_ENTRIES: usize = 10;

/// A concise completed-action receipt shown in the AI Bridge Live Activity Log.
#[derive(Clone, Debug)]
pub struct AiActivityEntry {
    pub agent_name: String,
    pub color: Color32,
    pub summary: String,
    pub undoable: bool,
    pub undone: bool,
}

/// A queued mutation waiting for its Ghost Cursor(s) to arrive at their target(s) before executing.
struct PendingVisualOp {
    /// Cursor `agent_id`s that must arrive before the mutation runs.
    cursor_ids: Vec<String>,
    /// Agent name & accent color for the Live Activity Log receipt.
    agent_name: String,
    color: Color32,
    /// Undo label for the grouped edit.
    undo_label: String,
    /// Action kind & parameters to execute on arrival.
    kind: PendingOpKind,
    /// Channel back to the requesting MCP client.
    reply: Sender<Result<Value, String>>,
}

enum PendingOpKind {
    Single { method: String, params: Value },
    Batch { actions: Vec<Value> },
}

/// Presentation & dispatch state for the Multi-Agent AI Bridge inside [`FilmcraftApp`].
#[derive(Default)]
pub struct AiBridgeState {
    pub rx: Option<Receiver<AiBridgeRequest>>,
    pub agents: Option<Arc<Mutex<Vec<AiBridgeAgent>>>>,
    pub status: AiBridgeStatus,
    pending: Vec<PendingVisualOp>,
    /// Recent completed mutating actions from connected external MCP agents.
    pub activity: Vec<AiActivityEntry>,
    /// Currently selected snippet tab in Settings ▸ AI Bridge (MCP).
    pub snippet_tab: usize,
    /// Transient confirmation label after copying a snippet.
    pub copied_notice: Option<(String, f64)>,
}

impl AiBridgeState {
    /// Snapshot of currently connected client agents.
    pub fn connected_agents(&self) -> Vec<AiBridgeAgent> {
        self.agents.as_ref().map(|m| m.lock().unwrap_or_else(PoisonError::into_inner).clone()).unwrap_or_default()
    }

    /// Whether any visual ghost-cursor operations are still in flight.
    pub fn has_pending(&self) -> bool {
        !self.pending.is_empty()
    }

    /// Record a completed external agent action in the compact Live Activity Log.
    pub fn record_activity(&mut self, agent_name: String, color: Color32, summary: String, undoable: bool) {
        self.activity.insert(0, AiActivityEntry { agent_name, color, summary, undoable, undone: false });
        if self.activity.len() > MAX_ACTIVITY_ENTRIES {
            self.activity.truncate(MAX_ACTIVITY_ENTRIES);
        }
    }

    /// Install a newly started native bridge handle.
    pub fn attach(&mut self, handle: AiBridgeServerHandle) {
        self.rx = Some(handle.rx);
        self.agents = Some(handle.agents);
        self.status = AiBridgeStatus { running: true, port: handle.port, error: None };
    }

    /// Mark the bridge stopped (and fail any in-flight visual ops cleanly).
    pub fn detach(&mut self, error: Option<String>) {
        self.rx = None;
        self.agents = None;
        self.status.running = false;
        self.status.error = error;
        for op in self.pending.drain(..) {
            let _ = op.reply.send(Err("AI Bridge was stopped before the action completed".into()));
        }
    }
}

/// Format a short one-line summary for the AI Bridge Live Activity Log.
pub fn format_activity_summary(method: &str, val: &Value) -> String {
    match method {
        "cut_dead_air" => {
            let removed = val["removed"].as_u64().unwrap_or(0);
            if removed == 0 {
                "No pauses found".into()
            } else if removed == 1 {
                "Cut 1 pause".into()
            } else {
                format!("Cut {removed} pauses")
            }
        }
        "trim_clip" => {
            let id = val["clip_id"].as_u64().unwrap_or(0);
            format!("Trimmed clip #{id}")
        }
        "split_clip" => "Split clip".into(),
        "move_clip" => "Moved clip".into(),
        "delete_clip" => "Deleted clip".into(),
        "import_media" => "Imported media".into(),
        "add_clip" => "Added clip to timeline".into(),
        "add_sfx" => {
            let sfx = val["sfx"].as_str().unwrap_or("SFX");
            format!("Added SFX ({sfx})")
        }
        "set_volume" => "Adjusted clip volume".into(),
        "add_audio_fade" => "Added audio fade".into(),
        "mute_track" => "Toggled track mute".into(),
        "normalize_audio" => "Normalized audio".into(),
        "add_caption" => {
            let text = val["text"].as_str().unwrap_or("").trim();
            if text.is_empty() {
                "Added caption".into()
            } else {
                let short: String = text.chars().take(24).collect();
                if text.chars().count() > 24 {
                    format!("Added caption \"{short}…\"")
                } else {
                    format!("Added caption \"{short}\"")
                }
            }
        }
        "generate_subtitles" => "Generated subtitles".into(),
        "edit_caption" => "Edited caption".into(),
        "apply_transition" => "Applied transition".into(),
        "set_aspect_ratio" => {
            let w = val["width"].as_u64().unwrap_or(0);
            let h = val["height"].as_u64().unwrap_or(0);
            if w > 0 && h > 0 { format!("Set aspect {w}×{h}") } else { "Updated aspect ratio".into() }
        }
        "set_playhead" => "Moved playhead".into(),
        "undo" => "Undid last edit".into(),
        "redo" => "Redid edit".into(),
        "export_video" => "Started video export".into(),
        "batch_actions" => {
            let count = val["count"].as_u64().unwrap_or(0);
            if count == 1 { "Ran 1 action".into() } else { format!("Ran {count} actions") }
        }
        _ => "Updated timeline".into(),
    }
}

/// Drain incoming AI Bridge requests and advance any pending Ghost Cursor operations.
pub fn pump(app: &mut FilmcraftApp, ctx: &egui::Context, now: f64) {
    // 1. Collect incoming requests without holding a borrow on `app.ai_bridge.rx`.
    let mut incoming = Vec::new();
    if let Some(rx) = &app.ai_bridge.rx {
        while let Ok(req) = rx.try_recv() {
            incoming.push(req);
        }
    }

    let had_incoming = !incoming.is_empty();
    let visual_mode = app.session.prefs.ai_bridge.ghost_cursors();
    for req in incoming {
        handle_request(app, req, visual_mode, now);
    }

    // 2. Execute any pending visual operations whose ghost cursor(s) have arrived at their targets.
    if !app.ai_bridge.pending.is_empty() {
        let pending = std::mem::take(&mut app.ai_bridge.pending);
        let mut still_waiting = Vec::with_capacity(pending.len());
        for op in pending {
            let ready = op.cursor_ids.iter().all(|cid| app.ghost_cursors.cursors.get(cid).is_none_or(|c| c.has_arrived()));
            if ready {
                let method = match &op.kind {
                    PendingOpKind::Single { method, .. } => method.as_str(),
                    PendingOpKind::Batch { .. } => "batch_actions",
                };
                let res = execute_pending_op(app, &op.kind, &op.undo_label);
                if let Ok(ref val) = res {
                    let summary = format_activity_summary(method, val);
                    let undoable = !crate::ai_bridge_actions::bypasses_undo_grouping(method);
                    app.ai_bridge.record_activity(op.agent_name, op.color, summary, undoable);
                }
                let _ = op.reply.send(res);
            } else {
                still_waiting.push(op);
            }
        }
        app.ai_bridge.pending = still_waiting;
    }

    if had_incoming {
        ctx.request_repaint();
    }
    if app.ai_bridge.has_pending() || app.ghost_cursors.is_active() {
        ctx.request_repaint_after(std::time::Duration::from_millis(16));
    }
}

/// Action category used to assign each concurrent MCP action its own Ghost Cursor instance,
/// accent color, track target, and compact pill label (`Audio`, `Captions`, `Timeline`, `Export`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ActionCategory {
    Audio,
    Captions,
    Timeline,
    Export,
}

impl ActionCategory {
    pub fn for_method(method: &str) -> Self {
        if let Some(spec) = crate::ai_bridge_actions::ACTIONS.iter().find(|a| a.name == method) {
            return spec.category;
        }
        let lower = method.to_ascii_lowercase();
        if lower.contains("export") {
            Self::Export
        } else if lower.contains("dead_air")
            || lower.contains("silence")
            || lower.contains("audio")
            || lower.contains("pause")
            || lower.contains("voice")
            || lower.contains("sfx")
            || lower.contains("volume")
            || lower.contains("mute")
            || lower.contains("normalize")
        {
            Self::Audio
        } else if lower.contains("caption") || lower.contains("subtitle") {
            Self::Captions
        } else {
            Self::Timeline
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Audio => "Audio",
            Self::Captions => "Captions",
            Self::Timeline => "Timeline",
            Self::Export => "Export",
        }
    }

    pub fn accent_hex(self) -> &'static str {
        match self {
            Self::Audio => "#3B82F6",
            Self::Captions => "#2EC4B6",
            Self::Timeline => "#F5C518",
            Self::Export => "#A855F7",
        }
    }
}

fn handle_request(app: &mut FilmcraftApp, req: AiBridgeRequest, visual_mode: bool, now: f64) {
    // Unwrap unified `execute_action` envelope into the underlying action + params while preserving
    // optional `agent_name` / `color` overrides so every action shares one Ghost Cursor + Undo path.
    let (method, params) = if req.method == "execute_action" {
        let Some(action) = req.params.get("action").and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty()) else {
            let _ = req.reply.send(Err("execute_action requires a non-empty `action` string".into()));
            return;
        };
        let mut inner = req.params.get("params").cloned().unwrap_or_else(|| json!({}));
        if let Some(obj) = inner.as_object_mut() {
            if !obj.contains_key("agent_name")
                && let Some(an) = req.params.get("agent_name").cloned()
            {
                obj.insert("agent_name".into(), an);
            }
            if !obj.contains_key("color")
                && let Some(c) = req.params.get("color").cloned()
            {
                obj.insert("color".into(), c);
            }
        }
        (action.to_string(), inner)
    } else {
        (req.method, req.params)
    };

    let agent_name = params.get("agent_name").and_then(Value::as_str).map(str::to_string).unwrap_or(req.agent_name);
    let explicit_color = params.get("color").and_then(Value::as_str).map(str::to_string);
    let color = explicit_color.clone().or(req.color);
    let resolved_color = resolve_agent_color(&agent_name, color.as_deref());

    // Read-only state queries always return immediately without blocking on cursor animation.
    if method == "ping" {
        let _ = req.reply.send(Ok(json!({
            "ok": true,
            "app": crate::APP_NAME,
            "mode": if visual_mode { "ghost" } else { "instant" },
            "port": app.session.prefs.ai_bridge.port,
        })));
        return;
    }
    if crate::ai_bridge_actions::is_read_only(&method) {
        let res = crate::ai_bridge_actions::execute_read_only(app, &method, &params);
        let _ = req.reply.send(res);
        return;
    }

    if method == "batch_actions" {
        let actions = match params.get("actions").and_then(Value::as_array) {
            Some(list) if !list.is_empty() => list.clone(),
            _ => {
                let _ = req.reply.send(Err("batch_actions requires a non-empty `actions` array".into()));
                return;
            }
        };
        let undo_label = format!("AI Batch ({}, {} actions)", agent_name, actions.len());
        if !visual_mode {
            let res = execute_batch_actions(&mut app.session, &actions, &undo_label);
            if let Ok(ref val) = res {
                let summary = format_activity_summary("batch_actions", val);
                app.ai_bridge.record_activity(agent_name, resolved_color, summary, true);
            }
            let _ = req.reply.send(res);
            return;
        }
        // Spawn a distinct virtual cursor per concurrent action/category in the batch!
        let mut cursor_ids = Vec::with_capacity(actions.len());
        for (idx, act) in actions.iter().enumerate() {
            let sub_method = act.get("action").or_else(|| act.get("method")).and_then(Value::as_str).unwrap_or("edit");
            let sub_params = act.get("params").cloned().unwrap_or_else(|| act.clone());
            let category = ActionCategory::for_method(sub_method);
            let sub_agent_name = sub_params
                .get("agent_name")
                .or_else(|| act.get("agent_name"))
                .and_then(Value::as_str)
                .map(str::to_string)
                .unwrap_or_else(|| agent_name.clone());
            // Use explicit per-action color if provided, otherwise the category's signature accent.
            let sub_color = sub_params
                .get("color")
                .or_else(|| act.get("color"))
                .and_then(Value::as_str)
                .map(str::to_string)
                .unwrap_or_else(|| category.accent_hex().to_string());
            let sub_cursor_id = format!("{}::batch::{idx}::{}", req.agent_id, category.label());
            let (target_pos, target_rect, target_eid) = resolve_action_target(app, sub_method, &sub_params, idx);
            app.ghost_cursors.animate_to(
                &sub_cursor_id,
                &sub_agent_name,
                Some(&sub_color),
                target_pos,
                target_rect,
                target_eid,
                category.label(),
                now,
            );
            cursor_ids.push(sub_cursor_id);
        }
        app.ai_bridge.pending.push(PendingVisualOp {
            cursor_ids,
            agent_name,
            color: resolved_color,
            undo_label,
            kind: PendingOpKind::Batch { actions },
            reply: req.reply,
        });
        return;
    }

    let category = ActionCategory::for_method(&method);
    let cat_color_hex = explicit_color.unwrap_or_else(|| category.accent_hex().to_string());
    let cat_color = resolve_agent_color(&agent_name, Some(&cat_color_hex));
    let undo_label = format!("AI {}: {}", agent_name, action_undo_name(&method));
    if !visual_mode {
        let res = execute_single_action(&mut app.session, &method, &params, &undo_label);
        if let Ok(ref val) = res {
            let summary = format_activity_summary(&method, val);
            let undoable = !crate::ai_bridge_actions::bypasses_undo_grouping(&method);
            app.ai_bridge.record_activity(agent_name, cat_color, summary, undoable);
        }
        let _ = req.reply.send(res);
        return;
    }

    let stagger = match category {
        ActionCategory::Audio => 0,
        ActionCategory::Captions => 1,
        ActionCategory::Timeline => 2,
        ActionCategory::Export => 3,
    };
    let (target_pos, target_rect, target_eid) = resolve_action_target(app, &method, &params, stagger);
    // Key by (agent_id, agent_name, category) so back-to-back MCP calls across Audio / Captions /
    // Timeline / Export animate simultaneously as distinct colored cursors!
    let cursor_key = format!("{}::{}::{}", req.agent_id, agent_name, category.label());
    app.ghost_cursors.animate_to(
        &cursor_key,
        &agent_name,
        Some(&cat_color_hex),
        target_pos,
        target_rect,
        target_eid,
        category.label(),
        now,
    );
    app.ai_bridge.pending.push(PendingVisualOp {
        cursor_ids: vec![cursor_key],
        agent_name,
        color: cat_color,
        undo_label,
        kind: PendingOpKind::Single { method, params },
        reply: req.reply,
    });
}

fn execute_pending_op(app: &mut FilmcraftApp, kind: &PendingOpKind, undo_label: &str) -> Result<Value, String> {
    match kind {
        PendingOpKind::Single { method, params } => execute_single_action(&mut app.session, method, params, undo_label),
        PendingOpKind::Batch { actions } => execute_batch_actions(&mut app.session, actions, undo_label),
    }
}

/// Resolve the screen target `(center, bounding_rect, element_id)` for a Ghost Cursor.
fn resolve_action_target(app: &FilmcraftApp, method: &str, params: &Value, stagger_idx: usize) -> (Pos2, Option<Rect>, Option<String>) {
    // 1. Direct clip lookup by clip_id (trim_clip, etc.)
    if let Some(clip_id) = params.get("clip_id").or_else(|| params.get("clip")).and_then(Value::as_u64) {
        let eid = format!("timeline.clip.{clip_id}");
        if let Some(el) = app.auto.find(&eid) {
            let r = Rect::from_min_size(pos2(el.rect[0], el.rect[1]), vec2(el.rect[2], el.rect[3]));
            return (r.center(), Some(r), Some(eid));
        }
    }

    // 2. Category-aware track targeting so simultaneous Audio, Captions, Timeline, and Export
    // cursors glide across their own respective targets without colliding.
    let category = ActionCategory::for_method(method);
    if category == ActionCategory::Export
        && let Some(el) = app.auto.find("header.export")
    {
        let r = Rect::from_min_size(pos2(el.rect[0], el.rect[1]), vec2(el.rect[2], el.rect[3]));
        return (r.center(), Some(r), Some(el.id.clone()));
    }
    if category == ActionCategory::Audio
        && let Some(seq) = app.session.active_sequence()
    {
        let first_audio = seq.audio_tracks.iter().flat_map(|t| t.items.iter()).next().map(|i| i.id.0);
        if let Some(cid) = first_audio {
            let eid = format!("timeline.clip.{cid}");
            if let Some(el) = app.auto.find(&eid) {
                let r = Rect::from_min_size(pos2(el.rect[0], el.rect[1]), vec2(el.rect[2], el.rect[3]));
                return (r.center(), Some(r), Some(eid));
            }
        }
    }
    if category == ActionCategory::Captions {
        if let Some(el) = app.auto.query("timeline.caption.").first().copied() {
            let r = Rect::from_min_size(pos2(el.rect[0], el.rect[1]), vec2(el.rect[2], el.rect[3]));
            return (r.center(), Some(r), Some(el.id.clone()));
        }
        if let Some(el) = app.auto.find("panel.Timeline").or_else(|| app.auto.query("timeline.").first().copied()) {
            let r = Rect::from_min_size(pos2(el.rect[0], el.rect[1]), vec2(el.rect[2], el.rect[3]));
            let caption_y = r.min.y + (r.height() * 0.22).clamp(28.0, 72.0);
            let target = pos2(r.center().x + (stagger_idx as f32) * 42.0, caption_y);
            return (target, None, None);
        }
    }

    // 3. Fallback to any visible timeline clip, staggered across clips for concurrent batch ops.
    let clips = app.auto.query("timeline.clip.");
    if !clips.is_empty() {
        let el = clips[stagger_idx % clips.len()];
        let r = Rect::from_min_size(pos2(el.rect[0], el.rect[1]), vec2(el.rect[2], el.rect[3]));
        return (r.center(), Some(r), Some(el.id.clone()));
    }

    // 4. Fallback to the Timeline panel rect if no clips are currently drawn.
    if let Some(el) = app.auto.find("panel.Timeline").or_else(|| app.auto.query("timeline.").first().copied()) {
        let r = Rect::from_min_size(pos2(el.rect[0], el.rect[1]), vec2(el.rect[2], el.rect[3]));
        let offset = vec2((stagger_idx as f32) * 36.0, (stagger_idx as f32) * 14.0);
        return (r.center() + offset, Some(r), Some(el.id.clone()));
    }

    (pos2(480.0 + (stagger_idx as f32) * 48.0, 520.0), None, None)
}

fn action_undo_name(method: &str) -> &'static str {
    match method {
        "import_media" => "Import Media",
        "add_clip" => "Add Clip",
        "add_sfx" => "Add SFX",
        "split_clip" => "Split Clip",
        "trim_clip" => "Trim Clip",
        "move_clip" => "Move Clip",
        "delete_clip" => "Delete Clip",
        "cut_dead_air" => "Cut Dead Air",
        "set_volume" => "Set Volume",
        "add_audio_fade" => "Add Audio Fade",
        "mute_track" => "Mute Track",
        "normalize_audio" => "Normalize Audio",
        "add_caption" => "Add Caption",
        "generate_subtitles" => "Generate Subtitles",
        "edit_caption" => "Edit Caption",
        "apply_transition" => "Apply Transition",
        "set_aspect_ratio" => "Set Aspect Ratio",
        "set_playhead" => "Set Playhead",
        "undo" => "Undo",
        "redo" => "Redo",
        "export_video" => "Export Video",
        "batch_actions" => "Batch Edit",
        _ => "Edit",
    }
}

// ------------------------------------------------------------------ Engine Execution (Undo-Grouped)

/// Serialize the active sequence timeline state for MCP `get_timeline_state()`.
pub fn build_timeline_state(session: &filmcraft_engine::Session) -> Result<Value, String> {
    let Some(seq) = session.active_sequence() else {
        return Ok(json!({
            "hasSequence": false,
            "sequence": null,
            "playheadSec": 0.0,
            "durationSec": 0.0,
            "videoTracks": [],
            "audioTracks": [],
            "captionTracks": [],
        }));
    };
    let to_sec = |t: Tick| t.0 as f64 / TICKS_PER_SECOND as f64;
    let map_tracks = |tracks: &[filmcraft_project::Track]| -> Vec<Value> {
        tracks
            .iter()
            .map(|tr| {
                let clips: Vec<Value> = tr
                    .items
                    .iter()
                    .map(|it| {
                        json!({
                            "clip_id": it.id.0,
                            "name": it.name,
                            "start": to_sec(it.start),
                            "end": to_sec(it.end()),
                            "duration": to_sec(it.duration),
                            "source_in": to_sec(it.source_in),
                            "enabled": it.enabled,
                        })
                    })
                    .collect();
                json!({
                    "id": tr.id.0,
                    "name": tr.name,
                    "locked": tr.locked,
                    "muted": tr.muted,
                    "clips": clips,
                })
            })
            .collect()
    };
    let caption_tracks: Vec<Value> = seq
        .caption_tracks
        .iter()
        .map(|ct| {
            let captions: Vec<Value> = ct
                .captions
                .iter()
                .map(|c| {
                    json!({
                        "id": c.id.0,
                        "text": c.text,
                        "start": to_sec(c.start),
                        "end": to_sec(c.end()),
                        "duration": to_sec(c.duration),
                    })
                })
                .collect();
            json!({
                "id": ct.id.0,
                "name": ct.name,
                "captions": captions,
            })
        })
        .collect();
    let seq_name = session.state.active_sequence.and_then(|id| session.project.items.get(&id)).map(|it| it.name.clone()).unwrap_or_else(|| "Sequence".into());
    Ok(json!({
        "hasSequence": true,
        "sequenceId": session.state.active_sequence.map(|id| id.0),
        "sequenceName": seq_name,
        "fps": seq.settings.frame_rate.as_f64(),
        "playheadSec": to_sec(session.playhead()),
        "durationSec": to_sec(seq.duration()),
        "videoTracks": map_tracks(&seq.video_tracks),
        "audioTracks": map_tracks(&seq.audio_tracks),
        "captionTracks": caption_tracks,
        "undoCount": session.history.undo.len(),
        "redoCount": session.history.redo.len(),
    }))
}

/// Execute a single AI Bridge mutation, grouped into ONE undo step.
pub fn execute_single_action(session: &mut filmcraft_engine::Session, method: &str, params: &Value, undo_label: &str) -> Result<Value, String> {
    if crate::ai_bridge_actions::bypasses_undo_grouping(method) {
        return run_action_ungrouped(session, method, params);
    }
    let mark = session.undo_mark();
    let res = run_action_ungrouped(session, method, params);
    match res {
        Ok(val) => {
            session.collapse_undo_since(mark, undo_label);
            Ok(val)
        }
        Err(e) => {
            session.revert_to(mark);
            Err(e)
        }
    }
}

/// Execute a batch of AI Bridge actions, grouped into ONE undo step so `Ctrl+Z` reverts the entire batch.
pub fn execute_batch_actions(session: &mut filmcraft_engine::Session, actions: &[Value], undo_label: &str) -> Result<Value, String> {
    let mark = session.undo_mark();
    let mut results = Vec::with_capacity(actions.len());
    for (idx, act) in actions.iter().enumerate() {
        let method = act
            .get("action")
            .or_else(|| act.get("method"))
            .and_then(Value::as_str)
            .ok_or_else(|| format!("batch action #{idx} is missing `action` string"))?;
        let params = act.get("params").cloned().unwrap_or_else(|| act.clone());
        match run_action_ungrouped(session, method, &params) {
            Ok(v) => results.push(json!({ "index": idx, "action": method, "ok": true, "result": v })),
            Err(e) => {
                session.revert_to(mark);
                return Err(format!("batch action #{idx} (`{method}`) failed: {e}"));
            }
        }
    }
    let collapsed = session.collapse_undo_since(mark, undo_label);
    Ok(json!({
        "ok": true,
        "count": results.len(),
        "undoGroupedSteps": collapsed,
        "results": results,
    }))
}

fn run_action_ungrouped(session: &mut filmcraft_engine::Session, method: &str, params: &Value) -> Result<Value, String> {
    crate::ai_bridge_actions::execute_session_action(session, method, params)
}

pub(crate) fn run_cut_dead_air(session: &mut filmcraft_engine::Session, params: &Value) -> Result<Value, String> {
    let threshold_sec = params.get("threshold_sec").and_then(Value::as_f64).unwrap_or(0.5);
    if !threshold_sec.is_finite() || threshold_sec <= 0.0 || threshold_sec > 60.0 {
        return Err("`threshold_sec` must be a finite number in (0, 60]".into());
    }
    let min_pause_ms = (threshold_sec * 1000.0).clamp(150.0, 2000.0);
    let threshold_db = params.get("threshold_db").and_then(Value::as_f64).filter(|v| v.is_finite()).unwrap_or(-38.0).clamp(-60.0, -15.0);
    let padding_ms = params.get("padding_ms").and_then(Value::as_f64).filter(|v| v.is_finite()).unwrap_or(80.0).clamp(0.0, 1000.0);
    session
        .execute("ai.removePauses", json!({ "thresholdDb": threshold_db, "minPauseMs": min_pause_ms, "paddingMs": padding_ms, "wait": true }))
        .map_err(|e| e.to_string())
}

pub(crate) fn run_trim_clip(session: &mut filmcraft_engine::Session, params: &Value) -> Result<Value, String> {
    let clip_id = params.get("clip_id").or_else(|| params.get("clip")).and_then(Value::as_u64).ok_or_else(|| "trim_clip requires integer `clip_id`".to_string())?;
    let new_start_sec = params.get("start").and_then(Value::as_f64);
    let new_end_sec = params.get("end").and_then(Value::as_f64);
    if let Some(s) = new_start_sec
        && (!s.is_finite() || s < 0.0)
    {
        return Err("`start` must be a non-negative finite number of seconds".into());
    }
    if let Some(e) = new_end_sec
        && (!e.is_finite() || e <= 0.0)
    {
        return Err("`end` must be a positive finite number of seconds".into());
    }
    if let (Some(s), Some(e)) = (new_start_sec, new_end_sec)
        && e <= s
    {
        return Err("`end` must be strictly greater than `start`".into());
    }

    let (orig_start, orig_end, rate) = {
        let seq = session.active_sequence().ok_or_else(|| "no active sequence".to_string())?;
        let (_, item) = seq.find_item(ClipId(clip_id)).ok_or_else(|| format!("clip {clip_id} not found in active sequence"))?;
        (item.start, item.end(), seq.settings.frame_rate)
    };

    if let Some(s) = new_start_sec {
        let target_in = rate.snap_nearest(Tick::from_seconds_f64(s));
        let delta = Tick(target_in.0.saturating_sub(orig_start.0));
        if delta != Tick::ZERO {
            session
                .execute("timeline.trim", json!({ "clip": clip_id, "edge": "in", "mode": "regular", "delta": delta.0 }))
                .map_err(|e| e.to_string())?;
        }
    }
    if let Some(e) = new_end_sec {
        let target_out = rate.snap_nearest(Tick::from_seconds_f64(e));
        let delta = Tick(target_out.0.saturating_sub(orig_end.0));
        if delta != Tick::ZERO {
            session
                .execute("timeline.trim", json!({ "clip": clip_id, "edge": "out", "mode": "regular", "delta": delta.0 }))
                .map_err(|e| e.to_string())?;
        }
    }

    let (final_start, final_end) = session
        .active_sequence()
        .and_then(|q| q.find_item(ClipId(clip_id)).map(|(_, it)| (it.start.0 as f64 / TICKS_PER_SECOND as f64, it.end().0 as f64 / TICKS_PER_SECOND as f64)))
        .unwrap_or((0.0, 0.0));
    Ok(json!({ "clip_id": clip_id, "start": final_start, "end": final_end }))
}

pub(crate) fn run_add_caption(session: &mut filmcraft_engine::Session, params: &Value) -> Result<Value, String> {
    let text = params.get("text").and_then(Value::as_str).filter(|s| !s.trim().is_empty()).ok_or_else(|| "add_caption requires non-empty `text`".to_string())?;
    let start_sec = params.get("start").and_then(Value::as_f64).ok_or_else(|| "add_caption requires numeric `start` (seconds)".to_string())?;
    let end_sec = params.get("end").and_then(Value::as_f64).ok_or_else(|| "add_caption requires numeric `end` (seconds)".to_string())?;
    if !start_sec.is_finite() || !end_sec.is_finite() || start_sec < 0.0 || end_sec <= start_sec {
        return Err("`start` and `end` must be finite seconds with 0 <= start < end".into());
    }
    let duration_sec = end_sec - start_sec;

    let added = session
        .execute("captions.add", json!({ "seconds": start_sec, "durationSeconds": duration_sec, "text": text }))
        .map_err(|e| e.to_string())?;

    if let Some(color_str) = params.get("color").and_then(Value::as_str)
        && let Some(c) = crate::ghost_cursors::parse_hex_color(color_str)
    {
        let hex = format_hex_color(c);
        let _ = session.execute("captions.setStyle", json!({ "track": "C1", "color": hex }));
    }

    Ok(json!({
        "caption": added,
        "text": text,
        "start": start_sec,
        "end": end_sec,
    }))
}

// ------------------------------------------------------------------ Setup Snippets for Settings Modal

/// Supported MCP client setup tabs shown in Settings ▸ AI Bridge (MCP).
pub const SNIPPET_TABS: &[&str] = &["Generic MCP (stdio)", "Claude Desktop", "Antigravity", "Cursor / Windsurf", "VS Code / Cline"];

/// Generate a copy-paste JSON/CLI configuration snippet for the given client tab and bridge port.
pub fn setup_snippet(tab_idx: usize, port: u16) -> String {
    let port_str = port.to_string();
    match tab_idx {
        // 0: Generic MCP (stdio)
        0 => format!(
            "# Run standalone universal MCP server over stdio:\norpheus-mcp --port {port_str}\n\n# Or configure any MCP client with:\n{{\n  \"command\": \"orpheus-mcp\",\n  \"args\": [\"--port\", \"{port_str}\"]\n}}"
        ),
        // 1: Claude Desktop (claude_desktop_config.json)
        1 => format!(
            "{{\n  \"mcpServers\": {{\n    \"orpheus\": {{\n      \"command\": \"orpheus-mcp\",\n      \"args\": [\"--port\", \"{port_str}\"]\n    }}\n  }}\n}}"
        ),
        // 2: Antigravity (mcp_config.json)
        2 => format!(
            "{{\n  \"mcpServers\": {{\n    \"orpheus\": {{\n      \"command\": \"orpheus-mcp\",\n      \"args\": [\"--port\", \"{port_str}\"],\n      \"env\": {{\n        \"ORPHEUS_BRIDGE_PORT\": \"{port_str}\"\n      }}\n    }}\n  }}\n}}"
        ),
        // 3: Cursor / Windsurf (.cursor/mcp.json or ~/.codeium/windsurf/mcp_config.json)
        3 => format!(
            "{{\n  \"mcpServers\": {{\n    \"orpheus\": {{\n      \"command\": \"orpheus-mcp\",\n      \"args\": [\"--port\", \"{port_str}\"]\n    }}\n  }}\n}}"
        ),
        // 4: VS Code / Cline (cline_mcp_settings.json / .vscode/mcp.json)
        _ => format!(
            "{{\n  \"servers\": {{\n    \"orpheus\": {{\n      \"type\": \"stdio\",\n      \"command\": \"orpheus-mcp\",\n      \"args\": [\"--port\", \"{port_str}\"]\n    }}\n  }}\n}}"
        ),
    }
}

/// Resolve a deterministic `#RRGGBB` hex color for an agent name + optional override.
pub fn resolve_agent_color_hex(agent_name: &str, color_override: Option<&str>) -> String {
    format_hex_color(resolve_agent_color(agent_name, color_override))
}

#[cfg(test)]
mod tests {
    use super::*;
    use filmcraft_engine::Session;

    fn test_demo_session() -> Session {
        let mut s = Session::default();
        let (proj, seq) = filmcraft_engine::demo::demo_project(&s.media);
        s.project = Arc::new(proj);
        s.state.active_sequence = Some(seq);
        s
    }

    #[test]
    fn trim_and_caption_group_into_single_undo_step() {
        let mut s = test_demo_session();
        let initial_state = build_timeline_state(&s).expect("timeline state");
        assert_eq!(initial_state["hasSequence"], true);
        let first_clip = initial_state["videoTracks"][0]["clips"][0]["clip_id"].as_u64().expect("demo clip");
        let orig_end = initial_state["videoTracks"][0]["clips"][0]["end"].as_f64().expect("orig end");
        let undo_before = s.history.undo.len();

        // Trim both start and end -> must collapse into 1 undo step
        let res = execute_single_action(&mut s, "trim_clip", &json!({ "clip_id": first_clip, "start": 0.5, "end": orig_end - 0.5 }), "AI Trim")
            .expect("trim_clip");
        assert!(res["start"].as_f64().unwrap() >= 0.45);
        assert_eq!(s.history.undo.len(), undo_before + 1);

        // Single Ctrl+Z reverts the entire trim
        s.undo();
        assert_eq!(s.history.undo.len(), undo_before);
    }

    #[test]
    fn batch_actions_reverts_cleanly_in_one_undo() {
        let mut s = test_demo_session();
        let undo_before = s.history.undo.len();
        let batch = vec![
            json!({ "action": "add_caption", "text": "Hello Orpheus", "start": 0.0, "end": 1.5, "color": "#2EC4B6" }),
            json!({ "action": "add_caption", "text": "Multi-Agent MCP", "start": 2.0, "end": 3.5 }),
        ];
        let res = execute_batch_actions(&mut s, &batch, "AI Batch").expect("batch");
        assert_eq!(res["count"], 2);
        assert_eq!(s.history.undo.len(), undo_before + 1);

        let st = build_timeline_state(&s).expect("state");
        assert_eq!(st["captionTracks"][0]["captions"].as_array().unwrap().len(), 2);

        // One Ctrl+Z removes both captions cleanly
        s.undo();
        let st_after = build_timeline_state(&s).expect("state");
        assert!(st_after["captionTracks"].as_array().unwrap().is_empty());
    }

    #[test]
    fn hostile_params_return_errors_without_panicking() {
        let mut s = test_demo_session();
        assert!(execute_single_action(&mut s, "trim_clip", &json!({ "clip_id": 999_999, "start": 0.0, "end": 1.0 }), "x").is_err());
        assert!(execute_single_action(&mut s, "trim_clip", &json!({ "clip_id": 1, "start": 5.0, "end": 2.0 }), "x").is_err());
        assert!(execute_single_action(&mut s, "add_caption", &json!({ "text": "", "start": 0.0, "end": 1.0 }), "x").is_err());
        assert!(execute_single_action(&mut s, "cut_dead_air", &json!({ "threshold_sec": -1.0 }), "x").is_err());
    }

    #[test]
    fn batch_and_back_to_back_calls_spawn_distinct_category_cursors() {
        let mut app = FilmcraftApp::new(test_demo_session());
        let (tx1, _rx1) = std::sync::mpsc::channel();
        handle_request(
            &mut app,
            AiBridgeRequest {
                agent_id: "agent-1".into(),
                agent_name: "Antigravity".into(),
                color: None,
                method: "batch_actions".into(),
                params: json!({
                    "actions": [
                        { "action": "cut_dead_air", "threshold_sec": 0.5 },
                        { "action": "add_caption", "text": "Intro", "start": 0.0, "end": 2.0 },
                        { "action": "trim_clip", "clip_id": 1, "start": 0.0, "end": 3.0 },
                    ]
                }),
                reply: tx1,
            },
            true,
            1.0,
        );
        assert_eq!(app.ghost_cursors.cursors.len(), 3);
        let labels: Vec<&str> = app.ghost_cursors.cursors.values().map(|c| c.action_label.as_str()).collect();
        assert!(labels.contains(&"Audio"));
        assert!(labels.contains(&"Captions"));
        assert!(labels.contains(&"Timeline"));

        // Back-to-back single MCP calls across different categories also run concurrently
        app.ghost_cursors.clear();
        let (tx2, _rx2) = std::sync::mpsc::channel();
        let (tx3, _rx3) = std::sync::mpsc::channel();
        handle_request(
            &mut app,
            AiBridgeRequest {
                agent_id: "agent-2".into(),
                agent_name: "Antigravity".into(),
                color: None,
                method: "cut_dead_air".into(),
                params: json!({ "threshold_sec": 0.5 }),
                reply: tx2,
            },
            true,
            2.0,
        );
        handle_request(
            &mut app,
            AiBridgeRequest {
                agent_id: "agent-2".into(),
                agent_name: "Antigravity".into(),
                color: None,
                method: "add_caption".into(),
                params: json!({ "text": "Hi", "start": 0.0, "end": 1.0 }),
                reply: tx3,
            },
            true,
            2.05,
        );
        assert_eq!(app.ghost_cursors.cursors.len(), 2);
        let c_audio = app.ghost_cursors.cursors.values().find(|c| c.action_label == "Audio").expect("audio cursor");
        let c_caps = app.ghost_cursors.cursors.values().find(|c| c.action_label == "Captions").expect("captions cursor");
        assert_eq!(c_audio.color, Color32::from_rgb(0x3B, 0x82, 0xF6));
        assert_eq!(c_caps.color, Color32::from_rgb(0x2E, 0xC4, 0xB6));
    }

    #[test]
    fn list_actions_and_execute_action_cover_full_editor_surface() {
        let mut app = FilmcraftApp::new(test_demo_session());

        // 1. list_actions returns all 26 registered actions
        let (tx, rx) = std::sync::mpsc::channel();
        handle_request(
            &mut app,
            AiBridgeRequest {
                agent_id: "a1".into(),
                agent_name: "Antigravity".into(),
                color: None,
                method: "list_actions".into(),
                params: json!({}),
                reply: tx,
            },
            false,
            1.0,
        );
        let catalog = rx.recv().expect("reply").expect("list_actions ok");
        let actions = catalog["actions"].as_array().expect("actions array");
        assert!(actions.len() >= 25);
        assert!(actions.iter().any(|a| a["name"] == "export_video" && a["category"] == "Export"));
        assert!(actions.iter().any(|a| a["name"] == "set_aspect_ratio"));
        assert!(actions.iter().any(|a| a["name"] == "add_sfx"));

        // 2. execute_action for read-only inspection (list_sfx, list_media, get_export_settings)
        for inspect in ["list_sfx", "list_media", "get_export_settings"] {
            let (tx, rx) = std::sync::mpsc::channel();
            handle_request(
                &mut app,
                AiBridgeRequest {
                    agent_id: "a1".into(),
                    agent_name: "Antigravity".into(),
                    color: None,
                    method: "execute_action".into(),
                    params: json!({ "action": inspect, "params": {} }),
                    reply: tx,
                },
                true, // even in visual mode, read-only actions reply immediately
                1.1,
            );
            assert!(rx.recv().expect("reply").is_ok(), "{inspect} should succeed");
        }

        // 3. execute_action for mutations (set_aspect_ratio, set_playhead, undo, redo)
        let (tx, rx) = std::sync::mpsc::channel();
        handle_request(
            &mut app,
            AiBridgeRequest {
                agent_id: "a1".into(),
                agent_name: "Antigravity".into(),
                color: None,
                method: "execute_action".into(),
                params: json!({ "action": "set_aspect_ratio", "params": { "aspect": "9:16" } }),
                reply: tx,
            },
            false,
            1.2,
        );
        let ar = rx.recv().expect("reply").expect("set_aspect_ratio ok");
        assert_eq!(ar["width"], 1080);
        assert_eq!(ar["height"], 1920);

        let (tx, rx) = std::sync::mpsc::channel();
        handle_request(
            &mut app,
            AiBridgeRequest {
                agent_id: "a1".into(),
                agent_name: "Antigravity".into(),
                color: None,
                method: "execute_action".into(),
                params: json!({ "action": "set_playhead", "params": { "seconds": 2.5 } }),
                reply: tx,
            },
            false,
            1.3,
        );
        assert!(rx.recv().expect("reply").is_ok());

        // Undo reverts set_aspect_ratio cleanly
        let (tx, rx) = std::sync::mpsc::channel();
        handle_request(
            &mut app,
            AiBridgeRequest {
                agent_id: "a1".into(),
                agent_name: "Antigravity".into(),
                color: None,
                method: "execute_action".into(),
                params: json!({ "action": "undo" }),
                reply: tx,
            },
            false,
            1.4,
        );
        let u = rx.recv().expect("reply").expect("undo ok");
        assert!(u["undone"].is_string());
        let seq = app.session.active_sequence().expect("seq");
        assert_ne!(seq.settings.width, 1080);

        // 4. Visual mode spawns an Export-category purple cursor for export_video
        let (tx, _rx) = std::sync::mpsc::channel();
        handle_request(
            &mut app,
            AiBridgeRequest {
                agent_id: "a1".into(),
                agent_name: "Antigravity".into(),
                color: None,
                method: "execute_action".into(),
                params: json!({ "action": "export_video", "params": { "path": "out.mp4" } }),
                reply: tx,
            },
            true,
            2.0,
        );
        let c_exp = app.ghost_cursors.cursors.values().find(|c| c.action_label == "Export").expect("export cursor");
        assert_eq!(c_exp.color, Color32::from_rgb(0xA8, 0x55, 0xF7));
    }

    #[test]
    fn read_only_inspections_reply_same_frame_without_cursor_or_pending_queue() {
        let mut app = FilmcraftApp::new(test_demo_session());
        let (tx_req, rx_req) = std::sync::mpsc::channel();
        app.ai_bridge.rx = Some(rx_req);

        let mut replies = Vec::new();
        for method in ["get_timeline_state", "list_media", "get_export_settings", "list_sfx", "list_actions"] {
            let (reply_tx, reply_rx) = std::sync::mpsc::channel();
            tx_req
                .send(AiBridgeRequest {
                    agent_id: "a1".into(),
                    agent_name: "Antigravity".into(),
                    color: None,
                    method: method.into(),
                    params: json!({}),
                    reply: reply_tx,
                })
                .expect("send");
            replies.push((method, reply_rx));
        }

        let ctx = egui::Context::default();
        pump(&mut app, &ctx, 1.0);

        // Every read-only call must have replied immediately on the same frame without queuing or spawning cursors.
        assert!(!app.ai_bridge.has_pending());
        assert!(!app.ghost_cursors.is_active());
        for (method, rx) in replies {
            let res = rx.try_recv().unwrap_or_else(|e| panic!("{method} did not reply on the same frame: {e}"));
            assert!(res.is_ok(), "{method} returned error: {res:?}");
        }
    }
}

//! Streamlined, calm Creator workspace for TikTok, YouTube Shorts, and Reels.
//!
//! - Left: compact rail (**Create · Media · Text · AI**) opening into a single calm vertical
//!   accordion following the natural order of making a Short (**Format · Cleanup · Text**).
//! - Center: maximized **Video Preview Monitor** (no duplicate aspect bar underneath).
//! - Bottom: clean **Timeline** with editing-only controls (**Split · Delete · Speed · Undo · Redo**).
//! - Export lives strictly in the single top-right blue `Export` button.

use std::sync::Arc;
use std::sync::atomic::Ordering;

use egui::{Align, Align2, Color32, CornerRadius, Id, Layout, Rect, Sense, Stroke, StrokeKind, pos2, vec2};
use filmcraft_engine::subtitles::{SUBTITLE_LANGUAGES, SubtitleLengthMode, SubtitleStatus};
use filmcraft_export::Progress;
use serde_json::json;

use crate::FilmcraftApp;
use crate::dock::PanelKind;
use crate::icons::{self, Icon};
use crate::state::CreatorTool;
use crate::theme::Tokens;

const GAP: f32 = 5.0;
const RAIL_W: f32 = 64.0;
const ACTIONS_DRAWER_W: f32 = 304.0;
const TOOL_DRAWER_W: f32 = 264.0;
const HEADER_H: f32 = 32.0;
const TIMELINE_BAR_H: f32 = 38.0;

const ROYAL_BLUE: Color32 = Color32::from_rgb(0x2F, 0x6F, 0xED);
const ROYAL_BLUE_HOVER: Color32 = Color32::from_rgb(0x3B, 0x7A, 0xF5);
const EMERALD: Color32 = Color32::from_rgb(0x10, 0xB9, 0x81);

pub fn show(app: &mut FilmcraftApp, ui: &mut egui::Ui, rect: Rect) {
    let t = app.tokens;
    ui.painter().rect_filled(rect, 0.0, t.app_bg);

    if rect.width() < 240.0 || rect.height() < 200.0 {
        return;
    }

    let top_h = (rect.height() * 0.62).round().clamp(180.0, (rect.height() - 140.0).max(180.0));
    let top_rect = Rect::from_min_max(rect.min, pos2(rect.max.x, rect.min.y + top_h));
    let bot_rect = Rect::from_min_max(pos2(rect.min.x, top_rect.max.y + GAP), rect.max);

    let rail_rect = Rect::from_min_max(top_rect.min, pos2((top_rect.min.x + RAIL_W).min(top_rect.max.x), top_rect.max.y));
    draw_tool_rail(app, ui, rail_rect, &t);

    let mut left_x = rail_rect.max.x + GAP;
    if let Some(tool) = app.ui.creator_tool {
        let target_w = if tool == CreatorTool::Actions { ACTIONS_DRAWER_W } else { TOOL_DRAWER_W };
        let max_frac = if tool == CreatorTool::Actions { 0.32 } else { 0.27 };
        let drawer_w = target_w.min((top_rect.width() * max_frac).max(200.0));
        let drawer_rect = Rect::from_min_max(pos2(left_x, top_rect.min.y), pos2((left_x + drawer_w).min(top_rect.max.x), top_rect.max.y));
        draw_tool_drawer(app, ui, drawer_rect, tool, &t);
        left_x = drawer_rect.max.x + GAP;
    }

    let preview_rect = Rect::from_min_max(pos2(left_x, top_rect.min.y), pos2(top_rect.max.x.max(left_x + 80.0), top_rect.max.y));
    draw_preview_pane(app, ui, preview_rect, &t);

    draw_bottom_timeline(app, ui, bot_rect, &t);
}

fn frame_panel(ui: &egui::Ui, rect: Rect, t: &Tokens, focused: bool) {
    let border = if focused { t.accent } else { t.control_border };
    ui.painter().rect_filled(rect, CornerRadius::same(8), t.panel_bg);
    ui.painter().rect_stroke(rect, CornerRadius::same(8), Stroke::new(1.0, border), StrokeKind::Inside);
}

fn active_job_progress(app: &FilmcraftApp, job_id: Option<u64>) -> Option<Arc<Progress>> {
    let id = job_id?;
    app.session.jobs.iter().find(|j| j.id == id && !j.progress.finished.load(Ordering::Relaxed)).map(|j| j.progress.clone())
}

fn draw_tool_rail(app: &mut FilmcraftApp, ui: &mut egui::Ui, rect: Rect, t: &Tokens) {
    frame_panel(ui, rect, t, false);
    let mut y = rect.min.y + 8.0;
    let items = [
        (CreatorTool::Actions, "actions", Icon::Fx, tl!("Create")),
        (CreatorTool::Media, "media", Icon::Film, tl!("Media")),
        (CreatorTool::Text, "text", Icon::Type, tl!("Text")),
        (CreatorTool::Ai, "ai", Icon::Sparkle, tl!("AI")),
    ];
    for (tool, id, icon, label) in items {
        let active = app.ui.creator_tool == Some(tool);
        let btn = Rect::from_min_size(pos2(rect.min.x + 6.0, y), vec2((rect.width() - 12.0).max(20.0), 54.0));
        let resp = ui.interact(btn, Id::unique(("creator-rail", id)), Sense::click());
        app.auto.add(&format!("creator.rail.{id}"), btn, label);
        let bg = if active {
            t.control_surface
        } else if resp.hovered() {
            t.hover
        } else {
            Color32::TRANSPARENT
        };
        if bg != Color32::TRANSPARENT {
            ui.painter().rect_filled(btn, 7.0, bg);
        }
        if active {
            ui.painter().rect_stroke(btn, 7.0, Stroke::new(1.0, t.control_border), StrokeKind::Inside);
        }
        let fg = if active || resp.hovered() { t.text } else { t.text_dim };
        let icon_center = pos2(btn.center().x, btn.min.y + 19.0);
        icons::paint(ui.painter(), Rect::from_center_size(icon_center, vec2(16.0, 16.0)), icon, fg);
        ui.painter().text(pos2(btn.center().x, btn.max.y - 12.0), Align2::CENTER_CENTER, label, Tokens::semibold(10.5), fg);
        if resp.clicked() {
            app.ui.creator_tool = if active { None } else { Some(tool) };
        }
        y = btn.max.y + 6.0;
    }
}

fn draw_tool_drawer(app: &mut FilmcraftApp, ui: &mut egui::Ui, rect: Rect, tool: CreatorTool, t: &Tokens) {
    let kind = match tool {
        CreatorTool::Actions => PanelKind::AiTools,
        CreatorTool::Media => PanelKind::Project,
        CreatorTool::Text => PanelKind::Text,
        CreatorTool::Ai => PanelKind::AiTools,
    };
    if ui.input(|i| i.pointer.any_pressed() && i.pointer.interact_pos().is_some_and(|p| rect.contains(p))) {
        app.ui.focused = kind;
    }
    frame_panel(ui, rect, t, app.ui.focused == kind);

    let hdr = Rect::from_min_max(rect.min, pos2(rect.max.x, (rect.min.y + HEADER_H).min(rect.max.y)));
    ui.painter().line_segment([hdr.left_bottom(), hdr.right_bottom()], Stroke::new(1.0, t.control_border));
    let title = match tool {
        CreatorTool::Actions => tl!("Create"),
        CreatorTool::Media => tl!("Media"),
        CreatorTool::Text => tl!("Text"),
        CreatorTool::Ai => tl!("AI Tools"),
    };

    let col_r = Rect::from_center_size(pos2(hdr.max.x - 16.0, hdr.center().y), vec2(22.0, 22.0));
    let col_resp = ui.interact(col_r, Id::unique("creator-drawer-close"), Sense::click()).on_hover_text(tl!("Close Panel"));
    app.auto.add("creator.drawer.close", col_r, tl!("Close Panel"));
    if col_resp.hovered() {
        ui.painter().rect_filled(col_r, 4.0, t.hover);
    }
    icons::paint(ui.painter(), col_r.shrink(5.0), Icon::ChevronLeft, if col_resp.hovered() { t.text } else { t.text_dim });
    if col_resp.clicked() {
        app.ui.creator_tool = None;
    }

    let mut title_max_x = col_r.min.x - 6.0;
    if tool == CreatorTool::Media {
        let imp_label = format!("+ {}", tl!("Import"));
        let imp_g = ui.painter().layout_no_wrap(imp_label.clone(), Tokens::semibold(11.0), t.text);
        let imp_w = imp_g.size().x + 14.0;
        let imp_r = Rect::from_min_size(pos2(col_r.min.x - imp_w - 6.0, hdr.center().y - 11.0), vec2(imp_w, 22.0));
        title_max_x = imp_r.min.x - 6.0;
        let imp_resp = ui.interact(imp_r, Id::unique("creator-import"), Sense::click());
        app.auto.add("creator.import", imp_r, &imp_label);
        ui.painter().rect_filled(imp_r, 5.0, if imp_resp.hovered() { t.hover } else { t.control_surface });
        ui.painter().rect_stroke(imp_r, 5.0, Stroke::new(1.0, t.control_border), StrokeKind::Inside);
        ui.painter().galley(pos2(imp_r.min.x + 7.0, imp_r.center().y - imp_g.size().y / 2.0), imp_g, t.text);
        if imp_resp.clicked() {
            let ctx = ui.ctx().clone();
            if let Err(e) = crate::menus::invoke(app, &ctx, "file.import", json!({})) {
                app.ui.status = e;
            }
        }
    }

    let title_clip = Rect::from_min_max(pos2(hdr.min.x + 8.0, hdr.min.y), pos2(title_max_x.max(hdr.min.x + 24.0), hdr.max.y));
    ui.painter().with_clip_rect(title_clip).text(pos2(hdr.min.x + 12.0, hdr.center().y), Align2::LEFT_CENTER, title, Tokens::semibold(12.5), t.text);

    let body = Rect::from_min_max(pos2(rect.min.x + 2.0, hdr.max.y + 1.0), pos2(rect.max.x - 2.0, rect.max.y - 2.0));
    if body.height() <= 10.0 {
        return;
    }
    if tool == CreatorTool::Actions {
        draw_create_accordion(app, ui, body, t);
    } else {
        let mut child = ui.new_child(egui::UiBuilder::new().max_rect(body).id_salt(("creator-drawer-body", kind)));
        child.set_clip_rect(body);
        super::show(app, &mut child, kind, body);
    }
}

// ------------------------------------------------------------------ Single Calm Accordion Workflow

fn draw_create_accordion(app: &mut FilmcraftApp, ui: &mut egui::Ui, rect: Rect, t: &Tokens) {
    let inner = rect.shrink2(vec2(10.0, 8.0));
    let mut child = ui.new_child(egui::UiBuilder::new().max_rect(inner).layout(Layout::top_down(Align::Min)));
    child.set_clip_rect(inner);

    let refreshing = app.ui.ai_tools.subtitle_download_job.is_none() && app.ui.ai_tools.subtitle_engine_download_job.is_none();
    let sub_status = super::ai_tools::cached_subtitle_status(ui.ctx(), !refreshing);

    let scroll_w = (inner.width() - 4.0).max(80.0);
    egui::ScrollArea::vertical().auto_shrink([false, false]).id_salt("creator-accordion").show(&mut child, |ui| {
        ui.set_width(scroll_w);
        ui.spacing_mut().item_spacing.y = 8.0;

        draw_format_section(app, ui, t);
        ui.separator();
        draw_cleanup_section(app, ui, t);
        ui.separator();
        draw_text_section(app, ui, t, &sub_status);
    });
}

fn draw_section_label(ui: &mut egui::Ui, t: &Tokens, title: &str) {
    ui.label(egui::RichText::new(title).font(Tokens::semibold(11.5)).color(t.text_dim));
}

/// 1. Format: segmented control `[16:9]` `[9:16]` `[9:16 + FaceCam]`
fn draw_format_section(app: &mut FilmcraftApp, ui: &mut egui::Ui, t: &Tokens) {
    draw_section_label(ui, t, "Format");
    if let Some(prog) = active_job_progress(app, app.ui.ai_tools.auto_reframe_job) {
        draw_inline_progress(ui, t, &prog, tl!("Reframing…"));
        return;
    }

    let is_vertical = app.session.active_sequence().is_some_and(|s| s.settings.height > s.settings.width);
    let is_facecam = app.session.active_sequence().is_some_and(|s| filmcraft_engine::subtitles::detect_game_stream_split_y(s).is_some());
    let active_idx = if !is_vertical { 0usize } else if is_facecam { 2 } else { 1 };
    let has_seq = app.session.active_sequence().is_some();
    let has_video = app.session.active_sequence().is_some_and(|q| q.video_tracks.iter().any(|tr| !tr.locked && tr.items.iter().any(|it| it.enabled)));

    let w = ui.available_width().max(120.0);
    let (bar_r, _) = ui.allocate_exact_size(vec2(w, 28.0), Sense::hover());
    ui.painter().rect_filled(bar_r, CornerRadius::same(6), t.field_bg);
    ui.painter().rect_stroke(bar_r, CornerRadius::same(6), Stroke::new(1.0, t.control_border), StrokeKind::Inside);

    let weights = [0.27_f32, 0.27_f32, 0.46_f32];
    let labels = ["16:9", "9:16", "9:16 + FaceCam"];
    let ids = ["creator.format.16x9", "creator.format.9x16", "creator.format.facecam"];
    let mut x = bar_r.min.x + 2.0;
    let inner_w = bar_r.width() - 4.0;
    for idx in 0..3 {
        let seg_w = inner_w * weights[idx];
        let seg_r = Rect::from_min_size(pos2(x, bar_r.min.y + 2.0), vec2(seg_w, 24.0));
        x += seg_w;
        let selected = has_seq && active_idx == idx;
        let resp = ui.interact(seg_r, Id::unique(("creator-fmt", idx)), Sense::click());
        app.auto.add(ids[idx], seg_r, labels[idx]);
        if selected {
            ui.painter().rect_filled(seg_r, CornerRadius::same(4), t.control_surface);
            ui.painter().rect_stroke(seg_r, CornerRadius::same(4), Stroke::new(1.0, t.control_border), StrokeKind::Inside);
        } else if resp.hovered() {
            ui.painter().rect_filled(seg_r, CornerRadius::same(4), t.hover);
        }
        let col = if selected || resp.hovered() { t.text } else { t.text_dim };
        ui.painter().text(seg_r.center(), Align2::CENTER_CENTER, labels[idx], Tokens::semibold(11.0), col);
        if resp.clicked() {
            apply_format_choice(app, ui.ctx(), idx, has_seq, has_video);
        }
    }
}

fn apply_format_choice(app: &mut FilmcraftApp, ctx: &egui::Context, idx: usize, has_seq: bool, has_video: bool) {
    match idx {
        0 => {
            let res = if has_seq {
                app.session.execute("sequence.settings", json!({ "width": 1920, "height": 1080, "scaleMotion": true }))
            } else {
                app.session.execute("file.newSequence", json!({ "name": "Widescreen", "width": 1920, "height": 1080, "fps": 60.0 }))
            };
            if let Err(e) = res {
                app.ui.status = e.to_string();
            }
        }
        1 => {
            if has_video {
                let _ = crate::menus::invoke(app, ctx, "ai.autoReframe", json!({ "aspect": "9:16", "resizeSequence": true, "splitScreen": false }));
            } else {
                let res = if has_seq {
                    app.session.execute("sequence.settings", json!({ "width": 1080, "height": 1920, "scaleMotion": true }))
                } else {
                    app.session.execute("file.newSequence", json!({ "name": "Shorts", "width": 1080, "height": 1920, "fps": 60.0 }))
                };
                if let Err(e) = res {
                    app.ui.status = e.to_string();
                }
            }
        }
        _ => {
            if has_video {
                let _ = crate::menus::invoke(
                    app,
                    ctx,
                    "ai.autoReframe",
                    json!({ "aspect": "9:16", "resizeSequence": true, "splitScreen": true, "facecamPlacement": "bottom", "facecamRegion": "auto" }),
                );
            } else if !has_seq {
                let _ = app.session.execute("file.newSequence", json!({ "name": "Shorts", "width": 1080, "height": 1920, "fps": 60.0 }));
            }
        }
    }
}

/// 2. Cleanup: clean toggle switches for `Remove pauses` and `Enhance voice`
fn draw_cleanup_section(app: &mut FilmcraftApp, ui: &mut egui::Ui, t: &Tokens) {
    draw_section_label(ui, t, "Cleanup");
    let has_seq = app.session.active_sequence().is_some();

    let pauses_id = Id::unique("creator-cleanup-pauses");
    let voice_id = Id::unique("creator-cleanup-voice");
    let mut pauses_on: bool = ui.ctx().data(|d| d.get_temp(pauses_id).unwrap_or(false));
    let mut voice_on: bool = ui.ctx().data(|d| d.get_temp(voice_id).unwrap_or(false));

    if draw_toggle_row(ui, &mut app.auto, t, "creator.cleanup.removePauses", "Remove pauses", &mut pauses_on, has_seq) {
        ui.ctx().data_mut(|d| d.insert_temp(pauses_id, pauses_on));
        if pauses_on {
            let ctx = ui.ctx().clone();
            if let Err(e) = crate::menus::invoke(app, &ctx, "ai.removePauses", json!({ "async": true })) {
                app.ui.status = e;
            }
        }
    }
    if let Some(prog) = active_job_progress(app, app.ui.ai_tools.silence_job) {
        draw_inline_progress(ui, t, &prog, tl!("Scanning audio…"));
    }

    if draw_toggle_row(ui, &mut app.auto, t, "creator.cleanup.enhanceVoice", "Enhance voice", &mut voice_on, has_seq) {
        ui.ctx().data_mut(|d| d.insert_temp(voice_id, voice_on));
        if voice_on {
            let ctx = ui.ctx().clone();
            let _ = crate::menus::invoke(app, &ctx, "ai.enhanceAudio", json!({ "strength": "balanced", "voiceClarity": true, "autoLevel": true }));
        }
    }
    if let Some(prog) = active_job_progress(app, app.ui.ai_tools.audio_enhance_job) {
        draw_inline_progress(ui, t, &prog, tl!("Enhancing audio…"));
    }
}

fn draw_toggle_row(
    ui: &mut egui::Ui,
    auto: &mut crate::automation::Registry,
    t: &Tokens,
    id: &str,
    label: &str,
    value: &mut bool,
    enabled: bool,
) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.label(egui::RichText::new(label).font(Tokens::ui(12.0)).color(if enabled { t.text } else { t.text_dim }));
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            let (rect, resp) = ui.allocate_exact_size(vec2(34.0, 18.0), if enabled { Sense::click() } else { Sense::hover() });
            auto.add(id, rect, label);
            let bg = if *value {
                EMERALD
            } else if enabled && resp.hovered() {
                t.hover
            } else {
                t.field_bg
            };
            ui.painter().rect_filled(rect, CornerRadius::same(9), bg);
            ui.painter().rect_stroke(rect, CornerRadius::same(9), Stroke::new(1.0, if *value { EMERALD } else { t.control_border }), StrokeKind::Inside);
            let knob_x = if *value { rect.max.x - 9.0 } else { rect.min.x + 9.0 };
            ui.painter().circle_filled(pos2(knob_x, rect.center().y), 6.5, Color32::WHITE);
            if enabled && resp.clicked() {
                *value = !*value;
                changed = true;
            }
        });
    });
    changed
}

/// 3. Text: Expanded `Subtitles` (Language, visual `[Aa]` style chips, ONE blue `Generate` button)
///    + Collapsed `Title / Hook`.
fn draw_text_section(app: &mut FilmcraftApp, ui: &mut egui::Ui, t: &Tokens, status: &SubtitleStatus) {
    draw_section_label(ui, t, "Text");

    let sub_open_id = Id::unique("creator-acc-subtitles");
    let hook_open_id = Id::unique("creator-acc-hook");
    let mut sub_open: bool = ui.ctx().data(|d| d.get_temp(sub_open_id).unwrap_or(true));
    let mut hook_open: bool = ui.ctx().data(|d| d.get_temp(hook_open_id).unwrap_or(false));

    // Subtitles accordion (expanded by default)
    if draw_accordion_header(ui, &mut app.auto, t, "creator.acc.subtitles", "Subtitles", sub_open) {
        sub_open = !sub_open;
        ui.ctx().data_mut(|d| d.insert_temp(sub_open_id, sub_open));
    }
    if sub_open {
        draw_subtitles_body(app, ui, t, status);
    }

    ui.add_space(4.0);

    // Title / Hook accordion (collapsed by default)
    if draw_accordion_header(ui, &mut app.auto, t, "creator.acc.hook", "Title / Hook", hook_open) {
        hook_open = !hook_open;
        ui.ctx().data_mut(|d| d.insert_temp(hook_open_id, hook_open));
    }
    if hook_open {
        draw_hook_body(app, ui, t);
    }
}

fn draw_accordion_header(ui: &mut egui::Ui, auto: &mut crate::automation::Registry, t: &Tokens, id: &str, title: &str, open: bool) -> bool {
    let w = ui.available_width().max(80.0);
    let (r, resp) = ui.allocate_exact_size(vec2(w, 26.0), Sense::click());
    auto.add(id, r, title);
    if resp.hovered() {
        ui.painter().rect_filled(r, CornerRadius::same(5), t.hover);
    }
    let chev = if open { Icon::ChevronDown } else { Icon::ChevronRight };
    icons::paint(ui.painter(), Rect::from_center_size(pos2(r.min.x + 9.0, r.center().y), vec2(11.0, 11.0)), chev, t.text_dim);
    ui.painter().text(pos2(r.min.x + 22.0, r.center().y), Align2::LEFT_CENTER, title, Tokens::semibold(12.0), t.text);
    resp.clicked()
}

fn draw_subtitles_body(app: &mut FilmcraftApp, ui: &mut egui::Ui, t: &Tokens, status: &SubtitleStatus) {
    #[cfg(target_arch = "wasm32")]
    {
        let _ = (app, ui, t, status);
        ui.label(egui::RichText::new("Desktop app required for offline subtitles.").font(Tokens::ui(11.0)).color(t.text_dim));
        return;
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        // Language dropdown (GPU/CPU execution toggle lives strictly in Settings)
        let cur_lang = SUBTITLE_LANGUAGES
            .iter()
            .find(|(code, _)| *code == app.ui.ai_tools.subtitle_language)
            .map_or_else(|| app.ui.ai_tools.subtitle_language.clone(), |(_, name)| crate::i18n::t(name).to_string());
        let w = ui.available_width().max(80.0);
        let cb = craft_ui::ComboBox::from_id_salt("creator-sub-lang").selected_text(&cur_lang).width(w).show_ui(ui, |ui| {
            for (code, name) in SUBTITLE_LANGUAGES {
                if ui.selectable_label(app.ui.ai_tools.subtitle_language == *code, crate::i18n::t(name)).clicked() {
                    app.ui.ai_tools.subtitle_language = (*code).to_string();
                }
            }
        });
        app.auto.add("creator.subtitles.language", cb.response.rect, tl!("Language"));

        // Visual style preview chips: [Aa] rendered in each actual style
        let third = ((w - 8.0) / 3.0).max(52.0);
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 4.0;
            for (mode, id, tip) in [
                (SubtitleLengthMode::TikTokCenterPop, "creator.subtitles.style.pop", "Bold Pop-In"),
                (SubtitleLengthMode::ReelsShort, "creator.subtitles.style.reels", "Reels"),
                (SubtitleLengthMode::Sentences, "creator.subtitles.style.standard", "Standard"),
            ] {
                let on = app.ui.ai_tools.subtitle_style == mode;
                let (r, resp) = ui.allocate_exact_size(vec2(third, 34.0), Sense::click());
                let resp = resp.on_hover_text(tip);
                app.auto.add(id, r, tip);
                let bg = if on { t.control_surface } else if resp.hovered() { t.hover } else { t.field_bg };
                let border = if on { t.text } else { t.control_border };
                ui.painter().rect_filled(r, CornerRadius::same(6), bg);
                ui.painter().rect_stroke(r, CornerRadius::same(6), Stroke::new(if on { 1.4 } else { 1.0 }, border), StrokeKind::Inside);
                paint_style_aa_preview(ui.painter(), r, mode, t);
                if resp.clicked() {
                    app.ui.ai_tools.subtitle_style = mode;
                    app.ui.ai_tools.subtitle_reels_mode = mode == SubtitleLengthMode::ReelsShort;
                }
            }
        });

        if let Some(prog) = active_job_progress(app, app.ui.ai_tools.subtitle_generate_job) {
            draw_inline_progress(ui, t, &prog, tl!("Generating subtitles…"));
            return;
        }
        if let Some(prog) = active_job_progress(app, app.ui.ai_tools.subtitle_download_job) {
            draw_inline_progress(ui, t, &prog, tl!("Downloading model…"));
            return;
        }
        if let Some(prog) = active_job_progress(app, app.ui.ai_tools.subtitle_engine_download_job) {
            draw_inline_progress(ui, t, &prog, tl!("Downloading engine…"));
            return;
        }

        let has_seq = app.session.active_sequence().is_some();
        let model_installed = status.models.iter().any(|m| m.id == app.ui.ai_tools.subtitle_model && m.installed);
        if !status.cli_found {
            if draw_neutral_button(ui, &mut app.auto, t, "creator.subtitles.downloadEngine", tl!("Download AI Engine"), w, true) {
                let ctx = ui.ctx().clone();
                let _ = crate::menus::invoke(app, &ctx, "ai.downloadSubtitleEngine", json!({"force": true}));
            }
        } else if !model_installed {
            if draw_neutral_button(ui, &mut app.auto, t, "creator.subtitles.downloadModel", tl!("Download Model"), w, true) {
                let ctx = ui.ctx().clone();
                let model = app.ui.ai_tools.subtitle_model.clone();
                let _ = crate::menus::invoke(app, &ctx, "ai.downloadSubtitleModel", json!({"model": model}));
            }
        } else if draw_primary_blue_cta(ui, &mut app.auto, t, "creator.card.generateSubtitles", "Generate", w, has_seq) {
            let ctx = ui.ctx().clone();
            let chosen_compute = app.ui.ai_tools.subtitle_compute.unwrap_or(status.recommendation.recommended);
            let _ = crate::menus::invoke(
                app,
                &ctx,
                "ai.generateSubtitles",
                json!({
                    "language": app.ui.ai_tools.subtitle_language,
                    "model": app.ui.ai_tools.subtitle_model,
                    "mode": app.ui.ai_tools.subtitle_style.as_id(),
                    "compute": chosen_compute.as_id(),
                }),
            );
        }
    }
}

/// Paint a visual `[Aa]` style preview chip matching each subtitle preset's actual typography.
fn paint_style_aa_preview(p: &egui::Painter, r: Rect, mode: SubtitleLengthMode, t: &Tokens) {
    match mode {
        SubtitleLengthMode::TikTokCenterPop => {
            // Bold Pop-In: chunky yellow Aa with dark shadow offset
            p.text(r.center() + vec2(1.2, 1.5), Align2::CENTER_CENTER, "Aa", Tokens::semibold(15.5), Color32::BLACK);
            p.text(r.center(), Align2::CENTER_CENTER, "Aa", Tokens::semibold(15.5), Color32::from_rgb(0xF5, 0xC5, 0x18));
        }
        SubtitleLengthMode::ReelsShort => {
            // Reels: crisp bold white Aa inside a subtle dark pill highlight
            let pill = Rect::from_center_size(r.center(), vec2(32.0, 20.0));
            p.rect_filled(pill, CornerRadius::same(4), Color32::from_rgba_unmultiplied(0, 0, 0, 150));
            p.text(r.center(), Align2::CENTER_CENTER, "Aa", Tokens::semibold(13.5), Color32::WHITE);
        }
        SubtitleLengthMode::Sentences => {
            // Standard: clean regular Aa with subtle caption bar underneath
            p.text(r.center() - vec2(0.0, 2.0), Align2::CENTER_CENTER, "Aa", Tokens::ui(13.0), t.text);
            let line_y = r.center().y + 8.0;
            p.line_segment([pos2(r.center().x - 10.0, line_y), pos2(r.center().x + 10.0, line_y)], Stroke::new(1.2, t.text_dim));
        }
    }
}

fn draw_hook_body(app: &mut FilmcraftApp, ui: &mut egui::Ui, t: &Tokens) {
    let has_seq = app.session.active_sequence().is_some();
    let w = ui.available_width().max(80.0);
    let edit = ui.add_sized(
        vec2(w, 26.0),
        egui::TextEdit::singleline(&mut app.ui.creator_hook_text).hint_text("WATCH THIS!").font(Tokens::ui(12.0)),
    );
    app.auto.add("creator.hook.input", edit.rect, "Title / Hook");
    let submit = edit.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
    let clicked = draw_neutral_button(ui, &mut app.auto, t, "creator.card.addBoldTitle", "Add Title", w, has_seq);
    if has_seq && (clicked || submit) {
        let ctx = ui.ctx().clone();
        let text = app.ui.creator_hook_text.clone();
        add_bold_title(app, &ctx, &text);
    }
}

fn draw_primary_blue_cta(ui: &mut egui::Ui, auto: &mut crate::automation::Registry, t: &Tokens, id: &str, label: &str, w: f32, enabled: bool) -> bool {
    let sense = if enabled { Sense::click() } else { Sense::hover() };
    let (r, resp) = ui.allocate_exact_size(vec2(w.max(48.0), 30.0), sense);
    auto.add(id, r, label);
    let bg = if !enabled {
        t.disabled_clip_bg
    } else if resp.hovered() {
        ROYAL_BLUE_HOVER
    } else {
        ROYAL_BLUE
    };
    ui.painter().rect_filled(r, CornerRadius::same(6), bg);
    ui.painter().text(r.center(), Align2::CENTER_CENTER, label, Tokens::semibold(12.0), if enabled { Color32::WHITE } else { t.text_dim });
    enabled && resp.clicked()
}

fn draw_neutral_button(ui: &mut egui::Ui, auto: &mut crate::automation::Registry, t: &Tokens, id: &str, label: &str, w: f32, enabled: bool) -> bool {
    let sense = if enabled { Sense::click() } else { Sense::hover() };
    let (r, resp) = ui.allocate_exact_size(vec2(w.max(48.0), 28.0), sense);
    auto.add(id, r, label);
    let bg = if !enabled {
        t.disabled_clip_bg
    } else if resp.hovered() {
        t.hover
    } else {
        t.control_surface
    };
    ui.painter().rect_filled(r, CornerRadius::same(6), bg);
    ui.painter().rect_stroke(r, CornerRadius::same(6), Stroke::new(1.0, t.control_border), StrokeKind::Inside);
    ui.painter().text(r.center(), Align2::CENTER_CENTER, label, Tokens::semibold(11.5), if enabled { t.text } else { t.text_dim });
    enabled && resp.clicked()
}

fn draw_inline_progress(ui: &mut egui::Ui, t: &Tokens, prog: &Arc<Progress>, fallback: &str) {
    let frac = prog.fraction().clamp(0.0, 1.0);
    let msg = match prog.status.try_lock() {
        Ok(s) if !s.is_empty() => s.clone(),
        _ => fallback.to_string(),
    };
    let w = ui.available_width();
    ui.horizontal(|ui| {
        let lbl_w = (w - 58.0).max(40.0);
        ui.add_sized(vec2(lbl_w, 18.0), egui::Label::new(egui::RichText::new(msg).font(Tokens::ui(10.5)).color(t.text_dim)).truncate());
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            if ui.small_button(tl!("Cancel")).clicked() {
                prog.cancel.store(true, Ordering::Relaxed);
            }
        });
    });
    let (r, _) = ui.allocate_exact_size(vec2(ui.available_width().max(40.0), 5.0), Sense::hover());
    ui.painter().rect_filled(r, 2.5, t.field_bg);
    let fill = Rect::from_min_max(r.min, pos2(r.min.x + r.width() * frac, r.max.y));
    ui.painter().rect_filled(fill, 2.5, ROYAL_BLUE);
}

fn add_bold_title(app: &mut FilmcraftApp, ctx: &egui::Context, text: &str) {
    let cleaned = text.trim();
    let final_text = if cleaned.is_empty() { "WATCH THIS!" } else { cleaned };
    let mut params = json!({ "text": final_text, "newClip": true });
    if let Some(seq) = app.session.active_sequence()
        && let Some(split_y) = filmcraft_engine::subtitles::detect_game_stream_split_y(seq)
    {
        let cx = f64::from(seq.settings.width.max(1)) * 0.5;
        let cy = (f64::from(seq.settings.height.max(1)) * (split_y - 0.03).clamp(0.45, 0.70)).round();
        params["position"] = json!([cx, cy]);
    }
    if let Err(e) = crate::menus::invoke(app, ctx, "graphics.newText", params) {
        app.ui.status = e;
    }
}

// ------------------------------------------------------------------ Preview Pane (Maximized)

fn draw_preview_pane(app: &mut FilmcraftApp, ui: &mut egui::Ui, rect: Rect, t: &Tokens) {
    if ui.input(|i| i.pointer.any_pressed() && i.pointer.interact_pos().is_some_and(|p| rect.contains(p))) {
        app.ui.focused = PanelKind::Program;
    }
    frame_panel(ui, rect, t, app.ui.focused == PanelKind::Program);

    let hdr = Rect::from_min_max(rect.min, pos2(rect.max.x, (rect.min.y + HEADER_H).min(rect.max.y)));
    ui.painter().line_segment([hdr.left_bottom(), hdr.right_bottom()], Stroke::new(1.0, t.control_border));
    ui.painter().text(pos2(hdr.min.x + 12.0, hdr.center().y), Align2::LEFT_CENTER, tl!("Preview"), Tokens::semibold(12.5), t.text);

    if let Some(seq) = app.session.active_sequence() {
        let meta = format!("{}×{} · {:.0} fps", seq.settings.width, seq.settings.height, seq.settings.frame_rate.as_f64());
        let mg = ui.painter().layout_no_wrap(meta, Tokens::ui(11.0), t.text_dim);
        let pill_w = mg.size().x + 14.0;
        let pill_r = Rect::from_min_size(pos2(hdr.max.x - 10.0 - pill_w, hdr.center().y - 10.0), vec2(pill_w, 20.0));
        ui.painter().rect_filled(pill_r, 5.0, t.field_bg);
        ui.painter().galley(pos2(pill_r.min.x + 7.0, pill_r.center().y - mg.size().y / 2.0), mg, t.text_dim);
    }

    let body = Rect::from_min_max(pos2(rect.min.x + 2.0, hdr.max.y + 1.0), pos2(rect.max.x - 2.0, rect.max.y - 2.0));
    if body.height() > 16.0 {
        let mut child = ui.new_child(egui::UiBuilder::new().max_rect(body).id_salt("creator-program-body"));
        child.set_clip_rect(body);
        super::show(app, &mut child, PanelKind::Program, body);
    }
}

// ------------------------------------------------------------------ Timeline (Editing Tools Only)

fn target_clips_for_speed(app: &FilmcraftApp) -> Vec<u64> {
    if !app.session.state.selection.is_empty() {
        return app.session.state.selection.iter().map(|c| c.0).collect();
    }
    let Some(seq) = app.session.active_sequence() else {
        return Vec::new();
    };
    seq.video_tracks
        .iter()
        .filter(|tr| !tr.locked)
        .flat_map(|tr| tr.items.iter().map(|it| it.id.0))
        .chain(seq.audio_tracks.iter().filter(|tr| !tr.locked).flat_map(|tr| tr.items.iter().map(|it| it.id.0)))
        .collect()
}

fn draw_bottom_timeline(app: &mut FilmcraftApp, ui: &mut egui::Ui, rect: Rect, t: &Tokens) {
    if rect.width() < 16.0 || rect.height() < 56.0 {
        return;
    }
    if ui.input(|i| i.pointer.any_pressed() && i.pointer.interact_pos().is_some_and(|p| rect.contains(p))) {
        app.ui.focused = PanelKind::Timeline;
    }
    frame_panel(ui, rect, t, app.ui.focused == PanelKind::Timeline);

    let bar = Rect::from_min_max(pos2(rect.min.x + 2.0, rect.min.y + 2.0), pos2(rect.max.x - 2.0, (rect.min.y + TIMELINE_BAR_H).min(rect.max.y)));
    ui.painter().line_segment([bar.left_bottom(), bar.right_bottom()], Stroke::new(1.0, t.control_border));

    // Right-aligned quick zoom controls (- | Fit | +)
    let mut rx = bar.max.x - 8.0;
    for (glyph, cmd, tip) in
        [("+", "view.zoomIn", tl!("Zoom In")), ("Fit", "view.zoomToSequence", tl!("Zoom to Sequence")), ("-", "view.zoomOut", tl!("Zoom Out"))]
    {
        let g = ui.painter().layout_no_wrap(glyph.to_string(), Tokens::semibold(11.0), t.text);
        let bw = (g.size().x + 14.0).max(26.0);
        let br = Rect::from_min_size(pos2(rx - bw, bar.center().y - 12.0), vec2(bw, 24.0));
        let resp = ui.interact(br, Id::unique(("creator-tl-zoom", cmd)), Sense::click()).on_hover_text(tip);
        app.auto.add(&format!("creator.zoom.{cmd}"), br, tip);
        ui.painter().rect_filled(br, 5.0, if resp.hovered() { t.hover } else { t.control_surface });
        ui.painter().rect_stroke(br, 5.0, Stroke::new(1.0, t.control_border), StrokeKind::Inside);
        ui.painter().galley(pos2(br.center().x - g.size().x / 2.0, br.center().y - g.size().y / 2.0), g, t.text);
        if resp.clicked() {
            let ctx = ui.ctx().clone();
            let _ = crate::menus::invoke(app, &ctx, cmd, json!({}));
        }
        rx = br.min.x - 5.0;
    }

    let delete_cmd =
        if filmcraft_engine::find_command("edit.rippleDelete").is_some_and(|c| (c.enabled)(&app.session).is_ok()) { "edit.rippleDelete" } else { "edit.clear" };
    let mut x = bar.min.x + 10.0;

    // Editing tools ONLY: Split, Delete, Speed, Undo, Redo
    for (id, cmd, label, icon) in [("split", "sequence.addEdit", tl!("Split"), Some(Icon::Razor)), ("delete", delete_cmd, tl!("Delete"), Some(Icon::Trash))] {
        x = draw_tl_pill(app, ui, t, bar.center().y, x, rx, id, cmd, label, icon);
    }
    x = draw_speed_pill(app, ui, t, bar.center().y, x, rx);
    for (id, cmd, label) in [("undo", "edit.undo", tl!("Undo")), ("redo", "edit.redo", tl!("Redo"))] {
        x = draw_tl_pill(app, ui, t, bar.center().y, x, rx, id, cmd, label, None);
    }

    let tl_body = Rect::from_min_max(pos2(rect.min.x + 2.0, bar.max.y + 1.0), pos2(rect.max.x - 2.0, rect.max.y - 2.0));
    if tl_body.height() > 16.0 {
        let mut child = ui.new_child(egui::UiBuilder::new().max_rect(tl_body).id_salt(("creator-panel", PanelKind::Timeline)));
        child.set_clip_rect(tl_body);
        super::show(app, &mut child, PanelKind::Timeline, tl_body);
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_tl_pill(
    app: &mut FilmcraftApp,
    ui: &mut egui::Ui,
    t: &Tokens,
    cy: f32,
    x: f32,
    max_x: f32,
    id: &str,
    cmd: &str,
    label: &str,
    icon: Option<Icon>,
) -> f32 {
    let enabled = filmcraft_engine::find_command(cmd).is_some_and(|c| (c.enabled)(&app.session).is_ok());
    let fg = if enabled { t.text } else { t.text_dim };
    let g = ui.painter().layout_no_wrap(label.to_string(), Tokens::semibold(11.5), fg);
    let icon_pad = if icon.is_some() { 16.0 } else { 0.0 };
    let btn = Rect::from_min_size(pos2(x, cy - 12.0), vec2(g.size().x + 18.0 + icon_pad, 24.0));
    if btn.max.x > max_x {
        return x;
    }
    let resp = ui.interact(btn, Id::unique(("creator-tl-act", id)), if enabled { Sense::click() } else { Sense::hover() });
    app.auto.add(&format!("creator.action.{id}"), btn, label);
    if let Some(el) = app.auto.elements.last_mut() {
        el.enabled = Some(enabled);
    }
    ui.painter().rect_filled(btn, 6.0, if enabled && resp.hovered() { t.hover } else { t.control_surface });
    ui.painter().rect_stroke(btn, 6.0, Stroke::new(1.0, t.control_border), StrokeKind::Inside);
    if let Some(ic) = icon {
        icons::paint(ui.painter(), Rect::from_center_size(pos2(btn.min.x + 13.0, btn.center().y), vec2(12.0, 12.0)), ic, fg);
    }
    ui.painter().galley(pos2(btn.min.x + 9.0 + icon_pad, btn.center().y - g.size().y / 2.0), g, fg);
    if enabled && resp.clicked() {
        let ctx = ui.ctx().clone();
        if let Err(e) = crate::menus::invoke(app, &ctx, cmd, json!({})) {
            app.ui.status = e;
        }
    }
    btn.max.x + 6.0
}

fn draw_speed_pill(app: &mut FilmcraftApp, ui: &mut egui::Ui, t: &Tokens, cy: f32, x: f32, max_x: f32) -> f32 {
    let clips = target_clips_for_speed(app);
    let enabled = !clips.is_empty();
    let label = tl!("Speed");
    let fg = if enabled { t.text } else { t.text_dim };
    let g = ui.painter().layout_no_wrap(label.to_string(), Tokens::semibold(11.5), fg);
    let btn = Rect::from_min_size(pos2(x, cy - 12.0), vec2(g.size().x + 30.0, 24.0));
    if btn.max.x > max_x {
        return x;
    }
    let resp = ui.interact(btn, Id::unique("creator-tl-speed"), if enabled { Sense::click() } else { Sense::hover() });
    app.auto.add("creator.action.speed", btn, label);
    if let Some(el) = app.auto.elements.last_mut() {
        el.enabled = Some(enabled);
    }
    ui.painter().rect_filled(btn, 6.0, if enabled && resp.hovered() { t.hover } else { t.control_surface });
    ui.painter().rect_stroke(btn, 6.0, Stroke::new(1.0, t.control_border), StrokeKind::Inside);
    ui.painter().galley(pos2(btn.min.x + 9.0, btn.center().y - g.size().y / 2.0), g, fg);
    icons::paint(ui.painter(), Rect::from_center_size(pos2(btn.max.x - 11.0, btn.center().y), vec2(10.0, 10.0)), Icon::ChevronDown, fg);

    if enabled {
        egui::Popup::menu(&resp).close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside).show(|ui| {
            for (lbl, pct) in
                [("0.5× (Slow)", 50.0), ("0.75×", 75.0), ("1.0× (Normal)", 100.0), ("1.25×", 125.0), ("1.5× (Fast)", 150.0), ("2.0× (Double)", 200.0)]
            {
                if ui.button(lbl).clicked() {
                    match app.session.execute("clip.speedDuration", json!({ "clips": clips, "speed": pct })) {
                        Ok(_) => app.ui.status = format!("Clip speed set to {pct:.0}%"),
                        Err(e) => app.ui.status = e.to_string(),
                    }
                    ui.close();
                }
            }
        });
    }
    btn.max.x + 6.0
}

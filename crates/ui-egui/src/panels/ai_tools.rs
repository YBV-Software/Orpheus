//! AI Tools panel (`PanelKind::AiTools`): local offline AI / DSP editing tools:
//! 1. **Auto-Cut Silence (Remove Pauses)** (`ai.thresholdDb`, `ai.minPauseMs`, `ai.paddingMs`,
//!    `ai.reset`, `ai.removePauses`).
//! 2. **AI Subtitles** (`ai.subtitles.language`, `ai.subtitles.model`, `ai.subtitles.compute.gpu`,
//!    `ai.subtitles.compute.cpu`, `ai.subtitles.download`, `ai.subtitles.downloadCancel`,
//!    `ai.subtitles.mode.reels`, `ai.subtitles.mode.sentences`, `ai.subtitles.generate`,
//!    `ai.subtitles.cancel`, `ai.subtitles.cliStatus`).

use std::sync::atomic::Ordering;
use std::sync::{Arc, PoisonError};

use egui::{Color32, CornerRadius, Margin, Rect, Sense, Stroke, pos2, vec2};
use filmcraft_engine::audio_enhance::NoiseReductionStrength;
use filmcraft_engine::auto_reframe::{FacecamPlacement, FacecamRegion, ReframeAspect, ReframeMode, ReframeSmoothing};
use filmcraft_engine::bg_removal::{BgEdgeSoftness, BgRemovalMode};
use filmcraft_engine::silence::{SilenceOptions, detect_sequence_silence};
use filmcraft_engine::smart_triggers::TriggerDensity;
use filmcraft_engine::subtitles::{
    self, AiFeatureWeight, SUBTITLE_LANGUAGES, SubtitleComputeDevice, SubtitleStatus, WHISPER_MODELS,
};
use filmcraft_engine::viral_clips::{self, ViralClip, ViralDurationPreset};
use filmcraft_export::Progress;
use filmcraft_time::TICKS_PER_SECOND;
use serde_json::json;

use crate::FilmcraftApp;
use crate::icons::Icon;
use crate::state::{AiToolsState, AiToolsTab};
use crate::ui::inspector_theme as it;
use crate::ui::inspector_theme::{SectionCardSpec, SegmentOption, TabItem};

#[derive(Clone, Debug, PartialEq, Eq)]
struct PreviewKey {
    revision: u64,
    seq: Option<u64>,
    selection: Vec<u64>,
    threshold_tenths: i64,
    min_pause_ms: i64,
    padding_ms: i64,
}

enum FinishedOutcome {
    Running,
    Ok(u64),
    Err(String),
}

fn check_job_finished(app: &FilmcraftApp, id: u64) -> Option<FinishedOutcome> {
    let job = app.session.jobs.iter().find(|j| j.id == id)?;
    if !job.progress.finished.load(Ordering::Relaxed) {
        return Some(FinishedOutcome::Running);
    }
    let res = job.result.lock().unwrap_or_else(PoisonError::into_inner);
    match res.as_ref() {
        Some(Ok(rep)) => Some(FinishedOutcome::Ok(rep.frames)),
        Some(Err(e)) => Some(FinishedOutcome::Err(e.clone())),
        None => Some(FinishedOutcome::Ok(0)),
    }
}

/// Poll finished subtitle download / generation jobs and update user status cleanly.
fn poll_vod_chapters_job(app: &mut FilmcraftApp) {
    let Some(id) = app.ui.ai_tools.vod_chapters_job else { return };
    match check_job_finished(app, id) {
        None => app.ui.ai_tools.vod_chapters_job = None,
        Some(FinishedOutcome::Running) => {}
        Some(FinishedOutcome::Ok(_)) => {
            app.ui.ai_tools.vod_chapters_job = None;
            let count =
                app.session.active_sequence().map_or(0, |seq| seq.markers.iter().filter(|m| m.kind == filmcraft_engine::project::MarkerKind::Chapter).count());
            // the worker finished but nothing was attached (no chapters found, project replaced): say so
            let failed = count == 0;
            app.ui.status = if failed {
                tlf!("Stream VOD Chapterizer failed: {err}", err = "no chapters were created")
            } else {
                tlf!("Created {n} stream chapter(s)", n = count)
            };
            app.ui.ai_tools.push_toast(tl!("Stream VOD Chapterizer"), app.ui.status.clone(), failed);
        }
        Some(FinishedOutcome::Err(e)) => {
            app.ui.ai_tools.vod_chapters_job = None;
            app.ui.status = tlf!("Stream VOD Chapterizer failed: {err}", err = e);
            app.ui.ai_tools.push_toast(tl!("Stream VOD Chapterizer"), app.ui.status.clone(), true);
        }
    }
}

fn poll_silence_job(app: &mut FilmcraftApp) {
    let Some(id) = app.ui.ai_tools.silence_job else { return };
    match check_job_finished(app, id) {
        None => app.ui.ai_tools.silence_job = None,
        Some(FinishedOutcome::Running) => {}
        Some(FinishedOutcome::Ok(n)) => {
            app.ui.ai_tools.silence_job = None;
            app.ui.status = if n > 0 { tlf!("Removed {n} silent pause(s)", n = n) } else { tl!("No silent pauses detected").into() };
            app.ui.ai_tools.push_toast(tl!("Auto-Cut Silence"), app.ui.status.clone(), false);
        }
        Some(FinishedOutcome::Err(e)) => {
            app.ui.ai_tools.silence_job = None;
            app.ui.status = tlf!("Auto-Cut Silence failed: {err}", err = e);
            app.ui.ai_tools.push_toast(tl!("Auto-Cut Silence"), app.ui.status.clone(), true);
        }
    }
}

pub fn poll_jobs(app: &mut FilmcraftApp) {
    if let Some(id) = app.ui.ai_tools.subtitle_engine_download_job {
        match check_job_finished(app, id) {
            None => app.ui.ai_tools.subtitle_engine_download_job = None,
            Some(FinishedOutcome::Running) => {}
            Some(FinishedOutcome::Ok(_)) => {
                app.ui.ai_tools.subtitle_engine_download_job = None;
                app.ui.ai_tools.subtitle_engine_download_error = None;
                app.ui.status = tl!("AI Engine ready").into();
                app.ui.ai_tools.push_toast(tl!("AI Subtitles"), app.ui.status.clone(), false);
            }
            Some(FinishedOutcome::Err(e)) => {
                app.ui.ai_tools.subtitle_engine_download_job = None;
                app.ui.ai_tools.subtitle_engine_download_error = Some(e.clone());
                app.ui.status = tlf!("AI Engine download failed: {err}", err = e);
                app.ui.ai_tools.push_toast(tl!("AI Subtitles"), app.ui.status.clone(), true);
            }
        }
    }
    if let Some(id) = app.ui.ai_tools.subtitle_download_job {
        match check_job_finished(app, id) {
            None => app.ui.ai_tools.subtitle_download_job = None,
            Some(FinishedOutcome::Running) => {}
            Some(FinishedOutcome::Ok(_)) => {
                app.ui.ai_tools.subtitle_download_job = None;
                app.ui.status = tl!("Model ready offline").into();
                app.ui.ai_tools.push_toast(tl!("AI Subtitles"), app.ui.status.clone(), false);
            }
            Some(FinishedOutcome::Err(e)) => {
                app.ui.ai_tools.subtitle_download_job = None;
                app.ui.status = tlf!("Model download failed: {err}", err = e);
                app.ui.ai_tools.push_toast(tl!("AI Subtitles"), app.ui.status.clone(), true);
            }
        }
    }
    if let Some(id) = app.ui.ai_tools.subtitle_generate_job {
        match check_job_finished(app, id) {
            None => app.ui.ai_tools.subtitle_generate_job = None,
            Some(FinishedOutcome::Running) => {}
            Some(FinishedOutcome::Ok(n)) => {
                app.ui.ai_tools.subtitle_generate_job = None;
                app.ui.status = if n > 0 { tlf!("Generated {n} subtitles", n = n) } else { tl!("No speech detected in audio").into() };
                app.ui.ai_tools.push_toast(tl!("AI Subtitles"), app.ui.status.clone(), false);
            }
            Some(FinishedOutcome::Err(e)) => {
                app.ui.ai_tools.subtitle_generate_job = None;
                app.ui.status = tlf!("Subtitle generation failed: {err}", err = e);
                app.ui.ai_tools.push_toast(tl!("AI Subtitles"), app.ui.status.clone(), true);
            }
        }
    }
    if let Some(id) = app.ui.ai_tools.viral_clips_job {
        match check_job_finished(app, id) {
            None => app.ui.ai_tools.viral_clips_job = None,
            Some(FinishedOutcome::Running) => {}
            Some(FinishedOutcome::Ok(n)) => {
                app.ui.ai_tools.viral_clips_job = None;
                app.ui.status = if n > 0 { tlf!("Found {n} viral clips", n = n) } else { tl!("No speech detected in audio").into() };
                app.ui.ai_tools.push_toast(tl!("AI Viral Clip Finder"), app.ui.status.clone(), false);
            }
            Some(FinishedOutcome::Err(e)) => {
                app.ui.ai_tools.viral_clips_job = None;
                app.ui.status = tlf!("Viral Clip Finder failed: {err}", err = e);
                app.ui.ai_tools.push_toast(tl!("AI Viral Clip Finder"), app.ui.status.clone(), true);
            }
        }
    }
    if let Some(id) = app.ui.ai_tools.smart_triggers_job {
        match check_job_finished(app, id) {
            None => app.ui.ai_tools.smart_triggers_job = None,
            Some(FinishedOutcome::Running) => {}
            Some(FinishedOutcome::Ok(n)) => {
                app.ui.ai_tools.smart_triggers_job = None;
                let count =
                    app.session.smart_trigger_report.as_ref().filter(|r| Some(r.seq) == app.session.state.active_sequence).map_or(n, |r| r.applied as u64);
                app.ui.status = if count > 0 { tlf!("Applied {n} smart triggers", n = count) } else { tl!("No emphasis triggers detected in speech").into() };
                app.ui.ai_tools.push_toast(tl!("AI Smart Triggers"), app.ui.status.clone(), false);
            }
            Some(FinishedOutcome::Err(e)) => {
                app.ui.ai_tools.smart_triggers_job = None;
                app.ui.status = tlf!("Smart Triggers failed: {err}", err = e);
                app.ui.ai_tools.push_toast(tl!("AI Smart Triggers"), app.ui.status.clone(), true);
            }
        }
    }
    if let Some(id) = app.ui.ai_tools.audio_enhance_job {
        match check_job_finished(app, id) {
            None => app.ui.ai_tools.audio_enhance_job = None,
            Some(FinishedOutcome::Running) => {}
            Some(FinishedOutcome::Ok(n)) => {
                app.ui.ai_tools.audio_enhance_job = None;
                let count = app
                    .session
                    .audio_enhance_report
                    .as_ref()
                    .filter(|r| Some(r.seq) == app.session.state.active_sequence)
                    .map_or(n, |r| r.enhanced_clips as u64);
                app.ui.status = tlf!("Enhanced {n} audio clips", n = count);
                app.ui.ai_tools.push_toast(tl!("AI Audio Enhance"), app.ui.status.clone(), false);
            }
            Some(FinishedOutcome::Err(e)) => {
                app.ui.ai_tools.audio_enhance_job = None;
                app.ui.status = tlf!("Audio Enhance failed: {err}", err = e);
                app.ui.ai_tools.push_toast(tl!("AI Audio Enhance"), app.ui.status.clone(), true);
            }
        }
    }
    if let Some(id) = app.ui.ai_tools.auto_reframe_job {
        match check_job_finished(app, id) {
            None => app.ui.ai_tools.auto_reframe_job = None,
            Some(FinishedOutcome::Running) => {}
            Some(FinishedOutcome::Ok(n)) => {
                app.ui.ai_tools.auto_reframe_job = None;
                let rep = app.session.auto_reframe_report.as_ref().filter(|r| Some(r.seq) == app.session.state.active_sequence);
                let count = rep.map_or(n, |r| r.reframed_clips as u64);
                let kf = rep.map_or(1, |r| r.total_keyframes as u64);
                let asp = rep.map_or_else(|| app.ui.ai_tools.reframe_aspect.as_id(), |r| r.aspect.as_id());
                let split_fallback = rep.is_some_and(|r| r.split_screen && r.split_screen_clips == 0);
                app.ui.status = if split_fallback {
                    tl!("No webcam detected — fell back to single-frame 9:16 Auto-Reframe").into()
                } else {
                    tlf!("Reframed {n} clip(s) to {aspect} ({kf} keyframes)", n = count, aspect = asp, kf = kf)
                };
                app.ui.ai_tools.push_toast(tl!("AI Auto-Reframe"), app.ui.status.clone(), split_fallback);
            }
            Some(FinishedOutcome::Err(e)) => {
                app.ui.ai_tools.auto_reframe_job = None;
                app.ui.status = tlf!("Auto-Reframe failed: {err}", err = e);
                app.ui.ai_tools.push_toast(tl!("AI Auto-Reframe"), app.ui.status.clone(), true);
            }
        }
    }
    if let Some(id) = app.ui.ai_tools.bg_removal_job {
        match check_job_finished(app, id) {
            None => app.ui.ai_tools.bg_removal_job = None,
            Some(FinishedOutcome::Running) => {}
            Some(FinishedOutcome::Ok(n)) => {
                app.ui.ai_tools.bg_removal_job = None;
                let count =
                    app.session.bg_removal_report.as_ref().filter(|r| Some(r.seq) == app.session.state.active_sequence).map_or(n, |r| r.processed_clips as u64);
                app.ui.status = tlf!("Removed background on {n} clip(s)", n = count);
                app.ui.ai_tools.push_toast(tl!("AI Background Removal"), app.ui.status.clone(), false);
            }
            Some(FinishedOutcome::Err(e)) => {
                app.ui.ai_tools.bg_removal_job = None;
                app.ui.status = tlf!("Background Removal failed: {err}", err = e);
                app.ui.ai_tools.push_toast(tl!("AI Background Removal"), app.ui.status.clone(), true);
            }
        }
    }
    if let Some(id) = app.ui.ai_tools.bg_model_download_job {
        match check_job_finished(app, id) {
            None => app.ui.ai_tools.bg_model_download_job = None,
            Some(FinishedOutcome::Running) => {}
            Some(FinishedOutcome::Ok(_)) => {
                app.ui.ai_tools.bg_model_download_job = None;
                app.ui.ai_tools.bg_model_download_error = None;
                app.ui.status = tl!("AI matting model ready offline").into();
                app.ui.ai_tools.push_toast(tl!("AI Background Removal"), app.ui.status.clone(), false);
            }
            Some(FinishedOutcome::Err(e)) => {
                app.ui.ai_tools.bg_model_download_job = None;
                app.ui.ai_tools.bg_model_download_error = Some(e.clone());
                app.ui.status = tlf!("AI matting model download failed: {err}", err = e);
                app.ui.ai_tools.push_toast(tl!("AI Background Removal"), app.ui.status.clone(), true);
            }
        }
    }
    if let Some(id) = app.ui.ai_tools.ai_models_download_job {
        match check_job_finished(app, id) {
            None => app.ui.ai_tools.ai_models_download_job = None,
            Some(FinishedOutcome::Running) => {}
            Some(FinishedOutcome::Ok(_)) => {
                app.ui.ai_tools.ai_models_download_job = None;
                app.ui.ai_tools.ai_models_download_error = None;
                app.ui.status = tl!("ONNX Neural Model Ready").into();
                app.ui.ai_tools.push_toast(tl!("AI Models"), app.ui.status.clone(), false);
            }
            Some(FinishedOutcome::Err(e)) => {
                app.ui.ai_tools.ai_models_download_job = None;
                app.ui.ai_tools.ai_models_download_error = Some(e.clone());
                app.ui.status = tlf!("Model download failed: {err}", err = e);
                app.ui.ai_tools.push_toast(tl!("AI Models"), app.ui.status.clone(), true);
            }
        }
    }
    if let Some(id) = app.ui.ai_tools.all_in_one_job {
        match check_job_finished(app, id) {
            None => app.ui.ai_tools.all_in_one_job = None,
            Some(FinishedOutcome::Running) => {}
            Some(FinishedOutcome::Ok(_)) => {
                app.ui.ai_tools.all_in_one_job = None;
                app.ui.status = tl!("Orpheus All-In-One complete").into();
                app.ui.ai_tools.push_toast(tl!("Orpheus All-In-One"), app.ui.status.clone(), false);
            }
            Some(FinishedOutcome::Err(e)) => {
                app.ui.ai_tools.all_in_one_job = None;
                app.ui.status = tlf!("Orpheus All-In-One failed: {err}", err = e);
                app.ui.ai_tools.push_toast(tl!("Orpheus All-In-One"), app.ui.status.clone(), true);
            }
        }
    }
    poll_vod_chapters_job(app);
    if let Some(id) = app.ui.ai_tools.vod_batch_export_job {
        match check_job_finished(app, id) {
            None => app.ui.ai_tools.vod_batch_export_job = None,
            Some(FinishedOutcome::Running) => {}
            Some(FinishedOutcome::Ok(count)) => {
                app.ui.ai_tools.vod_batch_export_job = None;
                app.ui.status = format!("Batch exported {count} chapter file(s)");
                app.ui.ai_tools.push_toast(tl!("Batch Export Chapters"), app.ui.status.clone(), false);
            }
            Some(FinishedOutcome::Err(e)) => {
                app.ui.ai_tools.vod_batch_export_job = None;
                app.ui.status = format!("Batch export failed: {e}");
                app.ui.ai_tools.push_toast(tl!("Batch Export Chapters"), app.ui.status.clone(), true);
            }
        }
    }
    poll_silence_job(app);
    if !app.ui.ai_tools.has_active_mutation_job()
        && let Some(next) = app.ui.ai_tools.job_queue.pending.pop_front()
    {
        let ctx = egui::Context::default();
        let _ = crate::menus::invoke(app, &ctx, &next.id, next.params);
    }
}

/// Non-blocking bottom-right AI Toast & Queue Progress overlay.
pub fn show_toast_overlay(app: &mut FilmcraftApp, ctx: &egui::Context) {
    let running_job = app.ui.ai_tools.has_active_mutation_job()
        || app.ui.ai_tools.bg_model_download_job.is_some()
        || app.ui.ai_tools.ai_models_download_job.is_some()
        || app.ui.ai_tools.subtitle_engine_download_job.is_some()
        || app.ui.ai_tools.subtitle_download_job.is_some();
    let queued_count = app.ui.ai_tools.job_queue.pending.len();
    let now = ctx.input(|i| i.time);

    if let Some(ref mut toast) = app.ui.ai_tools.toast {
        let start = *toast.shown_at.get_or_insert(now);
        if now - start >= 4.5 {
            app.ui.ai_tools.toast = None;
        } else {
            ctx.request_repaint_after(std::time::Duration::from_millis(200));
        }
    }

    if !running_job && app.ui.ai_tools.toast.is_none() {
        return;
    }

    let mut dismiss = false;
    let toast_snapshot = app.ui.ai_tools.toast.clone();

    egui::Area::new(egui::Id::unique("orpheus-ai-toast-overlay"))
        .order(egui::Order::Foreground)
        .anchor(egui::Align2::RIGHT_BOTTOM, vec2(-it::SPACE_LG, -it::SPACE_LG - it::SPACE_MD))
        .show(ctx, |ui| {
            let border = if toast_snapshot.as_ref().is_some_and(|ts| ts.is_error) { it::DANGER } else { it::SUCCESS };
            egui::Frame::new()
                .fill(it::BG_CARD)
                .stroke(Stroke::new(1.0, border))
                .corner_radius(CornerRadius::same(it::RADIUS_CARD))
                .inner_margin(Margin::same(it::SPACE_MD as i8))
                .show(ui, |ui| {
                    ui.set_max_width(320.0);
                    if running_job {
                        ui.horizontal(|ui| {
                            ui.spinner();
                            let active_label = if app.ui.ai_tools.bg_removal_job.is_some() {
                                tl!("Removing background…")
                            } else if app.ui.ai_tools.bg_model_download_job.is_some() {
                                tl!("Downloading AI matting model…")
                            } else if app.ui.ai_tools.ai_models_download_job.is_some() {
                                tl!("Downloading AI models…")
                            } else if app.ui.ai_tools.audio_enhance_job.is_some() {
                                tl!("Enhancing audio…")
                            } else if app.ui.ai_tools.auto_reframe_job.is_some() {
                                tl!("Tracking subject for Auto-Reframe…")
                            } else if app.ui.ai_tools.smart_triggers_job.is_some() {
                                tl!("Analyzing speech for Smart Triggers…")
                            } else if app.ui.ai_tools.viral_clips_job.is_some() {
                                tl!("Analyzing viral clips…")
                            } else if app.ui.ai_tools.all_in_one_job.is_some() {
                                if let Some(wp) = filmcraft_engine::all_in_one::active_whisper_prompt(&app.session) {
                                    if wp.downloading { tl!("Downloading Whisper AI…") } else { tl!("Whisper AI model needed — choose Download or Skip") }
                                } else {
                                    tl!("Running Orpheus All-In-One…")
                                }
                            } else if app.ui.ai_tools.vod_chapters_job.is_some() {
                                tl!("Chapterizing stream VOD…")
                            } else if app.ui.ai_tools.silence_job.is_some() {
                                tl!("Scanning audio for silent pauses…")
                            } else if app.ui.ai_tools.subtitle_download_job.is_some() {
                                tl!("Downloading AI model…")
                            } else {
                                tl!("Generating AI subtitles…")
                            };
                            let msg = if queued_count > 0 { format!("{active_label} (+{queued_count})") } else { active_label.to_string() };
                            ui.label(egui::RichText::new(msg).font(it::font_value_semibold()).color(it::TEXT_PRIMARY));
                        });
                    }
                    if let Some(ts) = &toast_snapshot {
                        if running_job {
                            ui.add_space(it::SPACE_XS);
                        }
                        ui.horizontal(|ui| {
                            let badge_col = if ts.is_error { it::DANGER } else { it::SUCCESS };
                            let badge_sym = if ts.is_error { "!" } else { "✓" };
                            ui.label(egui::RichText::new(badge_sym).font(it::font_section_title()).color(badge_col));
                            ui.vertical(|ui| {
                                ui.label(egui::RichText::new(&ts.title).font(it::font_value_semibold()).color(it::TEXT_PRIMARY));
                                ui.label(egui::RichText::new(&ts.summary).font(it::font_caption()).color(it::TEXT_MUTED));
                                if ts.show_support {
                                    ui.add_space(it::SPACE_XS);
                                    if it::ghost_button_sized(ui, &mut app.auto, "ai.toast.support", tl!("Support"), None, None, 24.0, true) {
                                        crate::header::open_donate_popover(ui.ctx());
                                        dismiss = true;
                                    }
                                }
                            });
                            if it::ghost_button_sized(ui, &mut app.auto, "ai.toast.dismiss", "×", None, Some(24.0), 24.0, true) {
                                dismiss = true;
                            }
                        });
                    }
                });
        });

    if dismiss {
        app.ui.ai_tools.toast = None;
    }
}

pub fn show(app: &mut FilmcraftApp, ui: &mut egui::Ui, rect: Rect) {
    ui.painter().rect_filled(rect, CornerRadius::ZERO, it::BG_PANEL);
    if rect.width() < 80.0 || rect.height() < 80.0 {
        return;
    }

    let inner = rect.shrink2(vec2(it::SPACE_MD, it::SPACE_SM));
    let mut child = ui.new_child(egui::UiBuilder::new().max_rect(inner).layout(egui::Layout::top_down(egui::Align::Min)));
    child.set_clip_rect(inner);

    let refresh_status = app.ui.ai_tools.subtitle_download_job.is_none() && app.ui.ai_tools.subtitle_engine_download_job.is_none();
    let status = cached_subtitle_status(ui.ctx(), !refresh_status);

    let tabs = [
        TabItem { value: AiToolsTab::AllInOne, auto_id: "ai.tab.allInOne", label: tl!("All-In-One (BETA)") },
        TabItem { value: AiToolsTab::AudioText, auto_id: "ai.tab.audioText", label: tl!("Audio & Text") },
        TabItem { value: AiToolsTab::VideoVisuals, auto_id: "ai.tab.videoVisuals", label: tl!("Video & Visuals") },
    ];
    it::tab_bar(&mut child, &mut app.auto, &mut app.ui.ai_tools.active_tab, &tabs);
    child.add_space(it::SPACE_MD);

    let scroll_w = (inner.width() - it::SPACE_SM).max(160.0);
    let scroll_h = child.available_height().max(120.0);
    egui::ScrollArea::vertical().auto_shrink([false, false]).id_salt("ai-tools-scroll").show(&mut child, |ui| {
        ui.set_min_width(scroll_w);
        ui.set_max_width(scroll_w);
        ui.spacing_mut().item_spacing = vec2(it::SPACE_SM, 0.0);
        match app.ui.ai_tools.active_tab {
            AiToolsTab::AllInOne => {
                draw_all_in_one_tab(app, ui, scroll_h);
            }
            AiToolsTab::AudioText => {
                draw_subtitles_card(app, ui, &status);
                draw_auto_cut_card(app, ui, &status);
                draw_viral_clips_card(app, ui, &status);
                draw_audio_enhance_card(app, ui, &status);
            }
            AiToolsTab::VideoVisuals => {
                draw_auto_reframe_card(app, ui, &status);
                draw_vod_chapters_card(app, ui, &status);
                draw_smart_triggers_card(app, ui, &status);
                draw_bg_removal_card(app, ui, &status);
            }
        }
    });
}

fn draw_card(app: &mut FilmcraftApp, ui: &mut egui::Ui, spec: &SectionCardSpec<'_>, body: impl FnOnce(&mut FilmcraftApp, &mut egui::Ui, f32)) {
    let help_r = it::section_card(ui, spec, |ui, inner_w| body(app, ui, inner_w));
    app.auto.add(spec.help_id, help_r, spec.help_tooltip);
}

fn hardware_tag_short(weight: AiFeatureWeight, status: &SubtitleStatus) -> (&'static str, bool) {
    use filmcraft_engine::ai_models::{ResolvedExecutionProvider, active_execution_mode, assess_machine_specs, detect_system_ram_mb};
    if weight == AiFeatureWeight::Lightweight {
        return ("CPU", false);
    }
    let mode = active_execution_mode();
    let specs = assess_machine_specs(mode, status.gpu.as_ref(), detect_system_ram_mb(), status.cpu_cores);
    let gpu = match weight {
        AiFeatureWeight::HeavyVisual => specs.resolved_provider == ResolvedExecutionProvider::DirectML,
        AiFeatureWeight::NeuralSpeech => {
            specs.resolved_provider == ResolvedExecutionProvider::DirectML
                || (status.vulkan_dll_found && mode != filmcraft_engine::ai_models::AiExecutionMode::Cpu)
        }
        AiFeatureWeight::Lightweight => false,
    };
    if gpu && specs.dedicated_vram_mb >= 4096 { ("GPU", true) } else { ("CPU", false) }
}

struct OnnxGateSpec<'a> {
    id_prefix: &'a str,
    model_name: &'a str,
    size_label: &'a str,
    download_arg: &'a str,
    kinds: &'a [filmcraft_engine::ai_models::AiModelKind],
}

fn draw_onnx_model_gate_card(app: &mut FilmcraftApp, ui: &mut egui::Ui, status: &SubtitleStatus, spec: &OnnxGateSpec<'_>) -> bool {
    use filmcraft_engine::ai_models::{
        ResolvedExecutionProvider, active_execution_mode, assess_machine_specs, detect_model, detect_system_ram_mb,
    };
    use filmcraft_engine::subtitles::host_cpu_cores;

    let installed = spec.kinds.iter().all(|&k| detect_model(k, None).is_some());
    let ram_mb = detect_system_ram_mb();
    let specs = assess_machine_specs(active_execution_mode(), status.gpu.as_ref(), ram_mb, host_cpu_cores());
    let hw_tip = match (&specs.gpu_name, specs.resolved_provider) {
        (Some(g), ResolvedExecutionProvider::DirectML) => format!("{} · {g} ({:.0} GB VRAM)", spec.model_name, specs.dedicated_vram_mb as f64 / 1024.0),
        _ => format!("{} · {} CPU threads", spec.model_name, specs.cpu_cores),
    };

    if installed {
        let txt = format!("{} · Ready ({})", spec.model_name, spec.size_label);
        let manage_id = format!("{}.manageSettings", spec.id_prefix);
        if it::status_row(
            ui,
            &mut app.auto,
            None,
            true,
            &txt,
            Some(&hw_tip),
            Some((&manage_id, tl!("Settings"), Some(tl!("Manage AI models in Settings")))),
        ) {
            let _ = crate::panels::settings::open(app, "aiModels");
        }
    } else if let Some(prog) = active_job_progress(app, app.ui.ai_tools.ai_models_download_job) {
        let shown = nonblocking_progress_status(&prog, tl!("Downloading…"));
        let cancel_id = format!("{}.cancelModel", spec.id_prefix);
        it::job_progress_bar(ui, &mut app.auto, prog.fraction(), &shown, &prog, &cancel_id, tl!("Cancel"));
    } else {
        let dl_label = format!("Download ({})", spec.size_label);
        let dl_id = format!("{}.downloadModel", spec.id_prefix);
        let status_txt = format!("{} not installed", spec.model_name);
        if it::status_row(ui, &mut app.auto, None, false, &status_txt, Some(&hw_tip), Some((&dl_id, &dl_label, Some(&hw_tip)))) {
            let ctx = ui.ctx().clone();
            let _ = crate::menus::invoke(app, &ctx, "ai.downloadModel", json!({ "model": spec.download_arg }));
        }
    }

    if !installed && let Some(ref err) = app.ui.ai_tools.ai_models_download_error {
        ui.add(egui::Label::new(egui::RichText::new(format!("Download failed: {err}")).font(it::font_caption()).color(it::DANGER)).wrap());
    }

    installed
}

fn viral_duration_label(p: ViralDurationPreset) -> &'static str {
    match p {
        ViralDurationPreset::Short15To30 => tl!("15–30s"),
        ViralDurationPreset::Medium30To60 => tl!("30–60s"),
        ViralDurationPreset::Long60To90 => tl!("60–90s"),
    }
}

fn viral_score_colors(score: u8) -> (Color32, Color32) {
    if score >= 80 {
        (it::SUCCESS, it::SUCCESS_TINT)
    } else if score >= 60 {
        (it::WARNING, it::WARNING_TINT)
    } else {
        (it::ACCENT_HOVER, it::ACCENT_TINT)
    }
}

fn draw_viral_clip_item(app: &mut FilmcraftApp, ui: &mut egui::Ui, clip: &ViralClip, preset: ViralDurationPreset, card_inner_w: f32) {
    let item_inner_w = (card_inner_w - it::SPACE_MD * 2.0).max(80.0);

    egui::Frame::new()
        .fill(it::BG_CONTROL_ACTIVE)
        .stroke(Stroke::new(1.0, it::BORDER))
        .corner_radius(CornerRadius::same(it::RADIUS_CONTROL))
        .inner_margin(Margin::same(it::SPACE_SM as i8))
        .show(ui, |ui| {
            ui.set_min_width(item_inner_w);
            ui.set_max_width(item_inner_w);
            ui.spacing_mut().item_spacing = vec2(it::SPACE_SM, it::SPACE_XS);

            let dur_sec = ((clip.duration_ms as f64) / 1000.0).round().max(1.0) as u64;
            let tc_text = format!("{} · {}s", clip.start_timecode, dur_sec);
            let tc_tip = format!("{} – {}", clip.start_timecode, clip.end_timecode);
            let badge_text = format!("#{} · {}", clip.rank, tlf!("Score {score}/100", score = clip.score));
            let (badge_fg, badge_fill) = viral_score_colors(clip.score);

            ui.horizontal(|ui| {
                let max_badge_w = (item_inner_w * 0.55).max(60.0);
                let g = it::layout_truncated(ui.painter(), &badge_text, it::font_caption(), badge_fg, (max_badge_w - it::SPACE_MD).max(16.0));
                let pill_w = (g.size().x + it::SPACE_MD).min(max_badge_w);
                let (pill_r, _) = ui.allocate_exact_size(vec2(pill_w, it::CHIP_H), Sense::hover());
                ui.painter().rect_filled(pill_r, CornerRadius::same(it::RADIUS_PILL), badge_fill);
                ui.painter().galley(pos2(pill_r.min.x + it::SPACE_SM - 2.0, pill_r.center().y - g.size().y * 0.5), g, badge_fg);

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.add(egui::Label::new(egui::RichText::new(&tc_text).font(it::font_tabular()).color(it::ACCENT_HOVER)).truncate()).on_hover_text(tc_tip);
                });
            });

            let hook_resp = ui
                .add(egui::Label::new(egui::RichText::new(&clip.title).font(it::font_value_semibold()).color(it::TEXT_PRIMARY)).wrap().sense(Sense::click()))
                .on_hover_cursor(egui::CursorIcon::PointingHand)
                .on_hover_text(tl!("Jump to clip start and add timeline In/Out range marker"));
            app.auto.add(&format!("ai.viralClips.clip.{}", clip.rank), hook_resp.rect, &clip.title);

            let payload = json!({
                "rank": clip.rank,
                "preset": preset.as_id(),
                "start": clip.start.0,
                "end": clip.end.0,
                "score": clip.score,
                "title": clip.title,
            });
            if hook_resp.clicked() {
                let ctx = ui.ctx().clone();
                let _ = crate::menus::invoke(app, &ctx, "ai.jumpToViralClip", payload.clone());
            }

            let half_w = ((item_inner_w - it::SPACE_SM) * 0.5).max(48.0);
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = it::SPACE_SM;
                let jump_id = format!("ai.viralClips.jump.{}", clip.rank);
                if it::ghost_button_sized(
                    ui,
                    &mut app.auto,
                    &jump_id,
                    tl!("Jump / Mark"),
                    Some(tl!("Jump to clip start and add timeline In/Out range marker")),
                    Some(half_w),
                    it::CONTROL_H,
                    true,
                ) {
                    let ctx = ui.ctx().clone();
                    let _ = crate::menus::invoke(app, &ctx, "ai.jumpToViralClip", payload.clone());
                }

                let extract_id = format!("ai.viralClips.extract.{}", clip.rank);
                let (r, resp) = ui.allocate_exact_size(vec2(half_w, it::CONTROL_H), Sense::click());
                let resp = resp.on_hover_text(tl!("Create trimmed sequence copy for this clip"));
                app.auto.add(&extract_id, r, tl!("Extract Clip"));
                let fill = if resp.is_pointer_button_down_on() {
                    it::ACCENT_ACTIVE
                } else if resp.hovered() {
                    it::ACCENT_HOVER
                } else {
                    it::ACCENT
                };
                ui.painter().rect_filled(r, CornerRadius::same(it::RADIUS_CONTROL), fill);
                let g = it::layout_truncated(ui.painter(), tl!("Extract Clip"), it::font_caption(), Color32::WHITE, (r.width() - it::SPACE_SM).max(16.0));
                ui.painter().galley(pos2(r.center().x - g.size().x * 0.5, r.center().y - g.size().y * 0.5), g, Color32::WHITE);
                if resp.clicked() {
                    let ctx = ui.ctx().clone();
                    let _ = crate::menus::invoke(app, &ctx, "ai.extractViralClip", payload);
                }
            });
        });
}

fn draw_viral_clips_card(app: &mut FilmcraftApp, ui: &mut egui::Ui, status: &SubtitleStatus) {
    let preset = app.ui.ai_tools.viral_duration;
    let has_seq = app.session.active_sequence().is_some();
    let has_subtitles = app.session.active_sequence().is_some_and(|q| viral_clips::sequence_has_subtitles(&app.session.project, q));
    let cached = viral_clips::latest_cached_clips(&app.session, preset).map(<[ViralClip]>::to_vec);
    let badge = hardware_tag_short(AiFeatureWeight::Lightweight, status);

    let spec = SectionCardSpec {
        id: "viralClips",
        title: tl!("AI Viral Clip Finder"),
        badge: Some(badge),
        help_id: "ai.help.viralClips",
        help_tooltip: tl!("Scores spoken highlights to find short-form hooks you can jump to or extract. Needs a sequence with spoken audio or subtitles."),
        collapsible: true,
        default_open: true,
    };

    draw_card(app, ui, &spec, |app, ui, inner_w| {
        let (summary, is_ready_status) = if let Some(ref clips) = cached {
            if clips.is_empty() {
                (tl!("No speech detected in audio").to_string(), false)
            } else {
                (tlf!("Found {n} viral clips", n = clips.len()), true)
            }
        } else if !has_seq {
            (tl!("Open a sequence first").to_string(), false)
        } else if !has_subtitles {
            (tl!("No subtitles yet — click to transcribe and find clips").to_string(), false)
        } else {
            (tl!("Subtitles ready — scan for top short-form hooks").to_string(), true)
        };
        it::status_row(ui, &mut app.auto, Some("ai.viralClips.status"), is_ready_status, &summary, None, None);

        let preset_choices = [
            (ViralDurationPreset::Short15To30, viral_duration_label(ViralDurationPreset::Short15To30)),
            (ViralDurationPreset::Medium30To60, viral_duration_label(ViralDurationPreset::Medium30To60)),
            (ViralDurationPreset::Long60To90, viral_duration_label(ViralDurationPreset::Long60To90)),
        ];
        it::combo_row(ui, &mut app.auto, "ai-viral-duration", "ai.viralClips.duration", tl!("Target Length"), &preset_choices, &mut app.ui.ai_tools.viral_duration);

        let yamnet_ready = draw_onnx_model_gate_card(
            app,
            ui,
            status,
            &OnnxGateSpec {
                id_prefix: "ai.viralClips",
                model_name: "YAMNet Audio Events",
                size_label: "~14 MB",
                download_arg: "yamnet",
                kinds: &[filmcraft_engine::ai_models::AiModelKind::Yamnet],
            },
        );

        if let Some(prog) = active_job_progress(app, app.ui.ai_tools.viral_clips_job) {
            let shown = nonblocking_progress_status(&prog, tl!("Scoring viral highlights…"));
            it::job_progress_bar(ui, &mut app.auto, prog.fraction(), &shown, &prog, "ai.viralClips.cancel", tl!("Cancel"));
            return;
        }

        let model_installed = status.models.iter().find(|m| m.id == app.ui.ai_tools.subtitle_model).is_some_and(|m| m.installed);
        let ready = yamnet_ready && has_seq && (has_subtitles || (status.cli_found && model_installed));
        let tip = if !yamnet_ready {
            Some(tl!("Download required model first"))
        } else if !has_seq {
            Some(tl!("Open a sequence first"))
        } else if !has_subtitles && !status.cli_found {
            Some(tl!("Install the Orpheus AI engine first"))
        } else if !has_subtitles && !model_installed {
            Some(tl!("Download the selected AI model first"))
        } else {
            None
        };
        let btn_label = if has_subtitles { tl!("Find Viral Clips") } else { tl!("Analyze & Find Clips") };
        ui.add_space(it::SPACE_XS);
        if it::primary_button(ui, &mut app.auto, "ai.viralClips.find", Icon::Sparkle, btn_label, ready, tip) {
            let ctx = ui.ctx().clone();
            let _ = crate::menus::invoke(app, &ctx, "ai.findViralClips", json!({ "preset": app.ui.ai_tools.viral_duration.as_id(), "force": true }));
        }

        if let Some(ref clips) = cached
            && !clips.is_empty()
        {
            ui.add_space(it::SPACE_XS);
            for clip in clips {
                draw_viral_clip_item(app, ui, clip, app.ui.ai_tools.viral_duration, inner_w);
            }
        }
    });
}

fn enhance_strength_label(s: NoiseReductionStrength) -> &'static str {
    match s {
        NoiseReductionStrength::Light => crate::i18n::tr_ctx("audioEnhance", "Light"),
        NoiseReductionStrength::Balanced => tl!("Balanced"),
        NoiseReductionStrength::StudioStrong => tl!("Studio Strong"),
    }
}

fn draw_audio_enhance_card(app: &mut FilmcraftApp, ui: &mut egui::Ui, status: &SubtitleStatus) {
    let active_seq = app.session.state.active_sequence;
    let has_seq = app.session.active_sequence().is_some();
    let has_unlocked_audio = app.session.active_sequence().is_some_and(|q| q.audio_tracks.iter().any(|tr| !tr.locked && !tr.items.is_empty()));
    let report = app.session.audio_enhance_report.as_ref().filter(|r| Some(r.seq) == active_seq).cloned();
    let badge = hardware_tag_short(AiFeatureWeight::Lightweight, status);

    let spec = SectionCardSpec {
        id: "audioEnhance",
        title: tl!("AI Audio Enhance"),
        badge: Some(badge),
        help_id: "ai.help.audioEnhance",
        help_tooltip: tl!("Reduces background noise, clarifies vocals, and balances loudness to -14 LUFS. Needs unlocked audio clips on the timeline."),
        collapsible: true,
        default_open: true,
    };

    draw_card(app, ui, &spec, |app, ui, _inner_w| {
        let (summary, is_ready_status) = if let Some(ref rep) = report {
            (tlf!("Enhanced {n} audio clips", n = rep.enhanced_clips), true)
        } else if !has_seq {
            (tl!("Open a sequence first").to_string(), false)
        } else if !has_unlocked_audio {
            (tl!("No audio clips found on unlocked tracks").to_string(), false)
        } else {
            (tl!("Ready — enhances selected clips or unlocked audio").to_string(), true)
        };
        it::status_row(ui, &mut app.auto, Some("ai.audioEnhance.status"), is_ready_status, &summary, None, None);

        let strength_choices = [
            (NoiseReductionStrength::Light, enhance_strength_label(NoiseReductionStrength::Light)),
            (NoiseReductionStrength::Balanced, enhance_strength_label(NoiseReductionStrength::Balanced)),
            (NoiseReductionStrength::StudioStrong, enhance_strength_label(NoiseReductionStrength::StudioStrong)),
        ];
        it::combo_row(
            ui,
            &mut app.auto,
            "ai-audio-enhance-strength",
            "ai.audioEnhance.strength",
            tl!("Noise Reduction"),
            &strength_choices,
            &mut app.ui.ai_tools.enhance_strength,
        );

        it::checkbox(
            ui,
            &mut app.auto,
            "ai.audioEnhance.voiceClarity",
            &mut app.ui.ai_tools.enhance_voice_clarity,
            tl!("Voice Clarity EQ"),
            Some(tl!("Boost vocal presence (3 kHz), warmth, and soften harsh sibilance")),
        );
        it::checkbox(
            ui,
            &mut app.auto,
            "ai.audioEnhance.autoLevel",
            &mut app.ui.ai_tools.enhance_auto_level,
            tl!("Auto-Level (-14 LUFS)"),
            Some(tl!("Apply smooth vocal compression and normalize loudness to -14 LUFS without clipping")),
        );

        let _speech_onnx_ready = draw_onnx_model_gate_card(
            app,
            ui,
            status,
            &OnnxGateSpec {
                id_prefix: "ai.audioEnhance",
                model_name: "RNNoise Speech Denoise",
                size_label: "~2 MB",
                download_arg: "speech_denoise",
                kinds: &[filmcraft_engine::ai_models::AiModelKind::SpeechDenoise],
            },
        );

        if let Some(prog) = active_job_progress(app, app.ui.ai_tools.audio_enhance_job) {
            let shown = nonblocking_progress_status(&prog, tl!("Enhancing audio…"));
            it::job_progress_bar(ui, &mut app.auto, prog.fraction(), &shown, &prog, "ai.audioEnhance.cancel", tl!("Cancel"));
            return;
        }

        let ready = has_seq && has_unlocked_audio;
        let tip = if !has_seq {
            Some(tl!("Open a sequence first"))
        } else if !has_unlocked_audio {
            Some(tl!("No audio clips found on unlocked tracks"))
        } else {
            None
        };
        ui.add_space(it::SPACE_XS);
        if it::primary_button(ui, &mut app.auto, "ai.audioEnhance.apply", Icon::Mic, tl!("Enhance Audio"), ready, tip) {
            let ctx = ui.ctx().clone();
            let _ = crate::menus::invoke(
                app,
                &ctx,
                "ai.enhanceAudio",
                json!({
                    "strength": app.ui.ai_tools.enhance_strength.as_id(),
                    "voiceClarity": app.ui.ai_tools.enhance_voice_clarity,
                    "autoLevel": app.ui.ai_tools.enhance_auto_level,
                }),
            );
        }
    });
}

fn reframe_aspect_label(a: ReframeAspect) -> &'static str {
    match a {
        ReframeAspect::Vertical9x16 => tl!("9:16 Vertical"),
        ReframeAspect::Portrait4x5 => tl!("4:5 Portrait"),
        ReframeAspect::Square1x1 => tl!("1:1 Square"),
    }
}

fn reframe_mode_label(m: ReframeMode) -> &'static str {
    match m {
        ReframeMode::SmartGameplayCenter => tl!("Smart Gameplay / Center"),
        ReframeMode::SpeakerFaceFollow => tl!("Speaker / Face Follow"),
        ReframeMode::StreamSplitCamTopGameBottom => tl!("Stream Split (Cam Top + Game Bottom)"),
    }
}

fn reframe_smoothing_label(s: ReframeSmoothing) -> &'static str {
    match s {
        ReframeSmoothing::Locked => tl!("Locked"),
        ReframeSmoothing::SmoothPan => tl!("Smooth Pan"),
        ReframeSmoothing::DynamicFollow => tl!("Dynamic Follow"),
    }
}

fn draw_auto_reframe_card(app: &mut FilmcraftApp, ui: &mut egui::Ui, status: &SubtitleStatus) {
    let active_seq = app.session.state.active_sequence;
    let has_seq = app.session.active_sequence().is_some();
    let has_unlocked_video = app.session.active_sequence().is_some_and(|q| q.video_tracks.iter().any(|tr| !tr.locked && tr.items.iter().any(|it| it.enabled)));
    let report = app.session.auto_reframe_report.as_ref().filter(|r| Some(r.seq) == active_seq).cloned();
    let badge = hardware_tag_short(AiFeatureWeight::HeavyVisual, status);

    let spec = SectionCardSpec {
        id: "autoReframe",
        title: tl!("AI Auto-Reframe (16:9 -> 9:16)"),
        badge: Some(badge),
        help_id: "ai.help.autoReframe",
        help_tooltip: tl!("Tracks the main subject and reframes widescreen video for vertical or square formats. Needs unlocked video clips on the timeline."),
        collapsible: true,
        default_open: true,
    };

    draw_card(app, ui, &spec, |app, ui, _inner_w| {
        let (summary, is_ready_status) = if let Some(ref rep) = report {
            (
                tlf!("Reframed {n} clip(s) to {aspect} ({kf} keyframes)", n = rep.reframed_clips, aspect = rep.aspect.as_id(), kf = rep.total_keyframes),
                true,
            )
        } else if !has_seq {
            (tl!("Open a sequence first").to_string(), false)
        } else if !has_unlocked_video {
            (tl!("No video clips found on unlocked tracks").to_string(), false)
        } else {
            (tl!("Ready — tracks subjects and reframes selected or V1 clips").to_string(), true)
        };
        it::status_row(ui, &mut app.auto, Some("ai.autoReframe.status"), is_ready_status, &summary, None, None);

        let mode_choices = [
            (ReframeMode::SmartGameplayCenter, reframe_mode_label(ReframeMode::SmartGameplayCenter)),
            (ReframeMode::SpeakerFaceFollow, reframe_mode_label(ReframeMode::SpeakerFaceFollow)),
            (ReframeMode::StreamSplitCamTopGameBottom, reframe_mode_label(ReframeMode::StreamSplitCamTopGameBottom)),
        ];
        it::combo_row(ui, &mut app.auto, "ai-auto-reframe-mode", "ai.autoReframe.mode", tl!("Reframe Mode"), &mode_choices, &mut app.ui.ai_tools.reframe_mode);
        if app.ui.ai_tools.reframe_mode == ReframeMode::StreamSplitCamTopGameBottom {
            app.ui.ai_tools.reframe_split_screen = true;
            app.ui.ai_tools.reframe_facecam_placement = FacecamPlacement::Top;
        }

        let aspect_choices = [
            (ReframeAspect::Vertical9x16, reframe_aspect_label(ReframeAspect::Vertical9x16)),
            (ReframeAspect::Portrait4x5, reframe_aspect_label(ReframeAspect::Portrait4x5)),
            (ReframeAspect::Square1x1, reframe_aspect_label(ReframeAspect::Square1x1)),
        ];
        it::combo_row(
            ui,
            &mut app.auto,
            "ai-auto-reframe-aspect",
            "ai.autoReframe.aspect",
            tl!("Target Format"),
            &aspect_choices,
            &mut app.ui.ai_tools.reframe_aspect,
        );

        let smoothing_choices = [
            (ReframeSmoothing::Locked, reframe_smoothing_label(ReframeSmoothing::Locked)),
            (ReframeSmoothing::SmoothPan, reframe_smoothing_label(ReframeSmoothing::SmoothPan)),
            (ReframeSmoothing::DynamicFollow, reframe_smoothing_label(ReframeSmoothing::DynamicFollow)),
        ];
        it::combo_row(
            ui,
            &mut app.auto,
            "ai-auto-reframe-smoothing",
            "ai.autoReframe.smoothing",
            tl!("Tracking Motion"),
            &smoothing_choices,
            &mut app.ui.ai_tools.reframe_smoothing,
        );

        it::checkbox(
            ui,
            &mut app.auto,
            "ai.autoReframe.resizeSequence",
            &mut app.ui.ai_tools.reframe_resize_sequence,
            tl!("Resize Sequence to Vertical (9:16)"),
            Some(tl!("Automatically set the sequence canvas resolution to match the selected vertical or portrait aspect ratio")),
        );

        let is_stream_split = app.ui.ai_tools.reframe_mode == ReframeMode::StreamSplitCamTopGameBottom;
        app.ui.ai_tools.reframe_split_screen = is_stream_split;
        if is_stream_split {
            let fc_choices = [
                (FacecamRegion::Auto, tl!("Auto-Detect")),
                (FacecamRegion::LeftMiddle, tl!("Left-Middle")),
                (FacecamRegion::BottomLeft, tl!("Bottom-Left")),
                (FacecamRegion::BottomRight, tl!("Bottom-Right")),
                (FacecamRegion::TopLeft, tl!("Top-Left")),
                (FacecamRegion::TopRight, tl!("Top-Right")),
                (FacecamRegion::RightMiddle, tl!("Right-Middle")),
            ];
            it::combo_row(
                ui,
                &mut app.auto,
                "ai-auto-reframe-facecam",
                "ai.autoReframe.facecam",
                tl!("FaceCam Position"),
                &fc_choices,
                &mut app.ui.ai_tools.reframe_facecam_region,
            );
        }

        let yolo_ready = draw_onnx_model_gate_card(
            app,
            ui,
            status,
            &OnnxGateSpec {
                id_prefix: "ai.autoReframe",
                model_name: "YOLO11n Subject Tracker",
                size_label: "~6 MB",
                download_arg: "yolo11n",
                kinds: &[filmcraft_engine::ai_models::AiModelKind::Yolo11n],
            },
        );
        if let Some(prog) = active_job_progress(app, app.ui.ai_tools.auto_reframe_job) {
            let shown = nonblocking_progress_status(&prog, tl!("Tracking subject for Auto-Reframe…"));
            it::job_progress_bar(ui, &mut app.auto, prog.fraction(), &shown, &prog, "ai.autoReframe.cancel", tl!("Cancel"));
            return;
        }

        let ready = yolo_ready && has_seq && has_unlocked_video;
        let tip = if !yolo_ready {
            Some(tl!("Download required model first"))
        } else if !has_seq {
            Some(tl!("Open a sequence first"))
        } else if !has_unlocked_video {
            Some(tl!("No video clips found on unlocked tracks"))
        } else {
            None
        };
        ui.add_space(it::SPACE_XS);
        if it::primary_button(ui, &mut app.auto, "ai.autoReframe.apply", Icon::Sequence, tl!("Auto-Reframe"), ready, tip) {
            let ctx = ui.ctx().clone();
            let is_split = app.ui.ai_tools.reframe_split_screen || app.ui.ai_tools.reframe_mode == ReframeMode::StreamSplitCamTopGameBottom;
            let placement = if app.ui.ai_tools.reframe_mode == ReframeMode::StreamSplitCamTopGameBottom {
                FacecamPlacement::Top
            } else {
                app.ui.ai_tools.reframe_facecam_placement
            };
            let _ = crate::menus::invoke(
                app,
                &ctx,
                "ai.autoReframe",
                json!({
                    "aspect": app.ui.ai_tools.reframe_aspect.as_id(),
                    "smoothing": app.ui.ai_tools.reframe_smoothing.as_id(),
                    "mode": app.ui.ai_tools.reframe_mode.as_id(),
                    "resizeSequence": app.ui.ai_tools.reframe_resize_sequence,
                    "splitScreen": is_split,
                    "facecamPlacement": placement.as_id(),
                    "facecamRegion": app.ui.ai_tools.reframe_facecam_region.as_id(),
                }),
            );
        }
    });
}

fn bg_softness_label(s: BgEdgeSoftness) -> &'static str {
    match s {
        BgEdgeSoftness::Crisp => tl!("Crisp"),
        BgEdgeSoftness::Natural => tl!("Natural"),
        BgEdgeSoftness::Soft => tl!("Soft"),
    }
}

fn bg_mode_label(m: BgRemovalMode) -> &'static str {
    match m {
        BgRemovalMode::TransparentAlpha => tl!("Transparent Alpha"),
        BgRemovalMode::CustomMedia => tl!("Custom Image / Video…"),
        BgRemovalMode::SolidColor => tl!("Solid Color"),
        BgRemovalMode::BlurBackground => tl!("Blur Original"),
    }
}

fn draw_bg_removal_card(app: &mut FilmcraftApp, ui: &mut egui::Ui, status: &SubtitleStatus) {
    let active_seq = app.session.state.active_sequence;
    let has_seq = app.session.active_sequence().is_some();
    let has_unlocked_video = app.session.active_sequence().is_some_and(|q| q.video_tracks.iter().any(|tr| !tr.locked && tr.items.iter().any(|it| it.enabled)));
    let report = app.session.bg_removal_report.as_ref().filter(|r| Some(r.seq) == active_seq).cloned();
    let badge = hardware_tag_short(AiFeatureWeight::HeavyVisual, status);

    let spec = SectionCardSpec {
        id: "bgRemoval",
        title: tl!("AI Background Removal"),
        badge: Some(badge),
        help_id: "ai.help.bgRemoval",
        help_tooltip: tl!("Separates the foreground subject to make the background transparent, blurred, or solid. Needs unlocked video clips on the timeline."),
        collapsible: true,
        default_open: true,
    };

    draw_card(app, ui, &spec, |app, ui, _inner_w| {
        let (summary, is_ready_status) = if let Some(ref rep) = report {
            if rep.used_onnx {
                let provider =
                    filmcraft_engine::ai_models::resolve_execution_provider(filmcraft_engine::ai_models::active_execution_mode(), status.gpu.as_ref());
                (format!("ONNX Neural Matting ({}) — {} clip(s)", provider.short_label(), rep.processed_clips), true)
            } else {
                (format!("Heuristic Fallback ({} clip(s)) — Download model in Settings", rep.processed_clips), false)
            }
        } else if !has_seq {
            (tl!("Open a sequence first").to_string(), false)
        } else if !has_unlocked_video {
            (tl!("No video clips found on unlocked tracks").to_string(), false)
        } else {
            (tl!("Ready — isolates foreground on selected or V1 clips").to_string(), true)
        };
        it::status_row(ui, &mut app.auto, Some("ai.bgRemoval.status"), is_ready_status, &summary, None, None);

        let soft_choices = [
            (BgEdgeSoftness::Crisp, bg_softness_label(BgEdgeSoftness::Crisp)),
            (BgEdgeSoftness::Natural, bg_softness_label(BgEdgeSoftness::Natural)),
            (BgEdgeSoftness::Soft, bg_softness_label(BgEdgeSoftness::Soft)),
        ];
        it::combo_row(ui, &mut app.auto, "ai-bg-softness", "ai.bgRemoval.softness", tl!("Edge Softness"), &soft_choices, &mut app.ui.ai_tools.bg_softness);

        let mode_choices = [
            (BgRemovalMode::TransparentAlpha, bg_mode_label(BgRemovalMode::TransparentAlpha)),
            (BgRemovalMode::CustomMedia, bg_mode_label(BgRemovalMode::CustomMedia)),
            (BgRemovalMode::SolidColor, bg_mode_label(BgRemovalMode::SolidColor)),
            (BgRemovalMode::BlurBackground, bg_mode_label(BgRemovalMode::BlurBackground)),
        ];
        it::combo_row(ui, &mut app.auto, "ai-bg-mode", "ai.bgRemoval.mode", tl!("Background Mode"), &mode_choices, &mut app.ui.ai_tools.bg_mode);

        if app.ui.ai_tools.bg_mode == BgRemovalMode::SolidColor {
            it::setting_row(ui, tl!("Background Color"), |ui, _ctrl_w| {
                egui::color_picker::color_edit_button_srgb(ui, &mut app.ui.ai_tools.bg_solid_rgb);
            });
        } else if app.ui.ai_tools.bg_mode == BgRemovalMode::CustomMedia
            && let Some(path) = &app.ui.ai_tools.bg_custom_path
        {
            let fname = std::path::Path::new(path).file_name().and_then(|n| n.to_str()).unwrap_or(path);
            ui.add(egui::Label::new(egui::RichText::new(format!("{}: {fname}", tl!("Background"))).font(it::font_caption()).color(it::TEXT_MUTED)).truncate());
        }

        if let Some(prog) = active_job_progress(app, app.ui.ai_tools.bg_model_download_job) {
            let shown = nonblocking_progress_status(&prog, tl!("Downloading AI matting model…"));
            it::job_progress_bar(ui, &mut app.auto, prog.fraction(), &shown, &prog, "ai.bgRemoval.cancelModel", tl!("Cancel"));
            return;
        }

        let onnx_installed = filmcraft_engine::bg_removal::detect_local_matting_onnx(None).is_some();
        if onnx_installed {
            let provider = filmcraft_engine::ai_models::resolve_execution_provider(filmcraft_engine::ai_models::active_execution_mode(), status.gpu.as_ref());
            let msg = format!("{} ({})", tl!("AI matting model ready offline"), provider.short_label());
            if it::status_row(
                ui,
                &mut app.auto,
                None,
                true,
                &msg,
                None,
                Some(("ai.bgRemoval.manageSettings", tl!("Settings"), Some(tl!("Manage AI models in Settings")))),
            ) {
                let _ = crate::panels::settings::open(app, "aiModels");
            }
        } else {
            if it::status_row(
                ui,
                &mut app.auto,
                None,
                false,
                tl!("Using built-in heuristic mask — download ONNX model in Settings ▸ AI Models for neural matting"),
                None,
                Some((
                    "ai.bgRemoval.downloadModel",
                    tl!("Download AI Matting Model (~25 MB)"),
                    Some(tl!("Download u2netp.onnx into local models folder for offline neural matting")),
                )),
            ) {
                let ctx = ui.ctx().clone();
                let _ = crate::menus::invoke(app, &ctx, "ai.downloadBgModel", json!({}));
            }
            if let Some(err) = &app.ui.ai_tools.bg_model_download_error {
                ui.add(egui::Label::new(egui::RichText::new(err).font(it::font_caption()).color(it::DANGER)).wrap());
            }
        }

        if let Some(prog) = active_job_progress(app, app.ui.ai_tools.bg_removal_job) {
            let shown = nonblocking_progress_status(&prog, tl!("Removing background…"));
            it::job_progress_bar(ui, &mut app.auto, prog.fraction(), &shown, &prog, "ai.bgRemoval.cancel", tl!("Cancel"));
            return;
        }

        let ready = has_seq && has_unlocked_video;
        let tip = if !has_seq {
            Some(tl!("Open a sequence first"))
        } else if !has_unlocked_video {
            Some(tl!("No video clips found on unlocked tracks"))
        } else {
            None
        };

        let mut do_pick_bg = it::ghost_button_sized(
            ui,
            &mut app.auto,
            "ai.bgRemoval.replace",
            tl!("Replace Background…"),
            tip.or(Some(tl!("Pick a custom image or video to place behind the cut-out subject"))),
            Some(ui.available_width()),
            it::CONTROL_H,
            ready,
        );
        let do_apply = it::primary_button(ui, &mut app.auto, "ai.bgRemoval.apply", Icon::Image, tl!("Remove Background"), ready, tip);

        if ready && do_apply && app.ui.ai_tools.bg_mode == BgRemovalMode::CustomMedia && app.ui.ai_tools.bg_custom_path.is_none() {
            do_pick_bg = true;
        }

        if ready && do_pick_bg {
            let ctx = ui.ctx().clone();
            let exts = ["png", "jpg", "jpeg", "webp", "mp4", "mov", "mkv"].into_iter().map(str::to_string).collect();
            let _ = app.pick(crate::native_dialogs::FileDialog::OpenFiles { exts }, move |app, paths| {
                if let Some(path) = paths.into_iter().next() {
                    app.ui.ai_tools.bg_mode = BgRemovalMode::CustomMedia;
                    app.ui.ai_tools.bg_custom_path = Some(path.clone());
                    let _ = crate::menus::invoke(
                        app,
                        &ctx,
                        "ai.removeBackground",
                        json!({
                            "softness": app.ui.ai_tools.bg_softness.as_id(),
                            "mode": BgRemovalMode::CustomMedia.as_id(),
                            "backgroundPath": path,
                        }),
                    );
                }
                Ok(serde_json::Value::Null)
            });
        } else if ready && do_apply {
            let ctx = ui.ctx().clone();
            let [r, g, b] = app.ui.ai_tools.bg_solid_rgb;
            let mut params = json!({
                "softness": app.ui.ai_tools.bg_softness.as_id(),
                "mode": app.ui.ai_tools.bg_mode.as_id(),
                "color": format!("#{r:02x}{g:02x}{b:02x}"),
            });
            if let Some(path) = &app.ui.ai_tools.bg_custom_path {
                params["backgroundPath"] = json!(path);
            }
            let _ = crate::menus::invoke(app, &ctx, "ai.removeBackground", params);
        }
    });
}

fn draw_vod_compute_selector(app: &mut FilmcraftApp, ui: &mut egui::Ui, status: &SubtitleStatus) {
    use filmcraft_engine::ai_models::AiExecutionMode;

    let has_gpu = status.gpu.is_some();
    let options = [
        SegmentOption::new(AiExecutionMode::Auto, "ai.vodChapters.compute", "Auto"),
        SegmentOption::new(AiExecutionMode::GpuDirectMl, "ai.vodChapters.compute.gpu", tl!("GPU"))
            .with_enabled(has_gpu, Some(tl!("No Vulkan-compatible discrete GPU detected"))),
        SegmentOption::new(AiExecutionMode::Cpu, "ai.vodChapters.compute.cpu", tl!("CPU")),
    ];
    it::setting_row(ui, tl!("Compute Device"), |ui, ctrl_w| {
        it::segmented(ui, &mut app.auto, ctrl_w, &mut app.ui.ai_tools.vod_compute_device, &options);
    });
}

fn draw_vod_chapters_card(app: &mut FilmcraftApp, ui: &mut egui::Ui, status: &SubtitleStatus) {
    let clip_installed = filmcraft_engine::ai_models::detect_model(filmcraft_engine::ai_models::AiModelKind::ClipVision, None).is_some()
        && filmcraft_engine::ai_models::detect_model(filmcraft_engine::ai_models::AiModelKind::ClipText, None).is_some();
    let resolved_ep = filmcraft_engine::ai_models::resolve_clip_execution_provider(app.ui.ai_tools.vod_compute_device, status.gpu.as_ref());
    let badge = match (clip_installed, resolved_ep) {
        (true, filmcraft_engine::ai_models::ResolvedExecutionProvider::DirectML) => ("CLIP · GPU", true),
        (true, filmcraft_engine::ai_models::ResolvedExecutionProvider::Cpu) => ("CLIP · CPU", false),
        (false, _) => ("CPU / Hybrid", false),
    };

    let spec = SectionCardSpec {
        id: "vodChapters",
        title: tl!("Stream VOD Chapterizer"),
        badge: Some(badge),
        help_id: "ai.help.vodChapters",
        help_tooltip: tl!("Scans recordings with CLIP vision, Windows OCR, and filename matching to split VODs into labeled chapters."),
        collapsible: true,
        default_open: true,
    };

    draw_card(app, ui, &spec, |app, ui, _inner_w| {
        ui.add(
            egui::Label::new(egui::RichText::new(tl!("Adaptive CLIP vision + HUD OCR + filename game detection")).font(it::font_caption()).color(it::TEXT_DIM))
                .wrap(),
        );

        let chapter_count =
            app.session.active_sequence().map_or(0, |seq| seq.markers.iter().filter(|m| m.kind == filmcraft_engine::project::MarkerKind::Chapter).count());
        if chapter_count > 0 {
            it::status_row(ui, &mut app.auto, None, true, &tlf!("{n} stream chapter(s) on timeline", n = chapter_count), None, None);
        }

        let clip_ready = draw_onnx_model_gate_card(
            app,
            ui,
            status,
            &OnnxGateSpec {
                id_prefix: "ai.vodChapters",
                model_name: "CLIP ViT-B/32 (Vision + Text)",
                size_label: "~340 MB",
                download_arg: "clip",
                kinds: &[filmcraft_engine::ai_models::AiModelKind::ClipVision, filmcraft_engine::ai_models::AiModelKind::ClipText],
            },
        );

        draw_vod_compute_selector(app, ui, status);

        // Auto-populate non-binding filename suggestions into "Games in VOD" whenever the
        // timeline's video clip paths change, without restricting detection until confirmed.
        let clip_paths: Vec<String> = app
            .session
            .active_sequence()
            .map(|seq| {
                let mut paths = Vec::new();
                for tr in &seq.video_tracks {
                    if tr.locked {
                        continue;
                    }
                    for item in &tr.items {
                        if let Some(pi) = app.session.project.item(item.item)
                            && let filmcraft_project::ItemKind::Media(mc) = &pi.kind
                            && let filmcraft_project::MediaRef::File { path } = &mc.media
                            && !paths.iter().any(|p| p == path)
                        {
                            paths.push(path.clone());
                        }
                    }
                }
                paths
            })
            .unwrap_or_default();
        let media_key = clip_paths.join("\n");
        if media_key != app.ui.ai_tools.vod_games_suggested_key {
            app.ui.ai_tools.vod_games_suggested_key = media_key;
            if !app.ui.ai_tools.vod_games_confirmed {
                let suggested = filmcraft_engine::vod_game_catalog::suggest_games_from_paths(&clip_paths);
                app.ui.ai_tools.vod_games_input = suggested.join(", ");
            }
        }

        it::setting_row(ui, tl!("Games in VOD"), |ui, ctrl_w| {
            let r = it::text_input(ui, &mut app.ui.ai_tools.vod_games_input, "Auto-detect all games (optional)", ctrl_w);
            if r.changed() {
                app.ui.ai_tools.vod_games_confirmed = !app.ui.ai_tools.vod_games_input.trim().is_empty();
            }
            app.auto.add("ai.vodChapters.gamesInVod", r.rect, tl!("Games in VOD"));
        });

        let has_vod_games_text = !app.ui.ai_tools.vod_games_input.trim().is_empty();
        if has_vod_games_text || app.ui.ai_tools.vod_games_confirmed {
            ui.horizontal(|ui| {
                let (caption, color) = if app.ui.ai_tools.vod_games_confirmed && has_vod_games_text {
                    (tl!("Confirmed allowlist"), it::ACCENT)
                } else {
                    (tl!("Suggestion only (auto-detecting all)"), it::TEXT_DIM)
                };
                ui.add(egui::Label::new(egui::RichText::new(caption).font(it::font_caption()).color(color)).truncate());
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if app.ui.ai_tools.vod_games_confirmed {
                        if it::ghost_button_sized(ui, &mut app.auto, "ai.vodChapters.resetGames", tl!("Auto"), None, None, 22.0, true) {
                            app.ui.ai_tools.vod_games_confirmed = false;
                            app.ui.ai_tools.vod_games_input.clear();
                        }
                    } else if has_vod_games_text
                        && it::ghost_button_sized(ui, &mut app.auto, "ai.vodChapters.confirmGames", tl!("Confirm"), None, None, 22.0, true)
                    {
                        app.ui.ai_tools.vod_games_confirmed = true;
                    }
                });
            });
        }

        it::setting_row(ui, tl!("Custom Game Hints (optional)"), |ui, ctrl_w| {
            let r = it::text_input(ui, &mut app.ui.ai_tools.vod_custom_game_hints, "e.g. Arc Raiders, Bodycam, Assetto Corsa", ctrl_w);
            app.auto.add("ai.vodChapters.customGames", r.rect, tl!("Custom Game Hints (optional)"));
        });

        ui.horizontal(|ui| {
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if it::ghost_button_sized(ui, &mut app.auto, "ai.vodChapters.openCatalog", tl!("Open Game Catalog"), None, None, 24.0, true) {
                    open_game_catalog_in_os();
                }
            });
        });

        it::checkbox(
            ui,
            &mut app.auto,
            "ai.vodChapters.splitSubChapters",
            &mut app.ui.ai_tools.vod_split_sub_chapters,
            tl!("Split Individual Matches / React Videos"),
            Some(tl!("Subdivide long gaming chapters into Match 1 / Match 2 and Reacting chapters into Video 1 / Video 2")),
        );

        if let Some(prog) = active_job_progress(app, app.ui.ai_tools.vod_chapters_job) {
            let shown = nonblocking_progress_status(&prog, tl!("Chapterizing stream VOD…"));
            it::job_progress_bar(ui, &mut app.auto, prog.fraction(), &shown, &prog, "ai.vodChapters.cancel", tl!("Cancel"));
            return;
        }

        let has_video = app.session.active_sequence().is_some_and(|seq| seq.video_tracks.iter().any(|tr| !tr.locked && !tr.items.is_empty()));
        let ready = clip_ready && has_video && !app.ui.ai_tools.has_active_mutation_job();
        let tip = if !clip_ready {
            Some(tl!("Download required model first"))
        } else if !has_video {
            Some(tl!("Add a video clip to the timeline first"))
        } else {
            None
        };
        ui.add_space(it::SPACE_XS);
        if it::primary_button(ui, &mut app.auto, "ai.vodChapters.apply", Icon::Marker, tl!("Auto-Split Stream Chapters"), ready, tip) {
            let ctx = ui.ctx().clone();
            let ollama = app.ui.ai_tools.all_in_one_ollama_url.trim().to_string();
            let custom_games = app.ui.ai_tools.vod_custom_game_hints.trim().to_string();
            let allowed_games = if app.ui.ai_tools.vod_games_confirmed {
                app.ui.ai_tools.vod_games_input.trim().to_string()
            } else {
                String::new()
            };
            let split_sub = app.ui.ai_tools.vod_split_sub_chapters;
            let compute_device = app.ui.ai_tools.vod_compute_device.as_id();
            let _ = crate::menus::invoke(
                app,
                &ctx,
                "ai.vodChapters",
                json!({
                    "splitClips": true,
                    "splitSubChapters": split_sub,
                    "computeDevice": compute_device,
                    "ollamaUrl": ollama,
                    "customGames": custom_games,
                    "allowedGames": allowed_games,
                }),
            );
        }

        if !app.session.last_vod_chapters.is_empty() {
            draw_vod_chapter_review_section(app, ui);
        }

        if chapter_count > 0 {
            draw_vod_batch_export_section(app, ui, chapter_count);
        }
    });
}

fn draw_vod_chapter_review_section(app: &mut FilmcraftApp, ui: &mut egui::Ui) {
    ui.add_space(it::SPACE_XS);
    it::inline_divider(ui);
    ui.add_space(it::SPACE_XS);

    ui.label(egui::RichText::new(tl!("Review Chapters & Visual Memory")).font(it::font_value_semibold()).color(it::TEXT_PRIMARY));
    ui.add(
        egui::Label::new(
            egui::RichText::new(tl!("Relabel any chapter and click Save Visual to remember your stream's look for future VODs"))
                .font(it::font_caption())
                .color(it::TEXT_DIM),
        )
        .wrap(),
    );
    ui.add_space(it::SPACE_XS);

    // Build game choice list: Just Chatting + built-in non-sink games + user hints.
    let mut game_choices: Vec<String> = vec!["Just Chatting".into()];
    for g in filmcraft_engine::vod_game_catalog::builtin_visual_games() {
        let low = g.title.to_ascii_lowercase();
        let is_sink = matches!(
            low.as_str(),
            "black screen" | "dark loading" | "game launcher" | "game lobby" | "loading / black" | "just chatting"
        );
        if !is_sink && !game_choices.iter().any(|x| x.eq_ignore_ascii_case(&g.title)) {
            game_choices.push(g.title);
        }
    }
    for hint in filmcraft_engine::vod_game_catalog::parse_custom_game_hints(&app.ui.ai_tools.vod_custom_game_hints)
        .into_iter()
        .chain(filmcraft_engine::vod_game_catalog::parse_custom_game_hints(&app.ui.ai_tools.vod_games_input))
    {
        if !game_choices.iter().any(|x| x.eq_ignore_ascii_case(&hint)) {
            game_choices.push(hint);
        }
    }

    let clusters = app.session.last_vod_chapters.clone();
    if app.ui.ai_tools.vod_chapter_relabel_picks.len() != clusters.len() {
        app.ui.ai_tools.vod_chapter_relabel_picks = clusters
            .iter()
            .map(|c| {
                if c.is_unnamed {
                    game_choices.first().cloned().unwrap_or_else(|| "Just Chatting".into())
                } else {
                    c.title.clone()
                }
            })
            .collect();
    }

    let mut pending_save: Option<(usize, String)> = None;
    for (idx, ch) in clusters.iter().enumerate() {
        let range = format!(
            "{}–{}",
            filmcraft_engine::vod_chapters::format_hms_ms(ch.start_ms),
            filmcraft_engine::vod_chapters::format_hms_ms(ch.end_ms)
        );
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new(&range).font(it::font_caption()).color(it::TEXT_DIM));
            let title_color = if ch.is_unnamed { it::ACCENT } else { it::TEXT_PRIMARY };
            ui.add(egui::Label::new(egui::RichText::new(&ch.title).font(it::font_caption()).color(title_color)).truncate());
        });

        let Some(pick) = app.ui.ai_tools.vod_chapter_relabel_picks.get_mut(idx) else {
            continue;
        };
        let avail_w = ui.available_width();
        let combo_w = (avail_w - 92.0).max(90.0);
        ui.horizontal(|ui| {
            let combo_resp = craft_ui::ComboBox::from_id_salt(("ai.vodChapters.relabel", idx))
                .width(combo_w)
                .selected_text(pick.as_str())
                .show_ui(ui, |ui| {
                    for opt in &game_choices {
                        ui.selectable_value(pick, opt.clone(), opt);
                    }
                });
            app.auto.add(&format!("ai.vodChapters.relabel.{idx}"), combo_resp.response.rect, tl!("Chapter Game"));

            let can_save = !ch.centroid.is_empty() && !pick.trim().is_empty();
            if it::ghost_button_sized(
                ui,
                &mut app.auto,
                &format!("ai.vodChapters.saveVisual.{idx}"),
                tl!("Save Visual"),
                None,
                None,
                22.0,
                can_save,
            ) {
                pending_save = Some((idx, pick.clone()));
            }
        });
        ui.add_space(2.0);
    }

    if let Some((idx, game)) = pending_save {
        let ctx = ui.ctx().clone();
        let _ = crate::menus::invoke(
            app,
            &ctx,
            "ai.saveVodClusterPrototype",
            json!({
                "chapterIndex": idx,
                "game": game,
                "relabel": true,
            }),
        );
    }
}

fn open_dir_in_os(path: &std::path::Path) {
    #[cfg(not(target_arch = "wasm32"))]
    {
        let _ = std::fs::create_dir_all(path);
        #[cfg(target_os = "windows")]
        {
            let _ = std::process::Command::new("explorer").arg(path).spawn();
        }
        #[cfg(target_os = "macos")]
        {
            let _ = std::process::Command::new("open").arg(path).spawn();
        }
        #[cfg(all(unix, not(target_os = "macos")))]
        {
            let _ = std::process::Command::new("xdg-open").arg(path).spawn();
        }
    }
}

fn draw_vod_batch_export_section(app: &mut FilmcraftApp, ui: &mut egui::Ui, chapter_count: usize) {
    ui.add_space(it::SPACE_XS);
    it::inline_divider(ui);
    ui.add_space(it::SPACE_XS);

    ui.label(egui::RichText::new(format!("Batch Export Chapters ({chapter_count})")).font(it::font_value_semibold()).color(it::TEXT_PRIMARY));

    if app.ui.ai_tools.vod_export_dir.trim().is_empty() {
        app.ui.ai_tools.vod_export_dir = filmcraft_engine::vod_chapters::default_chapter_export_dir(&app.session).to_string_lossy().into_owned();
    }
    let browse_w = 72.0;
    let total_w = ui.available_width().max(120.0);
    let path_w = (total_w - browse_w - it::SPACE_SM).max(60.0);
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = it::SPACE_SM;
        it::text_input(ui, &mut app.ui.ai_tools.vod_export_dir, "", path_w);
        if it::ghost_button_sized(ui, &mut app.auto, "ai.vodChapters.exportBrowse", tl!("Browse…"), None, Some(browse_w), it::CONTROL_H, true) {
            let at = (!app.ui.ai_tools.vod_export_dir.trim().is_empty()).then(|| app.ui.ai_tools.vod_export_dir.clone());
            let _ = app.pick(crate::native_dialogs::FileDialog::Folder { at }, |app, paths| {
                if let Some(dir) = paths.into_iter().next() {
                    app.ui.ai_tools.vod_export_dir = dir;
                }
                Ok(serde_json::Value::Null)
            });
        }
    });

    if app.ui.ai_tools.vod_export_mode != "xml" {
        app.ui.ai_tools.vod_export_mode = "mp4".into();
    }
    let mut is_xml = app.ui.ai_tools.vod_export_mode == "xml";
    let mode_opts = [
        SegmentOption::new(false, "ai.vodChapters.modeMp4", tl!("Lossless MP4 (-c copy)")),
        SegmentOption::new(true, "ai.vodChapters.modeXml", tl!("Batch NLE XML")),
    ];
    if it::segmented(ui, &mut app.auto, total_w, &mut is_xml, &mode_opts) {
        app.ui.ai_tools.vod_export_mode = if is_xml { "xml".into() } else { "mp4".into() };
    }

    if let Some(prog) = active_job_progress(app, app.ui.ai_tools.vod_batch_export_job) {
        let shown = nonblocking_progress_status(&prog, tl!("Exporting chapters…"));
        it::job_progress_bar(ui, &mut app.auto, prog.fraction(), &shown, &prog, "ai.vodChapters.exportCancel", tl!("Cancel"));
        return;
    }

    if let Some(ref last_dir) = app.ui.ai_tools.vod_last_export_dir.clone()
        && it::ghost_button_sized(ui, &mut app.auto, "ai.vodChapters.openExportDir", tl!("Open Folder"), None, Some(total_w), it::CONTROL_H, true)
    {
        open_dir_in_os(std::path::Path::new(last_dir));
    }

    if it::primary_button(ui, &mut app.auto, "ai.vodChapters.batchExport", Icon::Export, tl!("Export Chapters"), true, None) {
        let out_dir = app.ui.ai_tools.vod_export_dir.trim().to_string();
        let mode = app.ui.ai_tools.vod_export_mode.clone();
        match app.session.execute("ai.vodChapters.batchExport", json!({ "outputDir": out_dir, "mode": mode })) {
            Ok(v) => {
                if let Some(jid) = v.get("job").and_then(serde_json::Value::as_u64) {
                    app.ui.ai_tools.vod_batch_export_job = Some(jid);
                }
                if let Some(dir) = v.get("outputDir").and_then(serde_json::Value::as_str) {
                    app.ui.ai_tools.vod_last_export_dir = Some(dir.to_string());
                }
            }
            Err(e) => {
                app.ui.status = format!("Batch export failed: {e}");
                app.ui.ai_tools.push_toast(tl!("Batch Export Chapters"), app.ui.status.clone(), true);
            }
        }
    }
}

fn open_game_catalog_in_os() {
    #[cfg(not(target_arch = "wasm32"))]
    if let Some(path) = filmcraft_engine::vod_game_catalog::games_catalog_path() {
        let _ = filmcraft_engine::vod_game_catalog::ensure_games_catalog_file(&path);
        #[cfg(target_os = "windows")]
        {
            let _ = std::process::Command::new("explorer").arg(format!("/select,{}", path.display())).spawn();
        }
        #[cfg(target_os = "macos")]
        {
            let _ = std::process::Command::new("open").arg("-R").arg(&path).spawn();
        }
        #[cfg(all(unix, not(target_os = "macos")))]
        if let Some(parent) = path.parent() {
            let _ = std::process::Command::new("xdg-open").arg(parent).spawn();
        }
    }
}

fn open_skills_folder_in_os() {
    #[cfg(not(target_arch = "wasm32"))]
    if let Some(dir) = filmcraft_engine::all_in_one::skills_dir() {
        let _ = filmcraft_engine::all_in_one::ensure_skills_dir_with_template(&dir);
        #[cfg(target_os = "windows")]
        {
            let _ = std::process::Command::new("explorer").arg(&dir).spawn();
        }
        #[cfg(target_os = "macos")]
        {
            let _ = std::process::Command::new("open").arg(&dir).spawn();
        }
        #[cfg(all(unix, not(target_os = "macos")))]
        {
            let _ = std::process::Command::new("xdg-open").arg(&dir).spawn();
        }
    }
}

fn recipe_compact_subtitle(recipe: &filmcraft_engine::all_in_one::EditingSkillRecipe) -> String {
    let mut parts: Vec<String> = Vec::new();
    if recipe.remove_pauses {
        parts.push(format!("{:.0} dB cuts", recipe.silence_threshold_db));
    }
    if let Some(sc) = recipe.zoom_punch_scale {
        parts.push(format!("{sc:.0}% zoom"));
    } else if recipe.auto_reframe {
        parts.push(format!("{} reframe", recipe.aspect_ratio));
    }
    if recipe.generate_subtitles {
        let cap = match recipe.subtitle_style.as_str() {
            "tiktok" => "Kinetic captions",
            "reels" => "Bold captions",
            _ => "Clean subtitles",
        };
        parts.push(cap.to_string());
    }
    if parts.is_empty() { recipe.tagline.clone() } else { parts.join(" · ") }
}

fn draw_skill_recipes_section(app: &mut FilmcraftApp, ui: &mut egui::Ui, inner_w: f32) -> Option<filmcraft_engine::all_in_one::EditingSkillRecipe> {
    if !app.ui.ai_tools.skill_recipes_loaded {
        app.ui.ai_tools.cached_skill_recipes = filmcraft_engine::all_in_one::load_all_skill_recipes();
        app.ui.ai_tools.skill_recipes_loaded = true;
    }

    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = it::SPACE_SM;
        ui.label(egui::RichText::new(tl!("Editing Skill Recipes")).font(it::font_value_semibold()).color(it::TEXT_PRIMARY));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.spacing_mut().item_spacing.x = it::SPACE_XS;
            if it::ghost_button_sized(
                ui,
                &mut app.auto,
                "ai.allInOne.reloadSkills",
                tl!("Reload"),
                Some(tl!("Reload custom recipes from skills folder")),
                None,
                24.0,
                true,
            ) {
                app.ui.ai_tools.cached_skill_recipes = filmcraft_engine::all_in_one::load_all_skill_recipes();
                app.ui.ai_tools.skill_recipes_loaded = true;
            }
            if it::ghost_button_sized(
                ui,
                &mut app.auto,
                "ai.allInOne.openSkills",
                tl!("Skills Folder"),
                Some(tl!("Open %AppData%\\Orpheus\\skills\\")),
                None,
                24.0,
                true,
            ) {
                open_skills_folder_in_os();
            }
        });
    });

    let recipes = app.ui.ai_tools.cached_skill_recipes.clone();
    let cols = if inner_w >= 260.0 { 2usize } else { 1usize };
    let tile_w = ((inner_w - (cols.saturating_sub(1) as f32) * it::SPACE_SM) / cols as f32).max(96.0);

    for row in recipes.chunks(cols) {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = it::SPACE_SM;
            for recipe in row {
                let selected = app.ui.ai_tools.selected_skill_recipe_id.as_deref() == Some(recipe.id.as_str());
                let badge = if recipe.is_custom { " · Custom" } else { "" };
                let title_txt = format!("{}{badge}", recipe.name);
                let sub_txt = recipe_compact_subtitle(recipe);
                let auto_id = format!("ai.allInOne.recipe.{}", recipe.id);
                if it::recipe_tile(ui, &mut app.auto, &auto_id, tile_w, &title_txt, &sub_txt, selected) {
                    if selected {
                        app.ui.ai_tools.selected_skill_recipe_id = None;
                    } else {
                        app.ui.ai_tools.selected_skill_recipe_id = Some(recipe.id.clone());
                    }
                }
            }
        });
    }

    let active = app.ui.ai_tools.selected_skill_recipe_id.as_deref().and_then(|id| recipes.into_iter().find(|r| r.id == id));

    if let Some(ref recipe) = active {
        ui.add_space(it::SPACE_XS);
        let guard_title = format!("Active Guardrails · {}", recipe.name);
        let rows: Vec<(String, String)> = recipe.guardrail_lines().into_iter().map(|(k, v)| (k.to_string(), v)).collect();
        if it::guardrails_table(ui, &mut app.auto, &guard_title, "ai.allInOne.clearRecipe", tl!("Clear"), &rows) {
            app.ui.ai_tools.selected_skill_recipe_id = None;
        }
    }

    active
}

fn draw_all_in_one_tab(app: &mut FilmcraftApp, ui: &mut egui::Ui, scroll_h: f32) {
    let start_y = ui.cursor().min.y;
    let spec = SectionCardSpec {
        id: "allInOne",
        title: tl!("Orpheus All-In-One"),
        badge: Some((tl!("BETA, Not Recommended"), false)),
        help_id: "ai.help.allInOne",
        help_tooltip: tl!("Pick a deterministic Editing Skill Recipe or describe edits in plain text. Needs a selected recipe, prompt, or attached files."),
        collapsible: false,
        default_open: true,
    };

    draw_card(app, ui, &spec, |app, ui, inner_w| {
        ui.add(
            egui::Label::new(
                egui::RichText::new(tl!("(BETA, Not Recommended) — experimental multi-step assistant. For best reliability, use the dedicated Audio & Text or Video & Visuals tools."))
                    .font(it::font_caption())
                    .color(it::TEXT_DIM),
            )
            .wrap(),
        );
        ui.add_space(it::SPACE_XS);
        let active_recipe = draw_skill_recipes_section(app, ui, inner_w);

        ui.add_space(it::SPACE_XS);
        it::inline_divider(ui);
        ui.add_space(it::SPACE_XS);

        ui.add(
            egui::Label::new(
                egui::RichText::new(if active_recipe.is_some() {
                    "Optional prompt override or extra instructions (English / Bulgarian):"
                } else {
                    "Or describe your timeline edits in English or Bulgarian (subtitles, titles, cuts, speed, effects, audio):"
                })
                .font(it::font_caption())
                .color(it::TEXT_MUTED),
            )
            .wrap(),
        );

        // Let the prompt box grow cleanly with available vertical space while keeping controls + Apply button anchored.
        let used_h = (ui.cursor().min.y - start_y).max(0.0);
        let footer_reserve = 220.0;
        let prompt_h = (scroll_h - used_h - footer_reserve).clamp(76.0, 220.0);
        let prompt_resp = it::multiline_input(
            ui,
            &mut app.ui.ai_tools.all_in_one_prompt,
            "e.g. Add title \"Episode 1\", fade transitions, or Bulgarian subtitles",
            inner_w,
            prompt_h,
        );
        app.auto.add("ai.allInOne.prompt", prompt_resp.rect, tl!("Prompt"));

        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = it::SPACE_SM;
            if it::ghost_button(ui, &mut app.auto, "ai.allInOne.attach", tl!("Attach Files…"), None) {
                let exts = ["png", "jpg", "jpeg", "webp", "mp4", "mov", "mkv", "wav", "mp3"].into_iter().map(str::to_string).collect();
                let _ = app.pick(crate::native_dialogs::FileDialog::OpenFiles { exts }, |app, paths| {
                    for path in paths {
                        if !app.ui.ai_tools.all_in_one_attachments.contains(&path) && app.ui.ai_tools.all_in_one_attachments.len() < 16 {
                            app.ui.ai_tools.all_in_one_attachments.push(path);
                        }
                    }
                    Ok(serde_json::Value::Null)
                });
            }
            if !app.ui.ai_tools.all_in_one_attachments.is_empty()
                && it::ghost_button(ui, &mut app.auto, "ai.allInOne.clearAttach", tl!("Clear"), None)
            {
                app.ui.ai_tools.all_in_one_attachments.clear();
            }
        });

        if !app.ui.ai_tools.all_in_one_attachments.is_empty() {
            let mut remove_idx: Option<usize> = None;
            for (idx, path) in app.ui.ai_tools.all_in_one_attachments.iter().enumerate() {
                let name = std::path::Path::new(path).file_name().and_then(|n| n.to_str()).unwrap_or(path);
                ui.horizontal(|ui| {
                    let lbl_w = (inner_w - 32.0).max(40.0);
                    let (r, _) = ui.allocate_exact_size(vec2(lbl_w, 24.0), Sense::hover());
                    let g = it::layout_truncated(ui.painter(), name, it::font_caption(), it::TEXT_PRIMARY, lbl_w);
                    ui.painter().galley(pos2(r.min.x, r.center().y - g.size().y * 0.5), g, it::TEXT_PRIMARY);
                    let rm_id = format!("ai.allInOne.attachRemove.{idx}");
                    if it::ghost_button_sized(ui, &mut app.auto, &rm_id, "×", None, Some(24.0), 24.0, true) {
                        remove_idx = Some(idx);
                    }
                });
            }
            if let Some(i) = remove_idx {
                app.ui.ai_tools.all_in_one_attachments.remove(i);
            }
        }

        it::checkbox(
            ui,
            &mut app.auto,
            "ai.allInOne.fetchWikimedia",
            &mut app.ui.ai_tools.all_in_one_fetch_wikimedia,
            tl!("Auto-Search Stock Images"),
            Some(tl!("Fetch public-domain portraits and photos from Wikimedia Commons when building documentary scenes")),
        );

        it::setting_row(ui, tl!("Local Ollama URL (optional)"), |ui, ctrl_w| {
            it::text_input(ui, &mut app.ui.ai_tools.all_in_one_ollama_url, "http://localhost:11434", ctrl_w);
        });

        if let Some(wp) = filmcraft_engine::all_in_one::active_whisper_prompt(&app.session) {
            draw_all_in_one_whisper_banner(app, ui, &wp, inner_w);
            return;
        }
        if let Some(prog) = active_job_progress(app, app.ui.ai_tools.all_in_one_job) {
            let shown = nonblocking_progress_status(&prog, tl!("Running Orpheus All-In-One…"));
            it::job_progress_bar(ui, &mut app.auto, prog.fraction(), &shown, &prog, "ai.allInOne.cancel", tl!("Cancel"));
            return;
        }

        let parsed_plan = filmcraft_engine::all_in_one::plan_from_recipe_and_prompt(
            active_recipe.as_ref(),
            &app.ui.ai_tools.all_in_one_prompt,
            app.ui.ai_tools.all_in_one_attachments.len(),
        );
        let needs_reframe_model = parsed_plan.run_auto_reframe;
        let reframe_model_ready = if needs_reframe_model {
            let status = subtitles::status();
            draw_onnx_model_gate_card(
                app,
                ui,
                &status,
                &OnnxGateSpec {
                    id_prefix: "ai.allInOne.reframe",
                    model_name: "YOLO11n Subject Tracker",
                    size_label: "~6 MB",
                    download_arg: "yolo11n",
                    kinds: &[filmcraft_engine::ai_models::AiModelKind::Yolo11n],
                },
            )
        } else {
            true
        };

        let has_input = active_recipe.is_some()
            || !app.ui.ai_tools.all_in_one_prompt.trim().is_empty()
            || !app.ui.ai_tools.all_in_one_attachments.is_empty();
        let ready = has_input && reframe_model_ready;
        let tip = if !reframe_model_ready {
            Some(tl!("Download required model first"))
        } else if !has_input {
            Some(tl!("Select a skill recipe, enter a prompt, or attach files first"))
        } else {
            None
        };
        let btn_label = match &active_recipe {
            Some(r) => format!("Apply: {}", r.name),
            None => tl!("Generate & Apply").to_string(),
        };
        ui.add_space(it::SPACE_XS);
        if it::primary_button(ui, &mut app.auto, "ai.allInOne.run", Icon::Sparkle, &btn_label, ready, tip) {
            let ctx = ui.ctx().clone();
            let mut payload = json!({
                "prompt": app.ui.ai_tools.all_in_one_prompt,
                "attachments": app.ui.ai_tools.all_in_one_attachments,
                "fetchWikimedia": app.ui.ai_tools.all_in_one_fetch_wikimedia,
                "ollamaUrl": app.ui.ai_tools.all_in_one_ollama_url,
            });
            if let Some(ref recipe) = active_recipe {
                payload["recipeId"] = json!(recipe.id);
                payload["recipe"] = serde_json::to_value(recipe).unwrap_or(serde_json::Value::Null);
            }
            let _ = crate::menus::invoke(app, &ctx, "ai.allInOne", payload);
        }

        if let Some(ref rep) = app.session.all_in_one_report {
            let joined = rep.steps_applied.join(" · ");
            it::status_row(ui, &mut app.auto, None, true, &joined, None, None);
        }
    });
}

fn draw_all_in_one_whisper_banner(app: &mut FilmcraftApp, ui: &mut egui::Ui, wp: &filmcraft_engine::all_in_one::WhisperModelPromptState, card_inner_w: f32) {
    let border = if wp.downloading { it::ACCENT_HOVER } else { it::WARNING };
    let features = if wp.requested_features.is_empty() { "Speech AI".to_string() } else { wp.requested_features.join(", ") };
    let mut trigger_choice: Option<&'static str> = None;
    let banner_inner_w = (card_inner_w - it::SPACE_MD * 2.0).max(80.0);

    egui::Frame::new()
        .fill(it::BG_CONTROL_ACTIVE)
        .stroke(Stroke::new(1.0, border))
        .corner_radius(CornerRadius::same(it::RADIUS_CONTROL))
        .inner_margin(Margin::same(it::SPACE_MD as i8))
        .show(ui, |ui| {
            ui.set_min_width(banner_inner_w);
            ui.set_max_width(banner_inner_w);
            ui.spacing_mut().item_spacing.y = it::SPACE_SM;

            let header = if wp.downloading {
                format!("Downloading Whisper AI ({}, ~{} MB)…", wp.model_id, wp.approx_mb)
            } else {
                format!("Offline Whisper AI model needed (~{} MB for {})", wp.approx_mb, wp.model_id)
            };
            ui.label(egui::RichText::new(header).font(it::font_value_semibold()).color(border));

            let desc = if wp.downloading {
                format!("Requested for {features}. Orpheus All-In-One will resume automatically once finished.")
            } else {
                format!("Requested for {features}. Download the offline speech model now, or skip Speech AI and finish the remaining steps.")
            };
            ui.add(egui::Label::new(egui::RichText::new(desc).font(it::font_caption()).color(it::TEXT_MUTED)).wrap());

            if let Some(ref err) = wp.download_error
                && !wp.downloading
            {
                ui.add(egui::Label::new(egui::RichText::new(format!("Download failed: {err}")).font(it::font_caption()).color(it::DANGER)).wrap());
            }

            if wp.downloading {
                let clamped = if wp.download_progress.is_finite() { wp.download_progress.clamp(0.0, 1.0) } else { 0.0 };
                let pct = (clamped * 100.0).round() as u32;
                let txt = if wp.download_status.is_empty() { format!("Downloading… {pct}%") } else { format!("{} ({pct}%)", wp.download_status) };
                ui.label(egui::RichText::new(txt).font(it::font_caption()).color(it::TEXT_PRIMARY));
                let (bar_r, _) = ui.allocate_exact_size(vec2(banner_inner_w, it::PROGRESS_BAR_H), Sense::hover());
                ui.painter().rect_filled(bar_r, CornerRadius::same(it::RADIUS_PILL), it::BG_CONTROL);
                let fill_w = (bar_r.width() * clamped).max(it::PROGRESS_BAR_H);
                ui.painter().rect_filled(Rect::from_min_size(bar_r.min, vec2(fill_w.min(bar_r.width()), bar_r.height())), CornerRadius::same(it::RADIUS_PILL), border);

                if it::ghost_button_sized(ui, &mut app.auto, "ai.allInOne.whisperCancel", tl!("Cancel Download"), None, Some(banner_inner_w), it::CONTROL_H, true)
                    && let Some(dl_id) = wp.download_job_id
                    && let Some(j) = app.session.jobs.iter().find(|j| j.id == dl_id)
                {
                    j.progress.cancel.store(true, Ordering::Relaxed);
                }
            } else {
                let dl_label = format!("Download Whisper AI (~{} MB) & Continue", wp.approx_mb);
                if it::primary_button(ui, &mut app.auto, "ai.allInOne.whisperDownload", Icon::Import, &dl_label, true, None) {
                    trigger_choice = Some("download");
                }
                if it::ghost_button_sized(
                    ui,
                    &mut app.auto,
                    "ai.allInOne.whisperSkip",
                    tl!("Continue Without Speech AI"),
                    None,
                    Some(banner_inner_w),
                    it::CONTROL_H,
                    true,
                ) {
                    trigger_choice = Some("skip");
                }
            }
        });

    if let Some(choice) = trigger_choice {
        let ctx = ui.ctx().clone();
        let _ = crate::menus::invoke(app, &ctx, "ai.allInOneChoice", json!({ "job": wp.job_id, "choice": choice, "model": wp.model_id }));
    }
}

fn trigger_density_label(d: TriggerDensity) -> &'static str {
    match d {
        TriggerDensity::Subtle => tl!("Subtle"),
        TriggerDensity::Balanced => tl!("Balanced"),
        TriggerDensity::Dynamic => tl!("Dynamic"),
    }
}

fn draw_smart_triggers_card(app: &mut FilmcraftApp, ui: &mut egui::Ui, status: &SubtitleStatus) {
    let has_seq = app.session.active_sequence().is_some();
    let has_subtitles = app.session.active_sequence().is_some_and(|q| viral_clips::sequence_has_subtitles(&app.session.project, q));
    let last_report = app.session.smart_trigger_report.as_ref().filter(|r| Some(r.seq) == app.session.state.active_sequence).cloned();
    let badge = hardware_tag_short(AiFeatureWeight::Lightweight, status);

    let spec = SectionCardSpec {
        id: "smartTriggers",
        title: tl!("AI Smart Triggers"),
        badge: Some(badge),
        help_id: "ai.help.smartTriggers",
        help_tooltip: tl!("Adds zoom punch-ins, SFX accents, and callout markers on key speech moments. Needs a sequence with spoken audio or subtitles."),
        collapsible: true,
        default_open: true,
    };

    draw_card(app, ui, &spec, |app, ui, _inner_w| {
        let (summary, is_ready_status) = if let Some(ref rep) = last_report {
            if rep.applied > 0 {
                (tlf!("Applied {n} smart triggers", n = rep.applied), true)
            } else {
                (tl!("No emphasis triggers detected in speech").to_string(), false)
            }
        } else if !has_seq {
            (tl!("Open a sequence first").to_string(), false)
        } else if !has_subtitles {
            (tl!("No subtitles yet — click to transcribe and apply triggers").to_string(), false)
        } else {
            (tl!("Subtitles ready — apply zoom, SFX & callout accents").to_string(), true)
        };
        it::status_row(ui, &mut app.auto, Some("ai.smartTriggers.status"), is_ready_status, &summary, None, None);

        let density_choices = [
            (TriggerDensity::Subtle, trigger_density_label(TriggerDensity::Subtle)),
            (TriggerDensity::Balanced, trigger_density_label(TriggerDensity::Balanced)),
            (TriggerDensity::Dynamic, trigger_density_label(TriggerDensity::Dynamic)),
        ];
        it::combo_row(
            ui,
            &mut app.auto,
            "ai-smart-triggers-density",
            "ai.smartTriggers.density",
            tl!("Trigger Density"),
            &density_choices,
            &mut app.ui.ai_tools.trigger_density,
        );

        it::checkbox(
            ui,
            &mut app.auto,
            "ai.smartTriggers.zoom",
            &mut app.ui.ai_tools.trigger_zoom_punch_ins,
            tl!("Zoom Punch-Ins"),
            Some(tl!("Adds smooth 100% -> 108% -> 100% scale keyframes on emphasis cues")),
        );
        it::checkbox(
            ui,
            &mut app.auto,
            "ai.smartTriggers.sfx",
            &mut app.ui.ai_tools.trigger_sfx_accents,
            tl!("SFX Accents"),
            Some(tl!("Synthesizes pop, whoosh & ding WAV accents onto an AI SFX track")),
        );
        it::checkbox(
            ui,
            &mut app.auto,
            "ai.smartTriggers.markers",
            &mut app.ui.ai_tools.trigger_callout_markers,
            tl!("Callout Markers"),
            Some(tl!("Places labeled amber timeline markers for quick overlay drops")),
        );

        if let Some(prog) = active_job_progress(app, app.ui.ai_tools.smart_triggers_job) {
            let shown = nonblocking_progress_status(&prog, tl!("Detecting smart triggers…"));
            it::job_progress_bar(ui, &mut app.auto, prog.fraction(), &shown, &prog, "ai.smartTriggers.cancel", tl!("Cancel"));
            return;
        }

        let any_action = app.ui.ai_tools.trigger_zoom_punch_ins || app.ui.ai_tools.trigger_sfx_accents || app.ui.ai_tools.trigger_callout_markers;
        let model_installed = status.models.iter().find(|m| m.id == app.ui.ai_tools.subtitle_model).is_some_and(|m| m.installed);
        let ready = has_seq && any_action && (has_subtitles || (status.cli_found && model_installed));
        let tip = if !has_seq {
            Some(tl!("Open a sequence first"))
        } else if !any_action {
            Some(tl!("Enable at least one Smart Trigger action"))
        } else if !has_subtitles && !status.cli_found {
            Some(tl!("Install the Orpheus AI engine first"))
        } else if !has_subtitles && !model_installed {
            Some(tl!("Download the selected AI model first"))
        } else {
            None
        };
        ui.add_space(it::SPACE_XS);
        if it::primary_button(ui, &mut app.auto, "ai.smartTriggers.apply", Icon::Fx, tl!("Apply Smart Triggers"), ready, tip) {
            let ctx = ui.ctx().clone();
            let _ = crate::menus::invoke(
                app,
                &ctx,
                "ai.applySmartTriggers",
                json!({
                    "density": app.ui.ai_tools.trigger_density.as_id(),
                    "zoomPunchIns": app.ui.ai_tools.trigger_zoom_punch_ins,
                    "sfxAccents": app.ui.ai_tools.trigger_sfx_accents,
                    "calloutMarkers": app.ui.ai_tools.trigger_callout_markers,
                }),
            );
        }
    });
}

fn draw_auto_cut_card(app: &mut FilmcraftApp, ui: &mut egui::Ui, status: &SubtitleStatus) {
    let badge = hardware_tag_short(AiFeatureWeight::Lightweight, status);
    let spec = SectionCardSpec {
        id: "autoCutSilence",
        title: tl!("Auto-Cut Silence"),
        badge: Some(badge),
        help_id: "ai.help.silence",
        help_tooltip: tl!("Detects silent pauses in dialogue and ripple-deletes them automatically. Needs a sequence with audio clips."),
        collapsible: true,
        default_open: true,
    };

    draw_card(app, ui, &spec, |app, ui, _inner_w| {
        let preview = cached_preview(app, ui.ctx());
        let (summary, has_pauses) = match preview {
            Some((pauses, saved_secs)) if pauses > 0 => (tlf!("{n} pauses detected ({sec}s saved)", n = pauses, sec = format!("{saved_secs:.1}")), true),
            Some(_) => (tl!("No silent pauses detected").to_string(), false),
            None => (tl!("Long timeline (>2 min) — click Remove Pauses to scan in background").to_string(), true),
        };
        if it::status_row(ui, &mut app.auto, None, has_pauses, &summary, None, Some(("ai.reset", tl!("Reset"), None))) {
            let d = AiToolsState::default();
            app.ui.ai_tools.threshold_db = d.threshold_db;
            app.ui.ai_tools.min_pause_ms = d.min_pause_ms;
            app.ui.ai_tools.padding_ms = d.padding_ms;
        }

        it::slider_row(ui, &mut app.auto, "ai.thresholdDb", tl!("Silence Threshold"), &mut app.ui.ai_tools.threshold_db, -60.0..=-15.0, " dB", 1);
        it::slider_row(ui, &mut app.auto, "ai.minPauseMs", tl!("Minimum Pause"), &mut app.ui.ai_tools.min_pause_ms, 150.0..=2000.0, " ms", 0);
        it::slider_row(ui, &mut app.auto, "ai.paddingMs", tl!("Cut Padding"), &mut app.ui.ai_tools.padding_ms, 0.0..=500.0, " ms", 0);

        if let Some(prog) = active_job_progress(app, app.ui.ai_tools.silence_job) {
            let shown = nonblocking_progress_status(&prog, tl!("Scanning audio for silent pauses…"));
            it::job_progress_bar(ui, &mut app.auto, prog.fraction(), &shown, &prog, "ai.silence.cancel", tl!("Cancel"));
            return;
        }
        let has_seq = app.session.active_sequence().is_some();
        ui.add_space(it::SPACE_XS);
        if it::primary_button(ui, &mut app.auto, "ai.removePauses", Icon::Sparkle, tl!("Remove Pauses"), has_seq, Some(tl!("Open a sequence first"))) {
            let ctx = ui.ctx().clone();
            let params = json!({
                "thresholdDb": app.ui.ai_tools.threshold_db,
                "minPauseMs": app.ui.ai_tools.min_pause_ms,
                "paddingMs": app.ui.ai_tools.padding_ms,
                "async": true,
            });
            let _ = crate::menus::invoke(app, &ctx, "ai.removePauses", params);
        }
    });
}

fn draw_subtitles_card(app: &mut FilmcraftApp, ui: &mut egui::Ui, status: &SubtitleStatus) {
    let badge = hardware_tag_short(AiFeatureWeight::NeuralSpeech, status);
    let spec = SectionCardSpec {
        id: "subtitles",
        title: tl!("AI Subtitles"),
        badge: Some(badge),
        help_id: "ai.help.subtitles",
        help_tooltip: tl!("Transcribes speech offline into timed captions on the timeline. Needs a sequence with spoken audio and a downloaded speech model."),
        collapsible: true,
        default_open: true,
    };

    draw_card(app, ui, &spec, |app, ui, _inner_w| {
        let selected_installed = status.models.iter().find(|m| m.id == app.ui.ai_tools.subtitle_model).is_some_and(|m| m.installed);
        draw_cli_status(app, ui, status, selected_installed);

        draw_language_selector(app, ui);
        draw_model_selector(app, ui);
        let compute = draw_compute_selector(app, ui, status);
        let selected_installed = draw_model_download_section(app, ui, status);
        draw_style_selector(app, ui);

        ui.add_space(it::SPACE_XS);
        draw_generate_section(app, ui, status, selected_installed, compute);
    });
}

fn draw_cli_status(app: &mut FilmcraftApp, ui: &mut egui::Ui, status: &SubtitleStatus, model_installed: bool) {
    if let Some(prog) = active_job_progress(app, app.ui.ai_tools.subtitle_engine_download_job) {
        let shown = nonblocking_progress_status(&prog, tl!("Downloading Whisper AI engine…"));
        it::job_progress_bar(ui, &mut app.auto, prog.fraction(), &shown, &prog, "ai.subtitles.cancelEngine", tl!("Cancel"));
        return;
    }
    if status.cli_found {
        let status_txt = if model_installed {
            format!("Ready ({})", app.ui.ai_tools.subtitle_model)
        } else {
            tl!("Download model below").to_string()
        };
        if it::status_row(
            ui,
            &mut app.auto,
            Some("ai.subtitles.cliStatus"),
            model_installed,
            &status_txt,
            None,
            Some(("ai.subtitles.manageSettings", tl!("Settings"), Some(tl!("Manage AI models in Settings")))),
        ) {
            let _ = crate::panels::settings::open(app, "aiModels");
        }

        if !status.vulkan_dll_found && status.recommendation.recommended == SubtitleComputeDevice::Gpu {
            if it::ghost_button_sized(
                ui,
                &mut app.auto,
                "ai.subtitles.upgradeGpuEngine",
                tl!("Reinstall / Upgrade to GPU Engine"),
                Some(tl!("Download the Vulkan-accelerated whisper-cli.exe and ggml-vulkan.dll into %APPDATA%\\Orpheus\\bin\\")),
                Some(ui.available_width()),
                it::CONTROL_H,
                true,
            ) {
                let ctx = ui.ctx().clone();
                let _ = crate::menus::invoke(app, &ctx, "ai.downloadSubtitleEngine", json!({"force": true}));
            }
            if let Some(err) = &app.ui.ai_tools.subtitle_engine_download_error {
                ui.add(egui::Label::new(egui::RichText::new(err).font(it::font_caption()).color(it::DANGER)).wrap());
            }
        }
    } else {
        let title = tl!("Orpheus AI engine not found");
        let hint = tl!("Place whisper-cli.exe next to Orpheus or in %APPDATA%\\Orpheus\\bin\\whisper-cli.exe");
        let outer_w = ui.available_width().max(120.0);
        let inner_w = (outer_w - it::SPACE_MD * 2.0).max(80.0);
        let resp = egui::Frame::new()
            .fill(it::WARNING_TINT)
            .stroke(Stroke::new(1.0, it::WARNING))
            .corner_radius(CornerRadius::same(it::RADIUS_CONTROL))
            .inner_margin(Margin::same(it::SPACE_SM as i8))
            .show(ui, |ui| {
                ui.set_min_width(inner_w);
                ui.set_max_width(inner_w);
                ui.spacing_mut().item_spacing.y = it::SPACE_XS;
                ui.label(egui::RichText::new(title).font(it::font_value_semibold()).color(it::WARNING));
                ui.add(egui::Label::new(egui::RichText::new(hint).font(it::font_caption()).color(it::TEXT_MUTED)).wrap());
                if it::ghost_button_sized(
                    ui,
                    &mut app.auto,
                    "ai.subtitles.downloadEngine",
                    tl!("Download AI Engine"),
                    Some(tl!("Download whisper-cli.exe and ggml-vulkan.dll into %APPDATA%\\Orpheus\\bin\\")),
                    Some(inner_w),
                    it::CONTROL_H,
                    true,
                ) {
                    let ctx = ui.ctx().clone();
                    let _ = crate::menus::invoke(app, &ctx, "ai.downloadSubtitleEngine", json!({"force": true}));
                }
                if let Some(err) = &app.ui.ai_tools.subtitle_engine_download_error {
                    ui.add(egui::Label::new(egui::RichText::new(err).font(it::font_caption()).color(it::DANGER)).wrap());
                }
            });
        app.auto.add("ai.subtitles.cliStatus", resp.response.rect, title);
    }
}

fn model_display_label(model_id: &str, language: &str) -> String {
    match model_id {
        "large-v3-turbo" => {
            let lang_tag = if language.eq_ignore_ascii_case("auto") { tl!("All languages").to_string() } else { language.trim().to_ascii_uppercase() };
            tlf!("Large v3 Turbo — Most accurate ({lang})", lang = lang_tag)
        }
        "base" => tl!("Base — Fast").to_string(),
        other => WHISPER_MODELS.iter().find(|m| m.id == other).map_or_else(|| other.to_string(), |m| crate::i18n::t(m.label).to_string()),
    }
}

fn draw_language_selector(app: &mut FilmcraftApp, ui: &mut egui::Ui) {
    let cur_label = SUBTITLE_LANGUAGES
        .iter()
        .find(|(id, _)| *id == app.ui.ai_tools.subtitle_language)
        .map_or_else(|| app.ui.ai_tools.subtitle_language.clone(), |(_, name)| crate::i18n::t(name).to_string());
    let label = tl!("Language");
    it::setting_row(ui, label, |ui, ctrl_w| {
        it::combo_box_custom(ui, &mut app.auto, "ai-sub-lang", "ai.subtitles.language", label, ctrl_w, &cur_label, |ui| {
            for (code, raw_name) in SUBTITLE_LANGUAGES {
                let shown = crate::i18n::t(raw_name);
                if it::combo_popup_item(ui, shown, app.ui.ai_tools.subtitle_language == *code) {
                    app.ui.ai_tools.subtitle_language = (*code).to_string();
                    ui.close();
                }
            }
        });
    });
}

fn draw_model_selector(app: &mut FilmcraftApp, ui: &mut egui::Ui) {
    let cur_label = model_display_label(&app.ui.ai_tools.subtitle_model, &app.ui.ai_tools.subtitle_language);
    let label = tl!("AI Model");
    let gpu = subtitles::detect_primary_gpu();
    let ram_mb = filmcraft_engine::ai_models::detect_system_ram_mb();
    it::setting_row(ui, label, |ui, ctrl_w| {
        it::combo_box_custom(ui, &mut app.auto, "ai-sub-model", "ai.subtitles.model", label, ctrl_w, &cur_label, |ui| {
            for m in WHISPER_MODELS {
                let base_shown = model_display_label(m.id, &app.ui.ai_tools.subtitle_language);
                let (_, rec_for_specs) = filmcraft_engine::ai_models::whisper_tier_readiness_for_specs(m.id, gpu.as_ref(), ram_mb);
                let shown = if rec_for_specs { format!("{base_shown} ★ {}", tl!("Recommended for your specs")) } else { base_shown };
                if it::combo_popup_item(ui, &shown, app.ui.ai_tools.subtitle_model == m.id) {
                    app.ui.ai_tools.subtitle_model = m.id.to_string();
                    ui.close();
                }
            }
        });
    });
}

fn resolve_compute(stored: Option<SubtitleComputeDevice>, status: &SubtitleStatus) -> SubtitleComputeDevice {
    let chosen = stored.unwrap_or(status.recommendation.recommended);
    if chosen == SubtitleComputeDevice::Gpu && !status.recommendation.gpu_available { SubtitleComputeDevice::Cpu } else { chosen }
}

fn draw_compute_selector(app: &mut FilmcraftApp, ui: &mut egui::Ui, status: &SubtitleStatus) -> SubtitleComputeDevice {
    let rec = &status.recommendation;
    let mut active = resolve_compute(app.ui.ai_tools.subtitle_compute, status);
    let gpu_label = if let Some(name) = rec.gpu_display_name.as_deref() {
        let short = name.replace("AMD Radeon ", "").replace("NVIDIA GeForce ", "");
        format!("GPU · {short}")
    } else {
        tl!("GPU").to_string()
    };
    let gpu_tip = if !status.cli_found {
        Some(tl!("Install whisper-cli.exe with ggml-vulkan.dll for GPU acceleration"))
    } else if !status.vulkan_dll_found {
        Some(tl!("ggml-vulkan.dll was not found alongside whisper-cli.exe"))
    } else if !rec.gpu_available {
        Some(tl!("No Vulkan-compatible discrete GPU detected"))
    } else {
        None
    };

    let options = [
        SegmentOption::new(SubtitleComputeDevice::Gpu, "ai.subtitles.compute.gpu", &gpu_label).with_enabled(rec.gpu_available, gpu_tip),
        SegmentOption::new(SubtitleComputeDevice::Cpu, "ai.subtitles.compute.cpu", tl!("CPU")),
    ];
    it::setting_row(ui, tl!("Compute"), |ui, ctrl_w| {
        if it::segmented(ui, &mut app.auto, ctrl_w, &mut active, &options) {
            app.ui.ai_tools.subtitle_compute = Some(active);
        }
    });

    resolve_compute(app.ui.ai_tools.subtitle_compute, status)
}

fn nonblocking_progress_status(prog: &Progress, fallback: &'static str) -> String {
    match prog.status.try_lock() {
        Ok(s) if !s.is_empty() => crate::i18n::t(&s).into(),
        _ => fallback.into(),
    }
}

fn active_job_progress(app: &FilmcraftApp, job_id: Option<u64>) -> Option<Arc<Progress>> {
    let id = job_id?;
    app.session.jobs.iter().find(|j| j.id == id && !j.progress.finished.load(Ordering::Relaxed)).map(|j| j.progress.clone())
}

fn draw_model_download_section(app: &mut FilmcraftApp, ui: &mut egui::Ui, status: &SubtitleStatus) -> bool {
    let selected_id = app.ui.ai_tools.subtitle_model.clone();
    let model_info = status.models.iter().find(|m| m.id == selected_id);
    let installed = model_info.is_some_and(|m| m.installed);
    let approx_mb = model_info.map_or(1625, |m| m.approx_mb);

    if let Some(prog) = active_job_progress(app, app.ui.ai_tools.subtitle_download_job) {
        let done_mb = prog.done.load(Ordering::Relaxed) as f64 / (1024.0 * 1024.0);
        let total_mb = prog.total.load(Ordering::Relaxed).max(1) as f64 / (1024.0 * 1024.0);
        let pct = (prog.fraction() * 100.0).round().clamp(0.0, 100.0);
        let status_txt = tlf!("Downloading… {pct}% ({done}/{total} MB)", pct = pct as u64, done = format!("{done_mb:.0}"), total = format!("{total_mb:.0}"));
        it::job_progress_bar(ui, &mut app.auto, prog.fraction(), &status_txt, &prog, "ai.subtitles.downloadCancel", tl!("Cancel"));
        return false;
    }

    if installed {
        return true;
    }

    let dl_label = tlf!("Download Model (~{mb} MB)", mb = approx_mb);
    if it::ghost_button_sized(ui, &mut app.auto, "ai.subtitles.download", &dl_label, Some(tl!("Download Model")), Some(ui.available_width()), it::CONTROL_H, true) {
        let ctx = ui.ctx().clone();
        let _ = crate::menus::invoke(app, &ctx, "ai.downloadSubtitleModel", json!({"model": selected_id}));
    }
    false
}

fn draw_style_selector(app: &mut FilmcraftApp, ui: &mut egui::Ui) {
    use filmcraft_engine::subtitles::SubtitleLengthMode;

    let mut cur = app.ui.ai_tools.subtitle_style;
    let options = [
        SegmentOption::new(SubtitleLengthMode::ReelsShort, "ai.subtitles.mode.reels", tl!("Reels (1–3 words)")),
        SegmentOption::new(SubtitleLengthMode::Sentences, "ai.subtitles.mode.sentences", tl!("Standard sentences")),
        SegmentOption::new(SubtitleLengthMode::TikTokCenterPop, "ai.subtitles.mode.tiktok", tl!("Bold Pop-In Captions")),
    ];
    it::setting_row(ui, tl!("Caption Style"), |ui, ctrl_w| {
        if it::segmented(ui, &mut app.auto, ctrl_w, &mut cur, &options) {
            app.ui.ai_tools.subtitle_style = cur;
            app.ui.ai_tools.subtitle_reels_mode = cur == SubtitleLengthMode::ReelsShort;
        }
    });
}

fn draw_generate_section(
    app: &mut FilmcraftApp,
    ui: &mut egui::Ui,
    status: &SubtitleStatus,
    model_installed: bool,
    compute: SubtitleComputeDevice,
) {
    if let Some(prog) = active_job_progress(app, app.ui.ai_tools.subtitle_generate_job) {
        let shown = nonblocking_progress_status(&prog, tl!("Generating AI subtitles…"));
        it::job_progress_bar(ui, &mut app.auto, prog.fraction(), &shown, &prog, "ai.subtitles.cancel", tl!("Cancel"));
        return;
    }

    let has_seq = app.session.active_sequence().is_some();
    let ready = has_seq && status.cli_found && model_installed;
    let tip = if !has_seq {
        Some(tl!("Open a sequence first"))
    } else if !status.cli_found {
        Some(tl!("Install the Orpheus AI engine first"))
    } else if !model_installed {
        Some(tl!("Download the selected AI model first"))
    } else {
        None
    };
    if it::primary_button(ui, &mut app.auto, "ai.subtitles.generate", Icon::Captions, tl!("Generate Subtitles"), ready, tip) {
        let ctx = ui.ctx().clone();
        let mode = app.ui.ai_tools.subtitle_style.as_id();
        let _ = crate::menus::invoke(
            app,
            &ctx,
            "ai.generateSubtitles",
            json!({
                "language": app.ui.ai_tools.subtitle_language,
                "model": app.ui.ai_tools.subtitle_model,
                "mode": mode,
                "compute": compute.as_id(),
            }),
        );
    }
}

/// Maximum timeline duration for synchronous live silence preview in the Studio AI panel.
/// Longer timelines (such as multi-hour VODs) skip main-thread RMS scanning and scan on a worker
/// thread when the user triggers Remove Pauses.
const MAX_SYNC_SILENCE_PREVIEW_SECS: f64 = 120.0;

fn cached_preview(app: &FilmcraftApp, ctx: &egui::Context) -> Option<(usize, f64)> {
    let Some(seq) = app.session.active_sequence() else {
        return Some((0, 0.0));
    };
    if seq.duration().seconds() > MAX_SYNC_SILENCE_PREVIEW_SECS {
        return None;
    }
    let key = PreviewKey {
        revision: app.session.revision,
        seq: app.session.state.active_sequence.map(|i| i.0),
        selection: app.session.state.selection.iter().map(|c| c.0).collect(),
        threshold_tenths: (app.ui.ai_tools.threshold_db * 10.0).round() as i64,
        min_pause_ms: app.ui.ai_tools.min_pause_ms.round() as i64,
        padding_ms: app.ui.ai_tools.padding_ms.round() as i64,
    };
    let cache_id = egui::Id::unique("ai-silence-preview-cache");
    if let Some((saved_key, cached)) = ctx.data(|d| d.get_temp::<(PreviewKey, (usize, f64))>(cache_id))
        && saved_key == key
    {
        return Some(cached);
    }
    let opts =
        SilenceOptions { threshold_db: app.ui.ai_tools.threshold_db, min_pause_ms: app.ui.ai_tools.min_pause_ms, padding_ms: app.ui.ai_tools.padding_ms };
    let ranges = detect_sequence_silence(&app.session, &json!({}), opts);
    let total_ticks: i64 = ranges.iter().map(|r| r.duration.0).sum();
    let res = (ranges.len(), total_ticks as f64 / TICKS_PER_SECOND as f64);
    ctx.data_mut(|d| d.insert_temp(cache_id, (key, res)));
    Some(res)
}

pub(crate) fn cached_subtitle_status(ctx: &egui::Context, downloading: bool) -> SubtitleStatus {
    let now = ctx.input(|i| i.time);
    let cache_id = egui::Id::unique("ai-subtitles-status-cache");
    if let Some((saved_at, saved_dl, st)) = ctx.data(|d| d.get_temp::<(f64, bool, SubtitleStatus)>(cache_id))
        && saved_dl == downloading
        && (now - saved_at).abs() < 10.0
    {
        return st;
    }
    let st = subtitles::status();
    ctx.data_mut(|d| d.insert_temp(cache_id, (now, downloading, st.clone())));
    st
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ai_tools_renders_all_tabs_and_widths_without_panic() {
        let mut app = FilmcraftApp::new(filmcraft_engine::Session::default());
        let ctx = egui::Context::default();
        crate::theme::install(&ctx, &app.tokens);

        let tabs = [AiToolsTab::AllInOne, AiToolsTab::AudioText, AiToolsTab::VideoVisuals];
        let widths = [320.0_f32, 420.0_f32, 600.0_f32];

        for &tab in &tabs {
            app.ui.ai_tools.active_tab = tab;
            for &w in &widths {
                let raw = egui::RawInput {
                    screen_rect: Some(Rect::from_min_size(pos2(0.0, 0.0), vec2(w, 760.0))),
                    ..Default::default()
                };
                let mut out = ctx.run_ui(raw, |ui| {
                    let rect = Rect::from_min_size(pos2(0.0, 0.0), vec2(w, 760.0));
                    show(&mut app, ui, rect);
                });
                out.textures_delta.clear();
            }
        }

        // Also render All-In-One with a selected skill recipe so Active Guardrails table renders.
        app.ui.ai_tools.active_tab = AiToolsTab::AllInOne;
        if let Some(first) = app.ui.ai_tools.cached_skill_recipes.first().cloned() {
            app.ui.ai_tools.selected_skill_recipe_id = Some(first.id);
        }
        let raw = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(pos2(0.0, 0.0), vec2(420.0, 760.0))),
            ..Default::default()
        };
        let mut out = ctx.run_ui(raw, |ui| {
            show(&mut app, ui, Rect::from_min_size(pos2(0.0, 0.0), vec2(420.0, 760.0)));
        });
        out.textures_delta.clear();
    }
}

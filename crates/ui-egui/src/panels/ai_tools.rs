//! AI Tools panel (`PanelKind::AiTools`): local offline AI / DSP editing tools:
//! 1. **Auto-Cut Silence (Remove Pauses)** (`ai.thresholdDb`, `ai.minPauseMs`, `ai.paddingMs`,
//!    `ai.reset`, `ai.removePauses`).
//! 2. **AI Subtitles** (`ai.subtitles.language`, `ai.subtitles.model`, `ai.subtitles.compute.gpu`,
//!    `ai.subtitles.compute.cpu`, `ai.subtitles.download`, `ai.subtitles.downloadCancel`,
//!    `ai.subtitles.mode.reels`, `ai.subtitles.mode.sentences`, `ai.subtitles.generate`,
//!    `ai.subtitles.cancel`, `ai.subtitles.cliStatus`).

#![cfg_attr(target_arch = "wasm32", allow(dead_code, unused_imports))]

use std::sync::atomic::Ordering;
use std::sync::{Arc, PoisonError};

use egui::{Color32, CornerRadius, Margin, Rect, Sense, Stroke, StrokeKind, pos2, vec2};
use filmcraft_engine::ai_video_gen::{
    self, ClarifyingDimension, HardwareAssessment, HardwareCompatibility, MAX_STEPS, MIN_STEPS, VideoCameraPreset, VideoDurationPreset, VideoGenMode,
    VideoGenParams, VideoGenStatus, VideoResolutionPreset, VideoStylePreset,
};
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

fn poll_video_gen_jobs(app: &mut FilmcraftApp) {
    if let Some(id) = app.ui.ai_tools.video_gen_download_job {
        match check_job_finished(app, id) {
            None => app.ui.ai_tools.video_gen_download_job = None,
            Some(FinishedOutcome::Running) => {}
            Some(FinishedOutcome::Ok(_)) => {
                app.ui.ai_tools.video_gen_download_job = None;
                app.ui.ai_tools.video_gen_error = None;
                app.ui.status = tl!("Wan 2.2 TI2V-5B ready offline").into();
                app.ui.ai_tools.push_toast(tl!("AI Video Gen"), app.ui.status.clone(), false);
            }
            Some(FinishedOutcome::Err(e)) => {
                app.ui.ai_tools.video_gen_download_job = None;
                app.ui.ai_tools.video_gen_error = Some(e.clone());
                app.ui.status = tlf!("Wan 2.2 download failed: {err}", err = e);
                app.ui.ai_tools.push_toast(tl!("AI Video Gen"), app.ui.status.clone(), true);
            }
        }
    }
    if let Some(id) = app.ui.ai_tools.video_gen_generate_job {
        match check_job_finished(app, id) {
            None => app.ui.ai_tools.video_gen_generate_job = None,
            Some(FinishedOutcome::Running) => {}
            Some(FinishedOutcome::Ok(_)) => {
                app.ui.ai_tools.video_gen_generate_job = None;
                app.ui.ai_tools.video_gen_error = None;
                if let Some(path) = app.session.ai_video_gen_state.lock().unwrap_or_else(PoisonError::into_inner).last_output_path.clone() {
                    app.ui.ai_tools.video_gen_last_output = Some(path);
                }
                app.ui.status = tl!("AI Video Gen complete").into();
                app.ui.ai_tools.push_toast(tl!("AI Video Gen"), app.ui.status.clone(), false);
            }
            Some(FinishedOutcome::Err(e)) => {
                app.ui.ai_tools.video_gen_generate_job = None;
                app.ui.ai_tools.video_gen_error = Some(e.clone());
                app.ui.status = tlf!("AI Video Gen failed: {err}", err = e);
                app.ui.ai_tools.push_toast(tl!("AI Video Gen"), app.ui.status.clone(), true);
            }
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
    poll_video_gen_jobs(app);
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
        || app.ui.ai_tools.subtitle_download_job.is_some()
        || app.ui.ai_tools.video_gen_download_job.is_some()
        || app.ui.ai_tools.video_gen_generate_job.is_some();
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
                            } else if app.ui.ai_tools.video_gen_download_job.is_some() {
                                tl!("Downloading Wan 2.2 TI2V-5B…")
                            } else if app.ui.ai_tools.video_gen_generate_job.is_some() {
                                tl!("Generating AI video…")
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
        TabItem { value: AiToolsTab::AiVideoGen, auto_id: "ai.tab.videoGen", label: tl!("AI Video Gen") },
        TabItem { value: AiToolsTab::AudioText, auto_id: "ai.tab.audioText", label: tl!("Audio & Text") },
        TabItem { value: AiToolsTab::VideoVisuals, auto_id: "ai.tab.videoVisuals", label: tl!("Video & Visuals") },
    ];
    it::tab_bar(&mut child, &mut app.auto, &mut app.ui.ai_tools.active_tab, &tabs);
    child.add_space(it::SPACE_MD);

    let scroll_w = (inner.width() - it::SPACE_SM).max(160.0);
    let _scroll_h = child.available_height().max(120.0);
    egui::ScrollArea::vertical().auto_shrink([false, false]).id_salt("ai-tools-scroll").show(&mut child, |ui| {
        ui.set_min_width(scroll_w);
        ui.set_max_width(scroll_w);
        ui.spacing_mut().item_spacing = vec2(it::SPACE_SM, 0.0);
        match app.ui.ai_tools.active_tab {
            AiToolsTab::AiVideoGen => {
                draw_ai_video_gen_tab(app, ui, &status);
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

/// Renders a clean "Desktop Pro / AI Feature" lock badge with a direct download link to
/// `https://github.com/YBV-Software/Orpheus/releases/latest` on `wasm32` builds instead of
/// triggering local AI model downloads or desktop-only hardware probes.
#[cfg(any(target_arch = "wasm32", test))]
pub(crate) fn draw_desktop_ai_lock_card(
    app: &mut FilmcraftApp,
    ui: &mut egui::Ui,
    auto_id: &str,
    feature_title: &str,
    description: &str,
) {
    let frame = egui::Frame::new()
        .fill(it::STUDIO_CARD_BG)
        .stroke(Stroke::new(1.0, it::MIDNIGHT_BORDER))
        .corner_radius(CornerRadius::same(it::RADIUS_CARD))
        .inner_margin(Margin::same(12));

    frame.show(ui, |ui| {
        ui.set_width((ui.available_width() - 2.0).max(140.0));
        ui.spacing_mut().item_spacing = vec2(it::SPACE_SM, it::SPACE_SM);

        // Lock badge pill: "Desktop Pro / AI Feature"
        ui.horizontal(|ui| {
            let pill_frame = egui::Frame::new()
                .fill(it::WARNING_TINT)
                .stroke(Stroke::new(1.0, it::STYLE_AMBER.gamma_multiply(0.55)))
                .corner_radius(CornerRadius::same(it::RADIUS_PILL))
                .inner_margin(Margin::symmetric(8, 3));
            pill_frame.show(ui, |ui| {
                ui.spacing_mut().item_spacing.x = 5.0;
                let (lock_r, _) = ui.allocate_exact_size(vec2(12.0, 12.0), Sense::hover());
                crate::icons::paint(ui.painter(), lock_r, Icon::Lock, it::STYLE_AMBER);
                ui.label(egui::RichText::new("Desktop Pro / AI Feature").font(it::font_caption()).strong().color(it::STYLE_AMBER));
            });
        });

        ui.label(egui::RichText::new(feature_title).font(it::font_section_title()).color(it::TEXT_PRIMARY));
        ui.add(egui::Label::new(egui::RichText::new(description).font(it::font_caption()).color(it::TEXT_MUTED)).wrap());

        ui.add_space(it::SPACE_XS);
        if it::primary_button(
            ui,
            &mut app.auto,
            auto_id,
            Icon::ExternalLink,
            "Download Orpheus Desktop (Free)",
            true,
            Some(crate::links::DESKTOP_RELEASES_URL),
        ) {
            let ctx = ui.ctx().clone();
            crate::links::open(app, &ctx, crate::links::DESKTOP_RELEASES_URL);
        }
    });
}

fn draw_onnx_model_gate_card(app: &mut FilmcraftApp, ui: &mut egui::Ui, status: &SubtitleStatus, spec: &OnnxGateSpec<'_>) -> bool {
    #[cfg(target_arch = "wasm32")]
    {
        let _ = status;
        let auto_id = format!("{}.desktopDownload", spec.id_prefix);
        draw_desktop_ai_lock_card(
            app,
            ui,
            &auto_id,
            "Offline AI Feature",
            "Want Full Offline AI? Unlock Text-to-Video Generation, Auto-Captions, Smart Chapters & Background Removal — 100% free on Windows.",
        );
        return false;
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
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
    #[cfg(target_arch = "wasm32")]
    {
        let _ = status;
        let spec = SectionCardSpec {
            id: "viralClips",
            title: tl!("AI Viral Clip Finder"),
            badge: Some(("Desktop Pro", false)),
            help_id: "ai.help.viralClips",
            help_tooltip: tl!("Scores spoken highlights to find short-form hooks you can jump to or extract. Available in Orpheus Desktop."),
            collapsible: true,
            default_open: true,
        };
        draw_card(app, ui, &spec, |app, ui, _inner_w| {
            draw_desktop_ai_lock_card(
                app,
                ui,
                "ai.viralClips.desktopDownload",
                "Viral Clip Finder",
                "Automatically find the best short-form hooks and highlights in your videos offline in Orpheus Desktop — 100% free on Windows.",
            );
        });
        return;
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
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
}

fn enhance_strength_label(s: NoiseReductionStrength) -> &'static str {
    match s {
        NoiseReductionStrength::Light => crate::i18n::tr_ctx("audioEnhance", "Light"),
        NoiseReductionStrength::Balanced => tl!("Balanced"),
        NoiseReductionStrength::StudioStrong => tl!("Studio Strong"),
    }
}

fn draw_audio_enhance_card(app: &mut FilmcraftApp, ui: &mut egui::Ui, status: &SubtitleStatus) {
    #[cfg(target_arch = "wasm32")]
    {
        let _ = status;
        let spec = SectionCardSpec {
            id: "audioEnhance",
            title: tl!("AI Audio Enhance"),
            badge: Some(("Desktop Pro", false)),
            help_id: "ai.help.audioEnhance",
            help_tooltip: tl!("Reduces background noise, clarifies vocals, and balances loudness to -14 LUFS. Available in Orpheus Desktop."),
            collapsible: true,
            default_open: true,
        };
        draw_card(app, ui, &spec, |app, ui, _inner_w| {
            draw_desktop_ai_lock_card(
                app,
                ui,
                "ai.audioEnhance.desktopDownload",
                "AI Audio Enhance",
                "Remove background noise and clarify vocals to studio quality offline in Orpheus Desktop — 100% free on Windows.",
            );
        });
        return;
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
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
    #[cfg(target_arch = "wasm32")]
    {
        let _ = status;
        let spec = SectionCardSpec {
            id: "autoReframe",
            title: tl!("AI Auto-Reframe (16:9 -> 9:16)"),
            badge: Some(("Desktop Pro", false)),
            help_id: "ai.help.autoReframe",
            help_tooltip: tl!("Tracks the main subject and reframes widescreen video for vertical or square formats. Available in Orpheus Desktop."),
            collapsible: true,
            default_open: true,
        };
        draw_card(app, ui, &spec, |app, ui, _inner_w| {
            draw_desktop_ai_lock_card(
                app,
                ui,
                "ai.autoReframe.desktopDownload",
                "Auto-Reframe (16:9 to 9:16)",
                "Automatically track subjects and reframe widescreen videos for TikTok, Shorts, and Reels offline in Orpheus Desktop — 100% free on Windows.",
            );
        });
        return;
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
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
    #[cfg(target_arch = "wasm32")]
    {
        let _ = status;
        let spec = SectionCardSpec {
            id: "bgRemoval",
            title: tl!("AI Background Removal"),
            badge: Some(("Desktop Pro", false)),
            help_id: "ai.help.bgRemoval",
            help_tooltip: tl!("Separates the foreground subject to make the background transparent, blurred, or solid. Available in Orpheus Desktop."),
            collapsible: true,
            default_open: true,
        };
        draw_card(app, ui, &spec, |app, ui, _inner_w| {
            draw_desktop_ai_lock_card(
                app,
                ui,
                "ai.bgRemoval.desktopDownload",
                "Background Removal",
                "Want Full Offline AI? Unlock Text-to-Video Generation, Auto-Captions, Smart Chapters & Background Removal — 100% free on Windows.",
            );
        });
        return;
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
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
    #[cfg(target_arch = "wasm32")]
    {
        let _ = status;
        let spec = SectionCardSpec {
            id: "vodChapters",
            title: tl!("Stream VOD Chapterizer"),
            badge: Some(("Desktop Pro", false)),
            help_id: "ai.help.vodChapters",
            help_tooltip: tl!("Automatically splits streams and VODs into labeled chapters. Available in Orpheus Desktop."),
            collapsible: true,
            default_open: true,
        };
        draw_card(app, ui, &spec, |app, ui, _inner_w| {
            draw_desktop_ai_lock_card(
                app,
                ui,
                "ai.vodChapters.desktopDownload",
                "Smart Chapters",
                "Want Full Offline AI? Unlock Text-to-Video Generation, Auto-Captions, Smart Chapters & Background Removal — 100% free on Windows.",
            );
        });
        return;
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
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

fn cached_video_gen_assessment(ctx: &egui::Context) -> HardwareAssessment {
    let now = ctx.input(|i| i.time);
    let cache_id = egui::Id::unique("ai-video-gen-hw-cache");
    if let Some((saved_at, cached)) = ctx.data(|d| d.get_temp::<(f64, HardwareAssessment)>(cache_id))
        && (now - saved_at).abs() < 10.0
    {
        return cached;
    }
    let profile = ai_video_gen::GpuProfile::detect();
    let assessment = ai_video_gen::classify_hardware(&profile);
    ctx.data_mut(|d| d.insert_temp(cache_id, (now, assessment.clone())));
    assessment
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum VideoQualityPreset {
    Fast,
    Balanced,
    HighDetail,
}

impl VideoQualityPreset {
    fn from_steps(steps: f64) -> Self {
        let s = steps.round() as u32;
        if s <= 10 {
            Self::Fast
        } else if s >= 28 {
            Self::HighDetail
        } else {
            Self::Balanced
        }
    }

    fn steps(self) -> f64 {
        match self {
            Self::Fast => 6.0,
            Self::Balanced => 25.0,
            Self::HighDetail => 30.0,
        }
    }
}

fn video_gen_compat_pill(compat: HardwareCompatibility) -> (&'static str, Color32, Color32) {
    match compat {
        HardwareCompatibility::Optimal => ("Optimal", it::STYLE_EMERALD, it::tint(it::STYLE_EMERALD, 32)),
        HardwareCompatibility::Supported => ("Compatible", it::STYLE_AMBER, it::tint(it::STYLE_AMBER, 32)),
        HardwareCompatibility::Unsupported => ("Limited", it::CORAL_RED, it::tint(it::CORAL_RED, 32)),
    }
}

fn video_gen_compat_tooltip(assessment: &HardwareAssessment) -> String {
    let base = match assessment.compatibility {
        HardwareCompatibility::Optimal => {
            "Your graphics card has plenty of video memory (16 GB+ VRAM) to run the AI video engine at full speed."
        }
        HardwareCompatibility::Supported => {
            "Your system meets all requirements to generate AI videos locally. Because your GPU uses shared system memory during rendering, clips take a few minutes to create — use 'Fast' quality for the quickest results."
        }
        HardwareCompatibility::Unsupported => {
            "Your graphics card has limited video memory (under 8 GB VRAM). Video generation will still work using system RAM, but rendering will be significantly slower."
        }
    };
    match (&assessment.profile.name, assessment.profile.vram_mb) {
        (Some(name), vram) if vram > 0 => format!("{base}\n\nDetected GPU: {name} ({:.1} GB VRAM)", vram as f64 / 1024.0),
        (Some(name), _) => format!("{base}\n\nDetected GPU: {name}"),
        (None, _) => base.to_string(),
    }
}

fn style_card_visuals(style: VideoStylePreset) -> (Icon, Color32, Option<Color32>) {
    match style {
        VideoStylePreset::CinematicMoody => (Icon::Film, it::STYLE_AMBER, None),
        VideoStylePreset::DocumentaryDramatic => (Icon::Camera, it::STYLE_CRIMSON, None),
        VideoStylePreset::CyberNeon => (Icon::Fx, it::STYLE_CYAN, Some(it::STYLE_VIOLET)),
        VideoStylePreset::EerieMist => (Icon::Eye, it::STYLE_EMERALD, None),
        VideoStylePreset::ActionDynamic => (Icon::Adjust, it::STYLE_ORANGE, None),
        VideoStylePreset::SubtleMotionI2v => (Icon::Play, it::STYLE_SAPPHIRE, None),
    }
}

fn current_video_gen_params(ai: &AiToolsState) -> VideoGenParams {
    let (width, height) = ai.video_gen_resolution.dimensions();
    let seed = ai.video_gen_seed.trim().parse::<u64>().unwrap_or(42);
    let steps = (ai.video_gen_steps.round() as u32).clamp(MIN_STEPS, MAX_STEPS);
    VideoGenParams {
        mode: ai.video_gen_mode,
        prompt: ai.video_gen_prompt.clone(),
        negative_prompt: ai.video_gen_negative_prompt.clone(),
        width,
        height,
        frames: ai.video_gen_duration.frames(),
        steps,
        seed,
        reference_image: ai.video_gen_reference_image.clone(),
        style_preset: ai.video_gen_style,
        camera: ai.video_gen_camera,
    }
}

fn random_video_seed() -> u64 {
    use std::hash::{BuildHasher, Hasher};
    let raw = std::collections::hash_map::RandomState::new().build_hasher().finish();
    raw % 1_000_000_000
}

fn load_video_gen_preview_texture(app: &FilmcraftApp, ctx: &egui::Context, path: &str) -> Option<egui::TextureHandle> {
    let key = egui::Id::unique(("ai-video-gen-thumb", path));
    if let Some(cached) = ctx.data(|d| d.get_temp::<Option<egui::TextureHandle>>(key)) {
        return cached;
    }
    let tex = app
        .session
        .media
        .open_file(path, &*app.session.services)
        .ok()
        .and_then(|src| {
            let t = filmcraft_time::Tick(src.info().duration.0 / 4);
            let f = src.video_frame(filmcraft_media::FrameRequest { time: t, scale: 0.25 }).ok()?;
            let img = egui::ColorImage::from_rgba_unmultiplied([f.width as usize, f.height as usize], &f.to_rgba8());
            Some(ctx.load_texture(format!("ai-video-gen-thumb-{path}"), img, egui::TextureOptions::LINEAR))
        })
        .or_else(|| {
            let bytes = std::fs::read(path).ok()?;
            let decoded = image::load_from_memory(&bytes).ok()?.to_rgba8();
            let (w, h) = (decoded.width() as usize, decoded.height() as usize);
            let img = egui::ColorImage::from_rgba_unmultiplied([w, h], decoded.as_raw());
            Some(ctx.load_texture(format!("ai-video-gen-thumb-{path}"), img, egui::TextureOptions::LINEAR))
        });
    ctx.data_mut(|d| d.insert_temp(key, tex.clone()));
    tex
}

fn draw_thumbnail_box(app: &FilmcraftApp, ui: &mut egui::Ui, path: &str, max_w: f32, max_h: f32) {
    let name = std::path::Path::new(path).file_name().and_then(|n| n.to_str()).unwrap_or(path);
    egui::Frame::new()
        .fill(it::BG_CONTROL_ACTIVE)
        .stroke(Stroke::new(1.0, it::BORDER))
        .corner_radius(CornerRadius::same(it::RADIUS_CONTROL))
        .inner_margin(Margin::same(it::SPACE_SM as i8))
        .show(ui, |ui| {
            let inner_w = (max_w - it::SPACE_MD * 2.0).max(60.0);
            ui.set_min_width(inner_w);
            ui.set_max_width(inner_w);
            if let Some(tex) = load_video_gen_preview_texture(app, ui.ctx(), path) {
                let sz = tex.size_vec2();
                let aspect = if sz.y > 0.0 { sz.x / sz.y } else { 16.0 / 9.0 };
                let fit_w = inner_w.min(max_h * aspect);
                let fit_h = (fit_w / aspect).min(max_h);
                ui.add(egui::Image::new((tex.id(), vec2(fit_w.max(32.0), fit_h.max(24.0)))).corner_radius(CornerRadius::same(4)));
                ui.add_space(it::SPACE_XS);
            }
            ui.add(egui::Label::new(egui::RichText::new(name).font(it::font_caption()).color(it::TEXT_MUTED)).truncate()).on_hover_text(path);
        });
}

fn draw_studio_card(ui: &mut egui::Ui, accent_border: Option<Color32>, body: impl FnOnce(&mut egui::Ui, f32)) {
    let outer_w = ui.available_width().max(160.0);
    let inner_w = (outer_w - it::SPACE_MD * 2.0).max(120.0);
    let border = accent_border.unwrap_or(it::BORDER);

    egui::Frame::new()
        .fill(it::STUDIO_CARD_BG)
        .stroke(Stroke::new(1.0, border))
        .corner_radius(CornerRadius::same(it::RADIUS_CARD))
        .inner_margin(Margin::same(it::SPACE_MD as i8))
        .show(ui, |ui| {
            ui.set_min_width(inner_w);
            ui.set_max_width(inner_w);
            ui.spacing_mut().item_spacing = vec2(it::SPACE_SM, it::SPACE_SM);
            body(ui, inner_w);
        });
    ui.add_space(it::SPACE_SM + 2.0);
}

fn draw_video_gen_status_strip(app: &mut FilmcraftApp, ui: &mut egui::Ui, assessment: &HardwareAssessment) -> bool {
    let rt_status = ai_video_gen::current_status(&app.session);
    let installed = ai_video_gen::is_dry_run_env()
        || matches!(rt_status, VideoGenStatus::Ready | VideoGenStatus::Generating { .. })
        || ai_video_gen::is_runtime_installed();
    let (pill_label, pill_fg, pill_fill) = video_gen_compat_pill(assessment.compatibility);
    let dl_prog = active_job_progress(app, app.ui.ai_tools.video_gen_download_job);

    draw_studio_card(ui, Some(it::MIDNIGHT_BORDER), |ui, inner_w| {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing = vec2(it::SPACE_SM, it::SPACE_XS);

            // Left: Icon badge + AI Video Studio title + compact readiness pill
            let badge_r = ui.allocate_exact_size(vec2(24.0, 24.0), Sense::hover()).0;
            it::paint_rounded_gradient(ui.painter(), badge_r, 6.0, it::MIDNIGHT_LEFT, it::MIDNIGHT_RIGHT);
            ui.painter().rect_stroke(badge_r, CornerRadius::same(6), Stroke::new(1.0, it::MIDNIGHT_BORDER_HOVER), StrokeKind::Inside);
            crate::icons::paint(ui.painter(), Rect::from_center_size(badge_r.center(), vec2(13.0, 13.0)), Icon::Film, it::MIDNIGHT_IDLE_TEXT);

            ui.label(egui::RichText::new(tl!("AI Video Studio")).font(it::font_section_title()).color(it::TEXT_PRIMARY));
            ui.add_space(4.0);

            let dot_pill = format!("● {pill_label}");
            let compat_tip = video_gen_compat_tooltip(assessment);
            let pill_r = it::colored_pill(ui, &dot_pill, pill_fg, pill_fill, Some(&compat_tip));
            app.auto.add("ai.videoGen.hardwareBadge", pill_r.rect, pill_label);
        });

        ui.add_space(6.0);
        // Second row: Ready glowing pill or Download Engine button — cleanly separated so the
        // compatibility status pill never collides with the button on narrow panels.
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing = vec2(it::SPACE_SM, it::SPACE_XS);
            if dl_prog.is_some() {
                let pct = dl_prog.as_ref().map_or(0, |p| (p.fraction().clamp(0.0, 1.0) * 100.0).round() as u32);
                let dl_tag = format!("Downloading {pct}%");
                it::colored_pill(ui, &dl_tag, it::MIDNIGHT_GLOW, it::tint(it::MIDNIGHT_GLOW, 34), None);
            } else if installed {
                let ready_r = it::colored_pill(
                    ui,
                    "● Ready",
                    it::STYLE_EMERALD,
                    it::tint(it::STYLE_EMERALD, 36),
                    Some("AI Video Studio engine is installed and ready offline. Click to open the storage folder."),
                );
                ui.painter().rect_stroke(
                    ready_r.rect.expand(1.0),
                    CornerRadius::same(it::RADIUS_PILL),
                    Stroke::new(1.0, it::tint(it::STYLE_EMERALD, 65)),
                    StrokeKind::Inside,
                );
                app.auto.add("ai.videoGen.modelStatus", ready_r.rect, "Ready");
                if ready_r.interact(Sense::click()).clicked()
                    && let Some(dir) = ai_video_gen::ai_video_dir()
                {
                    open_dir_in_os(&dir);
                }
            } else {
                let btn_w = inner_w.min(210.0).max(160.0);
                let clicked = it::ghost_button_sized(
                    ui,
                    &mut app.auto,
                    "ai.videoGen.download",
                    "Download Engine (~12.4 GB)",
                    Some("Downloads Wan 2.2 TI2V-5B + built-in Turbo, Camera & Cinematic LoRA skills into %LOCALAPPDATA%\\Orpheus\\ai-video\\"),
                    Some(btn_w),
                    24.0,
                    true,
                );
                if clicked {
                    let ctx = ui.ctx().clone();
                    let _ = crate::menus::invoke(app, &ctx, "ai.videoGenDownload", json!({}));
                }
            }
        });

        if let Some(ref prog) = dl_prog {
            let done_gb = prog.done.load(Ordering::Relaxed) as f64 / 1_073_741_824.0;
            let total_gb = prog.total.load(Ordering::Relaxed).max(1) as f64 / 1_073_741_824.0;
            let stage = match &rt_status {
                VideoGenStatus::Downloading { stage, .. } if !stage.is_empty() => stage.clone(),
                _ => nonblocking_progress_status(prog, tl!("Downloading video engine…")),
            };
            let label = format!("{stage} ({done_gb:.2}/{total_gb:.1} GB)");
            it::job_progress_bar(ui, &mut app.auto, prog.fraction(), &label, prog, "ai.videoGen.downloadCancel", tl!("Cancel"));
        }

        if let Some(ref err) = app.ui.ai_tools.video_gen_error {
            ui.add(egui::Label::new(egui::RichText::new(err).font(it::font_caption()).color(it::CORAL_RED)).wrap());
        } else if let VideoGenStatus::Error(ref err) = rt_status {
            ui.add(egui::Label::new(egui::RichText::new(err).font(it::font_caption()).color(it::CORAL_RED)).wrap());
        }
    });

    installed
}

fn draw_video_gen_mode_and_reference(app: &mut FilmcraftApp, ui: &mut egui::Ui) {
    let total_w = ui.available_width().max(140.0);
    let mode_opts = [
        SegmentOption::new(VideoGenMode::TextToVideo, "ai.videoGen.mode.t2v", tl!("Create from Text")),
        SegmentOption::new(VideoGenMode::ImageToVideo, "ai.videoGen.mode.i2v", tl!("Animate Image")),
    ];
    if it::segmented(ui, &mut app.auto, total_w, &mut app.ui.ai_tools.video_gen_mode, &mode_opts)
        && app.ui.ai_tools.video_gen_mode == VideoGenMode::ImageToVideo
        && app.ui.ai_tools.video_gen_style == VideoStylePreset::CinematicMoody
    {
        app.ui.ai_tools.video_gen_style = VideoStylePreset::SubtleMotionI2v;
    }
    ui.add_space(it::SPACE_SM + 2.0);

    if app.ui.ai_tools.video_gen_mode != VideoGenMode::ImageToVideo {
        return;
    }

    let outer_w = ui.available_width().max(160.0);
    let inner_w = (outer_w - it::SPACE_MD * 2.0).max(120.0);
    let frame_resp = egui::Frame::new()
        .fill(it::STUDIO_ELEVATED_BG)
        .corner_radius(CornerRadius::same(it::RADIUS_CARD))
        .inner_margin(Margin::same(it::SPACE_MD as i8))
        .show(ui, |ui| {
            ui.set_min_width(inner_w);
            ui.set_max_width(inner_w);
            ui.spacing_mut().item_spacing = vec2(it::SPACE_SM, it::SPACE_SM);

            if let Some(ref ref_path) = app.ui.ai_tools.video_gen_reference_image.clone() {
                draw_thumbnail_box(app, ui, ref_path, inner_w, 120.0);
            } else {
                ui.vertical_centered(|ui| {
                    ui.label(
                        egui::RichText::new(tl!("Choose a starting frame or photo to animate"))
                            .font(it::font_caption())
                            .color(it::TEXT_MUTED),
                    );
                });
            }

            let has_seq = app.session.active_sequence().is_some();
            let has_ref = app.ui.ai_tools.video_gen_reference_image.is_some();
            let clear_w = if has_ref { 28.0 + it::SPACE_SM } else { 0.0 };
            let btn_w = ((inner_w - it::SPACE_SM - clear_w) * 0.5).max(70.0);

            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = it::SPACE_SM;
                if it::ghost_button_sized(
                    ui,
                    &mut app.auto,
                    "ai.videoGen.capturePlayhead",
                    tl!("Capture Frame"),
                    Some(if has_seq {
                        tl!("Capture the current timeline playhead frame to animate")
                    } else {
                        tl!("Open a sequence first")
                    }),
                    Some(btn_w),
                    it::CONTROL_H,
                    has_seq,
                ) {
                    let ctx = ui.ctx().clone();
                    let _ = crate::menus::invoke(app, &ctx, "ai.videoGenCapturePlayhead", json!({}));
                }

                if it::ghost_button_sized(
                    ui,
                    &mut app.auto,
                    "ai.videoGen.browseImage",
                    tl!("Upload Photo"),
                    Some(tl!("Pick a photo from your computer to animate")),
                    Some(btn_w),
                    it::CONTROL_H,
                    true,
                ) {
                    let exts = ["png", "jpg", "jpeg", "webp", "bmp"].into_iter().map(str::to_string).collect();
                    let _ = app.pick(crate::native_dialogs::FileDialog::OpenFiles { exts }, |app, paths| {
                        if let Some(path) = paths.into_iter().next() {
                            app.ui.ai_tools.video_gen_reference_image = Some(path);
                        }
                        Ok(serde_json::Value::Null)
                    });
                }

                if has_ref
                    && it::ghost_button_sized(ui, &mut app.auto, "ai.videoGen.clearRef", "×", Some(tl!("Clear photo")), Some(28.0), it::CONTROL_H, true)
                {
                    app.ui.ai_tools.video_gen_reference_image = None;
                }
            });
        });

    it::paint_dashed_border(ui.painter(), frame_resp.response.rect, it::MIDNIGHT_BORDER_HOVER);
    ui.add_space(it::SPACE_SM + 2.0);
}

fn quick_refine_category(dim: ClarifyingDimension) -> (&'static str, Color32) {
    match dim {
        ClarifyingDimension::CameraMotion => ("Camera", it::STYLE_SLATE_BLUE),
        ClarifyingDimension::Lighting => ("Lighting", it::STYLE_DEEP_INDIGO),
        ClarifyingDimension::Pacing => ("Pace", it::STYLE_TWILIGHT_VIOLET),
    }
}

fn draw_video_gen_quick_refine(app: &mut FilmcraftApp, ui: &mut egui::Ui, inner_w: f32) {
    let questions = ai_video_gen::detect_missing_dimensions(&app.ui.ai_tools.video_gen_prompt, app.ui.ai_tools.video_gen_mode);
    if questions.is_empty() {
        return;
    }

    let toggle_label = format!("Quick Refine ({} suggestions)", questions.len());
    it::collapsible_toggle_row(ui, &mut app.auto, "ai.videoGen.toggleClarify", &toggle_label, &mut app.ui.ai_tools.video_gen_show_clarifications);
    if !app.ui.ai_tools.video_gen_show_clarifications {
        return;
    }

    let box_inner_w = (inner_w - it::SPACE_MD * 2.0).max(80.0);
    egui::Frame::new()
        .fill(it::tint(it::MIDNIGHT_LEFT, 165))
        .stroke(Stroke::new(1.0, it::MIDNIGHT_BORDER))
        .corner_radius(CornerRadius::same(it::RADIUS_CARD))
        .inner_margin(Margin::same(it::SPACE_SM as i8))
        .show(ui, |ui| {
            ui.set_min_width(box_inner_w);
            ui.set_max_width(box_inner_w);
            ui.spacing_mut().item_spacing = vec2(it::SPACE_XS, it::SPACE_XS);

            for (q_idx, q) in questions.iter().enumerate() {
                let (cat_label, accent) = quick_refine_category(q.dimension);
                ui.label(egui::RichText::new(cat_label).font(it::font_caption()).color(it::brighten(accent, 0.35)));
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = vec2(it::SPACE_XS, it::SPACE_XS);
                    for (c_idx, chip) in q.chips.iter().enumerate() {
                        let cid = format!("ai.videoGen.clarify.{q_idx}.{c_idx}");
                        if it::tinted_chip(ui, &mut app.auto, &cid, &chip.label, accent) {
                            app.ui.ai_tools.video_gen_prompt = ai_video_gen::apply_clarifying_chip(&app.ui.ai_tools.video_gen_prompt, &chip.phrase);
                        }
                    }
                });
            }
        });
}

fn draw_video_gen_prompt_section(app: &mut FilmcraftApp, ui: &mut egui::Ui) {
    let placeholder = match app.ui.ai_tools.video_gen_mode {
        VideoGenMode::TextToVideo => "Describe what you want to see... e.g. A black cat walking down a rainy neon street at night",
        VideoGenMode::ImageToVideo => "Describe how the photo should move... e.g. Gentle wind swaying hair with a slow zoom-in",
    };

    draw_studio_card(ui, None, |ui, inner_w| {
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new(tl!("Your Idea")).font(it::font_value_semibold()).color(it::TEXT_PRIMARY));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let refine_spec = it::GradientButtonSpec {
                    id: "ai.videoGen.enhancePrompt",
                    icon: Some(Icon::Adjust),
                    text: tl!("Refine Prompt"),
                    left: it::MIDNIGHT_LEFT,
                    right: it::MIDNIGHT_RIGHT,
                    border: Some(it::MIDNIGHT_BORDER_HOVER),
                    glow: Some(it::MIDNIGHT_GLOW),
                    width: Some(122.0),
                    height: 26.0,
                    enabled: true,
                    tooltip: Some("Refines your description with structured lighting, camera movement, and quick-refine chips"),
                };
                if it::gradient_button(ui, &mut app.auto, &refine_spec) {
                    let llm_url = app.ui.ai_tools.all_in_one_ollama_url.trim();
                    let llm_opt = (!llm_url.is_empty()).then_some(llm_url);
                    let res = ai_video_gen::enhance_video_prompt_with_llm_and_camera(
                        &app.ui.ai_tools.video_gen_prompt,
                        app.ui.ai_tools.video_gen_style,
                        app.ui.ai_tools.video_gen_mode,
                        app.ui.ai_tools.video_gen_camera,
                        llm_opt,
                    );
                    app.ui.ai_tools.video_gen_prompt = res.enhanced_prompt;
                    app.ui.ai_tools.video_gen_negative_prompt = res.negative_prompt;
                    app.ui.ai_tools.video_gen_show_clarifications = true;
                }
            });
        });

        let prompt_resp = it::multiline_input(ui, &mut app.ui.ai_tools.video_gen_prompt, placeholder, inner_w, 86.0);
        app.auto.add("ai.videoGen.prompt", prompt_resp.rect, tl!("Prompt"));

        draw_video_gen_quick_refine(app, ui, inner_w);
    });
}

fn draw_video_gen_style_grid(app: &mut FilmcraftApp, ui: &mut egui::Ui) {
    draw_studio_card(ui, None, |ui, inner_w| {
        ui.label(egui::RichText::new(tl!("Style & Effects")).font(it::font_value_semibold()).color(it::TEXT_PRIMARY));

        let tile_w = ((inner_w - it::SPACE_SM) * 0.5).max(108.0);
        for pair in VideoStylePreset::ALL.chunks(2) {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = it::SPACE_SM;
                for &style in pair {
                    let (icon, accent, secondary) = style_card_visuals(style);
                    let auto_id = format!("ai.videoGen.style.{}", style.as_id());
                    let spec = it::StyleCardSpec {
                        auto_id: &auto_id,
                        title: style.label(),
                        subtitle: style.subtitle(),
                        icon,
                        accent,
                        secondary_accent: secondary,
                        selected: app.ui.ai_tools.video_gen_style == style,
                        width: tile_w,
                    };
                    if it::style_effect_card(ui, &mut app.auto, &spec) {
                        app.ui.ai_tools.video_gen_style = style;
                    }
                }
            });
        }
    });
}

fn draw_video_gen_format_controls(app: &mut FilmcraftApp, ui: &mut egui::Ui) {
    draw_studio_card(ui, None, |ui, _inner_w| {
        let resolution_choices = [
            (VideoResolutionPreset::Wide832x480, VideoResolutionPreset::Wide832x480.label()),
            (VideoResolutionPreset::Vertical480x832, VideoResolutionPreset::Vertical480x832.label()),
            (VideoResolutionPreset::Sd720x480, VideoResolutionPreset::Sd720x480.label()),
            (VideoResolutionPreset::Hd1280x720, VideoResolutionPreset::Hd1280x720.label()),
        ];
        it::combo_row(
            ui,
            &mut app.auto,
            "ai-video-gen-resolution",
            "ai.videoGen.resolution",
            tl!("Resolution"),
            &resolution_choices,
            &mut app.ui.ai_tools.video_gen_resolution,
        );

        let dur_opts = [
            SegmentOption::new(VideoDurationPreset::Sec3, "ai.videoGen.dur.3s", "3 sec"),
            SegmentOption::new(VideoDurationPreset::Sec5, "ai.videoGen.dur.5s", "5 sec"),
        ];
        it::setting_row(ui, tl!("Duration"), |ui, ctrl_w| {
            it::segmented(ui, &mut app.auto, ctrl_w, &mut app.ui.ai_tools.video_gen_duration, &dur_opts);
        });

        let mut quality = VideoQualityPreset::from_steps(app.ui.ai_tools.video_gen_steps);
        let quality_opts = [
            SegmentOption::new(VideoQualityPreset::Fast, "ai.videoGen.quality.fast", "Fast"),
            SegmentOption::new(VideoQualityPreset::Balanced, "ai.videoGen.quality.balanced", "Balanced"),
            SegmentOption::new(VideoQualityPreset::HighDetail, "ai.videoGen.quality.high", "High Detail"),
        ];
        it::setting_row(ui, tl!("Quality"), |ui, ctrl_w| {
            if it::segmented(ui, &mut app.auto, ctrl_w, &mut quality, &quality_opts) {
                app.ui.ai_tools.video_gen_steps = quality.steps();
            }
        });

        let camera_choices = [
            (VideoCameraPreset::Auto, VideoCameraPreset::Auto.label()),
            (VideoCameraPreset::SlowPushIn, VideoCameraPreset::SlowPushIn.label()),
            (VideoCameraPreset::DroneOrbit, VideoCameraPreset::DroneOrbit.label()),
            (VideoCameraPreset::FpvFlyThrough, VideoCameraPreset::FpvFlyThrough.label()),
            (VideoCameraPreset::CrashZoom, VideoCameraPreset::CrashZoom.label()),
            (VideoCameraPreset::Handheld, VideoCameraPreset::Handheld.label()),
            (VideoCameraPreset::StaticTripod, VideoCameraPreset::StaticTripod.label()),
        ];
        it::combo_row(
            ui,
            &mut app.auto,
            "ai-video-gen-camera",
            "ai.videoGen.camera",
            tl!("Camera"),
            &camera_choices,
            &mut app.ui.ai_tools.video_gen_camera,
        );
    });
}

fn draw_video_gen_hero_and_output(app: &mut FilmcraftApp, ui: &mut egui::Ui, assessment: &HardwareAssessment, installed: bool) {
    let params = current_video_gen_params(&app.ui.ai_tools);
    let est = ai_video_gen::estimate_render_time(&assessment.profile, &params);
    let eta_badge = ai_video_gen::format_render_time(est);

    if let Some(prog) = active_job_progress(app, app.ui.ai_tools.video_gen_generate_job) {
        let shown = nonblocking_progress_status(&prog, tl!("Creating your video…"));
        it::animated_gradient_progress_card(ui, &mut app.auto, prog.fraction(), &shown, &prog, "ai.videoGen.cancel", tl!("Cancel"));
    } else {
        let backend_ready = installed || (app.ui.ai_tools.video_gen_use_custom_endpoint && !app.ui.ai_tools.video_gen_custom_endpoint.trim().is_empty());
        let input_ready = match params.mode {
            VideoGenMode::TextToVideo => !params.prompt.trim().is_empty(),
            VideoGenMode::ImageToVideo => params.reference_image.is_some(),
        };
        let ready = backend_ready && input_ready && app.ui.ai_tools.video_gen_download_job.is_none();
        let locked = !backend_ready;
        let tip = if locked {
            Some("Download the ~12.4 GB AI Video Studio engine above first, or connect a custom server in Advanced Settings")
        } else if !input_ready {
            Some(match params.mode {
                VideoGenMode::TextToVideo => "Describe what you want to see in Your Idea first",
                VideoGenMode::ImageToVideo => "Capture a frame or upload a photo first",
            })
        } else {
            None
        };

        let cta = it::HeroCtaSpec {
            id: "ai.videoGen.generate",
            eta_auto_id: "ai.videoGen.estimatedTime",
            icon: Some(if locked { Icon::Lock } else { Icon::Film }),
            label: if locked { tl!("Download Engine to Generate") } else { tl!("Generate Video") },
            eta_badge: &eta_badge,
            enabled: ready,
            locked,
            disabled_tip: tip,
        };
        if it::hero_generate_cta(ui, &mut app.auto, &cta) {
            let ctx = ui.ctx().clone();
            let payload = json!({
                "mode": params.mode.as_id(),
                "prompt": params.prompt,
                "negativePrompt": params.negative_prompt,
                "resolution": app.ui.ai_tools.video_gen_resolution.as_id(),
                "width": params.width,
                "height": params.height,
                "durationSec": app.ui.ai_tools.video_gen_duration.seconds(),
                "frames": params.frames,
                "steps": params.steps,
                "seed": params.seed,
                "referenceImage": params.reference_image,
                "stylePreset": params.style_preset.as_id(),
                "camera": params.camera.as_id(),
                "useCustomEndpoint": app.ui.ai_tools.video_gen_use_custom_endpoint,
                "customEndpoint": app.ui.ai_tools.video_gen_custom_endpoint,
            });
            let _ = crate::menus::invoke(app, &ctx, "ai.videoGenGenerate", payload);
        }
    }

    ui.add_space(it::SPACE_SM + 2.0);

    let output_path = app
        .ui
        .ai_tools
        .video_gen_last_output
        .clone()
        .or_else(|| app.session.ai_video_gen_state.lock().unwrap_or_else(PoisonError::into_inner).last_output_path.clone());
    if let Some(out_path) = output_path {
        draw_studio_card(ui, Some(it::tint(it::STYLE_EMERALD, 110)), |ui, inner_w| {
            ui.label(egui::RichText::new(tl!("Generated Clip Ready")).font(it::font_value_semibold()).color(it::STYLE_EMERALD));
            draw_thumbnail_box(app, ui, &out_path, inner_w, 136.0);
            let has_seq = app.session.active_sequence().is_some();
            let add_spec = it::GradientButtonSpec {
                id: "ai.videoGen.insertAtPlayhead",
                icon: Some(Icon::Insert),
                text: tl!("Add to Timeline"),
                left: it::STYLE_EMERALD,
                right: it::STYLE_EMERALD_DEEP,
                border: Some(it::tint(it::STYLE_EMERALD, 160)),
                glow: Some(it::STYLE_EMERALD),
                width: Some(inner_w),
                height: it::PRIMARY_BTN_H,
                enabled: has_seq,
                tooltip: if has_seq { Some("Insert generated clip at the current playhead") } else { Some(tl!("Open a sequence first")) },
            };
            if it::gradient_button(ui, &mut app.auto, &add_spec) {
                let ctx = ui.ctx().clone();
                let _ = crate::menus::invoke(app, &ctx, "ai.videoGenInsertAtPlayhead", json!({ "path": out_path }));
            }
        });
    }
}

fn draw_video_gen_advanced_settings(app: &mut FilmcraftApp, ui: &mut egui::Ui) {
    draw_studio_card(ui, None, |ui, inner_w| {
        it::collapsible_toggle_row(
            ui,
            &mut app.auto,
            "ai.videoGen.toggleAdvanced",
            tl!("Advanced Settings"),
            &mut app.ui.ai_tools.video_gen_show_advanced,
        );
        if !app.ui.ai_tools.video_gen_show_advanced {
            return;
        }

        it::inline_divider(ui);

        it::setting_row(ui, tl!("Seed"), |ui, ctrl_w| {
            let rand_w = 32.0;
            let input_w = (ctrl_w - rand_w - it::SPACE_SM).max(60.0);
            ui.spacing_mut().item_spacing.x = it::SPACE_SM;
            let r = it::text_input(ui, &mut app.ui.ai_tools.video_gen_seed, "42", input_w);
            app.auto.add("ai.videoGen.seed", r.rect, tl!("Seed"));
            if it::ghost_button_sized(ui, &mut app.auto, "ai.videoGen.seedRandom", "🎲", Some(tl!("Randomize Seed")), Some(rand_w), it::CONTROL_H, true) {
                app.ui.ai_tools.video_gen_seed = random_video_seed().to_string();
            }
        });

        ui.label(egui::RichText::new(tl!("Negative Prompt")).font(it::font_caption()).color(it::TEXT_MUTED));
        let neg_resp = it::multiline_input(
            ui,
            &mut app.ui.ai_tools.video_gen_negative_prompt,
            ai_video_gen::DEFAULT_NEGATIVE_PROMPT,
            inner_w,
            64.0,
        );
        app.auto.add("ai.videoGen.negativePrompt", neg_resp.rect, tl!("Negative Prompt"));

        it::inline_divider(ui);

        it::checkbox(
            ui,
            &mut app.auto,
            "ai.videoGen.useCustomEndpoint",
            &mut app.ui.ai_tools.video_gen_use_custom_endpoint,
            tl!("Custom Local Server (Wan2GP / ComfyUI)"),
            Some("Connect to an already running local Wan2GP or ComfyUI server instead of downloading the local engine"),
        );

        let test_w = 56.0;
        let url_w = (inner_w - test_w - it::SPACE_SM).max(80.0);
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = it::SPACE_SM;
            let r = it::text_input(ui, &mut app.ui.ai_tools.video_gen_custom_endpoint, ai_video_gen::DEFAULT_CUSTOM_ENDPOINT, url_w);
            app.auto.add("ai.videoGen.customEndpoint", r.rect, tl!("Server URL"));
            if it::ghost_button_sized(
                ui,
                &mut app.auto,
                "ai.videoGen.testEndpoint",
                tl!("Test"),
                Some("Test local server connection"),
                Some(test_w),
                it::CONTROL_H,
                true,
            ) {
                let url = app.ui.ai_tools.video_gen_custom_endpoint.clone();
                match ai_video_gen::probe_custom_endpoint(&url) {
                    Ok(msg) => app.ui.ai_tools.video_gen_endpoint_status = Some((true, msg)),
                    Err(err) => app.ui.ai_tools.video_gen_endpoint_status = Some((false, err)),
                }
            }
        });

        if let Some((ok, ref msg)) = app.ui.ai_tools.video_gen_endpoint_status {
            let col = if ok { it::STYLE_EMERALD } else { it::CORAL_RED };
            ui.add(egui::Label::new(egui::RichText::new(msg).font(it::font_caption()).color(col)).wrap());
        }
    });
}

fn draw_ai_video_gen_tab(app: &mut FilmcraftApp, ui: &mut egui::Ui, _status: &SubtitleStatus) {
    #[cfg(target_arch = "wasm32")]
    {
        draw_desktop_ai_lock_card(
            app,
            ui,
            "ai.videoGen.desktopDownload",
            "Text-to-Video Generation",
            "Want Full Offline AI? Unlock Text-to-Video Generation, Auto-Captions, Smart Chapters & Background Removal — 100% free on Windows.",
        );
        return;
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        let assessment = cached_video_gen_assessment(ui.ctx());
        let installed = draw_video_gen_status_strip(app, ui, &assessment);
        draw_video_gen_mode_and_reference(app, ui);
        draw_video_gen_prompt_section(app, ui);
        draw_video_gen_style_grid(app, ui);
        draw_video_gen_format_controls(app, ui);
        draw_video_gen_hero_and_output(app, ui, &assessment, installed);
        draw_video_gen_advanced_settings(app, ui);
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
    #[cfg(target_arch = "wasm32")]
    {
        let _ = status;
        let spec = SectionCardSpec {
            id: "smartTriggers",
            title: tl!("AI Smart Triggers"),
            badge: Some(("Desktop Pro", false)),
            help_id: "ai.help.smartTriggers",
            help_tooltip: tl!("Adds zoom punch-ins, SFX accents, and callout markers on key speech moments. Available in Orpheus Desktop."),
            collapsible: true,
            default_open: true,
        };
        draw_card(app, ui, &spec, |app, ui, _inner_w| {
            draw_desktop_ai_lock_card(
                app,
                ui,
                "ai.smartTriggers.desktopDownload",
                "Smart Triggers",
                "Automatically add zoom punch-ins, sound effects, and callout markers on key moments offline in Orpheus Desktop — 100% free on Windows.",
            );
        });
        return;
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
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
                "async": !cfg!(target_arch = "wasm32"),
            });
            let _ = crate::menus::invoke(app, &ctx, "ai.removePauses", params);
        }
    });
}

fn draw_subtitles_card(app: &mut FilmcraftApp, ui: &mut egui::Ui, status: &SubtitleStatus) {
    #[cfg(target_arch = "wasm32")]
    {
        let _ = status;
        let spec = SectionCardSpec {
            id: "subtitles",
            title: tl!("AI Subtitles"),
            badge: Some(("Desktop Pro", false)),
            help_id: "ai.help.subtitles",
            help_tooltip: tl!("Transcribes speech offline into timed captions on the timeline. Available in Orpheus Desktop."),
            collapsible: true,
            default_open: true,
        };
        draw_card(app, ui, &spec, |app, ui, _inner_w| {
            draw_desktop_ai_lock_card(
                app,
                ui,
                "ai.subtitles.desktopDownload",
                "Auto-Captions",
                "Want Full Offline AI? Unlock Text-to-Video Generation, Auto-Captions, Smart Chapters & Background Removal — 100% free on Windows.",
            );
        });
        return;
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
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

        let tabs = [AiToolsTab::AiVideoGen, AiToolsTab::AudioText, AiToolsTab::VideoVisuals];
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

        // Also render AI Video Studio in Animate Image mode with Quick Refine and Advanced Settings expanded.
        app.ui.ai_tools.active_tab = AiToolsTab::AiVideoGen;
        app.ui.ai_tools.video_gen_mode = VideoGenMode::ImageToVideo;
        app.ui.ai_tools.video_gen_style = VideoStylePreset::CyberNeon;
        app.ui.ai_tools.video_gen_show_clarifications = true;
        app.ui.ai_tools.video_gen_show_advanced = true;
        let raw = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(pos2(0.0, 0.0), vec2(420.0, 760.0))),
            ..Default::default()
        };
        let mut out = ctx.run_ui(raw, |ui| {
            show(&mut app, ui, Rect::from_min_size(pos2(0.0, 0.0), vec2(420.0, 760.0)));
        });
        out.textures_delta.clear();

        // Verify key AI Video Studio automation bindings exist across the redesigned surface.
        assert!(app.auto.elements.iter().any(|e| e.id == "ai.videoGen.hardwareBadge"));
        assert!(app.auto.elements.iter().any(|e| e.id == "ai.videoGen.style.cyberNeon"));
        assert!(app.auto.elements.iter().any(|e| e.id == "ai.videoGen.enhancePrompt" && e.label == "Refine Prompt"));
        assert!(app.auto.elements.iter().any(|e| e.id == "ai.videoGen.quality.balanced"));
        assert!(app.auto.elements.iter().any(|e| e.id == "ai.videoGen.camera"));
        assert!(app.auto.elements.iter().any(|e| e.id == "ai.videoGen.generate"));
        assert!(app.auto.elements.iter().any(|e| e.id == "ai.videoGen.toggleAdvanced"));
    }

    #[test]
    fn desktop_ai_lock_card_opens_releases_url() {
        let opened = std::rc::Rc::new(std::cell::RefCell::new(Vec::<String>::new()));
        let rec = opened.clone();
        let mut app = crate::FilmcraftApp::new(filmcraft_engine::Session::default());
        app.hooks.open_url = Some(Box::new(move |u: &str| {
            rec.borrow_mut().push(u.to_string());
            Ok(())
        }));
        let ctx = egui::Context::default();
        let rect = Rect::from_min_size(pos2(0.0, 0.0), vec2(360.0, 260.0));
        let mut time = 0.0;
        let mut frame = |app: &mut crate::FilmcraftApp, events: Vec<egui::Event>| {
            app.auto.begin_frame();
            time += 0.05;
            let raw = egui::RawInput {
                time: Some(time),
                screen_rect: Some(rect),
                events,
                ..Default::default()
            };
            let mut out = ctx.run_ui(raw, |ui| {
                draw_desktop_ai_lock_card(
                    app,
                    ui,
                    "ai.videoGen.desktopDownload",
                    "Text-to-Video Generation",
                    "Want Full Offline AI? Unlock Text-to-Video Generation, Auto-Captions, Smart Chapters & Background Removal — 100% free on Windows.",
                );
            });
            out.textures_delta.clear();
        };

        for _ in 0..2 {
            frame(&mut app, Vec::new());
        }
        let btn = app
            .auto
            .elements
            .iter()
            .find(|e| e.id == "ai.videoGen.desktopDownload")
            .expect("desktop download CTA registered");
        let center = pos2(btn.rect[0] + btn.rect[2] / 2.0, btn.rect[1] + btn.rect[3] / 2.0);
        let press = |pressed| egui::Event::PointerButton {
            pos: center,
            button: egui::PointerButton::Primary,
            pressed,
            modifiers: Default::default(),
        };
        for evs in [vec![egui::Event::PointerMoved(center)], vec![press(true)], vec![press(false)], Vec::new()] {
            frame(&mut app, evs);
        }
        assert_eq!(*opened.borrow(), vec![crate::links::DESKTOP_RELEASES_URL.to_string()]);
    }
}

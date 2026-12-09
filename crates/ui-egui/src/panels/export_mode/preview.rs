use super::settings::{DragOptions, combo, drag};
use super::{
    Align2, CUSTOM, Color32, ExportUi, FilmcraftApp, FrameKey, Rect, Reg, Scaling, Sense, Target, Tick, Tokens, active_export_job, export_params, format_bytes,
    is_export_busy, json, output_path, pos2, vec2,
};

// ---------------------------------------------------------------------------------------------
// right: preview, range, summary, buttons
// ---------------------------------------------------------------------------------------------

pub(crate) const RANGES: [(&str, &str); 4] = [("entire", "Entire Source"), ("inOut", "Source In/Out"), ("workArea", "Work Area"), ("custom", "Custom")];

pub(super) fn preview_column(app: &mut FilmcraftApp, ui: &mut egui::Ui, rect: Rect, seq_id: filmcraft_engine::project::ItemId) {
    let t = app.tokens;
    let mut reg = Reg::default();
    let Some(q) = app.session.active_sequence().cloned() else { return };
    let rate = q.settings.frame_rate;
    // preview (aspect of the output frame)
    let r = app.ui.export.settings.resolve(q.settings.width, q.settings.height, rate, q.settings.sample_rate);
    let pv_area = Rect::from_min_size(rect.min + vec2(14.0, 14.0), vec2(rect.width() - 28.0, (rect.height() * 0.42).max(160.0)));
    let pic = crate::panels::monitor::fit(pv_area, r.width as f32, r.height as f32);
    ui.painter().rect_filled(pic, 0.0, Color32::BLACK);
    if app.ui.export.settings.has_video() {
        let frame = rate.frame_at(app.session.playhead());
        let key = FrameKey { target: Target::Sequence(seq_id), frame, size: 500, revision: app.session.revision, draft: false };
        let project = app.session.project.clone();
        app.frames.request(key, rate.tick_of(frame), 0.5, &project, 0);
        if let Some(img) = app.frames.get(&key) {
            let ctx = ui.ctx().clone();
            let tex = app.texture_for(&ctx, "export-preview", key, &img);
            let inner = match app.ui.export.settings.scaling {
                Scaling::StretchToFill => pic,
                Scaling::ScaleToFit => crate::panels::monitor::fit(pic, q.settings.width as f32, q.settings.height as f32),
                Scaling::ScaleToFill => {
                    let s = (pic.width() / q.settings.width as f32).max(pic.height() / q.settings.height as f32);
                    Rect::from_center_size(pic.center(), vec2(q.settings.width as f32 * s, q.settings.height as f32 * s))
                }
            };
            ui.painter().with_clip_rect(pic).image(tex, inner, Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)), Color32::WHITE);
        }
    } else {
        ui.painter().text(pic.center(), Align2::CENTER_CENTER, tl!("Audio only"), Tokens::ui(13.0), t.text_dim);
    }
    reg.add("export.preview", pic, "Preview");
    let busy = is_export_busy(app);
    let active_job = active_export_job(app);
    let queue_active = app.session.export_queue.is_active();
    // range + scaling
    let mut child = ui.new_child(
        egui::UiBuilder::new()
            .max_rect(Rect::from_min_max(pos2(rect.min.x + 14.0, pv_area.max.y + 8.0), pos2(rect.max.x - 14.0, rect.max.y - 50.0)))
            .id_salt("export-right"),
    );
    let ex = &mut app.ui.export;
    let has_work_area = q.work_area.is_some();
    child.add_enabled_ui(!busy, |child| {
        child.horizontal_wrapped(|ui| {
            ui.label(egui::RichText::new(tl!("Range")).color(t.text_dim));
            let cur = RANGES.iter().find(|(k, _)| *k == ex.range).map(|x| x.1).unwrap_or("Entire Source");
            let labels: Vec<(String, bool)> = RANGES.iter().map(|(k, l)| (l.to_string(), *k != "workArea" || has_work_area)).collect();
            if let Some(i) = combo(ui, &mut reg, "export.range", cur, &labels, 140.0) {
                ex.range = RANGES[i].0.into();
            }
            if ex.range == "custom" {
                drag(ui, &mut reg, "export.range.start", &mut ex.custom_start, DragOptions { range: 0.0..=86_400.0, speed: 0.04, suffix: " s", decimals: 2 });
                drag(ui, &mut reg, "export.range.end", &mut ex.custom_end, DragOptions { range: 0.0..=86_400.0, speed: 0.04, suffix: " s", decimals: 2 });
            }
            let (start, end) = range_ticks(ex, &q);
            let span = filmcraft_time::TimeRange::from_bounds(start, end);
            let frames = rate.frame_at(end - Tick(1)).saturating_add(1).saturating_sub(rate.frame_at(start)).max(0);
            let seconds = format!("{:.3}", span.duration.seconds());
            let label = if frames == 1 {
                tlf!("1 frame ({seconds} s)", seconds = seconds)
            } else {
                tlf!("{frames} frames ({seconds} s)", frames = frames, seconds = seconds)
            };
            let resp = ui.label(egui::RichText::new(&label).color(t.text_dim));
            reg.add("export.range.duration", resp.rect, label);
        });
        let (start, end) = range_ticks(ex, &q);
        if ex.range == "inOut" && filmcraft_engine::export_tools::single_frame_in_out(&q, filmcraft_time::TimeRange::from_bounds(start, end)) {
            let warning = tl!("Source In/Out is only 1 frame. Choose Entire Source to export the whole sequence.");
            let resp = child.add(egui::Label::new(egui::RichText::new(warning).color(t.danger)).wrap());
            reg.add("export.range.warning", resp.rect, warning);
        }
        if ex.settings.has_video() {
            child.horizontal(|ui| {
                ui.label(egui::RichText::new(tl!("Scaling")).color(t.text_dim));
                let o = [
                    (Scaling::ScaleToFit, tl!("Scale To Fit")),
                    (Scaling::ScaleToFill, tl!("Scale To Fill")),
                    (Scaling::StretchToFill, tl!("Stretch To Fill")),
                ];
                let cur = o.iter().find(|(x, _)| *x == ex.settings.scaling).map_or(o[0].1, |x| x.1);
                let labels: Vec<(String, bool)> = o.iter().map(|(_, l)| (l.to_string(), true)).collect();
                if let Some(i) = combo(ui, &mut reg, "export.scaling", cur, &labels, 140.0) {
                    ex.settings.scaling = o[i].0;
                }
            });
        }
    });
    // summary
    let range = range_ticks(ex, &q);
    let sum = ex.settings.summary(q.settings.width, q.settings.height, rate, q.settings.sample_rate, range.1 - range.0);
    child.add_space(8.0);
    let resp = egui::Frame::NONE
        .fill(t.field_bg)
        .corner_radius(4.0)
        .inner_margin(egui::Margin::same(10))
        .show(&mut child, |ui| {
            ui.set_width(ui.available_width());
            ui.label(egui::RichText::new(tl!("Summary")).strong());
            egui::Grid::new("export-summary-grid").num_columns(2).spacing(vec2(10.0, 3.0)).show(ui, |ui| {
                let line = |ui: &mut egui::Ui, k: &str, v: &str| {
                    ui.label(egui::RichText::new(crate::i18n::t(k)).color(t.text_dim).size(11.5));
                    ui.add(egui::Label::new(egui::RichText::new(v).size(11.5)).wrap_mode(egui::TextWrapMode::Wrap).halign(egui::Align::Min));
                    ui.end_row();
                };
                line(ui, "Output", &output_path(ex));
                line(ui, "", &sum.format);
                line(ui, "", &sum.video);
                line(ui, "", &sum.audio);
                line(
                    ui,
                    "Source",
                    &tlf!(
                        "Sequence, {w}x{h}, {fps} fps, {rate} Hz",
                        w = q.settings.width,
                        h = q.settings.height,
                        fps = rate.label(),
                        rate = q.settings.sample_rate
                    ),
                );
                line(
                    ui,
                    "Range",
                    &format!(
                        "{} ({:.2} s)",
                        crate::i18n::t(RANGES.iter().find(|(k, _)| *k == ex.range).map(|x| x.1).unwrap_or("")),
                        (range.1 - range.0).seconds()
                    ),
                );
            });
        })
        .response;
    reg.add("export.summary", resp.rect, sum.video.clone());
    child.add_space(4.0);
    let est = child.label(egui::RichText::new(tlf!("Estimated file size: {size}", size = format_bytes(sum.estimated_bytes))).color(t.text_dim));
    reg.add("export.estimate", est.rect, sum.estimated_size.clone());

    // Chapter ranges are clamped to the sequence; a hand-made chapter without a duration runs to the next one.
    let chapter_markers = filmcraft_engine::vod_chapters::chapter_export_ranges(&q.markers, q.duration());
    let mut batch_export_clicked = false;
    if !chapter_markers.is_empty() {
        child.add_space(6.0);
        child.horizontal_wrapped(|ui| {
            let batch_btn = ui.add_enabled(!busy && !queue_active, egui::Button::new(tl!("Export All Chapters as Separate Videos")));
            reg.add("export.chapters.exportAll", batch_btn.rect, "Export All Chapters as Separate Videos");
            batch_export_clicked = batch_btn.clicked();
        });
        if queue_active {
            let done_cnt = app.session.export_queue.items.iter().filter(|it| matches!(it.status, filmcraft_engine::export_tools::QueueStatus::Done)).count();
            let total_cnt = app.session.export_queue.items.len().max(1);
            let cur = (done_cnt + 1).min(total_cnt);
            child.label(egui::RichText::new(tlf!("Chapter {cur}/{total}…", cur = cur, total = total_cnt)).color(t.accent).size(11.5));
        }
    }

    child.add_space(6.0);
    let mut nle_xml_clicked = false;
    let mut nle_edl_clicked = false;
    child.horizontal_wrapped(|ui| {
        let xml_btn = ui.add(egui::Button::new(tl!("Export Premiere / Resolve (.xml)")));
        reg.add("export.premiereXml", xml_btn.rect, "Export Premiere / Resolve (.xml)");
        nle_xml_clicked = xml_btn.clicked();

        let edl_btn = ui.add(egui::Button::new(tl!("Export VEGAS Pro (.edl)")));
        reg.add("export.vegasEdl", edl_btn.rect, "Export VEGAS Pro (.edl)");
        nle_edl_clicked = edl_btn.clicked();
    });

    // Live export progress bar or latest export outcome (visible inline in Export mode, especially on web).
    if let Some(ref job) = active_job {
        let frac = job.progress.fraction().clamp(0.0, 1.0);
        let pct = (frac * 100.0).round() as u32;
        let eta_txt = job
            .progress
            .eta()
            .map(|s| format!(" · ~{}s left", s.as_secs_f64().ceil().max(1.0) as u64))
            .unwrap_or_default();
        child.add_space(8.0);
        egui::Frame::NONE
            .fill(t.field_bg)
            .stroke(egui::Stroke::new(1.0, t.accent))
            .corner_radius(6.0)
            .inner_margin(egui::Margin::same(10))
            .show(&mut child, |ui| {
                ui.set_width(ui.available_width());
                ui.horizontal(|ui| {
                    ui.label(egui::RichText::new(format!("Exporting… {pct}%{eta_txt}")).strong().size(12.0));
                });
                ui.add_space(4.0);
                ui.add(egui::ProgressBar::new(frac).desired_height(8.0).animate(true));
            });
    } else if let Some(last_export) = app.session.jobs.iter().rev().find(|j| j.label.starts_with("Export ") && j.progress.finished.load(std::sync::atomic::Ordering::Relaxed)) {
        let err_msg = last_export
            .progress
            .error
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
            .or_else(|| {
                last_export
                    .result
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .as_ref()
                    .and_then(|r| r.as_ref().err().cloned())
            });
        if let Some(err) = err_msg {
            child.add_space(8.0);
            egui::Frame::NONE
                .fill(Color32::from_rgba_unmultiplied(239, 68, 68, 28))
                .stroke(egui::Stroke::new(1.0, t.danger))
                .corner_radius(6.0)
                .inner_margin(egui::Margin::same(10))
                .show(&mut child, |ui| {
                    ui.set_width(ui.available_width());
                    ui.label(egui::RichText::new("Export failed").strong().color(t.danger).size(12.0));
                    ui.add(egui::Label::new(egui::RichText::new(err).color(t.text).size(11.5)).wrap());
                });
        } else if cfg!(target_arch = "wasm32") {
            child.add_space(8.0);
            egui::Frame::NONE
                .fill(Color32::from_rgba_unmultiplied(16, 185, 129, 24))
                .stroke(egui::Stroke::new(1.0, Color32::from_rgb(16, 185, 129)))
                .corner_radius(6.0)
                .inner_margin(egui::Margin::same(8))
                .show(&mut child, |ui| {
                    ui.set_width(ui.available_width());
                    ui.label(
                        egui::RichText::new("Export complete — your browser download has started.")
                            .color(Color32::from_rgb(110, 231, 183))
                            .size(11.5),
                    );
                });
        }
    }
    // buttons
    let go = Rect::from_min_size(pos2(rect.max.x - 120.0, rect.max.y - 44.0), vec2(104.0, 30.0));
    let queue = Rect::from_min_size(pos2(go.min.x - 132.0, go.min.y), vec2(122.0, 30.0));
    let qresp = ui.interact(queue, egui::Id::unique("export-queue-send"), if busy { Sense::hover() } else { Sense::click() });
    let stroke_color = if busy {
        t.text_faint
    } else if qresp.hovered() {
        t.text
    } else {
        t.text_dim
    };
    let text_color = if busy { t.text_faint } else { t.text };
    ui.painter().rect_stroke(queue, 15.0, egui::Stroke::new(1.0, stroke_color), egui::StrokeKind::Inside);
    ui.painter().text(queue.center(), Align2::CENTER_CENTER, tl!("Send to Queue"), Tokens::semibold(12.5), text_color);
    reg.add("export.sendToQueue", queue, "Send to Queue");

    let button_label = if queue_active {
        tl!("Exporting")
    } else if active_job.is_some() {
        tl!("Cancel")
    } else {
        tl!("Export")
    };
    let go_enabled = !queue_active;
    let resp = ui.interact(go, egui::Id::unique("export-go"), if go_enabled { Sense::click() } else { Sense::hover() });
    let fill_color = if !go_enabled {
        t.field_bg
    } else if active_job.is_some() {
        t.danger
    } else if resp.hovered() {
        t.accent_hover
    } else {
        t.accent
    };
    ui.painter().rect_filled(go, 15.0, fill_color);
    ui.painter().text(go.center(), Align2::CENTER_CENTER, button_label, Tokens::semibold(13.0), if go_enabled { Color32::WHITE } else { t.text_faint });
    reg.add("export.button", go, button_label);
    reg.flush(app);

    if resp.clicked() && go_enabled {
        if let Some(job) = active_job {
            job.progress.cancel.store(true, std::sync::atomic::Ordering::Relaxed);
        } else {
            let r = app.session.execute("file.exportMedia", export_params(app));
            match r {
                Ok(v) => app.ui.status = tlf!("Exporting {path}", path = v["path"].as_str().unwrap_or("")),
                Err(e) => {
                    let msg = e.to_string();
                    app.ui.status = msg.clone();
                    app.ui.ai_tools.push_toast(tl!("Export Failed"), msg, true);
                }
            }
        }
    }
    if qresp.clicked() && !busy {
        let mut p = export_params(app);
        if app.ui.export.preset != CUSTOM {
            // the queue shows which preset an item came from
            p["preset"] = json!(app.ui.export.preset);
        }
        match app.session.execute("export.queue.add", p) {
            Ok(_) => app.ui.status = tl!("Added to the export queue").into(),
            Err(e) => app.ui.status = e.to_string(),
        }
    }
    if batch_export_clicked && !busy && !queue_active {
        let start_dir = filmcraft_engine::export_tools::expand_home(app.ui.export.location.trim());
        let enqueue_chapters = move |app: &mut FilmcraftApp, dir: String| {
            if dir.trim().is_empty() {
                app.ui.status = tl!("Choose an output folder first").into();
                return;
            }
            let ext = app.ui.export.settings.extension().to_string();
            let settings_val = super::settings_json(&app.ui.export.settings);
            let preset_name = (app.ui.export.preset != CUSTOM).then(|| app.ui.export.preset.clone());
            let total = chapter_markers.len();
            let (mut added, mut last_error) = (0usize, None);
            for (idx, (raw_title, start_s, end_s)) in chapter_markers.iter().enumerate() {
                // numbered, so chapters with the same title never overwrite each other
                let filename = filmcraft_engine::vod_chapters::chapter_export_filename(idx, total, raw_title, &ext);
                let full_path = std::path::Path::new(&dir).join(filename).to_string_lossy().to_string();
                let mut p = json!({
                    "path": full_path,
                    "sequence": seq_id.0,
                    "settings": settings_val.clone(),
                    "range": "custom",
                    "startSeconds": start_s,
                    "endSeconds": end_s,
                });
                if let Some(ref pn) = preset_name {
                    p["preset"] = json!(pn);
                }
                match app.session.execute("export.queue.add", p) {
                    Ok(_) => added += 1,
                    Err(e) => last_error = Some(e.to_string()),
                }
            }
            if added > 0 {
                let _ = app.session.execute("export.queue.start", json!({}));
                app.ui.status = tlf!("Batch exporting {n} chapter(s)…", n = added);
            } else if let Some(e) = last_error {
                app.ui.status = e;
            }
        };
        let folder_dlg = crate::native_dialogs::FileDialog::Folder { at: Some(start_dir.clone()) };
        if folder_dlg.available(&app.hooks) {
            app.pick_ui(folder_dlg, move |app, paths| {
                if let Some(dir) = paths.into_iter().next() {
                    enqueue_chapters(app, dir);
                }
            });
        } else {
            enqueue_chapters(app, start_dir);
        }
    }
    if nle_xml_clicked {
        trigger_nle_export(app, seq_id, "export.premiereXml", "Premiere / Resolve XML", "xml");
    }
    if nle_edl_clicked {
        trigger_nle_export(app, seq_id, "export.vegasEdl", "VEGAS Pro EDL", "edl");
    }
}

fn trigger_nle_export(app: &mut FilmcraftApp, seq_id: filmcraft_engine::project::ItemId, cmd: &'static str, filter_label: &'static str, ext: &'static str) {
    let raw_stem = if !app.ui.export.file_name.trim().is_empty() {
        app.ui.export.file_name.trim().to_string()
    } else {
        app.session.project.item(seq_id).map(|i| i.name.clone()).unwrap_or_else(|| "Sequence".into())
    };
    let stem = filmcraft_engine::export_tools::file_safe(&raw_stem);
    let default_name = format!("{stem}.{ext}");
    let run_export = move |app: &mut FilmcraftApp, path: String| {
        let t0 = web_time::Instant::now();
        match app.session.execute(cmd, json!({ "path": path, "sequence": seq_id.0 })) {
            Ok(v) => {
                let saved = v["path"].as_str().unwrap_or(&path);
                let msg = match v["srtPath"].as_str() {
                    Some(srt) => format!("Saved {saved} + {srt}"),
                    None => format!("Saved {saved}"),
                };
                app.ui.status = msg.clone();
                if let Some(note) = crate::header::post_export_support_note(&app.session.project, seq_id, t0.elapsed().as_secs_f64()) {
                    app.ui.ai_tools.push_toast_with_support(filter_label, format!("{msg}\n{note}"), false, true);
                } else {
                    app.ui.ai_tools.push_toast(filter_label, msg, false);
                }
            }
            Err(e) => {
                let msg = e.to_string();
                app.ui.status = msg.clone();
                app.ui.ai_tools.push_toast(filter_label, msg, true);
            }
        }
    };
    let dlg = crate::native_dialogs::FileDialog::save_as(filter_label, &[ext], &default_name);
    if dlg.available(&app.hooks) {
        app.pick_ui(dlg, move |app, paths| {
            if let Some(p) = paths.into_iter().next() {
                run_export(app, p);
            }
        });
    } else {
        let dir = {
            let loc = filmcraft_engine::export_tools::expand_home(app.ui.export.location.trim());
            if loc.is_empty() { filmcraft_engine::export_tools::default_export_dir(&app.session) } else { std::path::PathBuf::from(loc) }
        };
        run_export(app, dir.join(default_name).to_string_lossy().into_owned());
    }
}

/// The export range in sequence ticks (for the summary).
fn range_ticks(ex: &ExportUi, q: &filmcraft_engine::project::Sequence) -> (Tick, Tick) {
    let fd = q.settings.frame_rate.frame_duration();
    let end = q.duration().max(fd);
    match ex.range.as_str() {
        "inOut" => {
            let a = q.mark_in.unwrap_or(Tick::ZERO);
            (a, q.mark_out.map(|o| o + fd).unwrap_or(end).max(a + fd))
        }
        "workArea" => q.work_area.map(|w| (w.start, w.end())).unwrap_or((Tick::ZERO, end)),
        "custom" => (Tick::from_seconds_f64(ex.custom_start.max(0.0)), Tick::from_seconds_f64(ex.custom_end.max(ex.custom_start + 0.001))),
        _ => (Tick::ZERO, end),
    }
}

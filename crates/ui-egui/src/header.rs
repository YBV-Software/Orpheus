//! The header bar (Premiere 26 layout, 38 pt): Home and Import / Edit / Export on the left, the
//! document title centred, the workspace name and quick actions on the right. On macOS the menus
//! live in the native menu bar (set up by the app); elsewhere a compact in-window menu bar follows
//! the mode tabs.

use egui::{Color32, Rect, Sense, Stroke, pos2, vec2};

use crate::FilmcraftApp;
use crate::icons::{self, Icon};
use crate::state::{AppExperience, Mode};
use crate::theme::Tokens;

/// Height of the header bar. With `integrated_titlebar` it sits in the macOS title-bar strip.
pub const HEIGHT: f32 = 38.0;

/// Draws the header bar in `rect` and handles its clicks: Home, the mode tabs, the workspace name
/// and its menu (the workspaces, then Reset to Saved Layout, Save Changes to this Workspace, Save as
/// New Workspace… and Edit Workspaces…), Discord and the quick actions.
pub fn show(app: &mut FilmcraftApp, ui: &mut egui::Ui, rect: Rect) {
    let t = app.tokens;
    let p = ui.painter().clone();
    p.rect_filled(rect, 0.0, t.header_bg);
    p.line_segment([rect.left_bottom(), rect.right_bottom()], Stroke::new(1.0, t.separator));
    let drag = ui.interact(rect, egui::Id::unique("header-drag"), Sense::click_and_drag());
    if drag.drag_started_by(egui::PointerButton::Primary) {
        ui.ctx().send_viewport_cmd(egui::ViewportCommand::StartDrag);
    }
    if drag.double_clicked() {
        let max = ui.ctx().input(|i| i.viewport().maximized.unwrap_or(false));
        ui.ctx().send_viewport_cmd(egui::ViewportCommand::Maximized(!max));
    }
    if app.ui.experience == AppExperience::Creator {
        show_creator_header(app, ui, rect, &t);
        return;
    }
    let mut x = rect.min.x + if app.integrated_titlebar { 104.0 } else { 14.0 };
    // Home
    let home = Rect::from_center_size(pos2(x + 10.0, rect.center().y), vec2(26.0, 26.0));
    let hresp = ui.interact(home, egui::Id::unique("hdr-home"), Sense::click()).on_hover_text(tl!("Home"));
    app.auto.add("header.home", home, "Home");
    if hresp.hovered() {
        p.rect_filled(home, 4.0, t.hover);
    }
    icons::paint(&p, home.shrink(5.0), Icon::Home, if hresp.hovered() { t.text } else { t.text_dim });
    if hresp.clicked() {
        app.ui.mode = Mode::Import;
    }
    x = home.max.x + 16.0;
    // Mode tabs (14 pt; active = primary text with a 2 pt underline under the label)
    // Export lives in the primary blue CTA button on the right to avoid duplicate top chrome.
    for (m, label, shown) in [(Mode::Import, "Import", tl!("Import")), (Mode::Edit, "Edit", tl!("Edit"))] {
        let active = app.ui.mode == m;
        let galley = p.layout_no_wrap(shown.to_string(), Tokens::ui(14.0), if active { t.tab_text_active } else { t.tab_text });
        let r = Rect::from_min_size(pos2(x - 6.0, rect.min.y + 6.0), vec2(galley.size().x + 12.0, rect.height() - 12.0));
        let resp = ui.interact(r, egui::Id::unique(("mode", label)), Sense::click());
        app.auto.add(&format!("header.mode.{}", label.to_ascii_lowercase()), r, label);
        let col = if active || resp.hovered() { t.tab_text_active } else { t.tab_text };
        let gw = galley.size().x;
        p.galley_with_override_text_color(pos2(x, rect.center().y - galley.size().y / 2.0), galley, col);
        if active {
            p.line_segment([pos2(x, rect.min.y + 29.0), pos2(x + gw, rect.min.y + 29.0)], Stroke::new(2.0, t.tab_text_active));
        }
        if resp.clicked() {
            app.ui.mode = m;
        }
        x += gw + 24.0;
    }
    let mut left_end = x;
    // In-window menus when there is no native menu bar.
    if app.ui.show_menu_bar {
        // Vertical divider between mode tabs (Import | Edit | Export) and the menu bar (File...).
        let div1_x = x - 10.0;
        p.line_segment([pos2(div1_x, rect.min.y + 9.0), pos2(div1_x, rect.max.y - 9.0)], Stroke::new(1.0, t.separator));
        let menu_rect = Rect::from_min_max(pos2(x + 2.0, rect.min.y + 7.0), pos2(x + 520.0, rect.max.y - 7.0));
        let mut mu = ui.new_child(egui::UiBuilder::new().max_rect(menu_rect).layout(egui::Layout::left_to_right(egui::Align::Center)));
        mu.style_mut().visuals.widgets.inactive.weak_bg_fill = Color32::TRANSPARENT;
        mu.style_mut().visuals.widgets.inactive.bg_stroke = Stroke::NONE;
        mu.style_mut().visuals.override_text_color = Some(t.text_dim);
        crate::menus::menu_bar(app, &mut mu);
        left_end = mu.min_rect().max.x;
    }
    // Document title, centred
    let title = if app.session.is_dirty() { tlf!("{name} - Edited", name = app.session.project.name) } else { app.session.project.name.clone() };
    // Right cluster: Export (primary blue CTA), Creator / Studio switcher, Workspaces, Appearance, Fullscreen.
    let mut rx = rect.max.x - 14.0;
    let exp_label = tl!("Export");
    let exp_g = p.layout_no_wrap(exp_label.to_string(), Tokens::semibold(12.5), Color32::WHITE);
    let exp_w = exp_g.size().x + 32.0;
    let exp_r = Rect::from_min_size(pos2(rx - exp_w, rect.center().y - 13.0), vec2(exp_w, 26.0));
    let exp_resp = ui.interact(exp_r, egui::Id::unique("hdr-export"), Sense::click()).on_hover_text(tl!("Export"));
    app.auto.add("header.export", exp_r, exp_label);
    let exp_bg = if app.ui.mode == Mode::Export || exp_resp.hovered() { t.accent_hover } else { t.accent };
    p.rect_filled(exp_r, 6.0, exp_bg);
    icons::paint(&p, Rect::from_center_size(pos2(exp_r.min.x + 14.0, exp_r.center().y), vec2(13.0, 13.0)), Icon::Export, Color32::WHITE);
    p.galley(pos2(exp_r.min.x + 25.0, exp_r.center().y - exp_g.size().y / 2.0), exp_g, Color32::WHITE);
    if exp_resp.clicked() {
        toggle_export_mode(app);
    }
    rx = exp_r.min.x - 8.0;
    // Donate moved to Help ▸ Support / Donate… so it doesn't compete with Export; still render
    // its popover when opened from the Help menu.
    draw_donate_popover(app, ui.ctx(), exp_r, &t);

    let mut btn = |ui: &mut egui::Ui, icon: Icon, id: &str, tip: &str, app: &mut FilmcraftApp| -> egui::Response {
        let r = Rect::from_center_size(pos2(rx - 14.0, rect.center().y), vec2(28.0, 28.0));
        rx -= 34.0;
        let resp = ui.interact(r, egui::Id::unique(("hdr", id)), Sense::click()).on_hover_text(tip);
        app.auto.add(&format!("header.{id}"), r, tip);
        if resp.hovered() {
            ui.painter().rect_filled(r, 4.0, t.hover);
        }
        icons::paint(ui.painter(), r.shrink(6.0), icon, if resp.hovered() { t.text } else { t.text_dim });
        resp
    };
    if btn(ui, Icon::Gear, "settings", tl!("Preferences"), app).clicked() {
        let _ = crate::panels::settings::open(app, "general");
    }
    if btn(ui, Icon::Fullscreen, "fullscreen", tl!("Full screen"), app).clicked() {
        let fs = ui.ctx().input(|i| i.viewport().fullscreen.unwrap_or(false));
        ui.ctx().send_viewport_cmd(egui::ViewportCommand::Fullscreen(!fs));
    }
    // Appearance Mode: click for the next one (Auto, Light, Dark); the icon shows the current one.
    let (icon, mode) = match app.session.prefs.appearance.appearance_mode.as_str() {
        "auto" => (Icon::Monitor, tl!("Sync with system")),
        "light" => (Icon::Sun, tl!("Light")),
        _ => (Icon::Moon, tl!("Dark")),
    };
    let tip = format!("{}: {mode}", tl!("Appearance Mode"));
    let appearance = btn(ui, icon, "appearance", &tip, app);
    appearance.context_menu(|ui| crate::panels::settings::appearance_context_menu(app, ui));
    if appearance.clicked() {
        crate::panels::settings::cycle_appearance(app, ui.ctx());
    }
    let ws_resp = btn(ui, Icon::Workspaces, "workspaces", tl!("Workspaces"), app);
    let ws = crate::i18n::to_uppercase(crate::i18n::t(&app.ui.workspace));
    app.auto.add("header.workspaceName", ws_resp.rect, &ws);
    {
        let sw_rect = paint_experience_switcher(app, ui, pos2(rx - 6.0, rect.center().y), true, &t);
        let ai_rect = crate::panels::ai_mode::paint_header_pill(app, ui, sw_rect.min.x - 8.0, rect.center().y, &t);
        // Vertical divider between the menu bar (Help) and the project title.
        if app.ui.show_menu_bar && left_end + 16.0 < ai_rect.min.x {
            let div2_x = left_end + 8.0;
            p.line_segment([pos2(div2_x, rect.min.y + 9.0), pos2(div2_x, rect.max.y - 9.0)], Stroke::new(1.0, t.separator));
        }
        // Localized menus and user titles can be wider than English. Truncate the title first on narrow windows
        // so the AI Mode pill, Creator/Studio switcher and Export button stay visible.
        let left = left_end + if app.ui.show_menu_bar { 18.0 } else { 12.0 };
        let right = ai_rect.min.x - 12.0;
        if right > left + 24.0 {
            let mut job = egui::text::LayoutJob::simple_singleline(title, Tokens::ui(14.0), t.tab_text_active);
            job.wrap.max_width = (right - left).max(1.0);
            job.wrap.max_rows = 1;
            job.wrap.break_anywhere = true;
            job.wrap.overflow_character = Some('…');
            let galley = p.layout_job(job);
            let half = galley.size().x / 2.0;
            let center = if rect.center().x - half >= left && rect.center().x + half <= right { rect.center().x } else { (left + right) / 2.0 };
            p.with_clip_rect(Rect::from_min_max(pos2(left, rect.min.y), pos2(right, rect.max.y))).galley(
                pos2(center - half, rect.center().y - galley.size().y / 2.0),
                galley,
                t.tab_text_active,
            );
        }
    }
    let popup_id = egui::Id::unique("workspaces-popup");
    if ws_resp.clicked() {
        ui.ctx().data_mut(|d| d.insert_temp(popup_id, true));
    }
    let open = ui.ctx().data(|d| d.get_temp::<bool>(popup_id).unwrap_or(false));
    if open {
        let anchor = pos2((ws_resp.rect.max.x - 220.0).max(rect.min.x + 8.0), rect.max.y + 4.0);
        let area = egui::Area::new(popup_id.with("area")).order(egui::Order::Foreground).fixed_pos(anchor).show(ui.ctx(), |ui| {
            egui::Frame::popup(ui.style()).show(ui, |ui| {
                ui.with_layout(egui::Layout::top_down_justified(egui::Align::Min), |ui| {
                    ui.set_min_width(220.0);
                    for w in crate::dock::names(&app.workspaces) {
                        let sel = app.ui.workspace == w;
                        if ui.selectable_label(sel, crate::i18n::t(&w)).clicked() {
                            app.set_workspace(&w);
                            ui.ctx().data_mut(|d| d.insert_temp(popup_id, false));
                        }
                    }
                    ui.separator();
                    // the actions of Window ▸ Workspaces, as in Premiere's workspace menu
                    let actions = [
                        ("reset", tl!("Reset to Saved Layout")),
                        ("saveChanges", tl!("Save Changes to this Workspace")),
                        ("saveAs", tl!("Save as New Workspace…")),
                        ("edit", tl!("Edit Workspaces…")),
                    ];
                    for (action, label) in actions {
                        let resp = ui.button(label);
                        app.auto.add(&format!("header.workspaces.{action}"), resp.rect, label);
                        if resp.clicked() {
                            ui.ctx().data_mut(|d| d.insert_temp(popup_id, false));
                            let ctx = ui.ctx().clone();
                            if let Err(e) = crate::menus::invoke(app, &ctx, &format!("window.workspace.{action}"), serde_json::json!({})) {
                                app.ui.status = e;
                            }
                        }
                    }
                });
            });
        });
        if area.response.clicked_elsewhere() && !ws_resp.clicked() {
            ui.ctx().data_mut(|d| d.insert_temp(popup_id, false));
        }
    }
}

fn show_creator_header(app: &mut FilmcraftApp, ui: &mut egui::Ui, rect: Rect, t: &Tokens) {
    let p = ui.painter().clone();
    let mut x = rect.min.x + if app.integrated_titlebar { 104.0 } else { 14.0 };

    // Lyre of Time badge (click returns to Edit if in Export/Import)
    let lyre_r = Rect::from_center_size(pos2(x + 12.0, rect.center().y), vec2(24.0, 24.0));
    let lyre_resp = ui.interact(lyre_r, egui::Id::unique("hdr-creator-lyre"), Sense::click()).on_hover_text(crate::APP_NAME);
    app.auto.add("header.lyre", lyre_r, crate::APP_NAME);
    crate::brand::paint_lyre_badge(&p, lyre_r, app.ui.dark);
    if lyre_resp.clicked() {
        app.ui.mode = Mode::Edit;
    }
    x = lyre_r.max.x + 12.0;

    // Project name beside the lyre
    let title = if app.session.is_dirty() { tlf!("{name} - Edited", name = app.session.project.name) } else { app.session.project.name.clone() };
    let tg = p.layout_no_wrap(title.clone(), Tokens::semibold(13.5), t.tab_text_active);
    let max_title_w = (rect.width() * 0.28).max(80.0);
    let title_clip = Rect::from_min_max(pos2(x, rect.min.y), pos2((x + max_title_w).min(rect.center().x - 80.0), rect.max.y));
    if title_clip.width() > 20.0 {
        p.with_clip_rect(title_clip).galley(pos2(x, rect.center().y - tg.size().y / 2.0), tg, t.tab_text_active);
    }

    // Center: AI Mode pill immediately left of the Creator / Studio switcher
    let sw = paint_experience_switcher(app, ui, rect.center(), false, t);
    let _ai = crate::panels::ai_mode::paint_header_pill(app, ui, sw.min.x - 8.0, rect.center().y, t);

    // Right: Export button (primary accent) + Save + Appearance
    let exp_label = tl!("Export");
    let exp_g = p.layout_no_wrap(exp_label.to_string(), Tokens::semibold(12.5), Color32::WHITE);
    let exp_w = exp_g.size().x + 32.0;
    let exp_r = Rect::from_min_size(pos2(rect.max.x - 14.0 - exp_w, rect.center().y - 13.0), vec2(exp_w, 26.0));
    let exp_resp = ui.interact(exp_r, egui::Id::unique("hdr-creator-export"), Sense::click());
    app.auto.add("header.creator.export", exp_r, exp_label);
    let exp_bg = if app.ui.mode == Mode::Export || exp_resp.hovered() { t.accent_hover } else { t.accent };
    p.rect_filled(exp_r, 6.0, exp_bg);
    icons::paint(&p, Rect::from_center_size(pos2(exp_r.min.x + 14.0, exp_r.center().y), vec2(13.0, 13.0)), Icon::Export, Color32::WHITE);
    p.galley(pos2(exp_r.min.x + 25.0, exp_r.center().y - exp_g.size().y / 2.0), exp_g, Color32::WHITE);
    if exp_resp.clicked() {
        toggle_export_mode(app);
    }

    // Settings vector gear right before Export in the top-right utility cluster
    let gear_r = Rect::from_center_size(pos2(exp_r.min.x - 20.0, rect.center().y), vec2(26.0, 26.0));
    let gear_resp = ui.interact(gear_r, egui::Id::unique("hdr-creator-settings-gear"), Sense::click()).on_hover_text(tl!("Preferences"));
    app.auto.add("header.settings", gear_r, "Preferences");
    if gear_resp.hovered() {
        p.rect_filled(gear_r, 4.0, t.hover);
    }
    icons::paint(&p, gear_r.shrink(5.0), Icon::Gear, if gear_resp.hovered() { t.text } else { t.text_dim });
    if gear_resp.clicked() {
        let _ = crate::panels::settings::open(app, "general");
    }

    // Save button to the left of Settings
    let save_label = tl!("Save");
    let save_g = p.layout_no_wrap(save_label.to_string(), Tokens::ui(12.0), t.text);
    let save_w = save_g.size().x + 20.0;
    let save_r = Rect::from_min_size(pos2(gear_r.min.x - save_w - 8.0, rect.center().y - 13.0), vec2(save_w, 26.0));
    let save_resp = ui.interact(save_r, egui::Id::unique("hdr-creator-save"), Sense::click());
    app.auto.add("header.creator.save", save_r, save_label);
    p.rect_filled(save_r, 6.0, if save_resp.hovered() { t.hover } else { t.control_surface });
    p.rect_stroke(save_r, 6.0, Stroke::new(1.0, t.control_border), egui::StrokeKind::Inside);
    p.galley(pos2(save_r.min.x + 10.0, save_r.center().y - save_g.size().y / 2.0), save_g, t.text);
    if save_resp.clicked() {
        let ctx = ui.ctx().clone();
        if let Err(e) = crate::menus::invoke(app, &ctx, "file.save", serde_json::json!({})) {
            app.ui.status = e;
        }
    }
    draw_donate_popover(app, ui.ctx(), exp_r, t);
}

/// Toggle into or out of full Export Mode; when entering Export Mode from a vertical (9:16)
/// sequence, automatically select the TikTok / Reels / Shorts 1080×1920 preset.
fn toggle_export_mode(app: &mut FilmcraftApp) {
    if app.ui.mode == Mode::Export {
        app.ui.mode = Mode::Edit;
        return;
    }
    let is_vertical = app.session.active_sequence().is_some_and(|s| s.settings.height > s.settings.width);
    if is_vertical {
        const VERTICAL_PRESET: &str = "TikTok / Reels / Shorts (9:16 • 1080×1920 • 60fps)";
        if let Some(p) = app.session.export_presets.find(VERTICAL_PRESET) {
            app.ui.export.preset = p.name;
            app.ui.export.settings = p.settings;
        }
    }
    app.ui.mode = Mode::Export;
}

fn donate_label() -> &'static str {
    let v = crate::i18n::t("header.donate");
    if v == "header.donate" { "♥ Donate" } else { v }
}

/// Donation funding goal constants displayed inside the `Donations` popover.
pub const DONATION_GOAL_CURRENT_EUR: u32 = 0;
pub const DONATION_GOAL_TARGET_EUR: u32 = 150;
const DONATION_GOAL_TITLE: &str = "Next YBV Tool: Free AI Website Generator";
const DONATION_GOAL_SUBTITLE: &str = "Funding development of a free, AI-powered generator for production-grade websites";

/// Open the top-bar `Donations` QR popover programmatically (e.g. from the post-export toast).
pub fn open_donate_popover(ctx: &egui::Context) {
    ctx.data_mut(|d| {
        d.insert_temp(egui::Id::unique("hdr-donate-popover-open"), true);
        d.insert_temp(egui::Id::unique("hdr-donate-toggled"), true);
    });
}

/// Compute `max(0, source_total_duration - exported_timeline_duration)` in seconds for `seq_id`.
pub fn time_saved_seconds(project: &filmcraft_engine::project::Project, seq_id: filmcraft_engine::project::ItemId) -> f64 {
    let Some(seq) = project.sequence(seq_id) else {
        return 0.0;
    };
    let mut unique_sources = std::collections::HashSet::new();
    for tr in seq.video_tracks.iter().chain(seq.audio_tracks.iter()) {
        for item in &tr.items {
            unique_sources.insert(item.item);
        }
    }
    let source_total: f64 =
        unique_sources.into_iter().filter_map(|id| project.item(id).and_then(|it| it.as_media())).map(|mc| mc.duration().seconds().max(0.0)).sum();
    (source_total - seq.duration().seconds().max(0.0)).max(0.0)
}

fn format_elapsed_brief(secs: f64) -> String {
    if !secs.is_finite() || secs < 1.0 {
        format!("{:.1}s", secs.clamp(0.1, 0.9))
    } else if secs < 60.0 {
        format!("{:.0}s", secs.round())
    } else {
        let total = secs.round() as u64;
        format!("{}m {}s", total / 60, total % 60)
    }
}

/// Build the post-export time-saved prompt when at least 2 minutes (120s) were cut from source media.
pub fn post_export_support_note(project: &filmcraft_engine::project::Project, seq_id: filmcraft_engine::project::ItemId, elapsed_secs: f64) -> Option<String> {
    let saved_secs = time_saved_seconds(project, seq_id);
    if saved_secs < 120.0 {
        return None;
    }
    let saved_mins = (saved_secs / 60.0).round().max(2.0) as u64;
    let elapsed = format_elapsed_brief(elapsed_secs);
    Some(format!("Exported in {elapsed} — saved ~{saved_mins}m of manual cutting. Enjoying Orpheus?"))
}

/// ISO/IEC 18004 Version 3-M (29×29) QR matrix encoding `https://revolut.me/yanismkbt`.
const DONATE_QR_SIZE: usize = 29;
const DONATE_QR_ROWS: [u32; DONATE_QR_SIZE] = [
    0x1FDEFF7F, 0x10533541, 0x17550E5D, 0x174ACD5D, 0x174F445D, 0x105BBA41, 0x1FD5557F, 0x00179700, 0x1A4EB0ED, 0x11FEEBAA, 0x0D673DDB, 0x11CD1826, 0x061AD0F4,
    0x1C69400B, 0x1D7BBBFC, 0x0999472F, 0x0B3DDE77, 0x0EA14A3A, 0x0597FAED, 0x04027D90, 0x07FF68E6, 0x1F119700, 0x0B5ED97F, 0x1310F941, 0x15F51C5D, 0x0B981D5D,
    0x1496195D, 0x0A56B241, 0x0ADE357F,
];

fn donate_tooltip() -> &'static str {
    let v = crate::i18n::t("header.donateTooltip");
    if v == "header.donateTooltip" { "Support YBV Software / Orpheus (Revolut)" } else { v }
}

fn paint_heart_icon(p: &egui::Painter, center: egui::Pos2, size: f32, col: Color32) {
    let r = size * 0.24;
    let l = pos2(center.x - r * 0.92, center.y - r * 0.42);
    let rc = pos2(center.x + r * 0.92, center.y - r * 0.42);
    p.circle_filled(l, r, col);
    p.circle_filled(rc, r, col);
    let pts = vec![pos2(center.x - r * 1.84, center.y - r * 0.10), pos2(center.x + r * 1.84, center.y - r * 0.10), pos2(center.x, center.y + size * 0.44)];
    p.add(egui::Shape::convex_polygon(pts, col, Stroke::NONE));
}

#[allow(dead_code)]
fn draw_donate_pill(app: &mut FilmcraftApp, ui: &mut egui::Ui, p: &egui::Painter, t: &Tokens, right_x: f32, cy: f32) -> Rect {
    let raw = donate_label();
    let shown = raw.trim_start_matches(['♥', ' ']);
    let tip = donate_tooltip();
    let open_id = egui::Id::unique("hdr-donate-popover-open");
    let toggled_id = egui::Id::unique("hdr-donate-toggled");
    let is_open = ui.ctx().data_mut(|d| d.get_temp::<bool>(open_id).unwrap_or(false));

    let g = p.layout_no_wrap(shown.to_string(), Tokens::semibold(11.5), t.text);
    let pill_w = g.size().x + 30.0;
    let r = Rect::from_min_size(pos2(right_x - pill_w, cy - 12.0), vec2(pill_w, 24.0));
    let resp = ui.interact(r, egui::Id::unique("hdr-donate-revolut"), Sense::click()).on_hover_text(tip);
    app.auto.add("header.donate", r, raw);

    let active = is_open || resp.hovered();
    let fg = if active { Color32::WHITE } else { t.text };
    let heart_col = Color32::from_rgb(0xEC, 0x48, 0x99);
    let bg = if is_open {
        Color32::from_rgba_unmultiplied(0xEC, 0x48, 0x99, 58)
    } else if resp.hovered() {
        Color32::from_rgba_unmultiplied(0xEC, 0x48, 0x99, 38)
    } else if app.ui.dark {
        Color32::from_rgba_unmultiplied(0x93, 0x33, 0xEA, 28)
    } else {
        Color32::from_rgba_unmultiplied(0xE5, 0xE7, 0xEB, 160)
    };
    let border = if active { heart_col } else { t.control_border };
    p.rect_filled(r, 12.0, bg);
    p.rect_stroke(r, 12.0, Stroke::new(1.0, border), egui::StrokeKind::Inside);
    paint_heart_icon(p, pos2(r.min.x + 12.0, r.center().y), 11.0, heart_col);
    p.galley_with_override_text_color(pos2(r.min.x + 21.0, r.center().y - g.size().y / 2.0), g, if app.ui.dark || is_open { fg } else { t.text });

    if resp.clicked() {
        ui.ctx().data_mut(|d| {
            d.insert_temp(open_id, !is_open);
            d.insert_temp(toggled_id, true);
        });
    }
    draw_donate_popover(app, ui.ctx(), r, t);
    r
}

fn draw_donate_popover(app: &mut FilmcraftApp, ctx: &egui::Context, pill_rect: Rect, t: &Tokens) {
    let open_id = egui::Id::unique("hdr-donate-popover-open");
    let toggled_id = egui::Id::unique("hdr-donate-toggled");
    let copied_id = egui::Id::unique("hdr-donate-copied-until");
    let is_open = ctx.data_mut(|d| d.get_temp::<bool>(open_id).unwrap_or(false));
    if !is_open {
        return;
    }

    let popup_w = 244.0;
    let screen_w = ctx.content_rect().max.x;
    let anchor_x = (pill_rect.max.x - popup_w).clamp(8.0, (screen_w - popup_w - 8.0).max(8.0));
    let anchor = pos2(anchor_x, pill_rect.max.y + 6.0);
    let now = ctx.input(|i| i.time);
    let copied_until = ctx.data_mut(|d| d.get_temp::<f64>(copied_id).unwrap_or(0.0));
    let show_copied = copied_until > now;
    if show_copied {
        ctx.request_repaint_after(std::time::Duration::from_millis(200));
    }

    let mut open_clicked = false;
    let mut copy_clicked = false;
    let mut link_rect = Rect::NOTHING;
    let mut copy_rect = Rect::NOTHING;

    let area = egui::Area::new(egui::Id::unique("hdr-donate-popover")).order(egui::Order::Foreground).fixed_pos(anchor).show(ctx, |ui| {
        egui::Frame::popup(ui.style()).corner_radius(10.0).inner_margin(egui::Margin::same(14)).show(ui, |ui| {
            ui.set_width(popup_w - 28.0);
            ui.vertical_centered(|ui| {
                ui.label(egui::RichText::new(tl!("Support YBV Software / Orpheus")).font(Tokens::semibold(12.5)).color(t.text));
                ui.add_space(8.0);

                let cell = 5.0;
                let quiet = 12.0;
                let side = DONATE_QR_SIZE as f32 * cell + quiet * 2.0;
                let (qr_rect, _) = ui.allocate_exact_size(vec2(side, side), Sense::hover());
                let qr_p = ui.painter();
                qr_p.rect_filled(qr_rect, 8.0, Color32::WHITE);
                let origin = qr_rect.min + vec2(quiet, quiet);
                for (row_idx, &bits) in DONATE_QR_ROWS.iter().enumerate() {
                    let y = origin.y + row_idx as f32 * cell;
                    for col_idx in 0..DONATE_QR_SIZE {
                        if (bits >> col_idx) & 1 != 0 {
                            let x = origin.x + col_idx as f32 * cell;
                            qr_p.rect_filled(Rect::from_min_size(pos2(x, y), vec2(cell, cell)), 0.0, Color32::BLACK);
                        }
                    }
                }

                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    let link_resp = ui
                        .add(egui::Button::new(egui::RichText::new("revolut.me/yanismkbt").font(Tokens::semibold(11.5)).color(t.accent)).frame(false))
                        .on_hover_text(crate::links::ORPHEUS_DONATE_URL);
                    link_rect = link_resp.rect;
                    open_clicked = link_resp.clicked();

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let copy_label = if show_copied { tl!("Copied!") } else { tl!("Copy") };
                        let copy_resp = ui.add(
                            egui::Button::new(egui::RichText::new(copy_label).font(Tokens::semibold(11.0)).color(if show_copied {
                                Color32::from_rgb(0x10, 0xB9, 0x81)
                            } else {
                                t.text
                            }))
                            .fill(t.control_surface)
                            .stroke(Stroke::new(1.0, t.control_border))
                            .corner_radius(6.0),
                        );
                        copy_rect = copy_resp.rect;
                        copy_clicked = copy_resp.clicked();
                    });
                });

                ui.add_space(6.0);
                ui.separator();
                ui.add_space(4.0);
                draw_donate_goal_bar(ui, t);
            });
        });
    });

    app.auto.add("header.donate.openLink", link_rect, "revolut.me/yanismkbt");
    app.auto.add("header.donate.copy", copy_rect, if show_copied { "Copied!" } else { "Copy" });

    if open_clicked {
        crate::links::open_donate_url(app, ctx);
    }
    if copy_clicked {
        ctx.copy_text(crate::links::ORPHEUS_DONATE_URL.to_string());
        ctx.data_mut(|d| d.insert_temp(copied_id, now + 1.8));
        app.ui.status = tl!("Copied donation link to clipboard").into();
    }

    let toggled = ctx.data_mut(|d| d.remove_temp::<bool>(toggled_id).unwrap_or(false));
    if crate::widgets::escape_closes(ctx) || (area.response.clicked_elsewhere() && !toggled) {
        ctx.data_mut(|d| d.insert_temp(open_id, false));
    }
}

fn draw_donate_goal_bar(ui: &mut egui::Ui, t: &Tokens) {
    let frac = if DONATION_GOAL_TARGET_EUR > 0 { (DONATION_GOAL_CURRENT_EUR as f32 / DONATION_GOAL_TARGET_EUR as f32).clamp(0.0, 1.0) } else { 0.0 };
    ui.vertical(|ui| {
        ui.spacing_mut().item_spacing.y = 3.0;
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new(DONATION_GOAL_TITLE).font(Tokens::semibold(10.5)).color(t.text));
        });
        ui.add(egui::Label::new(egui::RichText::new(DONATION_GOAL_SUBTITLE).font(Tokens::ui(9.5)).color(t.text_dim)).wrap());
        ui.add_space(2.0);
        let (bar_rect, _) = ui.allocate_exact_size(vec2(ui.available_width(), 6.0), Sense::hover());
        ui.painter().rect_filled(bar_rect, 3.0, t.separator);
        if frac > 0.0 {
            let fill_w = (bar_rect.width() * frac).max(4.0).min(bar_rect.width());
            ui.painter().rect_filled(Rect::from_min_size(bar_rect.min, vec2(fill_w, bar_rect.height())), 3.0, Color32::from_rgb(0xEC, 0x48, 0x99));
        }
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.label(egui::RichText::new(format!("€{DONATION_GOAL_CURRENT_EUR} / €{DONATION_GOAL_TARGET_EUR}")).font(Tokens::semibold(10.0)).color(t.text_dim));
        });
    });
}

fn paint_experience_switcher(app: &mut FilmcraftApp, ui: &mut egui::Ui, anchor: egui::Pos2, right_aligned: bool, t: &Tokens) -> Rect {
    let p = ui.painter().clone();
    let cg = p.layout_no_wrap("Creator".to_string(), Tokens::semibold(12.0), Color32::WHITE);
    let sg = p.layout_no_wrap("Studio".to_string(), Tokens::semibold(12.0), Color32::WHITE);
    let cw = cg.size().x + 18.0;
    let sw = sg.size().x + 18.0;
    let total_w = cw + sw + 4.0;
    let min_x = if right_aligned { anchor.x - total_w } else { anchor.x - total_w / 2.0 };
    let pill = Rect::from_min_size(pos2(min_x, anchor.y - 13.0), vec2(total_w, 26.0));
    p.rect_filled(pill, 6.0, t.control_surface);
    p.rect_stroke(pill, 6.0, Stroke::new(1.0, t.control_border), egui::StrokeKind::Inside);

    let c_rect = Rect::from_min_size(pos2(pill.min.x + 2.0, pill.min.y + 2.0), vec2(cw, 22.0));
    let s_rect = Rect::from_min_size(pos2(c_rect.max.x, pill.min.y + 2.0), vec2(sw, 22.0));

    for (exp, r, g, id, label) in [(AppExperience::Creator, c_rect, cg, "creator", "Creator"), (AppExperience::Studio, s_rect, sg, "studio", "Studio")] {
        let active = app.ui.experience == exp;
        let resp = ui.interact(r, egui::Id::unique(("hdr-exp", id)), Sense::click());
        app.auto.add(&format!("header.experience.{id}"), r, label);
        if active {
            p.rect_filled(r, 4.0, t.accent);
        } else if resp.hovered() {
            p.rect_filled(r, 4.0, t.hover);
        }
        let col = if active {
            Color32::WHITE
        } else if resp.hovered() {
            t.text
        } else {
            t.text_dim
        };
        p.galley(pos2(r.center().x - g.size().x / 2.0, r.center().y - g.size().y / 2.0), g, col);
        if resp.clicked() {
            app.ui.experience = exp;
            app.ui.mode = Mode::Edit;
            if let Some(path) = app.session.path.clone() {
                app.ui.remember_project_experience(&path, exp);
            }
        }
    }
    pill
}

#[cfg(test)]
mod tests {
    #[test]
    fn workspace_name_uppercasing_is_turkish_aware() {
        crate::i18n::set_current(crate::i18n::Language::Tr);
        assert_eq!(crate::i18n::to_uppercase("Birleştirme"), "BİRLEŞTİRME");
        assert_eq!(crate::i18n::to_uppercase("Altyazılar ve Grafikler"), "ALTYAZILAR VE GRAFİKLER");
        crate::i18n::set_current(crate::i18n::Language::En);
        assert_eq!(crate::i18n::to_uppercase("Birleştirme"), "BIRLEŞTIRME");
    }
}

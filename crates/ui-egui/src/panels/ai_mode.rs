//! Compact floating "AI Bridge" (MCP) popover anchored below the top-bar button.
//!
//! Pure, minimal external MCP bridge control: live loopback status (`127.0.0.1:47123`),
//! one-click `Connect` / `Disconnect` for genuinely installed MCP clients (`Antigravity`,
//! `Claude Desktop`, `Cursor`), optional compact recent activity receipts with inline `Undo`,
//! and a collapsible `Manual JSON` snippet at the bottom. Live Ghost Cursors remain always
//! enabled by default whenever an external agent edits the timeline.

use egui::{
    Align, Align2, Area, Color32, CornerRadius, Frame, Id, Key, Layout, Margin, Order, Pos2, Rect, RichText, Sense, Shadow, Shape, Stroke, StrokeKind, Ui,
    pos2, vec2,
};
use serde_json::json;

use crate::FilmcraftApp;
use crate::ai_connect::{DetectedMcpClient, connect_client_at_path, detect_clients, disconnect_client_at_path, resolve_orpheus_mcp_command};
use crate::icons::{self, Icon};
use crate::theme::Tokens;

/// Width of the floating AI Bridge popover (points).
pub const POPOVER_WIDTH: f32 = 304.0;
/// Signature yellow accent for the top-bar `AI Bridge` pill & active `Connect` buttons.
pub const AI_YELLOW: Color32 = Color32::from_rgb(0xF5, 0xC5, 0x18);
/// Dark readable text/icon drawn on top of [`AI_YELLOW`].
pub const AI_YELLOW_TEXT: Color32 = Color32::from_rgb(0x14, 0x14, 0x1A);
const STATUS_GREEN: Color32 = Color32::from_rgb(0x22, 0xC5, 0x5E);
const EMERALD: Color32 = Color32::from_rgb(0x10, 0xB9, 0x81);
const MAX_POPOVER_ACTIVITY: usize = 4;

/// Persistent UI state for the floating AI Bridge popover.
#[derive(Default)]
pub struct AiModeState {
    pub open: bool,
    pub anchor_rect: Option<Rect>,
    pub clients: Vec<DetectedMcpClient>,
    pub clients_loaded: bool,
    pub connect_error: Option<String>,
    pub advanced_open: bool,
    pub copied_at: Option<f64>,
}

impl AiModeState {
    /// Re-scan installed MCP clients on disk.
    pub fn refresh_clients(&mut self) {
        self.clients = detect_clients();
        self.clients_loaded = true;
    }
}

/// Toggle the AI Bridge popover from the top bar. Opening it automatically ensures the loopback
/// AI Bridge (`127.0.0.1:47123`) is enabled with Live Ghost Cursors active.
pub fn toggle(app: &mut FilmcraftApp, ctx: &egui::Context) {
    app.ai_mode.open = !app.ai_mode.open;
    if app.ai_mode.open {
        if !app.ai_mode.clients_loaded {
            app.ai_mode.refresh_clients();
        }
        if !app.session.prefs.ai_bridge.enabled || !app.session.prefs.ai_bridge.ghost_cursors() {
            let _ = app.session.execute("prefs.set", json!({ "key": "aiBridge.enabled", "value": true }));
            let _ = app.session.execute("prefs.set", json!({ "key": "aiBridge.mode", "value": "ghost" }));
            app.apply_prefs(ctx);
        }
    }
}

/// Render the floating AI Bridge popover directly below the top-bar `AI Bridge` button.
/// Dismisses cleanly on outside click, `Esc`, or clicking `×`.
pub fn show_popover(app: &mut FilmcraftApp, ctx: &egui::Context) {
    if !app.ai_mode.open {
        return;
    }
    if ctx.input(|i| i.key_pressed(Key::Escape)) {
        app.ai_mode.open = false;
        return;
    }

    let screen = ctx.content_rect();
    let pos = popover_origin(app.ai_mode.anchor_rect, screen, POPOVER_WIDTH);
    let t = app.tokens;

    let area_resp = Area::new(Id::unique("ai-bridge-popover"))
        .order(Order::Foreground)
        .fixed_pos(pos)
        .interactable(true)
        .show(ctx, |ui| {
            Frame::new()
                .fill(t.panel_bg)
                .stroke(Stroke::new(1.0, t.control_border))
                .corner_radius(CornerRadius::same(10))
                .shadow(Shadow { offset: [0, 8], blur: 22, spread: 0, color: Color32::from_black_alpha(128) })
                .inner_margin(Margin::same(12))
                .show(ui, |ui| {
                    ui.set_width(POPOVER_WIDTH - 24.0);
                    ui.spacing_mut().item_spacing.y = 8.0;

                    draw_header(app, ui, &t);
                    draw_separator(ui, &t);
                    draw_clients_section(app, ui, &t);

                    if !app.ai_bridge.activity.is_empty() {
                        draw_separator(ui, &t);
                        draw_activity_section(app, ui, &t);
                    }

                    draw_separator(ui, &t);
                    draw_manual_json_section(app, ui, &t);
                });
        });

    // Dismiss on outside click (ignore clicks on the header anchor button itself so toggle works cleanly).
    let clicked_outside = ctx.input(|i| {
        if !i.pointer.any_pressed() {
            return false;
        }
        let Some(p) = i.pointer.interact_pos() else {
            return false;
        };
        let in_popover = area_resp.response.rect.contains(p);
        let in_anchor = app.ai_mode.anchor_rect.is_some_and(|r| r.contains(p));
        !in_popover && !in_anchor
    });
    if clicked_outside {
        app.ai_mode.open = false;
    }
}

fn popover_origin(anchor: Option<Rect>, screen: Rect, width: f32) -> Pos2 {
    let margin = 8.0;
    let max_x = (screen.max.x - width - margin).max(screen.min.x + margin);
    let (raw_x, y) = match anchor {
        Some(r) => (r.right() - width, r.bottom() + 6.0),
        None => (max_x, screen.min.y + 44.0),
    };
    pos2(raw_x.clamp(screen.min.x + margin, max_x), y.max(screen.min.y + margin))
}

fn header_status_dot(is_active_edit: bool, bridge_running: bool, idle_color: Color32) -> (Color32, &'static str) {
    if is_active_edit {
        (AI_YELLOW, "External agent executing edit")
    } else if bridge_running {
        (STATUS_GREEN, "AI Bridge listening on 127.0.0.1")
    } else {
        (idle_color, "AI Bridge stopped")
    }
}

fn draw_separator(ui: &mut Ui, t: &Tokens) {
    let (r, _) = ui.allocate_exact_size(vec2(ui.available_width(), 1.0), Sense::hover());
    ui.painter().line_segment([r.left_center(), r.right_center()], Stroke::new(1.0, t.separator));
}

fn draw_header(app: &mut FilmcraftApp, ui: &mut Ui, t: &Tokens) {
    let is_active_edit = app.ai_bridge.has_pending() || app.ghost_cursors.is_active();
    let (status_col, status_tip) = header_status_dot(is_active_edit, app.ai_bridge.status.running, t.text_faint);

    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 6.0;
        let (dot_r, dot_resp) = ui.allocate_exact_size(vec2(8.0, 14.0), Sense::hover());
        ui.painter().circle_filled(dot_r.center(), 3.2, status_col);
        dot_resp.on_hover_text(status_tip);

        ui.label(RichText::new("AI Bridge").font(Tokens::semibold(13.0)).color(t.text));
        if app.ai_bridge.status.running {
            ui.label(RichText::new(format!(":{}", app.ai_bridge.status.port)).font(Tokens::mono(10.5)).color(t.text_dim));
        }

        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            let (close_r, close_resp) = ui.allocate_exact_size(vec2(22.0, 22.0), Sense::click());
            let close_resp = close_resp.on_hover_text("Close AI Bridge");
            app.auto.add("aiMode.close", close_r, "Close AI Bridge");
            if close_resp.hovered() {
                ui.painter().rect_filled(close_r, CornerRadius::same(5), t.hover);
            }
            icons::paint(ui.painter(), close_r.shrink(5.5), Icon::Close, if close_resp.hovered() { t.text } else { t.text_dim });
            if close_resp.clicked() {
                app.ai_mode.open = false;
            }

            let (ref_r, ref_resp) = ui.allocate_exact_size(vec2(22.0, 22.0), Sense::click());
            let ref_resp = ref_resp.on_hover_text("Re-scan installed MCP clients");
            app.auto.add("aiMode.refresh", ref_r, "Refresh clients");
            if ref_resp.hovered() {
                ui.painter().rect_filled(ref_r, CornerRadius::same(5), t.hover);
            }
            paint_refresh_icon(ui.painter(), ref_r.shrink(3.0), if ref_resp.hovered() { t.text } else { t.text_dim });
            if ref_resp.clicked() {
                app.ai_mode.refresh_clients();
            }
        });
    });

    let agents = app.ai_bridge.connected_agents();
    if !agents.is_empty() {
        ui.horizontal_wrapped(|ui| {
            for ag in &agents {
                let col = crate::ghost_cursors::parse_hex_color(&ag.color).unwrap_or(Color32::from_rgb(0x3B, 0x82, 0xF6));
                Frame::new()
                    .fill(Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), 28))
                    .stroke(Stroke::new(1.0, col))
                    .corner_radius(CornerRadius::same(10))
                    .inner_margin(Margin::symmetric(7, 2))
                    .show(ui, |ui| {
                        ui.label(RichText::new(&ag.agent_name).font(Tokens::ui(10.0)).color(t.text));
                    });
            }
        });
    }
}

enum ClientAction {
    Connect(usize),
    Disconnect(usize),
}

fn draw_clients_section(app: &mut FilmcraftApp, ui: &mut Ui, t: &Tokens) {
    let port = app.session.prefs.ai_bridge.port;
    let mut pending_action: Option<ClientAction> = None;

    for (idx, client) in app.ai_mode.clients.iter().enumerate() {
        ui.horizontal(|ui| {
            let name_color = if client.installed { t.text } else { t.text_faint };
            ui.label(RichText::new(client.name).font(Tokens::ui(11.5)).color(name_color));
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if !client.installed {
                    let _ = ui.add_enabled(
                        false,
                        egui::Button::new(RichText::new("Connect").font(Tokens::ui(10.0)).color(t.text_faint))
                            .fill(Color32::TRANSPARENT)
                            .stroke(Stroke::new(1.0, t.separator))
                            .corner_radius(CornerRadius::same(5))
                            .min_size(vec2(62.0, 22.0)),
                    );
                    ui.label(RichText::new("Not detected").font(Tokens::ui(10.0)).color(t.text_faint));
                } else if client.connected {
                    let dc = ui.add(
                        egui::Button::new(RichText::new("Disconnect").font(Tokens::ui(10.0)).color(t.text_dim))
                            .fill(Color32::TRANSPARENT)
                            .stroke(Stroke::new(1.0, t.separator))
                            .corner_radius(CornerRadius::same(5))
                            .min_size(vec2(66.0, 22.0)),
                    );
                    app.auto.add_response(&format!("aiMode.disconnect.{}", client.id), &dc, &format!("Disconnect {}", client.name));
                    if dc.clicked() {
                        pending_action = Some(ClientAction::Disconnect(idx));
                    }
                    ui.label(RichText::new("Connected").font(Tokens::semibold(10.0)).color(EMERALD));
                } else {
                    let btn = ui.add(
                        egui::Button::new(RichText::new("Connect").font(Tokens::semibold(10.5)).color(AI_YELLOW_TEXT))
                            .fill(AI_YELLOW)
                            .corner_radius(CornerRadius::same(5))
                            .min_size(vec2(62.0, 22.0)),
                    );
                    app.auto.add_response(&format!("aiMode.connect.{}", client.id), &btn, &format!("Connect {}", client.name));
                    if btn.clicked() {
                        pending_action = Some(ClientAction::Connect(idx));
                    }
                }
            });
        });
        if client.just_connected && client.connected {
            ui.label(RichText::new(format!("Restart {} once, then prompt it directly.", client.name)).font(Tokens::ui(10.0)).color(EMERALD));
        }
    }

    match pending_action {
        Some(ClientAction::Connect(idx)) => {
            if let Some(client) = app.ai_mode.clients.get_mut(idx)
                && client.installed
            {
                let cmd = resolve_orpheus_mcp_command();
                match connect_client_at_path(&client.config_path, &cmd, port) {
                    Ok(()) => {
                        client.connected = true;
                        client.just_connected = true;
                        app.ai_mode.connect_error = None;
                    }
                    Err(e) => app.ai_mode.connect_error = Some(e),
                }
            }
        }
        Some(ClientAction::Disconnect(idx)) => {
            if let Some(client) = app.ai_mode.clients.get_mut(idx) {
                match disconnect_client_at_path(&client.config_path) {
                    Ok(()) => {
                        client.connected = false;
                        client.just_connected = false;
                        app.ai_mode.connect_error = None;
                    }
                    Err(e) => app.ai_mode.connect_error = Some(e),
                }
            }
        }
        None => {}
    }

    if let Some(ref err) = app.ai_mode.connect_error {
        ui.label(RichText::new(err).font(Tokens::ui(10.0)).color(Color32::from_rgb(0xEF, 0x44, 0x44)));
    }
}

fn draw_activity_section(app: &mut FilmcraftApp, ui: &mut Ui, t: &Tokens) {
    let mut undo_idx: Option<usize> = None;
    ui.horizontal(|ui| {
        ui.label(RichText::new("Recent Activity").font(Tokens::semibold(10.5)).color(t.text_dim));
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            if ui.small_button("Clear").clicked() {
                app.ai_bridge.activity.clear();
            }
        });
    });

    for (idx, entry) in app.ai_bridge.activity.iter().take(MAX_POPOVER_ACTIVITY).enumerate() {
        ui.horizontal(|ui| {
            let (dot_r, _) = ui.allocate_exact_size(vec2(6.0, 14.0), Sense::hover());
            ui.painter().circle_filled(dot_r.center(), 2.6, entry.color);
            let text_col = if entry.undone { t.text_faint } else { t.text };
            ui.label(RichText::new(&entry.summary).font(Tokens::ui(10.5)).color(text_col));
            if entry.undoable {
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if draw_quiet_undo_pill(ui, &mut app.auto, t, idx, entry.undone) {
                        undo_idx = Some(idx);
                    }
                });
            }
        });
    }

    if let Some(idx) = undo_idx {
        let _ = app.session.undo();
        if let Some(entry) = app.ai_bridge.activity.get_mut(idx) {
            entry.undone = true;
        }
    }
}

fn draw_quiet_undo_pill(ui: &mut Ui, auto: &mut crate::automation::Registry, t: &Tokens, idx: usize, undone: bool) -> bool {
    let label = if undone { "Undone" } else { "Undo" };
    let sense = if undone { Sense::hover() } else { Sense::click() };
    let w = if undone { 48.0 } else { 52.0 };
    let (r, resp) = ui.allocate_exact_size(vec2(w, 19.0), sense);
    auto.add(&format!("aiMode.activity.undo.{idx}"), r, label);
    let bg = if !undone && resp.hovered() { t.hover } else { Color32::TRANSPARENT };
    let border = if undone { t.separator } else { t.control_border };
    let fg = if undone { t.text_faint } else if resp.hovered() { t.text } else { t.text_dim };
    ui.painter().rect_filled(r, CornerRadius::same(9), bg);
    ui.painter().rect_stroke(r, CornerRadius::same(9), Stroke::new(1.0, border), StrokeKind::Inside);
    if !undone {
        paint_tiny_undo_arrow(ui.painter(), pos2(r.min.x + 9.0, r.center().y), fg);
        ui.painter().text(pos2(r.min.x + 18.0, r.center().y), Align2::LEFT_CENTER, label, Tokens::ui(9.5), fg);
    } else {
        ui.painter().text(r.center(), Align2::CENTER_CENTER, label, Tokens::ui(9.5), fg);
    }
    !undone && resp.clicked()
}

fn paint_tiny_undo_arrow(p: &egui::Painter, c: Pos2, col: Color32) {
    let s = Stroke::new(1.2, col);
    p.line_segment([pos2(c.x - 3.0, c.y - 1.5), pos2(c.x + 2.0, c.y - 1.5)], s);
    p.line_segment([pos2(c.x + 2.0, c.y - 1.5), pos2(c.x + 3.2, c.y + 0.5)], s);
    p.line_segment([pos2(c.x + 3.2, c.y + 0.5), pos2(c.x + 2.0, c.y + 2.5)], s);
    p.line_segment([pos2(c.x + 2.0, c.y + 2.5), pos2(c.x - 1.8, c.y + 2.5)], s);
    p.line_segment([pos2(c.x - 3.0, c.y - 1.5), pos2(c.x - 1.0, c.y - 3.4)], s);
    p.line_segment([pos2(c.x - 3.0, c.y - 1.5), pos2(c.x - 1.0, c.y + 0.4)], s);
}

fn paint_refresh_icon(p: &egui::Painter, r: Rect, col: Color32) {
    let c = r.center();
    let rad = (r.width().min(r.height()) * 0.36).max(3.0);
    let mut pts = Vec::with_capacity(14);
    for i in 0..=12 {
        let ang = -0.35 + (i as f32 / 12.0) * std::f32::consts::TAU * 0.78;
        pts.push(pos2(c.x + rad * ang.cos(), c.y + rad * ang.sin()));
    }
    p.add(Shape::line(pts, Stroke::new(1.4, col)));
    let tip = pos2(c.x + rad * (-0.35_f32).cos(), c.y + rad * (-0.35_f32).sin());
    p.line_segment([tip, tip + vec2(-3.5, -1.5)], Stroke::new(1.4, col));
    p.line_segment([tip, tip + vec2(1.0, -3.5)], Stroke::new(1.4, col));
}

fn draw_manual_json_section(app: &mut FilmcraftApp, ui: &mut Ui, t: &Tokens) {
    let w = ui.available_width().max(80.0);
    let (hdr_r, hdr_resp) = ui.allocate_exact_size(vec2(w, 20.0), Sense::click());
    app.auto.add("aiMode.advancedJson", hdr_r, "Manual JSON");
    if hdr_resp.hovered() {
        ui.painter().rect_filled(hdr_r, CornerRadius::same(4), t.hover);
    }
    let chev = if app.ai_mode.advanced_open { Icon::ChevronDown } else { Icon::ChevronRight };
    icons::paint(ui.painter(), Rect::from_center_size(pos2(hdr_r.min.x + 8.0, hdr_r.center().y), vec2(9.0, 9.0)), chev, t.text_dim);
    ui.painter().text(pos2(hdr_r.min.x + 19.0, hdr_r.center().y), Align2::LEFT_CENTER, "Manual JSON", Tokens::ui(10.5), t.text_dim);
    if hdr_resp.clicked() {
        app.ai_mode.advanced_open = !app.ai_mode.advanced_open;
    }

    if app.ai_mode.advanced_open {
        let port = app.session.prefs.ai_bridge.port;
        let snippet = crate::ai_bridge::setup_snippet(1, port);
        Frame::new().fill(t.app_bg).stroke(Stroke::new(1.0, t.field_border)).corner_radius(CornerRadius::same(6)).inner_margin(Margin::same(7)).show(ui, |ui| {
            let mut copy_buf = snippet.clone();
            ui.add(egui::TextEdit::multiline(&mut copy_buf).font(Tokens::mono(9.5)).desired_width(f32::INFINITY).desired_rows(5));
        });
        let now = ui.input(|i| i.time);
        ui.horizontal(|ui| {
            if ui.small_button("Copy JSON").clicked() {
                ui.ctx().copy_text(snippet);
                app.ai_mode.copied_at = Some(now);
            }
            if let Some(at) = app.ai_mode.copied_at
                && now - at < 2.5
            {
                ui.label(RichText::new("Copied").font(Tokens::ui(10.0)).color(EMERALD));
            }
        });
    }
}

/// Paint the compact yellow `AI Bridge` pill in the top header bar, anchored immediately to the LEFT
/// of the `[Creator | Studio]` switcher. Returns the pill's screen rect and records it as the
/// popover's anchor.
pub fn paint_header_pill(app: &mut FilmcraftApp, ui: &mut Ui, right_x: f32, center_y: f32, t: &Tokens) -> Rect {
    let p = ui.painter().clone();
    let active = app.ai_mode.open;
    let label = "AI Bridge";
    let g = p.layout_no_wrap(label.to_string(), Tokens::semibold(12.0), if active { AI_YELLOW_TEXT } else { AI_YELLOW });
    let w = g.size().x + 24.0;
    let pill = Rect::from_min_size(pos2(right_x - w, center_y - 13.0), vec2(w, 26.0));
    app.ai_mode.anchor_rect = Some(pill);

    let resp = ui.interact(pill, Id::unique("hdr-ai-mode"), Sense::click()).on_hover_text("Toggle AI Bridge (MCP)");
    app.auto.add("header.aiMode", pill, label);

    let hovered = resp.hovered();
    let (bg, border, text_col, dot_col) = if active || hovered {
        (AI_YELLOW, AI_YELLOW, AI_YELLOW_TEXT, AI_YELLOW_TEXT)
    } else {
        (Color32::from_rgba_unmultiplied(0xF5, 0xC5, 0x18, 28), AI_YELLOW, AI_YELLOW, AI_YELLOW)
    };
    p.rect_filled(pill, 6.0, bg);
    p.rect_stroke(pill, 6.0, Stroke::new(1.0, border), StrokeKind::Inside);
    p.circle_filled(pos2(pill.min.x + 9.0, pill.center().y), 3.0, dot_col);
    p.galley(pos2(pill.min.x + 16.0, pill.center().y - g.size().y / 2.0), g, text_col);
    if resp.clicked() {
        let ctx = ui.ctx().clone();
        toggle(app, &ctx);
    }
    let _ = t;
    pill
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_ai_bridge_popover_starts_closed() {
        let state = AiModeState::default();
        assert!(!state.open);
        assert!(state.anchor_rect.is_none());
        assert!(!state.clients_loaded);
        assert!(state.clients.is_empty());
        assert!(!state.advanced_open);
    }

    #[test]
    fn header_status_dot_reflects_stopped_listening_and_active_edit() {
        let idle = Color32::from_rgb(0x70, 0x70, 0x7A);
        assert_eq!(header_status_dot(false, false, idle).0, idle);
        assert_eq!(header_status_dot(false, true, idle).0, STATUS_GREEN);
        assert_eq!(header_status_dot(true, false, idle).0, AI_YELLOW);
        assert_eq!(header_status_dot(true, true, idle).0, AI_YELLOW);
    }

    #[test]
    fn popover_origin_stays_clamped_within_screen_bounds() {
        let screen = Rect::from_min_size(pos2(0.0, 0.0), vec2(1280.0, 720.0));
        let anchor = Rect::from_min_size(pos2(980.0, 6.0), vec2(84.0, 26.0));
        let p = popover_origin(Some(anchor), screen, POPOVER_WIDTH);
        assert!(p.x >= 8.0 && p.x + POPOVER_WIDTH <= 1280.0 - 8.0);
        assert_eq!(p.y, anchor.bottom() + 6.0);
    }
}

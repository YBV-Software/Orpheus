//! Dark Resolve/Linear design system and reusable inspector widgets.
//!
//! Single source of truth for spacing, heights, typography, colors, and layout helpers
//! so panel code stays free of magic numbers and hand-rolled geometry.

use std::ops::RangeInclusive;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use egui::{Align2, Color32, CornerRadius, FontId, Margin, Rect, Sense, Shape, Stroke, StrokeKind, pos2, vec2};
use filmcraft_export::Progress;

use crate::automation::Registry;
use crate::icons::{self, Icon};
use crate::theme::Tokens;

// ---------------------------------------------------------------------------
// 1. Design Tokens (Spacing, Geometry, Corner Radii, Colors, Typography)
// ---------------------------------------------------------------------------

/// Strict 4-step spacing scale: 4, 8, 12, 16.
pub const SPACE_XS: f32 = 4.0;
pub const SPACE_SM: f32 = 8.0;
pub const SPACE_MD: f32 = 12.0;
pub const SPACE_LG: f32 = 16.0;

/// Control and layout dimensions.
pub const CONTROL_H: f32 = 28.0;
pub const PRIMARY_BTN_H: f32 = 32.0;
pub const TAB_BAR_H: f32 = 32.0;
pub const LABEL_COL_W: f32 = 112.0;
pub const SLIDER_TRACK_H: f32 = 4.0;
pub const SLIDER_HANDLE_D: f32 = 12.0;
pub const SLIDER_VALUE_W: f32 = 56.0;
pub const CHECKBOX_SIZE: f32 = 16.0;
pub const CHIP_H: f32 = 20.0;
pub const HELP_ICON_SIZE: f32 = 16.0;
pub const PROGRESS_BAR_H: f32 = 4.0;
pub const RECIPE_CARD_H: f32 = 56.0;

/// Corner radii.
pub const RADIUS_CHECKBOX: u8 = 4;
pub const RADIUS_CONTROL: u8 = 6;
pub const RADIUS_CARD: u8 = 8;
pub const RADIUS_PILL: u8 = 255;

/// Disabled opacity factor (40%, no hover highlight).
pub const DISABLED_OPACITY: f32 = 0.40;

/// Named dark Resolve/Linear palette with a single blue accent.
pub const BG_PANEL: Color32 = Color32::from_rgb(0x12, 0x14, 0x18);
pub const BG_CARD: Color32 = Color32::from_rgb(0x19, 0x1C, 0x22);
pub const BG_CONTROL: Color32 = Color32::from_rgb(0x20, 0x24, 0x2D);
pub const BG_CONTROL_HOVER: Color32 = Color32::from_rgb(0x28, 0x2D, 0x38);
pub const BG_CONTROL_ACTIVE: Color32 = Color32::from_rgb(0x16, 0x19, 0x20);
pub const BORDER: Color32 = Color32::from_rgba_premultiplied(20, 20, 20, 20);
pub const BORDER_HOVER: Color32 = Color32::from_rgba_premultiplied(38, 38, 38, 38);
pub const BORDER_FOCUS: Color32 = Color32::from_rgb(0x3B, 0x82, 0xF6);

pub const TEXT_PRIMARY: Color32 = Color32::from_rgb(0xEC, 0xEE, 0xF2);
pub const TEXT_MUTED: Color32 = Color32::from_rgb(0x9C, 0xA3, 0xAF);
pub const TEXT_DIM: Color32 = Color32::from_rgb(0x6B, 0x72, 0x80);

pub const ACCENT: Color32 = Color32::from_rgb(0x25, 0x63, 0xEB);
pub const ACCENT_HOVER: Color32 = Color32::from_rgb(0x3B, 0x82, 0xF6);
pub const ACCENT_ACTIVE: Color32 = Color32::from_rgb(0x1D, 0x4E, 0xD8);
pub const ACCENT_TINT: Color32 = Color32::from_rgba_premultiplied(9, 19, 37, 38);

pub const SUCCESS: Color32 = Color32::from_rgb(0x22, 0xC5, 0x5E);
pub const SUCCESS_TINT: Color32 = Color32::from_rgba_premultiplied(4, 25, 12, 32);
pub const WARNING: Color32 = Color32::from_rgb(0xF5, 0x9E, 0x0B);
pub const WARNING_TINT: Color32 = Color32::from_rgba_premultiplied(29, 19, 1, 30);
pub const DANGER: Color32 = Color32::from_rgb(0xEF, 0x44, 0x44);

/// 4 typography styles only: Section title (13px semibold), Label (12px regular),
/// Value (12px regular), Caption/hint (11px regular).
pub fn font_section_title() -> FontId {
    Tokens::semibold(13.0)
}

pub fn font_label() -> FontId {
    Tokens::ui(12.0)
}

pub fn font_value() -> FontId {
    Tokens::ui(12.0)
}

pub fn font_value_semibold() -> FontId {
    Tokens::semibold(12.0)
}

pub fn font_caption() -> FontId {
    Tokens::ui(11.0)
}

pub fn font_tabular() -> FontId {
    Tokens::mono(11.0)
}

/// Apply `DISABLED_OPACITY` to any color.
pub fn with_disabled_alpha(c: Color32) -> Color32 {
    c.linear_multiply(DISABLED_OPACITY)
}

// ---------------------------------------------------------------------------
// 2. Text & Vector Drawing Helpers
// ---------------------------------------------------------------------------

/// Truncate single-line text safely at UTF-8 char boundaries so it never overflows `max_w`.
pub fn layout_truncated(painter: &egui::Painter, text: &str, font: FontId, color: Color32, max_w: f32) -> Arc<egui::Galley> {
    let full = painter.layout_no_wrap(text.to_string(), font.clone(), color);
    if full.size().x <= max_w || max_w <= SPACE_SM || text.is_empty() {
        return full;
    }
    let mut end = text.len();
    while end > 0 {
        let prev = text[..end].char_indices().next_back().map_or(0, |(idx, _)| idx);
        end = prev;
        let candidate = if end == 0 { "…".to_string() } else { format!("{}…", &text[..end]) };
        let g = painter.layout_no_wrap(candidate, font.clone(), color);
        if g.size().x <= max_w || end == 0 {
            return g;
        }
    }
    full
}

/// Paint a crisp 2-segment vector chevron (down when `expanded`, right when collapsed).
fn paint_chevron(painter: &egui::Painter, center: egui::Pos2, expanded: bool, color: Color32) {
    let stroke = Stroke::new(1.5, color);
    if expanded {
        let pts = vec![pos2(center.x - 3.5, center.y - 1.5), pos2(center.x, center.y + 2.0), pos2(center.x + 3.5, center.y - 1.5)];
        painter.add(Shape::line(pts, stroke));
    } else {
        let pts = vec![pos2(center.x - 1.5, center.y - 3.5), pos2(center.x + 2.0, center.y), pos2(center.x - 1.5, center.y + 3.5)];
        painter.add(Shape::line(pts, stroke));
    }
}

/// Paint a crisp downward combo-box chevron.
fn paint_dropdown_chevron(painter: &egui::Painter, center: egui::Pos2, color: Color32) {
    paint_chevron(painter, center, true, color);
}

/// Paint a crisp checkmark inside a `16px` checkbox.
fn paint_checkmark(painter: &egui::Painter, rect: Rect, color: Color32) {
    let cx = rect.center().x;
    let cy = rect.center().y;
    let pts = vec![pos2(cx - 3.5, cy + 0.2), pos2(cx - 1.0, cy + 2.8), pos2(cx + 3.8, cy - 2.6)];
    painter.add(Shape::line(pts, Stroke::new(1.8, color)));
}

// ---------------------------------------------------------------------------
// 3. Top Tab Bar
// ---------------------------------------------------------------------------

pub struct TabItem<'a, T: Copy + PartialEq> {
    pub value: T,
    pub auto_id: &'a str,
    pub label: &'a str,
}

/// Unified top tab bar with 2px `ACCENT` bottom indicator on the active tab.
pub fn tab_bar<T: Copy + PartialEq>(ui: &mut egui::Ui, auto: &mut Registry, current: &mut T, tabs: &[TabItem<'_, T>]) {
    if tabs.is_empty() {
        return;
    }
    let w = ui.available_width().max(80.0);
    let (bar_r, _) = ui.allocate_exact_size(vec2(w, TAB_BAR_H), Sense::hover());
    ui.painter().line_segment([pos2(bar_r.min.x, bar_r.max.y), pos2(bar_r.max.x, bar_r.max.y)], Stroke::new(1.0, BORDER));

    let count = tabs.len() as f32;
    let tab_w = (bar_r.width() / count).max(24.0);
    for (i, tab) in tabs.iter().enumerate() {
        let x0 = bar_r.min.x + tab_w * i as f32;
        let x1 = if i + 1 == tabs.len() { bar_r.max.x } else { x0 + tab_w };
        let r = Rect::from_min_max(pos2(x0, bar_r.min.y), pos2(x1, bar_r.max.y));
        let active = *current == tab.value;
        let resp = ui.interact(r, egui::Id::unique(tab.auto_id), Sense::click());
        auto.add(tab.auto_id, r, tab.label);

        if resp.hovered() && !active {
            ui.painter().rect_filled(r, CornerRadius::ZERO, BG_CONTROL_HOVER.linear_multiply(0.45));
        }
        if active {
            let line_y = r.max.y - 1.0;
            ui.painter().line_segment([pos2(r.min.x + SPACE_SM, line_y), pos2(r.max.x - SPACE_SM, line_y)], Stroke::new(2.0, ACCENT_HOVER));
        }

        let fg = if active || resp.hovered() { TEXT_PRIMARY } else { TEXT_MUTED };
        let font = if active { font_value_semibold() } else { font_label() };
        let g = layout_truncated(ui.painter(), tab.label, font, fg, (r.width() - SPACE_MD).max(12.0));
        ui.painter().galley(pos2((r.center().x - g.size().x * 0.5).max(r.min.x + SPACE_XS), r.center().y - g.size().y * 0.5), g, fg);

        if resp.clicked() {
            *current = tab.value;
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Pill Chip & Help Icon
// ---------------------------------------------------------------------------

/// Pill-shaped badge (`ACCENT_TINT` for GPU/Active, neutral muted for CPU/Idle).
pub fn chip(ui: &mut egui::Ui, text: &str, is_accent: bool) -> egui::Response {
    let fg = if is_accent { ACCENT_HOVER } else { TEXT_MUTED };
    let fill = if is_accent { ACCENT_TINT } else { BG_CONTROL };
    let stroke_col = if is_accent { ACCENT_HOVER.linear_multiply(0.35) } else { BORDER };
    let font = font_caption();
    let g = ui.painter().layout_no_wrap(text.to_string(), font, fg);
    let w = (g.size().x + SPACE_MD + SPACE_XS).max(32.0);
    let (r, resp) = ui.allocate_exact_size(vec2(w, CHIP_H), Sense::hover());
    ui.painter().rect_filled(r, CornerRadius::same(RADIUS_PILL), fill);
    ui.painter().rect_stroke(r, CornerRadius::same(RADIUS_PILL), Stroke::new(1.0, stroke_col), StrokeKind::Inside);
    ui.painter().galley(pos2(r.center().x - g.size().x * 0.5, r.center().y - g.size().y * 0.5), g, fg);
    resp
}

/// Hoverable (and click-to-pin) `?` help icon. Returns its allocated rect for automation registration.
pub fn help_icon(ui: &mut egui::Ui, id: &str, tooltip: &str) -> Rect {
    let (r, resp) = ui.allocate_exact_size(vec2(HELP_ICON_SIZE, HELP_ICON_SIZE), Sense::click());
    let pin_id = egui::Id::unique(("inspector-help-pin", id));
    let mut pinned = ui.ctx().data(|d| d.get_temp::<bool>(pin_id).unwrap_or(false));
    if resp.clicked() {
        pinned = !pinned;
    } else if pinned && ui.input(|i| i.pointer.any_pressed()) && !resp.hovered() {
        pinned = false;
    }
    ui.ctx().data_mut(|d| d.insert_temp(pin_id, pinned));

    let active = resp.hovered() || pinned;
    let center = r.center();
    let radius = HELP_ICON_SIZE * 0.5 - 0.5;
    let fill = if active { ACCENT_TINT } else { BG_CONTROL };
    let stroke_col = if active { BORDER_FOCUS } else { BORDER };
    let text_col = if active { TEXT_PRIMARY } else { TEXT_MUTED };
    ui.painter().circle_filled(center, radius, fill);
    ui.painter().circle_stroke(center, radius, Stroke::new(1.0, stroke_col));
    ui.painter().text(center, Align2::CENTER_CENTER, "?", font_caption(), text_col);

    if active {
        let anchor = if resp.hovered() { egui::PopupAnchor::Pointer } else { egui::PopupAnchor::from(r) };
        egui::Tooltip::always_open(ui.ctx().clone(), ui.layer_id(), egui::Id::unique(("inspector-help-tip", id)), anchor).show(|ui| {
            ui.set_max_width(260.0);
            ui.label(egui::RichText::new(tooltip).font(font_caption()).color(TEXT_PRIMARY));
        });
    }
    r
}

// ---------------------------------------------------------------------------
// 5. Section Card
// ---------------------------------------------------------------------------

pub struct SectionCardSpec<'a> {
    pub id: &'a str,
    pub title: &'a str,
    pub badge: Option<(&'a str, bool)>,
    pub help_id: &'a str,
    pub help_tooltip: &'a str,
    pub collapsible: bool,
    pub default_open: bool,
}

/// Unified dark section card with `BG_CARD`, `8px` radius, `1px` `BORDER`, `12px` inner padding,
/// `12px` bottom gap, and header with painted vector chevron, `13px` semibold title,
/// right-aligned pill chip (`badge`) + hoverable `?` help icon. Returns the help icon rect.
pub fn section_card(ui: &mut egui::Ui, spec: &SectionCardSpec<'_>, add_contents: impl FnOnce(&mut egui::Ui, f32)) -> Rect {
    let state_id = egui::Id::unique(("inspector-card-open", spec.id));
    let mut open = if spec.collapsible { ui.ctx().data(|d| d.get_temp::<bool>(state_id).unwrap_or(spec.default_open)) } else { true };
    let mut help_rect = Rect::NOTHING;

    let outer_w = ui.available_width().max(160.0);
    let inner_w = (outer_w - SPACE_MD * 2.0).max(120.0);

    egui::Frame::new()
        .fill(BG_CARD)
        .stroke(Stroke::new(1.0, BORDER))
        .corner_radius(CornerRadius::same(RADIUS_CARD))
        .inner_margin(Margin::same(SPACE_MD as i8))
        .show(ui, |ui| {
            ui.set_min_width(inner_w);
            ui.set_max_width(inner_w);
            ui.spacing_mut().item_spacing = vec2(SPACE_SM, SPACE_SM);

            // Header row
            let badge_w = spec.badge.map_or(0.0, |(txt, _)| {
                let g = ui.painter().layout_no_wrap(txt.to_string(), font_caption(), TEXT_MUTED);
                (g.size().x + SPACE_MD + SPACE_XS).max(32.0) + SPACE_SM
            });
            let right_w = HELP_ICON_SIZE + badge_w + SPACE_SM;
            let title_btn_w = (inner_w - right_w).max(60.0);

            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = SPACE_SM;

                let sense = if spec.collapsible { Sense::click() } else { Sense::hover() };
                let (hdr_r, hdr_resp) = ui.allocate_exact_size(vec2(title_btn_w, CONTROL_H), sense);
                if spec.collapsible && hdr_resp.hovered() {
                    ui.painter().rect_filled(hdr_r, CornerRadius::same(RADIUS_CONTROL), BG_CONTROL_HOVER.linear_multiply(0.45));
                }

                let text_x = if spec.collapsible {
                    paint_chevron(ui.painter(), pos2(hdr_r.min.x + SPACE_SM, hdr_r.center().y), open, TEXT_MUTED);
                    hdr_r.min.x + SPACE_LG + SPACE_XS
                } else {
                    hdr_r.min.x
                };

                let max_title_w = (hdr_r.max.x - text_x - SPACE_XS).max(20.0);
                let title_g = layout_truncated(ui.painter(), spec.title, font_section_title(), TEXT_PRIMARY, max_title_w);
                ui.painter().galley(pos2(text_x, hdr_r.center().y - title_g.size().y * 0.5), title_g, TEXT_PRIMARY);

                if spec.collapsible && hdr_resp.clicked() {
                    open = !open;
                }

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.spacing_mut().item_spacing.x = SPACE_SM;
                    help_rect = help_icon(ui, spec.help_id, spec.help_tooltip);
                    if let Some((badge_txt, is_accent)) = spec.badge
                        && !badge_txt.is_empty()
                    {
                        chip(ui, badge_txt, is_accent);
                    }
                });
            });

            if open {
                ui.add_space(SPACE_XS);
                add_contents(ui, inner_w);
            }
        });

    if spec.collapsible {
        ui.ctx().data_mut(|d| d.insert_temp(state_id, open));
    }

    // 12px gap between cards
    ui.add_space(SPACE_MD);
    help_rect
}

// ---------------------------------------------------------------------------
// 6. Setting Row & Inline Divider
// ---------------------------------------------------------------------------

/// Compute exact label width (`112px` across standard `320px..600px` panel widths) and
/// exact remaining right control width so every control shares identical left/right edges.
pub fn split_setting_columns(inner_w: f32) -> (f32, f32) {
    let safe_w = inner_w.max(120.0);
    let label_w = LABEL_COL_W.min((safe_w - SPACE_SM - 72.0).max(56.0));
    let ctrl_w = (safe_w - label_w - SPACE_SM).max(60.0);
    (label_w, ctrl_w)
}

/// Two-column inspector row: fixed `112px` left-aligned muted label + right control filling `ctrl_w`.
pub fn setting_row<R>(ui: &mut egui::Ui, label: &str, add_control: impl FnOnce(&mut egui::Ui, f32) -> R) -> R {
    let avail_w = ui.available_width().max(120.0);
    let (label_w, ctrl_w) = split_setting_columns(avail_w);
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = SPACE_SM;
        let (lbl_r, _) = ui.allocate_exact_size(vec2(label_w, CONTROL_H), Sense::hover());
        let g = layout_truncated(ui.painter(), label, font_label(), TEXT_MUTED, (label_w - SPACE_XS).max(16.0));
        ui.painter().galley(pos2(lbl_r.min.x, lbl_r.center().y - g.size().y * 0.5), g, TEXT_MUTED);

        ui.allocate_ui_with_layout(vec2(ctrl_w, CONTROL_H), egui::Layout::left_to_right(egui::Align::Center), |ui| {
            ui.set_min_width(ctrl_w);
            ui.set_max_width(ctrl_w);
            add_control(ui, ctrl_w)
        })
        .inner
    })
    .inner
}

/// Thin 1px horizontal divider inside a card.
pub fn inline_divider(ui: &mut egui::Ui) {
    let w = ui.available_width().max(20.0);
    let (r, _) = ui.allocate_exact_size(vec2(w, 1.0), Sense::hover());
    ui.painter().rect_filled(r, CornerRadius::ZERO, BORDER);
}

// ---------------------------------------------------------------------------
// 7. Segmented Control
// ---------------------------------------------------------------------------

pub struct SegmentOption<'a, T: Copy + PartialEq> {
    pub value: T,
    pub auto_id: &'a str,
    pub label: &'a str,
    pub enabled: bool,
    pub disabled_tip: Option<&'a str>,
}

impl<'a, T: Copy + PartialEq> SegmentOption<'a, T> {
    pub fn new(value: T, auto_id: &'a str, label: &'a str) -> Self {
        Self { value, auto_id, label, enabled: true, disabled_tip: None }
    }

    pub fn with_enabled(mut self, enabled: bool, disabled_tip: Option<&'a str>) -> Self {
        self.enabled = enabled;
        self.disabled_tip = disabled_tip;
        self
    }
}

/// Equal-width segments in one row (`28px` height, `6px` radius, `ACCENT` selected fill, `BG_CONTROL` unselected).
pub fn segmented<T: Copy + PartialEq>(ui: &mut egui::Ui, auto: &mut Registry, width: f32, current: &mut T, options: &[SegmentOption<'_, T>]) -> bool {
    if options.is_empty() {
        return false;
    }
    let total_w = width.max(60.0);
    let (outer_r, _) = ui.allocate_exact_size(vec2(total_w, CONTROL_H), Sense::hover());
    ui.painter().rect_filled(outer_r, CornerRadius::same(RADIUS_CONTROL), BG_CONTROL);
    ui.painter().rect_stroke(outer_r, CornerRadius::same(RADIUS_CONTROL), Stroke::new(1.0, BORDER), StrokeKind::Inside);

    let count = options.len() as f32;
    let pad = 2.0;
    let inner_r = outer_r.shrink(pad);
    let seg_w = (inner_r.width() / count).max(16.0);
    let mut changed = false;

    for (i, opt) in options.iter().enumerate() {
        let x0 = inner_r.min.x + seg_w * i as f32;
        let x1 = if i + 1 == options.len() { inner_r.max.x } else { x0 + seg_w };
        let seg_r = Rect::from_min_max(pos2(x0, inner_r.min.y), pos2(x1, inner_r.max.y));

        let sense = if opt.enabled { Sense::click() } else { Sense::hover() };
        let mut resp = ui.interact(seg_r, egui::Id::unique(opt.auto_id), sense);
        if !opt.enabled
            && let Some(tip) = opt.disabled_tip
        {
            resp = resp.on_hover_text(tip);
        }

        auto.add(opt.auto_id, seg_r, opt.label);
        if let Some(el) = auto.elements.last_mut() {
            el.enabled = Some(opt.enabled);
        }

        let selected = *current == opt.value && opt.enabled;
        let fill = if !opt.enabled {
            Color32::TRANSPARENT
        } else if selected {
            if resp.is_pointer_button_down_on() {
                ACCENT_ACTIVE
            } else if resp.hovered() {
                ACCENT_HOVER
            } else {
                ACCENT
            }
        } else if resp.hovered() {
            BG_CONTROL_HOVER
        } else {
            Color32::TRANSPARENT
        };

        if fill != Color32::TRANSPARENT {
            ui.painter().rect_filled(seg_r, CornerRadius::same(RADIUS_CHECKBOX), fill);
        }

        let fg = if !opt.enabled {
            with_disabled_alpha(TEXT_MUTED)
        } else if selected {
            Color32::WHITE
        } else if resp.hovered() {
            TEXT_PRIMARY
        } else {
            TEXT_MUTED
        };
        let font = if selected { font_value_semibold() } else { font_label() };
        let g = layout_truncated(ui.painter(), opt.label, font, fg, (seg_r.width() - SPACE_SM).max(10.0));
        ui.painter().galley(pos2((seg_r.center().x - g.size().x * 0.5).max(seg_r.min.x + SPACE_XS), seg_r.center().y - g.size().y * 0.5), g, fg);

        if opt.enabled && resp.clicked() && *current != opt.value {
            *current = opt.value;
            changed = true;
        }
    }

    changed
}

// ---------------------------------------------------------------------------
// 8. Custom Slider Row
// ---------------------------------------------------------------------------

/// Fixed `112px` label column + fluid `4px`-tall custom-drawn track rail (`ACCENT` filled
/// portion + `12px` round handle) + fixed-width (`56px`) right-aligned tabular value label.
#[allow(clippy::too_many_arguments)]
pub fn slider_row(
    ui: &mut egui::Ui,
    auto: &mut Registry,
    id: &str,
    label: &str,
    value: &mut f64,
    range: RangeInclusive<f64>,
    suffix: &str,
    decimals: usize,
) -> bool {
    let min_v = *range.start();
    let max_v = *range.end();
    let (lo, hi) = if min_v <= max_v { (min_v, max_v) } else { (max_v, min_v) };
    let span = hi - lo;

    let mut changed = false;
    setting_row(ui, label, |ui, ctrl_w| {
        ui.spacing_mut().item_spacing.x = SPACE_SM;
        let track_w = (ctrl_w - SLIDER_VALUE_W - SPACE_SM).max(32.0);
        let (track_r, resp) = ui.allocate_exact_size(vec2(track_w, CONTROL_H), Sense::click_and_drag());
        auto.add(id, track_r, label);

        let handle_r = SLIDER_HANDLE_D * 0.5;
        let rail_min_x = track_r.min.x + handle_r;
        let rail_max_x = (track_r.max.x - handle_r).max(rail_min_x + 1.0);
        let rail_w = rail_max_x - rail_min_x;

        if (resp.clicked() || resp.dragged())
            && let Some(pos) = resp.interact_pointer_pos()
            && span > 0.0
            && span.is_finite()
        {
            let t = f64::from(((pos.x - rail_min_x) / rail_w).clamp(0.0, 1.0));
            let next = (lo + t * span).clamp(lo, hi);
            if next.is_finite() && (next - *value).abs() > f64::EPSILON {
                *value = next;
                changed = true;
            }
        }

        let norm = if span > 0.0 && value.is_finite() { ((*value - lo) / span).clamp(0.0, 1.0) as f32 } else { 0.0 };
        let handle_x = rail_min_x + norm * rail_w;
        let cy = track_r.center().y;

        // Background track rail (4px tall)
        let rail_rect = Rect::from_min_max(pos2(rail_min_x, cy - SLIDER_TRACK_H * 0.5), pos2(rail_max_x, cy + SLIDER_TRACK_H * 0.5));
        ui.painter().rect_filled(rail_rect, CornerRadius::same(RADIUS_PILL), BG_CONTROL);
        ui.painter().rect_stroke(rail_rect, CornerRadius::same(RADIUS_PILL), Stroke::new(1.0, BORDER), StrokeKind::Inside);

        // Filled ACCENT portion
        let fill_rect = Rect::from_min_max(rail_rect.min, pos2(handle_x.max(rail_min_x), rail_rect.max.y));
        ui.painter().rect_filled(fill_rect, CornerRadius::same(RADIUS_PILL), ACCENT);

        // 12px round handle
        let active = resp.dragged() || resp.is_pointer_button_down_on();
        let hovered = resp.hovered();
        if active || hovered {
            ui.painter().circle_filled(pos2(handle_x, cy), handle_r + 3.0, ACCENT_TINT);
        }
        let handle_fill = if active { TEXT_PRIMARY } else { Color32::WHITE };
        let handle_stroke = if active || hovered { ACCENT_HOVER } else { ACCENT };
        ui.painter().circle_filled(pos2(handle_x, cy), handle_r, handle_fill);
        ui.painter().circle_stroke(pos2(handle_x, cy), handle_r, Stroke::new(1.5, handle_stroke));

        // Fixed-width (56px) right-aligned tabular readout
        let formatted = if decimals == 0 {
            format!("{:.0}{suffix}", *value)
        } else {
            format!("{:.prec$}{suffix}", *value, prec = decimals)
        };
        let (val_r, _) = ui.allocate_exact_size(vec2(SLIDER_VALUE_W, CONTROL_H), Sense::hover());
        let val_g = layout_truncated(ui.painter(), &formatted, font_tabular(), TEXT_PRIMARY, SLIDER_VALUE_W);
        ui.painter().galley(pos2((val_r.max.x - val_g.size().x).max(val_r.min.x), val_r.center().y - val_g.size().y * 0.5), val_g, TEXT_PRIMARY);
    });
    changed
}

// ---------------------------------------------------------------------------
// 9. Buttons (Primary & Ghost)
// ---------------------------------------------------------------------------

/// Full card inner width (`inner_w`), `32px` height, `6px` radius, `ACCENT` fill,
/// crisp vector icon left of text. Disabled state renders at 40% opacity with no hover highlight.
pub fn primary_button(
    ui: &mut egui::Ui,
    auto: &mut Registry,
    id: &str,
    icon: Icon,
    text: &str,
    enabled: bool,
    disabled_tip: Option<&str>,
) -> bool {
    let w = ui.available_width().max(80.0);
    let sense = if enabled { Sense::click() } else { Sense::hover() };
    let (r, mut resp) = ui.allocate_exact_size(vec2(w, PRIMARY_BTN_H), sense);
    if !enabled
        && let Some(tip) = disabled_tip
    {
        resp = resp.on_hover_text(tip);
    }

    auto.add(id, r, text);
    if let Some(el) = auto.elements.last_mut() {
        el.enabled = Some(enabled);
    }

    let fill = if !enabled {
        with_disabled_alpha(ACCENT)
    } else if resp.is_pointer_button_down_on() {
        ACCENT_ACTIVE
    } else if resp.hovered() {
        ACCENT_HOVER
    } else {
        ACCENT
    };
    let fg = if enabled { Color32::WHITE } else { with_disabled_alpha(Color32::WHITE) };

    ui.painter().rect_filled(r, CornerRadius::same(RADIUS_CONTROL), fill);
    if enabled && resp.has_focus() {
        ui.painter().rect_stroke(r, CornerRadius::same(RADIUS_CONTROL), Stroke::new(1.5, BORDER_FOCUS), StrokeKind::Inside);
    }

    let icon_s = 14.0;
    let gap = SPACE_SM;
    let max_text_w = (r.width() - icon_s - gap - SPACE_LG).max(16.0);
    let g = layout_truncated(ui.painter(), text, font_value_semibold(), fg, max_text_w);
    let total = icon_s + gap + g.size().x;
    let sx = (r.center().x - total * 0.5).max(r.min.x + SPACE_SM);
    icons::paint(ui.painter(), Rect::from_center_size(pos2(sx + icon_s * 0.5, r.center().y), vec2(icon_s, icon_s)), icon, fg);
    ui.painter().galley(pos2(sx + icon_s + gap, r.center().y - g.size().y * 0.5), g, fg);

    enabled && resp.clicked()
}

/// Compact secondary ghost button (`Settings`, `Open Game Catalog`, `Reset`, `Skills Folder`, `Reload`, etc.)
/// with consistent subtle border and hover.
pub fn ghost_button(ui: &mut egui::Ui, auto: &mut Registry, id: &str, text: &str, tooltip: Option<&str>) -> bool {
    ghost_button_sized(ui, auto, id, text, tooltip, None, CONTROL_H, true)
}

/// Compact ghost button variant with explicit height (e.g. `24px` inside tight toolbars) or full width.
#[allow(clippy::too_many_arguments)]
pub fn ghost_button_sized(
    ui: &mut egui::Ui,
    auto: &mut Registry,
    id: &str,
    text: &str,
    tooltip: Option<&str>,
    fixed_w: Option<f32>,
    height: f32,
    enabled: bool,
) -> bool {
    let font = font_caption();
    let raw_g = ui.painter().layout_no_wrap(text.to_string(), font.clone(), TEXT_MUTED);
    let raw_w = fixed_w.unwrap_or_else(|| (raw_g.size().x + SPACE_LG).max(48.0));
    let w = if raw_w.is_finite() { raw_w.max(1.0) } else { 48.0 };
    let h = if height.is_finite() { height.max(1.0) } else { CONTROL_H };
    let sense = if enabled { Sense::click() } else { Sense::hover() };
    let (r, mut resp) = ui.allocate_exact_size(vec2(w, h), sense);
    if let Some(tip) = tooltip {
        resp = resp.on_hover_text(tip);
    }
    auto.add(id, r, text);
    if let Some(el) = auto.elements.last_mut() {
        el.enabled = Some(enabled);
    }

    let fill = if !enabled {
        Color32::TRANSPARENT
    } else if resp.is_pointer_button_down_on() {
        BG_CONTROL_ACTIVE
    } else if resp.hovered() {
        BG_CONTROL_HOVER
    } else {
        BG_CONTROL.linear_multiply(0.55)
    };
    let border = if !enabled {
        with_disabled_alpha(BORDER)
    } else if resp.hovered() {
        BORDER_HOVER
    } else {
        BORDER
    };
    let fg = if !enabled {
        with_disabled_alpha(TEXT_MUTED)
    } else if resp.hovered() {
        TEXT_PRIMARY
    } else {
        TEXT_MUTED
    };

    ui.painter().rect_filled(r, CornerRadius::same(RADIUS_CONTROL), fill);
    ui.painter().rect_stroke(r, CornerRadius::same(RADIUS_CONTROL), Stroke::new(1.0, border), StrokeKind::Inside);

    let g = layout_truncated(ui.painter(), text, font, fg, (r.width() - SPACE_SM).max(12.0));
    ui.painter().galley(pos2((r.center().x - g.size().x * 0.5).max(r.min.x + SPACE_XS), r.center().y - g.size().y * 0.5), g, fg);

    enabled && resp.clicked()
}

// ---------------------------------------------------------------------------
// 10. Status Row
// ---------------------------------------------------------------------------

/// Compact status row with colored status dot (`SUCCESS`/`WARNING`) + muted text on the left,
/// and optional right-aligned `ghost_button` (e.g. `Settings` or `Reset`).
#[allow(clippy::too_many_arguments)]
pub fn status_row(
    ui: &mut egui::Ui,
    auto: &mut Registry,
    status_auto_id: Option<&str>,
    is_ready: bool,
    status_text: &str,
    status_tooltip: Option<&str>,
    action: Option<(&str, &str, Option<&str>)>,
) -> bool {
    let mut action_clicked = false;
    let total_w = ui.available_width().max(120.0);
    let action_w = action.map_or(0.0, |(_, label, _)| {
        let g = ui.painter().layout_no_wrap(label.to_string(), font_caption(), TEXT_MUTED);
        (g.size().x + SPACE_LG).max(48.0) + SPACE_SM
    });
    let left_w = (total_w - action_w).max(60.0);

    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = SPACE_SM;

        let (left_r, mut left_resp) = ui.allocate_exact_size(vec2(left_w, CONTROL_H), Sense::hover());
        if let Some(tip) = status_tooltip {
            left_resp = left_resp.on_hover_text(tip);
        }
        let _ = left_resp;
        if let Some(aid) = status_auto_id {
            auto.add(aid, left_r, status_text);
        }

        let dot_col = if is_ready { SUCCESS } else { WARNING };
        let dot_center = pos2(left_r.min.x + SPACE_XS, left_r.center().y);
        ui.painter().circle_filled(dot_center, 3.5, dot_col);

        let text_x = left_r.min.x + SPACE_MD;
        let max_txt_w = (left_r.max.x - text_x).max(16.0);
        let g = layout_truncated(ui.painter(), status_text, font_caption(), TEXT_MUTED, max_txt_w);
        ui.painter().galley(pos2(text_x, left_r.center().y - g.size().y * 0.5), g, TEXT_MUTED);

        if let Some((act_id, act_label, act_tip)) = action {
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ghost_button_sized(ui, auto, act_id, act_label, act_tip, None, 24.0, true) {
                    action_clicked = true;
                }
            });
        }
    });

    action_clicked
}

// ---------------------------------------------------------------------------
// 11. Custom Checkbox
// ---------------------------------------------------------------------------

/// Custom `16px` square checkbox (`4px` radius, `ACCENT` fill + vector checkmark when checked,
/// full label row clickable).
pub fn checkbox(ui: &mut egui::Ui, auto: &mut Registry, id: &str, checked: &mut bool, label: &str, tooltip: Option<&str>) -> bool {
    let w = ui.available_width().max(80.0);
    let (row_r, mut resp) = ui.allocate_exact_size(vec2(w, CONTROL_H), Sense::click());
    if let Some(tip) = tooltip {
        resp = resp.on_hover_text(tip);
    }
    auto.add(id, row_r, label);

    let box_r = Rect::from_min_size(pos2(row_r.min.x, row_r.center().y - CHECKBOX_SIZE * 0.5), vec2(CHECKBOX_SIZE, CHECKBOX_SIZE));
    let fill = if *checked {
        if resp.hovered() { ACCENT_HOVER } else { ACCENT }
    } else if resp.hovered() {
        BG_CONTROL_HOVER
    } else {
        BG_CONTROL
    };
    let stroke_col = if *checked {
        if resp.hovered() { ACCENT_HOVER } else { ACCENT }
    } else if resp.hovered() {
        BORDER_HOVER
    } else {
        BORDER
    };

    ui.painter().rect_filled(box_r, CornerRadius::same(RADIUS_CHECKBOX), fill);
    ui.painter().rect_stroke(box_r, CornerRadius::same(RADIUS_CHECKBOX), Stroke::new(1.0, stroke_col), StrokeKind::Inside);
    if *checked {
        paint_checkmark(ui.painter(), box_r, Color32::WHITE);
    }

    let text_x = box_r.max.x + SPACE_SM;
    let text_fg = if resp.hovered() || *checked { TEXT_PRIMARY } else { TEXT_MUTED };
    let g = layout_truncated(ui.painter(), label, font_value(), text_fg, (row_r.max.x - text_x).max(16.0));
    ui.painter().galley(pos2(text_x, row_r.center().y - g.size().y * 0.5), g, text_fg);

    if resp.clicked() {
        *checked = !*checked;
        true
    } else {
        false
    }
}

// ---------------------------------------------------------------------------
// 12. Unified Combo Box
// ---------------------------------------------------------------------------

/// Unified `28px` combo box with `BG_CONTROL` fill, `BORDER`, vector chevron on the right,
/// and `BG_CARD` popup styling.
#[allow(clippy::too_many_arguments)]
pub fn combo_box<T: Copy + PartialEq>(
    ui: &mut egui::Ui,
    auto: &mut Registry,
    salt: &str,
    auto_id: &str,
    auto_label: &str,
    width: f32,
    selected_text: &str,
    choices: &[(T, &str)],
    current: &mut T,
) -> bool {
    let mut changed = false;
    combo_box_custom(ui, auto, salt, auto_id, auto_label, width, selected_text, |ui| {
        for &(val, shown) in choices {
            let is_sel = *current == val;
            if combo_popup_item(ui, shown, is_sel) {
                *current = val;
                changed = true;
                ui.close();
            }
        }
    });
    changed
}

/// Unified `28px` combo box with custom popup item builder (for dynamic labels like language/model lists).
#[allow(clippy::too_many_arguments)]
pub fn combo_box_custom(
    ui: &mut egui::Ui,
    auto: &mut Registry,
    salt: &str,
    auto_id: &str,
    auto_label: &str,
    width: f32,
    selected_text: &str,
    add_items: impl FnOnce(&mut egui::Ui),
) {
    let w = width.max(60.0);
    let (r, resp) = ui.allocate_exact_size(vec2(w, CONTROL_H), Sense::click());
    auto.add(auto_id, r, auto_label);

    let popup_id = egui::Id::unique(("inspector-combo", salt));
    let is_open = egui::Popup::is_id_open(ui.ctx(), popup_id);

    let fill = if is_open || resp.hovered() { BG_CONTROL_HOVER } else { BG_CONTROL };
    let border = if is_open { BORDER_FOCUS } else if resp.hovered() { BORDER_HOVER } else { BORDER };

    ui.painter().rect_filled(r, CornerRadius::same(RADIUS_CONTROL), fill);
    ui.painter().rect_stroke(r, CornerRadius::same(RADIUS_CONTROL), Stroke::new(1.0, border), StrokeKind::Inside);

    let chevron_zone = 24.0;
    let text_max_w = (r.width() - chevron_zone - SPACE_SM).max(16.0);
    let g = layout_truncated(ui.painter(), selected_text, font_value(), TEXT_PRIMARY, text_max_w);
    ui.painter().galley(pos2(r.min.x + SPACE_SM, r.center().y - g.size().y * 0.5), g, TEXT_PRIMARY);

    let chevron_c = pos2(r.max.x - chevron_zone * 0.5, r.center().y);
    paint_dropdown_chevron(ui.painter(), chevron_c, if is_open { TEXT_PRIMARY } else { TEXT_MUTED });

    let popup_frame = egui::Frame::new()
        .fill(BG_CARD)
        .stroke(Stroke::new(1.0, BORDER_HOVER))
        .corner_radius(CornerRadius::same(RADIUS_CONTROL))
        .inner_margin(Margin::same(SPACE_XS as i8));

    egui::Popup::menu(&resp)
        .id(popup_id)
        .frame(popup_frame)
        .width(w)
        .show(|ui| {
            ui.set_min_width((w - SPACE_SM).max(120.0));
            ui.spacing_mut().item_spacing.y = 2.0;
            egui::ScrollArea::vertical().max_height(260.0).show(ui, |ui| {
                add_items(ui);
            });
        });
}

/// Styled selectable item inside a `combo_box_custom` popup.
pub fn combo_popup_item(ui: &mut egui::Ui, label: &str, selected: bool) -> bool {
    let w = ui.available_width().max(80.0);
    let (r, resp) = ui.allocate_exact_size(vec2(w, CONTROL_H), Sense::click());
    let fill = if selected {
        ACCENT_TINT
    } else if resp.hovered() {
        BG_CONTROL_HOVER
    } else {
        Color32::TRANSPARENT
    };
    if fill != Color32::TRANSPARENT {
        ui.painter().rect_filled(r, CornerRadius::same(RADIUS_CHECKBOX), fill);
    }
    let fg = if selected { ACCENT_HOVER } else if resp.hovered() { TEXT_PRIMARY } else { TEXT_MUTED };
    let font = if selected { font_value_semibold() } else { font_value() };
    let g = layout_truncated(ui.painter(), label, font, fg, (r.width() - SPACE_MD).max(16.0));
    ui.painter().galley(pos2(r.min.x + SPACE_SM, r.center().y - g.size().y * 0.5), g, fg);
    resp.clicked()
}

/// Convenience helper: `setting_row` + unified `combo_box`.
pub fn combo_row<T: Copy + PartialEq>(
    ui: &mut egui::Ui,
    auto: &mut Registry,
    salt: &str,
    auto_id: &str,
    label: &str,
    choices: &[(T, &str)],
    current: &mut T,
) -> bool {
    let cur_label = choices.iter().find(|(v, _)| v == current).map_or("", |(_, s)| *s);
    setting_row(ui, label, |ui, ctrl_w| combo_box(ui, auto, salt, auto_id, label, ctrl_w, cur_label, choices, current))
}

// ---------------------------------------------------------------------------
// 13. Text Inputs (Single-Line & Multiline)
// ---------------------------------------------------------------------------

/// Unified `28px`-tall single-line text input with `BG_CONTROL` fill and `BORDER`/`BORDER_FOCUS`.
pub fn text_input(ui: &mut egui::Ui, text: &mut String, hint: &str, width: f32) -> egui::Response {
    let w = if width.is_finite() { width.max(60.0) } else { 120.0 };
    let mut inner_resp: Option<egui::Response> = None;
    let has_focus_id = egui::Id::unique(("inspector-text-focus", ui.next_auto_id()));
    let focused = ui.ctx().data(|d| d.get_temp::<bool>(has_focus_id).unwrap_or(false));

    egui::Frame::new()
        .fill(BG_CONTROL)
        .stroke(Stroke::new(1.0, if focused { BORDER_FOCUS } else { BORDER }))
        .corner_radius(CornerRadius::same(RADIUS_CONTROL))
        .inner_margin(Margin::symmetric(SPACE_SM as i8, SPACE_XS as i8))
        .show(ui, |ui| {
            let inner_w = (w - SPACE_LG).max(32.0);
            ui.set_min_width(inner_w);
            ui.set_max_width(inner_w);
            ui.set_min_height(CONTROL_H - SPACE_SM);
            ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                let r = ui.add(
                    egui::TextEdit::singleline(text)
                        .frame(egui::Frame::NONE)
                        .font(font_value())
                        .text_color(TEXT_PRIMARY)
                        .hint_text(egui::RichText::new(hint).font(font_value()).color(TEXT_DIM))
                        .desired_width(inner_w),
                );
                // Read focus before acquiring `Context::data_mut` to avoid re-entrant RwLock deadlock.
                let is_focused = r.has_focus();
                ui.ctx().data_mut(|d| d.insert_temp(has_focus_id, is_focused));
                inner_resp = Some(r);
            });
        });

    inner_resp.unwrap_or_else(|| ui.response())
}

/// Unified multiline text input with `BG_CONTROL` fill, `BORDER`/`BORDER_FOCUS`, and growing height.
pub fn multiline_input(ui: &mut egui::Ui, text: &mut String, hint: &str, width: f32, min_height: f32) -> egui::Response {
    let w = if width.is_finite() { width.max(80.0) } else { 160.0 };
    let h = if min_height.is_finite() { min_height.max(68.0) } else { 80.0 };
    let has_focus_id = egui::Id::unique(("inspector-multi-focus", ui.next_auto_id()));
    let focused = ui.ctx().data(|d| d.get_temp::<bool>(has_focus_id).unwrap_or(false));
    let mut inner_resp: Option<egui::Response> = None;

    egui::Frame::new()
        .fill(BG_CONTROL)
        .stroke(Stroke::new(1.0, if focused { BORDER_FOCUS } else { BORDER }))
        .corner_radius(CornerRadius::same(RADIUS_CONTROL))
        .inner_margin(Margin::same(SPACE_SM as i8))
        .show(ui, |ui| {
            let inner_w = (w - SPACE_LG).max(48.0);
            let inner_h = (h - SPACE_LG).max(48.0);
            ui.set_min_width(inner_w);
            ui.set_max_width(inner_w);
            ui.set_min_height(inner_h);
            let rows = ((inner_h / 18.0).floor() as usize).max(3);
            let r = ui.add(
                egui::TextEdit::multiline(text)
                    .frame(egui::Frame::NONE)
                    .font(font_value())
                    .text_color(TEXT_PRIMARY)
                    .hint_text(egui::RichText::new(hint).font(font_value()).color(TEXT_DIM))
                    .desired_width(inner_w)
                    .desired_rows(rows),
            );
            // Read focus before acquiring `Context::data_mut` to avoid re-entrant RwLock deadlock.
            let is_focused = r.has_focus();
            ui.ctx().data_mut(|d| d.insert_temp(has_focus_id, is_focused));
            inner_resp = Some(r);
        });

    inner_resp.unwrap_or_else(|| ui.response())
}

// ---------------------------------------------------------------------------
// 14. Job Progress Bar
// ---------------------------------------------------------------------------

/// Unified progress row with `4px` `ACCENT` progress rail and compact `ghost_button` Cancel.
pub fn job_progress_bar(ui: &mut egui::Ui, auto: &mut Registry, fraction: f32, label: &str, prog: &Arc<Progress>, cancel_id: &str, cancel_label: &str) {
    let w = ui.available_width().max(80.0);
    ui.horizontal(|ui| {
        let cancel_w = 64.0;
        let lbl_w = (w - cancel_w - SPACE_SM).max(40.0);
        let (lbl_r, _) = ui.allocate_exact_size(vec2(lbl_w, 24.0), Sense::hover());
        let g = layout_truncated(ui.painter(), label, font_caption(), TEXT_PRIMARY, lbl_w);
        ui.painter().galley(pos2(lbl_r.min.x, lbl_r.center().y - g.size().y * 0.5), g, TEXT_PRIMARY);

        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ghost_button_sized(ui, auto, cancel_id, cancel_label, None, Some(cancel_w), 24.0, true) {
                prog.cancel.store(true, Ordering::Relaxed);
            }
        });
    });

    let (bar_r, _) = ui.allocate_exact_size(vec2(w, PROGRESS_BAR_H), Sense::hover());
    ui.painter().rect_filled(bar_r, CornerRadius::same(RADIUS_PILL), BG_CONTROL);
    let clamped = if fraction.is_finite() { fraction.clamp(0.0, 1.0) } else { 0.0 };
    let fill_w = (bar_r.width() * clamped).max(PROGRESS_BAR_H);
    ui.painter().rect_filled(Rect::from_min_size(bar_r.min, vec2(fill_w.min(bar_r.width()), bar_r.height())), CornerRadius::same(RADIUS_PILL), ACCENT);
}

// ---------------------------------------------------------------------------
// 15. All-In-One Specific Helpers (Recipe Tile & Guardrails Table)
// ---------------------------------------------------------------------------

/// Equal-height selectable recipe tile: semibold title + muted 1-line summary,
/// `ACCENT` border + `ACCENT_TINT` fill when selected.
#[allow(clippy::too_many_arguments)]
pub fn recipe_tile(
    ui: &mut egui::Ui,
    auto: &mut Registry,
    auto_id: &str,
    width: f32,
    title: &str,
    summary: &str,
    selected: bool,
) -> bool {
    let (r, resp) = ui.allocate_exact_size(vec2(width.max(96.0), RECIPE_CARD_H), Sense::click());
    auto.add(auto_id, r, title);

    let fill = if selected {
        ACCENT_TINT
    } else if resp.hovered() {
        BG_CONTROL_HOVER
    } else {
        BG_CONTROL
    };
    let stroke_col = if selected { ACCENT_HOVER } else if resp.hovered() { BORDER_HOVER } else { BORDER };

    ui.painter().rect_filled(r, CornerRadius::same(RADIUS_CONTROL), fill);
    ui.painter().rect_stroke(r, CornerRadius::same(RADIUS_CONTROL), Stroke::new(1.0, stroke_col), StrokeKind::Inside);

    let inner_x = r.min.x + SPACE_SM;
    let max_w = (r.width() - SPACE_LG).max(24.0);
    let title_g = layout_truncated(ui.painter(), title, font_value_semibold(), TEXT_PRIMARY, max_w);
    let sub_g = layout_truncated(ui.painter(), summary, font_caption(), TEXT_MUTED, max_w);

    let total_text_h = if summary.is_empty() { title_g.size().y } else { title_g.size().y + SPACE_XS + sub_g.size().y };
    let top_y = r.center().y - total_text_h * 0.5;
    ui.painter().galley(pos2(inner_x, top_y), title_g, TEXT_PRIMARY);
    if !summary.is_empty() {
        ui.painter().galley(pos2(inner_x, top_y + total_text_h - sub_g.size().y), sub_g, TEXT_MUTED);
    }

    resp.clicked()
}

/// Clean 2-column key/value table for Active Guardrails with fixed `112px` muted label column,
/// normal value column, and thin `1px` row dividers.
pub fn guardrails_table(
    ui: &mut egui::Ui,
    auto: &mut Registry,
    title: &str,
    clear_id: &str,
    clear_label: &str,
    rows: &[(String, String)],
) -> bool {
    let mut cleared = false;
    let outer_w = ui.available_width().max(120.0);
    let inner_w = (outer_w - SPACE_MD * 2.0).max(80.0);

    egui::Frame::new()
        .fill(BG_CONTROL_ACTIVE)
        .stroke(Stroke::new(1.0, BORDER))
        .corner_radius(CornerRadius::same(RADIUS_CONTROL))
        .inner_margin(Margin::same(SPACE_MD as i8))
        .show(ui, |ui| {
            ui.set_min_width(inner_w);
            ui.set_max_width(inner_w);
            ui.spacing_mut().item_spacing = vec2(SPACE_SM, SPACE_XS);

            ui.horizontal(|ui| {
                let lbl_w = (inner_w - 64.0).max(40.0);
                let (r, _) = ui.allocate_exact_size(vec2(lbl_w, 24.0), Sense::hover());
                let g = layout_truncated(ui.painter(), title, font_value_semibold(), TEXT_PRIMARY, lbl_w);
                ui.painter().galley(pos2(r.min.x, r.center().y - g.size().y * 0.5), g, TEXT_PRIMARY);

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ghost_button_sized(ui, auto, clear_id, clear_label, None, None, 24.0, true) {
                        cleared = true;
                    }
                });
            });

            let (label_w, val_w) = split_setting_columns(inner_w);
            for (idx, (k, v)) in rows.iter().enumerate() {
                if idx > 0 {
                    inline_divider(ui);
                }
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = SPACE_SM;
                    let (kr, _) = ui.allocate_exact_size(vec2(label_w, 22.0), Sense::hover());
                    let kg = layout_truncated(ui.painter(), k, font_caption(), TEXT_MUTED, (label_w - SPACE_XS).max(16.0));
                    ui.painter().galley(pos2(kr.min.x, kr.center().y - kg.size().y * 0.5), kg, TEXT_MUTED);

                    let (vr, _) = ui.allocate_exact_size(vec2(val_w, 22.0), Sense::hover());
                    let vg = layout_truncated(ui.painter(), v, font_value(), TEXT_PRIMARY, val_w);
                    ui.painter().galley(pos2(vr.min.x, vr.center().y - vg.size().y * 0.5), vg, TEXT_PRIMARY);
                });
            }
        });

    cleared
}

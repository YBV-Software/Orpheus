//! Live Multi-Agent Ghost Cursors Overlay.
//!
//! Renders a transparent, pointer-events-none foreground layer over the Orpheus workspace showing
//! one or more concurrent AI agents moving smoothly along curved paths to their target clips or
//! timeline regions, playing a click ripple, highlighting the target bounding box with a pulsing
//! glow and floating pill badge (`"{agent_name}: {action}..."`), and fading out cleanly when idle.

use std::collections::HashMap;

use egui::{Align2, Color32, CornerRadius, FontId, Id, LayerId, Order, Pos2, Rect, Shape, Stroke, StrokeKind, Vec2, pos2, vec2};

/// Travel duration from previous position to target (seconds) — crisp & snappy ease-out.
const TRAVEL_DURATION_S: f64 = 0.34;
/// Click ripple duration after arriving at the target (seconds).
const RIPPLE_DURATION_S: f64 = 0.32;
/// Active highlight duration after the click ripple begins (seconds).
const HIGHLIGHT_HOLD_S: f64 = 0.65;
/// Idle time before the cursor starts fading out (seconds).
const IDLE_BEFORE_FADE_S: f64 = 1.4;
/// Fade-out duration once idle (seconds).
const FADE_DURATION_S: f64 = 0.55;

/// Vibrant fallback palette for arbitrary agent names.
const AGENT_PALETTE: &[Color32] = &[
    Color32::from_rgb(0xA8, 0x55, 0xF7), // Purple
    Color32::from_rgb(0xF9, 0x73, 0x16), // Orange
    Color32::from_rgb(0xEC, 0x48, 0x99), // Pink
    Color32::from_rgb(0x10, 0xB9, 0x81), // Emerald
    Color32::from_rgb(0x06, 0xB6, 0xD4), // Cyan
    Color32::from_rgb(0x63, 0x66, 0xF1), // Indigo
    Color32::from_rgb(0xF4, 0x3F, 0x5E), // Rose
    Color32::from_rgb(0x84, 0xCC, 0x16), // Lime
];

/// Parse a `#RRGGBB` or `#RRGGBBAA` hex color string into [`Color32`].
pub fn parse_hex_color(raw: &str) -> Option<Color32> {
    let hex = raw.trim().strip_prefix('#').unwrap_or(raw.trim());
    if !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let byte = |i: usize| u8::from_str_radix(hex.get(i..i + 2)?, 16).ok();
    match hex.len() {
        6 => Some(Color32::from_rgb(byte(0)?, byte(2)?, byte(4)?)),
        8 => Some(Color32::from_rgba_unmultiplied(byte(0)?, byte(2)?, byte(4)?, byte(6)?)),
        _ => None,
    }
}

/// Format a [`Color32`] as `#RRGGBB`.
pub fn format_hex_color(c: Color32) -> String {
    format!("#{:02X}{:02X}{:02X}", c.r(), c.g(), c.b())
}

/// Deterministic accent color for an agent name, honoring an optional `#RRGGBB` override.
///
/// Built-in role hints:
/// - Audio / Sound / Silence → `#3B82F6`
/// - Captions / Subtitles → `#2EC4B6`
/// - Motion / VFX → `#F5C518`
/// - Any other name → deterministic FNV-1a hash into [`AGENT_PALETTE`].
pub fn resolve_agent_color(agent_name: &str, color_override: Option<&str>) -> Color32 {
    if let Some(c) = color_override.and_then(parse_hex_color) {
        return c;
    }
    let lower = agent_name.to_ascii_lowercase();
    if lower.contains("audio") || lower.contains("sound") || lower.contains("silence") {
        return Color32::from_rgb(0x3B, 0x82, 0xF6);
    }
    if lower.contains("caption") || lower.contains("subtitle") {
        return Color32::from_rgb(0x2E, 0xC4, 0xB6);
    }
    if lower.contains("motion") || lower.contains("vfx") {
        return Color32::from_rgb(0xF5, 0xC5, 0x18);
    }
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for b in lower.as_bytes() {
        hash ^= u64::from(*b);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    let idx = (hash as usize) % AGENT_PALETTE.len();
    AGENT_PALETTE.get(idx).copied().unwrap_or(Color32::from_rgb(0xA8, 0x55, 0xF7))
}

/// Lifecycle phase of a single virtual agent cursor.
#[derive(Clone, Debug)]
pub enum CursorPhase {
    /// Gliding along a quadratic Bézier curve toward the target.
    Moving { start: Pos2, control: Pos2, target: Pos2, started_at: f64, duration: f64 },
    /// Arrived at target: playing click ripple and pulsing target highlight.
    Acting { pos: Pos2, started_at: f64 },
    /// Idle at last target; fades out after [`IDLE_BEFORE_FADE_S`].
    Idle { pos: Pos2, since: f64 },
}

/// State of one active AI agent's ghost cursor.
#[derive(Clone, Debug)]
pub struct GhostCursor {
    pub agent_id: String,
    pub agent_name: String,
    pub color: Color32,
    pub action_label: String,
    pub target_element_id: Option<String>,
    pub target_rect: Option<Rect>,
    pub phase: CursorPhase,
    pub current_pos: Pos2,
    pub last_activity: f64,
    pub alpha: f32,
}

/// Screen-space target for a ghost cursor.
#[derive(Clone, Debug)]
struct CursorTarget {
    pos: Pos2,
    rect: Option<Rect>,
    element_id: Option<String>,
}

impl GhostCursor {
    /// Create a new cursor entering smoothly from near the top edge of the workspace.
    fn spawn(agent_id: String, agent_name: String, color: Color32, target: CursorTarget, action_label: String, now: f64) -> Self {
        // Offset spawn point slightly above and left/right based on agent id hash so simultaneous
        // cursors fan in from distinct entry angles.
        let mut h: u64 = 0x517c_c1b7_2722_0a95;
        for b in agent_id.as_bytes() {
            h = h.wrapping_mul(31).wrapping_add(u64::from(*b));
        }
        let side = if h.is_multiple_of(2) { -1.0_f32 } else { 1.0_f32 };
        let start = pos2((target.pos.x + side * 140.0).max(24.0), (target.pos.y - 110.0).max(24.0));
        let control = curve_control_point(start, target.pos, side);
        Self {
            agent_id,
            agent_name,
            color,
            action_label,
            target_element_id: target.element_id,
            target_rect: target.rect,
            phase: CursorPhase::Moving { start, control, target: target.pos, started_at: now, duration: TRAVEL_DURATION_S },
            current_pos: start,
            last_activity: now,
            alpha: 1.0,
        }
    }

    /// Retarget an existing cursor smoothly from its current position to a new target.
    fn retarget(&mut self, agent_name: String, color: Color32, target: CursorTarget, action_label: String, now: f64) {
        self.agent_name = agent_name;
        self.color = color;
        self.action_label = action_label;
        self.target_element_id = target.element_id;
        self.target_rect = target.rect;
        let start = self.current_pos;
        let side = if target.pos.x >= start.x { -1.0 } else { 1.0 };
        let control = curve_control_point(start, target.pos, side);
        self.phase = CursorPhase::Moving { start, control, target: target.pos, started_at: now, duration: TRAVEL_DURATION_S };
        self.last_activity = now;
        self.alpha = 1.0;
    }

    /// Advance cursor animation to `now`. Returns `true` if the cursor should remain alive.
    fn advance(&mut self, now: f64) -> bool {
        match self.phase {
            CursorPhase::Moving { start, control, target, started_at, duration } => {
                let raw_t = if duration > 0.0 { ((now - started_at) / duration).clamp(0.0, 1.0) } else { 1.0 };
                let t = ease_out_cubic(raw_t as f32);
                self.current_pos = quad_bezier(start, control, target, t);
                self.alpha = 1.0;
                if raw_t >= 1.0 {
                    self.current_pos = target;
                    self.phase = CursorPhase::Acting { pos: target, started_at: now };
                    self.last_activity = now;
                }
                true
            }
            CursorPhase::Acting { pos, started_at } => {
                self.current_pos = pos;
                self.alpha = 1.0;
                if now - started_at >= HIGHLIGHT_HOLD_S {
                    self.phase = CursorPhase::Idle { pos, since: now };
                }
                true
            }
            CursorPhase::Idle { pos, since } => {
                self.current_pos = pos;
                let idle = (now - since).max(0.0);
                if idle <= IDLE_BEFORE_FADE_S {
                    self.alpha = 1.0;
                    true
                } else {
                    let fade_t = ((idle - IDLE_BEFORE_FADE_S) / FADE_DURATION_S).clamp(0.0, 1.0);
                    self.alpha = (1.0 - fade_t) as f32;
                    fade_t < 1.0
                }
            }
        }
    }

    /// Whether this cursor has reached its target (arrived and entered Acting/Idle).
    pub fn has_arrived(&self) -> bool {
        !matches!(self.phase, CursorPhase::Moving { .. })
    }
}

/// Manages all live virtual agent cursors keyed by `agent_id`.
#[derive(Default)]
pub struct GhostCursorManager {
    pub cursors: HashMap<String, GhostCursor>,
}

impl GhostCursorManager {
    /// Start or retarget a virtual cursor for `agent_id`.
    #[allow(clippy::too_many_arguments)]
    pub fn animate_to(
        &mut self,
        agent_id: &str,
        agent_name: &str,
        color_override: Option<&str>,
        target_pos: Pos2,
        target_rect: Option<Rect>,
        target_element_id: Option<String>,
        action_label: &str,
        now: f64,
    ) {
        let color = resolve_agent_color(agent_name, color_override);
        let target = CursorTarget { pos: target_pos, rect: target_rect, element_id: target_element_id };
        if let Some(existing) = self.cursors.get_mut(agent_id) {
            existing.retarget(agent_name.to_string(), color, target, action_label.to_string(), now);
        } else {
            let cursor = GhostCursor::spawn(agent_id.to_string(), agent_name.to_string(), color, target, action_label.to_string(), now);
            self.cursors.insert(agent_id.to_string(), cursor);
        }
    }

    /// Whether any virtual cursor is currently visible or animating.
    pub fn is_active(&self) -> bool {
        !self.cursors.is_empty()
    }

    /// Remove all cursors (e.g. when switching to Instant Mode or disabling the AI Bridge).
    pub fn clear(&mut self) {
        self.cursors.clear();
    }

    /// Advance all active cursors and paint them on a transparent, pointer-events-none foreground
    /// layer. Keeps requesting repaints while any cursor is animating or fading out.
    pub fn tick_and_paint(&mut self, ctx: &egui::Context, auto: &crate::automation::Registry, now: f64) {
        if self.cursors.is_empty() {
            return;
        }
        // Refresh target rects from the latest layout pass if the target clip moved or zoomed.
        for cursor in self.cursors.values_mut() {
            if let Some(ref eid) = cursor.target_element_id
                && let Some(el) = auto.find(eid)
            {
                let r = Rect::from_min_size(pos2(el.rect[0], el.rect[1]), vec2(el.rect[2], el.rect[3]));
                cursor.target_rect = Some(r);
            }
        }
        self.cursors.retain(|_, c| c.advance(now));
        if self.cursors.is_empty() {
            return;
        }
        let painter = ctx.layer_painter(LayerId::new(Order::Foreground, Id::unique("orpheus_ghost_cursors_overlay")));
        for cursor in self.cursors.values() {
            paint_cursor(&painter, cursor, now);
        }
        // Smooth 60 fps repaint cadence while any ghost cursor is visible.
        ctx.request_repaint_after(std::time::Duration::from_millis(16));
    }
}

fn ease_out_cubic(t: f32) -> f32 {
    let inv = 1.0 - t.clamp(0.0, 1.0);
    1.0 - inv * inv * inv
}

fn quad_bezier(p0: Pos2, p1: Pos2, p2: Pos2, t: f32) -> Pos2 {
    let u = 1.0 - t;
    let x = u * u * p0.x + 2.0 * u * t * p1.x + t * t * p2.x;
    let y = u * u * p0.y + 2.0 * u * t * p1.y + t * t * p2.y;
    pos2(x, y)
}

fn curve_control_point(start: Pos2, target: Pos2, side: f32) -> Pos2 {
    let mid = pos2((start.x + target.x) * 0.5, (start.y + target.y) * 0.5);
    let delta = target - start;
    let dist = delta.length().max(1.0);
    let perp = vec2(-delta.y / dist, delta.x / dist);
    let arc = (dist * 0.22).clamp(18.0, 90.0) * side;
    mid + perp * arc
}

fn with_alpha(c: Color32, alpha: f32) -> Color32 {
    let a = (f32::from(c.a()) * alpha.clamp(0.0, 1.0)).round() as u8;
    Color32::from_rgba_unmultiplied(c.r(), c.g(), c.b(), a)
}

fn paint_cursor(painter: &egui::Painter, cursor: &GhostCursor, now: f64) {
    let a = cursor.alpha;
    if a <= 0.01 {
        return;
    }
    let accent = cursor.color;

    // 1. Target clip pulsing glow highlight while moving or acting.
    if let Some(rect) = cursor.target_rect {
        let pulse = match cursor.phase {
            CursorPhase::Moving { .. } => 0.45 + 0.25 * ((now * 6.0).sin() as f32 * 0.5 + 0.5),
            CursorPhase::Acting { started_at, .. } => {
                let elapsed = ((now - started_at) / HIGHLIGHT_HOLD_S).clamp(0.0, 1.0) as f32;
                (1.0 - elapsed * 0.45) * (0.75 + 0.25 * ((now * 10.0).sin() as f32 * 0.5 + 0.5))
            }
            CursorPhase::Idle { .. } => 0.25,
        };
        let glow_rect = rect.expand(3.0);
        painter.rect_filled(rect, CornerRadius::same(4), with_alpha(accent, 0.14 * pulse * a));
        painter.rect_stroke(glow_rect, CornerRadius::same(6), Stroke::new(3.5, with_alpha(accent, 0.28 * pulse * a)), StrokeKind::Outside);
        painter.rect_stroke(rect, CornerRadius::same(4), Stroke::new(1.8, with_alpha(accent, 0.92 * pulse * a)), StrokeKind::Outside);
    }

    // 2. Click ripple when arriving at target.
    if let CursorPhase::Acting { pos, started_at } = cursor.phase {
        let elapsed = (now - started_at).max(0.0);
        if elapsed < RIPPLE_DURATION_S {
            let t = (elapsed / RIPPLE_DURATION_S) as f32;
            let eased = ease_out_cubic(t);
            let radius = 6.0 + eased * 28.0;
            let ring_alpha = (1.0 - t) * a;
            painter.circle_stroke(pos, radius, Stroke::new(2.2, with_alpha(accent, 0.85 * ring_alpha)));
            painter.circle_filled(pos, 4.0 + eased * 10.0, with_alpha(accent, 0.22 * ring_alpha));
        }
    }

    // 3. Crisp vector pointer cursor with dark outline + accent fill.
    let tip = cursor.current_pos;
    let arrow = vec![
        tip,
        tip + Vec2::new(0.0, 17.5),
        tip + Vec2::new(4.4, 13.4),
        tip + Vec2::new(7.8, 19.6),
        tip + Vec2::new(10.4, 18.2),
        tip + Vec2::new(7.1, 12.1),
        tip + Vec2::new(12.8, 12.1),
    ];
    let shadow_arrow: Vec<Pos2> = arrow.iter().map(|p| *p + vec2(1.2, 1.6)).collect();
    painter.add(Shape::convex_polygon(shadow_arrow, with_alpha(Color32::from_rgba_unmultiplied(0, 0, 0, 120), a), Stroke::NONE));
    painter.add(Shape::convex_polygon(arrow, with_alpha(accent, a), Stroke::new(1.4, with_alpha(Color32::WHITE, a))));

    // 4. Clean modern floating pill badge: "{agent_name} • {action}"
    let clean_action = cursor.action_label.trim_end_matches("...").trim();
    let badge_text = if clean_action.is_empty() {
        cursor.agent_name.clone()
    } else {
        format!("{} • {}", cursor.agent_name, clean_action)
    };
    let font = FontId::proportional(11.5);
    let galley = painter.layout_no_wrap(badge_text, font, with_alpha(Color32::WHITE, a));
    let pad = vec2(9.0, 4.5);
    let badge_origin = tip + vec2(14.0, 14.0);
    let badge_rect = Rect::from_min_size(badge_origin, galley.size() + pad * 2.0 + vec2(10.0, 0.0));
    let pill_bg = with_alpha(Color32::from_rgb(0x16, 0x16, 0x1E), 0.94 * a);
    painter.rect_filled(badge_rect, CornerRadius::same(11), pill_bg);
    painter.rect_stroke(badge_rect, CornerRadius::same(11), Stroke::new(1.1, with_alpha(accent, 0.85 * a)), StrokeKind::Outside);
    // Subtle colored status dot inside the pill
    painter.circle_filled(pos2(badge_rect.min.x + pad.x + 3.0, badge_rect.center().y), 3.0, with_alpha(accent, a));
    let text_pos = pos2(badge_rect.min.x + pad.x + 10.0, badge_rect.center().y);
    painter.text(text_pos, Align2::LEFT_CENTER, galley.text(), FontId::proportional(11.5), with_alpha(Color32::WHITE, a));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_agent_colors_and_role_hints() {
        assert_eq!(resolve_agent_color("Audio Cleaner", None), Color32::from_rgb(0x3B, 0x82, 0xF6));
        assert_eq!(resolve_agent_color("Captions Agent", None), Color32::from_rgb(0x2E, 0xC4, 0xB6));
        assert_eq!(resolve_agent_color("Motion Bot", None), Color32::from_rgb(0xF5, 0xC5, 0x18));
        assert_eq!(resolve_agent_color("Claude Desktop", Some("#FF00AA")), Color32::from_rgb(0xFF, 0x00, 0xAA));
        // Arbitrary names are deterministic across calls
        let c1 = resolve_agent_color("Antigravity", None);
        let c2 = resolve_agent_color("Antigravity", None);
        assert_eq!(c1, c2);
    }

    #[test]
    fn multiple_cursors_animate_and_fade_independently() {
        let mut mgr = GhostCursorManager::default();
        mgr.animate_to("agent-1", "Audio Agent", None, pos2(300.0, 400.0), None, None, "Cutting dead air...", 1.0);
        mgr.animate_to("agent-2", "Captions Agent", None, pos2(600.0, 420.0), None, None, "Adding caption...", 1.0);
        assert_eq!(mgr.cursors.len(), 2);
        assert!(!mgr.cursors["agent-1"].has_arrived());
        assert!(!mgr.cursors["agent-2"].has_arrived());

        // Advance past travel time -> both arrive and enter Acting
        for c in mgr.cursors.values_mut() {
            assert!(c.advance(1.5));
            assert!(c.has_arrived());
        }
        // Advance past hold + idle + fade -> both fade out and clean up
        mgr.cursors.retain(|_, c| c.advance(1.5 + HIGHLIGHT_HOLD_S + 0.01));
        mgr.cursors.retain(|_, c| c.advance(1.5 + HIGHLIGHT_HOLD_S + IDLE_BEFORE_FADE_S + FADE_DURATION_S + 0.5));
        assert!(!mgr.is_active());
    }
}

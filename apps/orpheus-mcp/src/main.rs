//! Universal standalone MCP server (`orpheus-mcp`) for the Orpheus Multi-Agent AI Bridge.
//!
//! Speaks standard Model Context Protocol over `stdio`, making it compatible with any MCP client
//! (Antigravity, Claude Desktop, Claude Code, Cursor, Windsurf, VS Code / Cline, Codex CLI, or
//! custom local agents). Connects strictly over loopback (`127.0.0.1:<port>`, default `47123`)
//! to a running Orpheus instance with Settings ▸ AI Bridge (MCP) enabled.

#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unimplemented, clippy::todo, clippy::unreachable))]

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use rmcp::handler::server::router::tool::ToolRouter;
use rmcp::handler::server::wrapper::Parameters;
use rmcp::model::{CallToolResult, ContentBlock as Content, InitializeRequestParams, InitializeResult, ServerCapabilities, ServerConfig};
use rmcp::service::RequestContext;
use rmcp::{ErrorData as McpError, RoleServer, ServerHandler, ServiceExt, tool, tool_handler, tool_router};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::TcpStream;
use tokio::sync::{Mutex, RwLock};

const DEFAULT_PORT: u16 = 47123;
const DEFAULT_AGENT_NAME: &str = "AI Agent";
const IO_TIMEOUT: Duration = Duration::from_secs(65);

const INSTRUCTIONS: &str = "\
You are connected to Orpheus's Multi-Agent AI Bridge.
Use get_timeline_state to inspect clips, tracks, and clip_ids, and call list_actions to discover the full set of editor actions (media/SFX, timeline editing, audio, captions/visuals, transport, and export).
Use execute_action to invoke any action from list_actions, or batch_actions to run multiple actions concurrently in a single Ctrl+Z undo step.
All edits route through Orpheus's Undo/Redo stack and animate live Ghost Cursors when Visual Mode is enabled.
Pass optional agent_name and color (e.g. '#3B82F6') on any tool call to spawn distinct virtual sub-agents.";

// ------------------------------------------------------------------ Bridge TCP Client

type Conn = (BufReader<tokio::net::tcp::OwnedReadHalf>, tokio::net::tcp::OwnedWriteHalf);

struct BridgeConn {
    port: u16,
    conn: Mutex<Option<Conn>>,
    client_name: RwLock<String>,
    next_id: AtomicU64,
}

impl BridgeConn {
    fn new(port: u16) -> Self {
        Self {
            port,
            conn: Mutex::new(None),
            client_name: RwLock::new(DEFAULT_AGENT_NAME.to_string()),
            next_id: AtomicU64::new(1),
        }
    }

    async fn set_client_name(&self, name: String) {
        let trimmed = name.trim();
        let resolved = if trimmed.is_empty() { DEFAULT_AGENT_NAME.to_string() } else { trimmed.to_string() };
        *self.client_name.write().await = resolved.clone();
        // Best-effort registration if Orpheus is already listening.
        let _ = self.call("agent.register", json!({ "agent_name": resolved })).await;
    }

    async fn current_client_name(&self) -> String {
        self.client_name.read().await.clone()
    }

    async fn connect(&self) -> Result<Conn, String> {
        let addr = format!("127.0.0.1:{}", self.port);
        let stream = tokio::time::timeout(Duration::from_secs(5), TcpStream::connect(&addr))
            .await
            .map_err(|_| format!("timed out connecting to Orpheus AI Bridge at {addr}"))?
            .map_err(|e| format!("could not connect to Orpheus AI Bridge at {addr} (enable Settings ▸ AI Bridge (MCP) in Orpheus): {e}"))?;
        let (r, w) = stream.into_split();
        let mut conn = (BufReader::new(r), w);
        // Register our captured MCP client name immediately on every new connection.
        let name = self.current_client_name().await;
        let _ = send_on_conn(&mut conn, self.next_id.fetch_add(1, Ordering::Relaxed), "agent.register", json!({ "agent_name": name })).await;
        Ok(conn)
    }

    async fn call(&self, method: &str, params: Value) -> Result<Value, String> {
        let mut guard = self.conn.lock().await;
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);

        if let Some(ref mut existing) = *guard {
            match send_on_conn(existing, id, method, params.clone()).await {
                Ok(v) => return Ok(v),
                Err(_) => {
                    // Drop stale connection and reconnect once.
                    *guard = None;
                }
            }
        }

        let mut fresh = self.connect().await?;
        let res = send_on_conn(&mut fresh, id, method, params).await;
        if res.is_ok() {
            *guard = Some(fresh);
        }
        res
    }
}

async fn send_on_conn(conn: &mut Conn, id: u64, method: &str, params: Value) -> Result<Value, String> {
    let payload = json!({ "id": id, "method": method, "params": params });
    let mut line = serde_json::to_string(&payload).map_err(|e| format!("serialize error: {e}"))?;
    line.push('\n');

    tokio::time::timeout(IO_TIMEOUT, conn.1.write_all(line.as_bytes()))
        .await
        .map_err(|_| "timed out writing to Orpheus AI Bridge".to_string())?
        .map_err(|e| format!("bridge write error: {e}"))?;

    let mut reply_line = String::new();
    let n = tokio::time::timeout(IO_TIMEOUT, conn.0.read_line(&mut reply_line))
        .await
        .map_err(|_| "timed out waiting for Orpheus AI Bridge reply".to_string())?
        .map_err(|e| format!("bridge read error: {e}"))?;
    if n == 0 {
        return Err("Orpheus AI Bridge closed the connection".into());
    }

    let resp: Value = serde_json::from_str(reply_line.trim()).map_err(|e| format!("invalid bridge JSON reply: {e}"))?;
    if resp.get("ok").and_then(Value::as_bool) == Some(true) {
        Ok(resp.get("result").cloned().unwrap_or(Value::Null))
    } else {
        let err = resp.get("error").and_then(Value::as_str).unwrap_or("unknown bridge error");
        Err(err.to_string())
    }
}

// ------------------------------------------------------------------ MCP Tool Schemas

#[derive(Debug, Default, Deserialize, JsonSchema)]
pub struct CutDeadAirParams {
    /// Minimum silence duration in seconds to cut (e.g. 0.5).
    pub threshold_sec: f64,
    /// Optional agent display name override (spawns a dedicated Ghost Cursor).
    #[serde(default)]
    pub agent_name: Option<String>,
    /// Optional hex accent color override (e.g. "#3B82F6").
    #[serde(default)]
    pub color: Option<String>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct TrimClipParams {
    /// Numeric clip id from `get_timeline_state`.
    pub clip_id: u64,
    /// New clip start time on the timeline (seconds).
    pub start: f64,
    /// New clip end time on the timeline (seconds).
    pub end: f64,
    /// Optional agent display name override (spawns a dedicated Ghost Cursor).
    #[serde(default)]
    pub agent_name: Option<String>,
    /// Optional hex accent color override (e.g. "#F5C518").
    #[serde(default)]
    pub color: Option<String>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct AddCaptionParams {
    /// Caption text to display.
    pub text: String,
    /// Caption start time on the timeline (seconds).
    pub start: f64,
    /// Caption end time on the timeline (seconds).
    pub end: f64,
    /// Optional hex color (e.g. "#2EC4B6") applied to the caption style and Ghost Cursor.
    #[serde(default)]
    pub color: Option<String>,
    /// Optional agent display name override (spawns a dedicated Ghost Cursor).
    #[serde(default)]
    pub agent_name: Option<String>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct BatchActionsParams {
    /// Array of action objects, each with `action` (any action name from `list_actions`)
    /// plus its parameters and optional `agent_name` / `color` for concurrent virtual cursors.
    pub actions: Vec<Value>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct ExecuteActionParams {
    /// Name of any action returned by `list_actions` (e.g. `split_clip`, `move_clip`, `delete_clip`,
    /// `add_sfx`, `set_volume`, `mute_track`, `normalize_audio`, `apply_transition`, `set_aspect_ratio`,
    /// `set_playhead`, `undo`, `redo`, `export_video`, `list_media`, `get_clip_properties`, `get_export_settings`).
    pub action: String,
    /// JSON object of parameters for the action (see `list_actions` for each action's schema).
    #[serde(default)]
    pub params: Option<Value>,
    /// Optional agent display name override (spawns a dedicated Ghost Cursor).
    #[serde(default)]
    pub agent_name: Option<String>,
    /// Optional hex accent color override (e.g. "#F5C518").
    #[serde(default)]
    pub color: Option<String>,
}

#[derive(Debug, Default, Deserialize, JsonSchema)]
pub struct GenerateSubtitlesParams {
    /// Spoken language code (e.g. "auto", "en", "es", "fr"). Defaults to "auto".
    #[serde(default)]
    pub language: Option<String>,
    /// Subtitle pacing/style mode: "reels", "tiktok", or "sentences".
    #[serde(default)]
    pub style: Option<String>,
    /// Optional offline Whisper model id.
    #[serde(default)]
    pub model: Option<String>,
    /// Optional agent display name override (spawns a dedicated Ghost Cursor).
    #[serde(default)]
    pub agent_name: Option<String>,
    /// Optional hex accent color override (e.g. "#2EC4B6").
    #[serde(default)]
    pub color: Option<String>,
}

// ------------------------------------------------------------------ MCP Server

#[derive(Clone)]
struct OrpheusMcp {
    bridge: Arc<BridgeConn>,
    tool_router: ToolRouter<Self>,
}

impl OrpheusMcp {
    fn new(port: u16) -> Self {
        Self { bridge: Arc::new(BridgeConn::new(port)), tool_router: Self::tool_router() }
    }

    async fn resolve_agent(&self, override_name: Option<String>) -> String {
        match override_name {
            Some(s) if !s.trim().is_empty() => s.trim().to_string(),
            _ => self.bridge.current_client_name().await,
        }
    }
}

fn to_tool_result(res: Result<Value, String>) -> Result<CallToolResult, McpError> {
    match res {
        Ok(val) => {
            let text = serde_json::to_string_pretty(&val).unwrap_or_else(|_| val.to_string());
            Ok(CallToolResult::success(vec![Content::text(text)]))
        }
        Err(err) => Ok(CallToolResult::error(vec![Content::text(err)])),
    }
}

#[tool_router]
impl OrpheusMcp {
    #[tool(
        title = "Get Timeline State",
        description = "Read the active Orpheus sequence timeline state: fps, playhead, duration, video/audio tracks with clip_ids and timings, and caption tracks.",
        annotations(read_only_hint = true, destructive_hint = false, idempotent_hint = true, open_world_hint = false)
    )]
    async fn get_timeline_state(&self) -> Result<CallToolResult, McpError> {
        to_tool_result(self.bridge.call("get_timeline_state", json!({})).await)
    }

    #[tool(
        title = "Cut Dead Air",
        description = "Detect and ripple-remove silent pauses longer than threshold_sec across the active timeline in one undoable step.",
        annotations(read_only_hint = false, destructive_hint = true, idempotent_hint = false, open_world_hint = false)
    )]
    async fn cut_dead_air(&self, Parameters(p): Parameters<CutDeadAirParams>) -> Result<CallToolResult, McpError> {
        let agent_name = self.resolve_agent(p.agent_name).await;
        let params = json!({
            "threshold_sec": p.threshold_sec,
            "agent_name": agent_name,
            "color": p.color,
        });
        to_tool_result(self.bridge.call("cut_dead_air", params).await)
    }

    #[tool(
        title = "Trim Clip",
        description = "Trim a timeline clip's start and end points (in seconds) in one undoable step.",
        annotations(read_only_hint = false, destructive_hint = true, idempotent_hint = false, open_world_hint = false)
    )]
    async fn trim_clip(&self, Parameters(p): Parameters<TrimClipParams>) -> Result<CallToolResult, McpError> {
        let agent_name = self.resolve_agent(p.agent_name).await;
        let params = json!({
            "clip_id": p.clip_id,
            "start": p.start,
            "end": p.end,
            "agent_name": agent_name,
            "color": p.color,
        });
        to_tool_result(self.bridge.call("trim_clip", params).await)
    }

    #[tool(
        title = "Add Caption",
        description = "Add a caption on the active sequence's caption track from start to end (seconds) in one undoable step.",
        annotations(read_only_hint = false, destructive_hint = false, idempotent_hint = false, open_world_hint = false)
    )]
    async fn add_caption(&self, Parameters(p): Parameters<AddCaptionParams>) -> Result<CallToolResult, McpError> {
        let agent_name = self.resolve_agent(p.agent_name).await;
        let params = json!({
            "text": p.text,
            "start": p.start,
            "end": p.end,
            "color": p.color,
            "agent_name": agent_name,
        });
        to_tool_result(self.bridge.call("add_caption", params).await)
    }

    #[tool(
        title = "List Actions",
        description = "List every action supported by Orpheus (inspection, media & SFX, timeline editing, audio, captions & visuals, transport, and export) along with its category and parameter schema.",
        annotations(read_only_hint = true, destructive_hint = false, idempotent_hint = true, open_world_hint = false)
    )]
    async fn list_actions(&self) -> Result<CallToolResult, McpError> {
        to_tool_result(self.bridge.call("list_actions", json!({})).await)
    }

    #[tool(
        title = "Execute Action",
        description = "Execute any Orpheus editor action from `list_actions` (e.g. import_media, add_clip, add_sfx, split_clip, move_clip, delete_clip, set_volume, add_audio_fade, mute_track, normalize_audio, edit_caption, apply_transition, set_aspect_ratio, set_playhead, undo, redo, export_video, list_media, get_clip_properties, get_export_settings) with live Ghost Cursors and single-step Undo.",
        annotations(read_only_hint = false, destructive_hint = true, idempotent_hint = false, open_world_hint = false)
    )]
    async fn execute_action(&self, Parameters(p): Parameters<ExecuteActionParams>) -> Result<CallToolResult, McpError> {
        let agent_name = self.resolve_agent(p.agent_name).await;
        let params = json!({
            "action": p.action,
            "params": p.params.unwrap_or_else(|| json!({})),
            "agent_name": agent_name,
            "color": p.color,
        });
        to_tool_result(self.bridge.call("execute_action", params).await)
    }

    #[tool(
        title = "Generate Subtitles",
        description = "Generate offline Whisper subtitles for the active sequence in one undoable step.",
        annotations(read_only_hint = false, destructive_hint = false, idempotent_hint = false, open_world_hint = false)
    )]
    async fn generate_subtitles(&self, Parameters(p): Parameters<GenerateSubtitlesParams>) -> Result<CallToolResult, McpError> {
        let agent_name = self.resolve_agent(p.agent_name).await;
        let params = json!({
            "language": p.language,
            "style": p.style,
            "model": p.model,
            "agent_name": agent_name,
            "color": p.color,
        });
        to_tool_result(self.bridge.call("generate_subtitles", params).await)
    }

    #[tool(
        title = "Batch Actions",
        description = "Run multiple timeline actions concurrently across distinct virtual Ghost Cursors and commit them as a single Ctrl+Z undo step.",
        annotations(read_only_hint = false, destructive_hint = true, idempotent_hint = false, open_world_hint = false)
    )]
    async fn batch_actions(&self, Parameters(p): Parameters<BatchActionsParams>) -> Result<CallToolResult, McpError> {
        let agent_name = self.bridge.current_client_name().await;
        let params = json!({
            "actions": p.actions,
            "agent_name": agent_name,
        });
        to_tool_result(self.bridge.call("batch_actions", params).await)
    }
}

#[tool_handler(router = self.tool_router)]
impl ServerHandler for OrpheusMcp {
    fn get_info(&self) -> ServerConfig {
        ServerConfig::new(ServerCapabilities::builder().enable_tools().build())
            .with_server_info(rmcp::model::Implementation::new("orpheus-mcp", env!("CARGO_PKG_VERSION")))
            .with_instructions(INSTRUCTIONS.to_string())
    }

    async fn initialize(&self, request: InitializeRequestParams, context: RequestContext<RoleServer>) -> Result<InitializeResult, McpError> {
        let client_name = request.client_info.name.clone();
        context.peer.set_peer_info(request);
        self.bridge.set_client_name(client_name).await;
        Ok(self.get_info())
    }
}

fn parse_port() -> u16 {
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == "--port"
            && let Some(val) = args.next()
            && let Ok(p) = val.parse::<u16>()
            && p >= 1024
        {
            return p;
        }
        if let Some(val) = arg.strip_prefix("--port=")
            && let Ok(p) = val.parse::<u16>()
            && p >= 1024
        {
            return p;
        }
    }
    std::env::var("ORPHEUS_BRIDGE_PORT").ok().and_then(|v| v.parse::<u16>().ok()).filter(|&p| p >= 1024).unwrap_or(DEFAULT_PORT)
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let port = parse_port();
    let server = OrpheusMcp::new(port);
    let transport = (tokio::io::stdin(), tokio::io::stdout());
    let running = server.serve(transport).await?;
    let _ = running.waiting().await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_port_is_47123() {
        assert_eq!(DEFAULT_PORT, 47123);
    }

    #[tokio::test]
    async fn captures_and_falls_back_client_name() {
        let conn = BridgeConn::new(47123);
        assert_eq!(conn.current_client_name().await, "AI Agent");
        conn.set_client_name("Claude Desktop".into()).await;
        assert_eq!(conn.current_client_name().await, "Claude Desktop");
        conn.set_client_name("   ".into()).await;
        assert_eq!(conn.current_client_name().await, "AI Agent");
    }
}

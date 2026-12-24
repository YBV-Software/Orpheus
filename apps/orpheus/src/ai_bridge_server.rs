//! Multi-client localhost (`127.0.0.1`) AI Bridge server for universal MCP clients.
//!
//! Binds strictly to `127.0.0.1:<port>` (default `47123`), supports up to [`MAX_CONNECTIONS`]
//! concurrent client connections, tracks each connected agent (`agent_id`, `agent_name`, `color`),
//! and forwards newline-delimited JSON requests to the UI thread so every edit flows through
//! Orpheus's Undo/Redo stack and live Ghost Cursors overlay.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{Sender, channel};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use filmcraft_ui_egui::ai_bridge::{AiBridgeAgent, AiBridgeRequest, AiBridgeServerHandle, resolve_agent_color_hex};
use serde_json::{Value, json};

/// Maximum accepted JSON request line length (4 MiB).
const MAX_LINE: usize = 4 * 1024 * 1024;
/// Maximum simultaneous MCP client connections.
const MAX_CONNECTIONS: usize = 32;
/// Socket read/write timeout so idle or dead clients release their slot.
const IO_TIMEOUT: Duration = Duration::from_secs(120);
/// UI-thread reply wait timeout.
const REPLY_TIMEOUT: Duration = Duration::from_secs(60);

/// Manages the lifecycle of the running loopback AI Bridge server so Settings can toggle it
/// on/off or change ports cleanly at runtime.
#[derive(Default)]
pub struct AiBridgeRuntime {
    stop_flag: Option<Arc<AtomicBool>>,
    active_port: Option<u16>,
}

impl AiBridgeRuntime {
    /// Reconcile the running TCP listener with Settings `(enabled, port)`.
    pub fn sync(&mut self, enabled: bool, port: u16, ctx: &egui::Context) -> Result<Option<AiBridgeServerHandle>, String> {
        if !enabled {
            self.stop();
            return Ok(None);
        }
        if self.active_port == Some(port) && self.stop_flag.as_ref().is_some_and(|f| !f.load(Ordering::SeqCst)) {
            // Already running on the requested port; restart cleanly only when port changed.
            self.stop();
        } else {
            self.stop();
        }

        let listener = TcpListener::bind(("127.0.0.1", port)).map_err(|e| format!("could not bind 127.0.0.1:{port}: {e}"))?;
        listener.set_nonblocking(true).map_err(|e| format!("failed to configure listener: {e}"))?;
        log::info!("AI Bridge (MCP) listening on 127.0.0.1:{port}");

        let (tx, rx) = channel::<AiBridgeRequest>();
        let agents: Arc<Mutex<Vec<AiBridgeAgent>>> = Arc::new(Mutex::new(Vec::new()));
        let stop = Arc::new(AtomicBool::new(false));

        let loop_stop = Arc::clone(&stop);
        let loop_agents = Arc::clone(&agents);
        let loop_ctx = ctx.clone();

        std::thread::Builder::new()
            .name("ai-bridge-accept".into())
            .spawn(move || {
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
                    accept_loop(listener, tx, loop_agents, loop_ctx, loop_stop);
                }));
            })
            .map_err(|e| format!("failed to spawn AI Bridge thread: {e}"))?;

        self.stop_flag = Some(stop);
        self.active_port = Some(port);
        Ok(Some(AiBridgeServerHandle { rx, agents, port }))
    }

    pub fn stop(&mut self) {
        if let Some(flag) = self.stop_flag.take() {
            flag.store(true, Ordering::SeqCst);
        }
        self.active_port = None;
    }
}

impl Drop for AiBridgeRuntime {
    fn drop(&mut self) {
        self.stop();
    }
}

struct ConnGuard {
    open: Arc<AtomicUsize>,
    agents: Arc<Mutex<Vec<AiBridgeAgent>>>,
    agent_id: String,
    ctx: egui::Context,
}

impl Drop for ConnGuard {
    fn drop(&mut self) {
        self.open.fetch_sub(1, Ordering::SeqCst);
        let mut list = self.agents.lock().unwrap_or_else(PoisonError::into_inner);
        list.retain(|a| a.agent_id != self.agent_id);
        drop(list);
        self.ctx.request_repaint();
    }
}

fn accept_loop(
    listener: TcpListener,
    tx: Sender<AiBridgeRequest>,
    agents: Arc<Mutex<Vec<AiBridgeAgent>>>,
    ctx: egui::Context,
    stop: Arc<AtomicBool>,
) {
    let open = Arc::new(AtomicUsize::new(0));
    let next_id = AtomicU64::new(1);

    while !stop.load(Ordering::SeqCst) {
        match listener.accept() {
            Ok((mut stream, _addr)) => {
                if open.fetch_add(1, Ordering::SeqCst) >= MAX_CONNECTIONS {
                    open.fetch_sub(1, Ordering::SeqCst);
                    let _ = writeln!(stream, "{}", json!({"ok": false, "error": "too many AI Bridge connections"}));
                    continue;
                }
                let seq = next_id.fetch_add(1, Ordering::SeqCst);
                let agent_id = format!("agent-{seq}");
                let initial_name = "AI Agent".to_string();
                let initial_color = resolve_agent_color_hex(&initial_name, None);
                {
                    let mut list = agents.lock().unwrap_or_else(PoisonError::into_inner);
                    list.push(AiBridgeAgent { agent_id: agent_id.clone(), agent_name: initial_name.clone(), color: initial_color.clone() });
                }
                ctx.request_repaint();

                let tx = tx.clone();
                let agents_cl = Arc::clone(&agents);
                let ctx_cl = ctx.clone();
                let stop_cl = Arc::clone(&stop);
                let guard = ConnGuard { open: Arc::clone(&open), agents: Arc::clone(&agents), agent_id: agent_id.clone(), ctx: ctx.clone() };

                let spawned = std::thread::Builder::new().name(format!("ai-bridge-{agent_id}")).spawn(move || {
                    let _guard = guard;
                    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
                        serve_client(stream, &agent_id, initial_name, initial_color, &tx, &agents_cl, &ctx_cl, &stop_cl);
                    }));
                });
                if let Err(e) = spawned {
                    log::warn!("AI Bridge connection thread failed to start: {e}");
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                std::thread::sleep(Duration::from_millis(50));
            }
            Err(e) => {
                log::warn!("AI Bridge accept error: {e}");
                std::thread::sleep(Duration::from_millis(100));
            }
        }
    }
    log::info!("AI Bridge (MCP) listener stopped");
}

#[allow(clippy::too_many_arguments)]
fn serve_client(
    stream: TcpStream,
    agent_id: &str,
    mut agent_name: String,
    mut color: String,
    tx: &Sender<AiBridgeRequest>,
    agents: &Arc<Mutex<Vec<AiBridgeAgent>>>,
    ctx: &egui::Context,
    stop: &Arc<AtomicBool>,
) {
    let _ = stream.set_nonblocking(false);
    let _ = stream.set_read_timeout(Some(IO_TIMEOUT));
    let _ = stream.set_write_timeout(Some(IO_TIMEOUT));
    let Ok(mut writer) = stream.try_clone() else { return };
    let mut reader = BufReader::new(stream);
    let mut buf = Vec::new();

    loop {
        if stop.load(Ordering::SeqCst) {
            break;
        }
        buf.clear();
        let read_res = (&mut reader).take((MAX_LINE + 1) as u64).read_until(b'\n', &mut buf);
        match read_res {
            Ok(0) => break,
            Ok(n) if n > MAX_LINE => {
                let _ = writeln!(writer, "{}", json!({"ok": false, "error": "request exceeds 4 MiB limit; closing connection"}));
                break;
            }
            Ok(_) => {}
            Err(e) if matches!(e.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut) => break,
            Err(_) => break,
        }

        let Ok(line) = std::str::from_utf8(&buf) else {
            let _ = writeln!(writer, "{}", json!({"ok": false, "error": "invalid UTF-8; closing connection"}));
            break;
        };
        let line = line.trim();
        if line.is_empty() {
            continue;
        }

        let parsed: Value = match serde_json::from_str::<Value>(line) {
            Ok(v) if v.is_object() => v,
            _ => {
                let _ = writeln!(writer, "{}", json!({"ok": false, "error": "expected JSON object with `method`; closing connection"}));
                break;
            }
        };
        let id = parsed.get("id").cloned().unwrap_or(Value::Null);
        let Some(method) = parsed.get("method").and_then(Value::as_str).map(str::to_string) else {
            let _ = writeln!(writer, "{}", json!({"id": id, "ok": false, "error": "missing string `method`; closing connection"}));
            break;
        };
        let params = parsed.get("params").cloned().unwrap_or_else(|| json!({}));

        if method == "agent.register" {
            if let Some(name) = params.get("agent_name").and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty()) {
                agent_name = name.to_string();
            }
            let color_override = params.get("color").and_then(Value::as_str);
            color = resolve_agent_color_hex(&agent_name, color_override);
            {
                let mut list = agents.lock().unwrap_or_else(PoisonError::into_inner);
                if let Some(entry) = list.iter_mut().find(|a| a.agent_id == agent_id) {
                    entry.agent_name = agent_name.clone();
                    entry.color = color.clone();
                }
            }
            ctx.request_repaint();
            let reply = json!({
                "id": id,
                "ok": true,
                "result": { "agent_id": agent_id, "agent_name": agent_name, "color": color },
            });
            if writeln!(writer, "{reply}").is_err() {
                break;
            }
            continue;
        }

        let req_agent_name = params.get("agent_name").and_then(Value::as_str).map(str::to_string).unwrap_or_else(|| agent_name.clone());
        let req_color = params.get("color").and_then(Value::as_str).map(str::to_string).or_else(|| Some(color.clone()));

        let (reply_tx, reply_rx) = channel();
        let req = AiBridgeRequest {
            agent_id: agent_id.to_string(),
            agent_name: req_agent_name,
            color: req_color,
            method,
            params,
            reply: reply_tx,
        };
        if tx.send(req).is_err() {
            let _ = writeln!(writer, "{}", json!({"id": id, "ok": false, "error": "Orpheus UI is no longer accepting bridge requests"}));
            break;
        }
        ctx.request_repaint();

        let deadline = std::time::Instant::now() + REPLY_TIMEOUT;
        let response = loop {
            let remaining = deadline.saturating_duration_since(std::time::Instant::now());
            if remaining.is_zero() {
                break json!({"id": id, "ok": false, "error": "timed out waiting for Orpheus UI response"});
            }
            let wait = remaining.min(Duration::from_millis(250));
            match reply_rx.recv_timeout(wait) {
                Ok(Ok(result)) => break json!({"id": id, "ok": true, "result": result}),
                Ok(Err(error)) => break json!({"id": id, "ok": false, "error": error}),
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                    // Re-nudge egui so unfocused/background windows wake up promptly.
                    ctx.request_repaint();
                }
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                    break json!({"id": id, "ok": false, "error": "Orpheus UI dropped the bridge request"});
                }
            }
        };
        if writeln!(writer, "{response}").is_err() {
            break;
        }
    }
}

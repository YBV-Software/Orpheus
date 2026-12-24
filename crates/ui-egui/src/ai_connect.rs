//! Honest auto-detection and atomic Connect / Disconnect for external MCP clients
//! (Antigravity, Claude Desktop, Cursor).
//!
//! Never creates directories for apps that are not installed on disk, never reports `Connected`
//! for missing apps, and preserves all other `mcpServers` entries when adding or removing `"orpheus"`.

use std::path::{Path, PathBuf};

use serde_json::{Map, Value, json};

/// A locally detected (or missing) external MCP client on the user's machine.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DetectedMcpClient {
    pub id: &'static str,
    pub name: &'static str,
    pub config_path: PathBuf,
    /// True ONLY when the client's actual application/config directory exists on disk.
    pub installed: bool,
    /// True ONLY when `installed` is true AND the config file contains `mcpServers.orpheus`.
    pub connected: bool,
    /// True right after the user clicked "Connect" in this session (shows restart hint).
    pub just_connected: bool,
}

/// Inspect a JSON config string and check whether `mcpServers.orpheus` is configured.
pub fn config_has_orpheus(raw: &str) -> bool {
    let Ok(v) = serde_json::from_str::<Value>(raw) else { return false };
    v.get("mcpServers").and_then(Value::as_object).is_some_and(|m| m.contains_key("orpheus"))
}

/// Merge `"orpheus"` into an existing MCP config JSON document while preserving every other key
/// and every other entry under `mcpServers`.
pub fn merge_orpheus_config(existing_raw: Option<&str>, command: &str, port: u16) -> Result<String, String> {
    let mut root = match existing_raw {
        Some(raw) if !raw.trim().is_empty() => {
            let v: Value = serde_json::from_str(raw).map_err(|e| format!("existing MCP config is not valid JSON: {e}"))?;
            if !v.is_object() {
                return Err("existing MCP config root must be a JSON object".into());
            }
            v
        }
        _ => Value::Object(Map::new()),
    };

    let obj = root.as_object_mut().ok_or_else(|| "MCP config root must be a JSON object".to_string())?;
    let servers = obj.entry("mcpServers".to_string()).or_insert_with(|| Value::Object(Map::new()));
    let servers_map = servers.as_object_mut().ok_or_else(|| "`mcpServers` in existing config is not a JSON object".to_string())?;

    servers_map.insert(
        "orpheus".to_string(),
        json!({
            "command": command,
            "args": ["--port", port.to_string()],
        }),
    );

    serde_json::to_string_pretty(&root).map_err(|e| format!("failed to serialize MCP config: {e}"))
}

/// Remove ONLY `"orpheus"` from `mcpServers` in an existing MCP config JSON document, preserving
/// all other servers and top-level keys.
pub fn remove_orpheus_config(existing_raw: &str) -> Result<String, String> {
    if existing_raw.trim().is_empty() {
        return Ok("{}".into());
    }
    let mut root: Value = serde_json::from_str(existing_raw).map_err(|e| format!("existing MCP config is not valid JSON: {e}"))?;
    if !root.is_object() {
        return Err("existing MCP config root must be a JSON object".into());
    }
    if let Some(servers) = root.get_mut("mcpServers").and_then(Value::as_object_mut) {
        servers.remove("orpheus");
    }
    serde_json::to_string_pretty(&root).map_err(|e| format!("failed to serialize MCP config: {e}"))
}

/// Resolve the best command path for `orpheus-mcp`: prefers a sibling binary next to the running
/// `orpheus` executable, falling back to `"orpheus-mcp"` on `PATH`.
#[cfg(not(target_arch = "wasm32"))]
pub fn resolve_orpheus_mcp_command() -> String {
    let bin_name = if cfg!(windows) { "orpheus-mcp.exe" } else { "orpheus-mcp" };
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        let sibling = dir.join(bin_name);
        if sibling.is_file() {
            return sibling.to_string_lossy().into_owned();
        }
    }
    "orpheus-mcp".to_string()
}

#[cfg(target_arch = "wasm32")]
pub fn resolve_orpheus_mcp_command() -> String {
    "orpheus-mcp".to_string()
}

/// Detect installed MCP clients on disk without creating any directories or false positives.
///
/// Verifies real application presence (installed executable/app bundle or real app data markers
/// alongside the config directory) so a lone leftover `mcp_config.json` folder never reports
/// a missing app as installed or connected.
#[cfg(not(target_arch = "wasm32"))]
pub fn detect_clients() -> Vec<DetectedMcpClient> {
    let home = home_dir();
    let local_app = local_app_data_dir();
    let roaming_app = roaming_app_data_dir();
    let mut out = Vec::new();

    // 1. Antigravity (prefer ~/.gemini/config/mcp_config.json over legacy antigravity-ide paths)
    if let Some(ref h) = home {
        let mut app_paths = vec![h.join(".gemini").join("antigravity").join("brain"), h.join(".gemini").join("antigravity").join("builtin")];
        if let Some(ref la) = local_app {
            app_paths.push(la.join("Programs").join("Antigravity").join("Antigravity.exe"));
            app_paths.push(la.join("Programs").join("antigravity").join("Antigravity.exe"));
        }
        #[cfg(target_os = "macos")]
        app_paths.push(PathBuf::from("/Applications/Antigravity.app"));

        let chosen = select_antigravity_config_path(h);
        out.push(inspect_client("antigravity", "Antigravity", chosen, &app_paths, &["brain", "builtin", "conversations", "mcp", "plugins"]));
    }

    // 2. Claude Desktop
    if let Some(claude_path) = claude_desktop_config_path(home.as_deref()) {
        let mut app_paths = Vec::new();
        if let Some(ref la) = local_app {
            app_paths.push(la.join("AnthropicClaude").join("claude.exe"));
            app_paths.push(la.join("Programs").join("Claude").join("Claude.exe"));
        }
        #[cfg(target_os = "macos")]
        app_paths.push(PathBuf::from("/Applications/Claude.app"));

        out.push(inspect_client(
            "claude_desktop",
            "Claude Desktop",
            claude_path,
            &app_paths,
            &["config.json", "Preferences", "Local Storage", "Session Storage", "IndexedDB", "Cache", "Network"],
        ));
    }

    // 3. Cursor
    if let Some(ref h) = home {
        let cursor_path = h.join(".cursor").join("mcp.json");
        let mut app_paths = Vec::new();
        if let Some(ref la) = local_app {
            app_paths.push(la.join("Programs").join("cursor").join("Cursor.exe"));
            app_paths.push(la.join("Programs").join("Cursor").join("Cursor.exe"));
        }
        if let Some(ref ra) = roaming_app {
            app_paths.push(ra.join("Cursor").join("User"));
        }
        #[cfg(target_os = "macos")]
        {
            app_paths.push(PathBuf::from("/Applications/Cursor.app"));
            app_paths.push(h.join("Library").join("Application Support").join("Cursor").join("User"));
        }
        #[cfg(all(not(windows), not(target_os = "macos")))]
        app_paths.push(h.join(".config").join("Cursor").join("User"));

        out.push(inspect_client("cursor", "Cursor", cursor_path, &app_paths, &["extensions", "argv.json", "projects", "ai-tracking"]));
    }

    out
}

#[cfg(target_arch = "wasm32")]
pub fn detect_clients() -> Vec<DetectedMcpClient> {
    Vec::new()
}

/// Check whether a client's config directory has real application presence (either an installed
/// app/executable path exists, or the config directory contains at least one app-specific marker
/// beyond a lone `mcp_config.json`).
#[cfg(not(target_arch = "wasm32"))]
fn has_real_app_presence(config_path: &Path, app_paths: &[PathBuf], dir_markers: &[&str]) -> bool {
    let Some(dir) = config_path.parent() else {
        return false;
    };
    if !dir.is_dir() {
        return false;
    }
    if app_paths.iter().any(|p| p.exists()) {
        return true;
    }
    dir_markers.iter().any(|m| dir.join(m).exists())
}

#[cfg(not(target_arch = "wasm32"))]
fn select_antigravity_config_path(home: &Path) -> PathBuf {
    let candidates = [
        home.join(".gemini").join("config").join("mcp_config.json"),
        home.join(".gemini").join("antigravity").join("mcp_config.json"),
        home.join(".gemini").join("antigravity-ide").join("mcp_config.json"),
    ];
    candidates
        .iter()
        .find(|p| p.is_file())
        .or_else(|| candidates.iter().find(|p| p.parent().is_some_and(Path::is_dir)))
        .cloned()
        .unwrap_or_else(|| candidates[0].clone())
}

#[cfg(not(target_arch = "wasm32"))]
fn inspect_client(id: &'static str, name: &'static str, config_path: PathBuf, app_paths: &[PathBuf], dir_markers: &[&str]) -> DetectedMcpClient {
    let installed = has_real_app_presence(&config_path, app_paths, dir_markers);
    let file_exists = installed && config_path.is_file();
    let connected = file_exists && std::fs::read_to_string(&config_path).ok().is_some_and(|raw| config_has_orpheus(&raw));
    DetectedMcpClient { id, name, config_path, installed, connected, just_connected: false }
}

/// Atomically merge `"orpheus"` into `config_path` and write it back to disk.
/// Refuses to create directories for an app that is not installed.
#[cfg(not(target_arch = "wasm32"))]
pub fn connect_client_at_path(config_path: &Path, command: &str, port: u16) -> Result<(), String> {
    let parent = config_path.parent().filter(|p| !p.as_os_str().is_empty());
    if let Some(dir) = parent
        && !dir.is_dir()
    {
        return Err(format!("client directory does not exist ({}); install the client first", dir.display()));
    }
    let existing = if config_path.is_file() {
        Some(std::fs::read_to_string(config_path).map_err(|e| format!("failed to read {}: {e}", config_path.display()))?)
    } else {
        None
    };

    let updated = merge_orpheus_config(existing.as_deref(), command, port)?;
    atomic_write(config_path, &format!("{updated}\n"))
}

/// Atomically remove `"orpheus"` from `config_path` while keeping all other servers intact.
#[cfg(not(target_arch = "wasm32"))]
pub fn disconnect_client_at_path(config_path: &Path) -> Result<(), String> {
    if !config_path.is_file() {
        return Ok(());
    }
    let existing = std::fs::read_to_string(config_path).map_err(|e| format!("failed to read {}: {e}", config_path.display()))?;
    let updated = remove_orpheus_config(&existing)?;
    atomic_write(config_path, &format!("{updated}\n"))
}

#[cfg(target_arch = "wasm32")]
pub fn connect_client_at_path(_config_path: &Path, _command: &str, _port: u16) -> Result<(), String> {
    Err("One-click desktop MCP config editing is only available in the native Orpheus app".into())
}

#[cfg(target_arch = "wasm32")]
pub fn disconnect_client_at_path(_config_path: &Path) -> Result<(), String> {
    Err("One-click desktop MCP config editing is only available in the native Orpheus app".into())
}

#[cfg(not(target_arch = "wasm32"))]
fn atomic_write(config_path: &Path, content: &str) -> Result<(), String> {
    let file_name = config_path.file_name().and_then(|n| n.to_str()).unwrap_or("mcp_config.json");
    let tmp_path = config_path.with_file_name(format!(".{file_name}.orpheus-tmp.{}", std::process::id()));
    std::fs::write(&tmp_path, content).map_err(|e| format!("failed to write temp config: {e}"))?;

    if let Err(rename_err) = std::fs::rename(&tmp_path, config_path) {
        if config_path.exists() {
            let backup = config_path.with_file_name(format!(".{file_name}.orpheus-bak.{}", std::process::id()));
            let _ = std::fs::remove_file(&backup);
            std::fs::rename(config_path, &backup).map_err(|e| {
                let _ = std::fs::remove_file(&tmp_path);
                format!("failed to stage backup for {}: {e} (rename error: {rename_err})", config_path.display())
            })?;
            if let Err(e) = std::fs::rename(&tmp_path, config_path) {
                let _ = std::fs::rename(&backup, config_path);
                let _ = std::fs::remove_file(&tmp_path);
                return Err(format!("failed to replace {}: {e}", config_path.display()));
            }
            let _ = std::fs::remove_file(&backup);
        } else {
            let _ = std::fs::remove_file(&tmp_path);
            return Err(format!("failed to move temp config to {}: {rename_err}", config_path.display()));
        }
    }
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
fn home_dir() -> Option<PathBuf> {
    #[cfg(windows)]
    {
        std::env::var_os("USERPROFILE").map(PathBuf::from)
    }
    #[cfg(not(windows))]
    {
        std::env::var_os("HOME").map(PathBuf::from)
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn local_app_data_dir() -> Option<PathBuf> {
    #[cfg(windows)]
    {
        std::env::var_os("LOCALAPPDATA").map(PathBuf::from)
    }
    #[cfg(not(windows))]
    {
        None
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn roaming_app_data_dir() -> Option<PathBuf> {
    #[cfg(windows)]
    {
        std::env::var_os("APPDATA").map(PathBuf::from)
    }
    #[cfg(not(windows))]
    {
        None
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn claude_desktop_config_path(home: Option<&Path>) -> Option<PathBuf> {
    #[cfg(windows)]
    {
        let _ = home;
        std::env::var_os("APPDATA").map(|d| PathBuf::from(d).join("Claude").join("claude_desktop_config.json"))
    }
    #[cfg(target_os = "macos")]
    {
        home.map(|h| h.join("Library").join("Application Support").join("Claude").join("claude_desktop_config.json"))
    }
    #[cfg(all(not(windows), not(target_os = "macos")))]
    {
        home.map(|h| h.join(".config").join("Claude").join("claude_desktop_config.json"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merge_and_remove_preserve_existing_servers_and_top_level_keys() {
        let existing = r#"{
            "theme": "dark",
            "mcpServers": {
                "github": { "command": "npx", "args": ["-y", "@modelcontextprotocol/server-github"] }
            }
        }"#;
        assert!(!config_has_orpheus(existing));
        let merged = merge_orpheus_config(Some(existing), "/usr/local/bin/orpheus-mcp", 47123).expect("merge");
        assert!(config_has_orpheus(&merged));
        let v: Value = serde_json::from_str(&merged).expect("valid json");
        assert_eq!(v["theme"], "dark");
        assert_eq!(v["mcpServers"]["github"]["command"], "npx");
        assert_eq!(v["mcpServers"]["orpheus"]["command"], "/usr/local/bin/orpheus-mcp");

        let removed = remove_orpheus_config(&merged).expect("remove");
        assert!(!config_has_orpheus(&removed));
        let v2: Value = serde_json::from_str(&removed).expect("valid json");
        assert_eq!(v2["theme"], "dark");
        assert_eq!(v2["mcpServers"]["github"]["command"], "npx");
    }

    #[test]
    fn missing_app_directory_is_not_detected_and_refuses_connect() {
        let missing = std::env::temp_dir().join(format!("orpheus_missing_client_{}", std::process::id())).join("mcp.json");
        let _ = std::fs::remove_dir_all(missing.parent().unwrap());
        let client = inspect_client("cursor", "Cursor", missing.clone(), &[], &["extensions"]);
        assert!(!client.installed);
        assert!(!client.connected);
        assert!(connect_client_at_path(&missing, "orpheus-mcp", 47123).is_err());
        assert!(!missing.parent().unwrap().exists());
    }

    #[test]
    fn lone_config_folder_without_app_markers_is_not_detected() {
        let dir = std::env::temp_dir().join(format!("orpheus_lone_cfg_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");
        let cfg = dir.join("claude_desktop_config.json");
        std::fs::write(&cfg, r#"{"mcpServers":{"orpheus":{"command":"orpheus-mcp"}}}"#).expect("write");

        // Without any real app marker or executable, a lone config file must not report installed/connected.
        let lone = inspect_client("claude_desktop", "Claude Desktop", cfg.clone(), &[], &["Preferences", "Local Storage"]);
        assert!(!lone.installed);
        assert!(!lone.connected);

        // Once a real app data marker exists alongside the config, it is honestly detected as installed & connected.
        std::fs::write(dir.join("Preferences"), "{}").expect("marker");
        let real = inspect_client("claude_desktop", "Claude Desktop", cfg, &[], &["Preferences", "Local Storage"]);
        assert!(real.installed);
        assert!(real.connected);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn atomic_connect_and_disconnect_roundtrip_on_temp_file() {
        let dir = std::env::temp_dir().join(format!("orpheus_ai_connect_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let cfg = dir.join("mcp_config.json");
        std::fs::create_dir_all(&dir).expect("mkdir");
        std::fs::write(&cfg, r#"{"mcpServers":{"existing":{"command":"foo"}}}"#).expect("write");

        connect_client_at_path(&cfg, "orpheus-mcp", 47123).expect("connect");
        let after = std::fs::read_to_string(&cfg).expect("read");
        assert!(config_has_orpheus(&after));

        disconnect_client_at_path(&cfg).expect("disconnect");
        let after_disc = std::fs::read_to_string(&cfg).expect("read");
        assert!(!config_has_orpheus(&after_disc));
        let v: Value = serde_json::from_str(&after_disc).expect("json");
        assert_eq!(v["mcpServers"]["existing"]["command"], "foo");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn antigravity_prefers_gemini_config_over_antigravity_ide() {
        let fake_home = std::env::temp_dir().join(format!("orpheus_ag_pref_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&fake_home);
        let cfg_dir = fake_home.join(".gemini").join("config");
        let ide_dir = fake_home.join(".gemini").join("antigravity-ide");
        std::fs::create_dir_all(&cfg_dir).expect("mkdir config");
        std::fs::create_dir_all(&ide_dir).expect("mkdir ide");
        std::fs::write(cfg_dir.join("mcp_config.json"), "{}").expect("write config");
        std::fs::write(ide_dir.join("mcp_config.json"), "{}").expect("write ide");

        let chosen = select_antigravity_config_path(&fake_home);
        assert_eq!(chosen, cfg_dir.join("mcp_config.json"));
        let _ = std::fs::remove_dir_all(&fake_home);
    }
}

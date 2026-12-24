# Orpheus

**Orpheus** (formerly working title **FrameForge**) is a fork/modification of **FilmCraft** (an open-source, pure-Rust non-linear video editor by the ArtCraft team, licensed under `MIT OR Apache-2.0`).

> **Note:** The visible product name is centralized in `filmcraft_ui_egui::APP_NAME` (`crates/ui-egui/src/lib.rs`).

## Running Orpheus

```powershell
# Desktop application (builds and launches target\release\orpheus.exe)
cargo run --release -p filmcraft

# Open a specific project file
cargo run --release -p filmcraft -- path\to\project.fcproj

# Launch with the JSON-lines control server
cargo run --release -p filmcraft -- --control 9876

# Standalone stdio MCP server for AI Bridge (Antigravity, Claude Desktop, Cursor)
cargo run --release -p orpheus-mcp
```

- **Windows executables:** `target\release\orpheus.exe` and `target\release\orpheus-mcp.exe`
- **Quality checks before committing:** `cargo xtask ci` (or `cargo fmt --check`, `cargo clippy`, `cargo xtask layers`, `cargo xtask assets`)

## AI Bridge & MCP (`orpheus-mcp`)

- **Floating AI Bridge Popover:** Open the compact AI Bridge popover from the top bar without shrinking the timeline workspace.
- **MCP Client Support:** `orpheus-mcp` provides clean stdio JSON-RPC over loopback (`127.0.0.1:47123`) with real app presence detection and one-click config for **Antigravity** (prioritizing `~/.gemini/config/mcp_config.json`), **Claude Desktop**, and **Cursor**.
- **Background Wakeup & Whisper Subtitles:** Incoming bridge commands wake Orpheus immediately when unfocused (`ctx.request_repaint()`), and local Whisper subtitle actions support an explicit `language` parameter with structured `whisper_model_missing` error reporting.

## Compatibility & Internal Identifiers

To preserve Cargo workspace tooling and compatibility with existing `.fcproj` projects, the following apply:
- Workspace crate names remain `filmcraft-*` and package name `-p filmcraft` (`default-run = "orpheus"`).
- Project files (`.fcproj`) and preset/template JSON files accept legacy `filmcraft.*` / `FilmCraft` headers while writing `orpheus.*` / `Orpheus`.
- Default data directory uses `Orpheus` (`%APPDATA%\Orpheus` on Windows, `~/Library/Application Support/Orpheus` on macOS, `$XDG_DATA_HOME/orpheus` / `~/.local/share/orpheus` on Linux).
- Environment variables accept `ORPHEUS_*` first (`ORPHEUS_CONTROL_PORT`, `ORPHEUS_CONTROL_TOKEN`, `ORPHEUS_DATA_DIR`, etc.) with `FILMCRAFT_*` fallbacks.

## Credits & Licensing

Orpheus is built on [FilmCraft](https://github.com/storytold/filmcraft) and retains all upstream contributor credits (`contributors/`), open-source licenses (`LICENSE-MIT`, `LICENSE-APACHE`, `NOTICE`), and asset attributions (`ATTRIBUTION.md`). Upstream ArtCraft trademarked wordmarks in `docs/brand/` are not used in the Orpheus UI per `AGENTS.md` §1.8 and `docs/brand/LICENSE-brand.txt`.

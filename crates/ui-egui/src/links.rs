//! Help and issue links (Help menu, About dialog, documentation links).

/// Upstream repository URL (used for documentation and issue links).
pub const GITHUB: &str = "https://github.com/YBV-Software/Orpheus";
/// Issue tracker URL.
pub const ISSUES: &str = "https://github.com/YBV-Software/Orpheus/issues/new";
/// Central Revolut.me donation URL — update this constant in one place.
pub const ORPHEUS_DONATE_URL: &str = "https://revolut.me/yanismkbt";
/// Direct download URL for the latest Orpheus Desktop release (used when gating local AI features on wasm32).
pub const DESKTOP_RELEASES_URL: &str = "https://github.com/YBV-Software/Orpheus/releases/latest";

/// (command id, label, url) for every Help link command.
pub const ALL: [(&str, &str, &str); 1] = [("help.reportIssue", "Report an Issue…", ISSUES)];

/// A link the web browser couldn't open (`ui.failedLink`): the address and the reason.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct FailedLink {
    pub url: String,
    pub error: String,
}

/// The URL a `help.*` link command opens.
pub fn url_for(command: &str) -> Option<&'static str> {
    ALL.iter().find(|(id, _, _)| *id == command).map(|(_, _, u)| *u)
}

/// What a Help menu item does, shown when the pointer rests on it: just the address a link opens
/// in the web browser, or what an item that stays inside Orpheus does.
pub fn menu_hint(command: &str) -> Option<String> {
    if let Some(url) = url_for(command) {
        return Some(url.to_string());
    }
    Some(
        match command {
            "help.filmcraftHelp" => tl!("Opens the built-in offline Orpheus v1.0 documentation & release notes."),
            "help.quickStart" => tl!("Opens the built-in Quick Start Guide for editing and AI tools."),
            "help.shortcuts" => tl!("Opens the keyboard shortcut editor."),
            "help.revealLogFiles" => tl!("Saves this session's log and shows it in your file manager."),
            "help.donate" => "Opens the Support / Donate popover in Orpheus.",
            "help.systemCompatibilityReport" => tl!("Shows a report on this computer."),
            "app.about" => tl!("Shows the version and credits in an Orpheus window."),
            "app.checkForUpdates" => tl!("Looks for a newer Orpheus release and offers to update."),
            _ => return None,
        }
        .to_string(),
    )
}

/// Open `url` in the system browser (a new tab on the web). The desktop host's
/// [`HostHooks::open_url`](crate::HostHooks::open_url) opens it; without the hook, or when it
/// fails, it goes through `ctx.open_url`, which only does something on the web: the native egui
/// backend is built without its `links` feature, so there it would only log (#642). When the
/// host can't open a browser, a dialog shows the address until it is closed ([`show_failed`]),
/// so the click is never silently lost: the clipboard can fail too, and egui only logs that.
pub fn open(app: &mut crate::FilmcraftApp, ctx: &egui::Context, url: &str) {
    if let Some(f) = app.hooks.open_url.as_mut() {
        match f(url) {
            Ok(()) => return,
            Err(error) => {
                log::warn!("can't open {url} in the browser: {error}");
                app.ui.failed_link = Some(FailedLink { url: url.to_string(), error });
            }
        }
    }
    ctx.open_url(egui::OpenUrl::new_tab(url));
}

/// Spawn a non-blocking background thread to open `ORPHEUS_DONATE_URL` in the system browser
/// (`cmd /C start "" <url>` on Windows, `open` on macOS, `xdg-open` on Linux) without blocking the UI.
pub fn open_donate_url(app: &mut crate::FilmcraftApp, ctx: &egui::Context) {
    if !(ORPHEUS_DONATE_URL.starts_with("https://") || ORPHEUS_DONATE_URL.starts_with("http://")) {
        return;
    }
    if cfg!(test) && app.hooks.open_url.is_some() {
        open(app, ctx, ORPHEUS_DONATE_URL);
        return;
    }
    #[cfg(target_arch = "wasm32")]
    {
        open(app, ctx, ORPHEUS_DONATE_URL);
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let url = ORPHEUS_DONATE_URL.to_string();
        if let Err(e) = std::thread::Builder::new().name("orpheus-open-url".into()).spawn(move || {
            if let Err(err) = spawn_browser_command(&url) {
                log::warn!("can't open {url} in browser: {err}");
            }
        }) {
            log::warn!("can't spawn browser opener thread: {e}");
            open(app, ctx, ORPHEUS_DONATE_URL);
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn spawn_browser_command(url: &str) -> std::io::Result<()> {
    use std::process::{Command, Stdio};

    #[cfg(windows)]
    let mut cmd = {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        let mut c = Command::new("cmd");
        c.args(["/C", "start", "", url]).creation_flags(CREATE_NO_WINDOW);
        c
    };
    #[cfg(target_os = "macos")]
    let mut cmd = {
        let mut c = Command::new("open");
        c.arg(url);
        c
    };
    #[cfg(all(unix, not(target_os = "macos")))]
    let mut cmd = {
        let mut c = Command::new("xdg-open");
        c.arg(url);
        c
    };

    let mut child = cmd.stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null()).spawn()?;
    let _ = child.wait();
    Ok(())
}

/// The dialog for a link the browser couldn't open: the reason, and the address in a read-only
/// field you can select from, with Copy. It stays until Close or Escape, so the address is still
/// there after switching to another window. Automation ids: `failedLink.url`, `failedLink.copy`,
/// `failedLink.close`.
pub fn show_failed(app: &mut crate::FilmcraftApp, ctx: &egui::Context) {
    let Some(link) = app.ui.failed_link.clone() else { return };
    let mut close = false;
    let mut elems: Vec<(&str, egui::Rect, String)> = Vec::new();
    egui::Window::new(tl!("Couldn't open your web browser"))
        .id(egui::Id::unique("failed-link"))
        .collapsible(false)
        .resizable(false)
        .pivot(egui::Align2::CENTER_CENTER)
        .default_pos(ctx.content_rect().center())
        .show(ctx, |ui| {
            ui.set_max_width(460.0);
            if !link.error.is_empty() {
                ui.label(egui::RichText::new(&link.error).small());
            }
            ui.label(tl!("Open this address in your browser yourself:"));
            ui.horizontal(|ui| {
                let mut text = link.url.as_str();
                let r = crate::widgets::accessible_name(ui.add(egui::TextEdit::singleline(&mut text).desired_width(340.0)), "Link address");
                elems.push(("failedLink.url", r.rect, link.url.clone()));
                let c = ui.button(tl!("Copy"));
                elems.push(("failedLink.copy", c.rect, "Copy".into()));
                if c.clicked() {
                    ui.ctx().copy_text(link.url.clone());
                }
            });
            ui.add_space(6.0);
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let r = ui.button(tl!("Close"));
                elems.push(("failedLink.close", r.rect, "Close".into()));
                close |= r.clicked();
            });
        });
    for (id, r, label) in elems {
        app.auto.add(id, r, &label);
    }
    if close || ctx.input(|i| i.key_pressed(egui::Key::Escape) && !i.pointer.any_down()) {
        app.ui.failed_link = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn help_links_are_valid_urls() {
        assert!(ALL.iter().all(|(id, _, u)| id.starts_with("help.") && u.starts_with("https://")));
        assert_eq!(url_for("help.reportIssue"), Some(ISSUES));
        assert_eq!(url_for("help.nope"), None);
    }

    #[test]
    fn links_open_through_the_host_hook() {
        use std::cell::RefCell;
        use std::rc::Rc;
        let opened: Rc<RefCell<Vec<String>>> = Rc::default();
        let rec = opened.clone();
        let mut app = crate::FilmcraftApp::new(filmcraft_engine::Session::default());
        app.hooks.open_url = Some(Box::new(move |u: &str| {
            rec.borrow_mut().push(u.to_string());
            Ok(())
        }));
        let ctx = egui::Context::default();
        for (id, _, url) in ALL {
            let r = crate::menus::invoke(&mut app, &ctx, id, serde_json::json!({})).unwrap();
            assert_eq!(r["url"], url, "{id}");
            assert_eq!(opened.borrow().last().map(String::as_str), Some(url), "{id}");
        }

        // A failing opener falls back to `ctx.open_url` instead of losing the click.
        app.hooks.open_url = Some(Box::new(|_: &str| Err("no browser".into())));
        open(&mut app, &ctx, ISSUES);
        let fallback: Vec<String> =
            ctx.output(|o| o.commands.iter().filter_map(|c| if let egui::OutputCommand::OpenUrl(u) = c { Some(u.url.clone()) } else { None }).collect());
        assert_eq!(fallback, [ISSUES]);
        // ... and keeps the address on screen with the reason until the dialog is closed
        assert_eq!(app.ui.failed_link, Some(FailedLink { url: ISSUES.into(), error: "no browser".into() }));
    }

    /// The failed-link dialog shows the address until it is closed, and Copy copies it.
    #[test]
    fn failed_link_dialog_keeps_the_address_until_closed() {
        let mut app = crate::FilmcraftApp::new(filmcraft_engine::Session::default());
        app.hooks.open_url = Some(Box::new(|_: &str| Err("no browser".into())));
        let ctx = egui::Context::default();
        let time = std::cell::Cell::new(0.0);
        let frame = |app: &mut crate::FilmcraftApp, events: Vec<egui::Event>| {
            app.auto.begin_frame();
            time.set(time.get() + 0.05);
            let mut out = ctx.run_ui(egui::RawInput { time: Some(time.get()), events, ..Default::default() }, |ui| show_failed(app, ui.ctx()));
            out.textures_delta.clear();
            out
        };
        open(&mut app, &egui::Context::default(), ISSUES);
        for _ in 0..3 {
            frame(&mut app, Vec::new());
        }
        assert!(app.auto.elements.iter().find(|e| e.id == "failedLink.url").is_some_and(|e| e.label == ISSUES), "address shown");
        let at = |app: &crate::FilmcraftApp, id: &str| {
            app.auto.elements.iter().find(|e| e.id == id).map(|e| egui::pos2(e.rect[0] + e.rect[2] / 2.0, e.rect[1] + e.rect[3] / 2.0)).unwrap()
        };
        // press and release on separate frames; returns what was copied
        let click = |app: &mut crate::FilmcraftApp, p: egui::Pos2| {
            let b = |pressed| egui::Event::PointerButton { pos: p, button: egui::PointerButton::Primary, pressed, modifiers: Default::default() };
            let mut copied: Vec<String> = Vec::new();
            for events in [vec![egui::Event::PointerMoved(p)], vec![b(true)], vec![b(false)], Vec::new()] {
                let out = frame(app, events);
                copied
                    .extend(out.platform_output.commands.iter().filter_map(|c| if let egui::OutputCommand::CopyText(t) = c { Some(t.clone()) } else { None }));
            }
            copied
        };
        let copy = at(&app, "failedLink.copy");
        assert_eq!(click(&mut app, copy), [ISSUES]);
        // other frames (another window in front) don't close it; Close does
        for _ in 0..3 {
            frame(&mut app, Vec::new());
        }
        assert!(app.ui.failed_link.is_some());
        let close = at(&app, "failedLink.close");
        click(&mut app, close);
        assert_eq!(app.ui.failed_link, None);
    }

    #[test]
    fn help_menu_items_say_where_they_go() {
        // links show just their address; the other Help items say what they do instead
        for (id, _, url) in ALL {
            assert_eq!(menu_hint(id).as_deref(), Some(url), "{id}");
        }
        let help_items: Vec<String> = crate::menus::menu_items(&crate::FilmcraftApp::new(filmcraft_engine::Session::default()))
            .into_iter()
            .filter(|it| it.path.first().map(String::as_str) == Some("Help"))
            .map(|it| it.id)
            .collect();
        assert!(help_items.len() >= ALL.len() + 3, "{help_items:?}");
        for id in &help_items {
            let hint = menu_hint(id).unwrap_or_else(|| panic!("{id} has no hover hint"));
            let link = url_for(id).is_some();
            assert_eq!(hint.starts_with("https://"), link, "{id}: {hint}");
        }
        assert_eq!(menu_hint("edit.undo"), None);
    }

    #[test]
    fn donate_url_is_revolut_and_uses_hook_in_tests() {
        assert!(ORPHEUS_DONATE_URL.starts_with("https://revolut.me/"));
        let opened = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
        let seen = opened.clone();
        let mut app = crate::FilmcraftApp::new(filmcraft_engine::Session::default());
        app.hooks.open_url = Some(Box::new(move |u: &str| {
            seen.borrow_mut().push(u.to_string());
            Ok(())
        }));
        open_donate_url(&mut app, &egui::Context::default());
        assert_eq!(*opened.borrow(), vec![ORPHEUS_DONATE_URL.to_string()]);
    }
}

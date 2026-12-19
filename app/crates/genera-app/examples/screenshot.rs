//! The app against the mock server, with no window: a description, an edit,
//! the settings and the phone layout, each saved as a PNG. Rendered on
//! whatever graphics adapter there is (lavapipe on a machine with no GPU).
//!
//! ```sh
//! cargo run -p genera-app --example screenshot -- <out dir>
//! GENERA_SERVER=http://127.0.0.1:8770 cargo run -p genera-app --example screenshot -- <out dir>
//! ```

use std::path::PathBuf;
use std::time::{Duration, Instant};

use genera_app::{GeneraApp, Layout, Msg};
use genera_client::{AppSettings, Settings, Store};
use neo::testing::Harness;
use neo::Size;

fn wait(h: &mut Harness<GeneraApp>, most: Duration) {
    let start = Instant::now();
    while h.app().is_waiting() && start.elapsed() < most {
        std::thread::sleep(Duration::from_millis(100));
        h.frame(Duration::from_millis(100), 1.0);
    }
    for _ in 0..4 {
        h.frame(Duration::from_millis(50), 1.0);
    }
}

fn main() -> Result<(), String> {
    let out = PathBuf::from(std::env::args().nth(1).unwrap_or_else(|| "screenshots".into()));
    std::fs::create_dir_all(&out).map_err(|e| e.to_string())?;
    // The mock, unless another server is named (`GENERA_SERVER=http://...`):
    // Genera's own `serve` with its stand-in runner, say.
    let mock = genera_mock::start("127.0.0.1:0", 4.0).map_err(|e| e.to_string())?;
    let server = std::env::var("GENERA_SERVER").unwrap_or_else(|_| mock.url());

    // A fresh place for the sessions, pointed at the mock.
    let home = std::env::temp_dir().join(format!("genera-shots-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&home);
    let store = Store::open(&home).map_err(|e| e.to_string())?;
    store.save_settings(&AppSettings { server: server.clone(), generation: Settings { size: 512, steps: 20, random_seed: false, seed: 7, ..Settings::default() }, open: None }).map_err(|e| e.to_string())?;

    let app = GeneraApp::new(store.clone()).with_layout(Layout::Desktop);
    let mut h = Harness::new(app, Size::new(1280.0, 800.0))?;
    h.frame(Duration::ZERO, 1.0);
    h.save_png(out.join("1-empty.png"), 1.0).map_err(|e| e.to_string())?;

    h.app_mut().set_prompt("A lighthouse on a cliff at dusk, waves breaking below, warm light in the windows");
    h.app().post(Msg::Send);
    h.frame(Duration::from_millis(16), 1.0);
    std::thread::sleep(Duration::from_millis(900));
    for _ in 0..3 {
        h.frame(Duration::from_millis(100), 1.0);
        std::thread::sleep(Duration::from_millis(100));
    }
    h.save_png(out.join("2-generating.png"), 1.0).map_err(|e| e.to_string())?;
    wait(&mut h, Duration::from_secs(20));
    h.save_png(out.join("3-generated.png"), 1.0).map_err(|e| e.to_string())?;

    h.app_mut().set_prompt("Make it a stormy night with lightning");
    h.app().post(Msg::Send);
    h.frame(Duration::from_millis(16), 1.0);
    wait(&mut h, Duration::from_secs(20));
    // Turn the card a little, as a drag in the viewer would.
    h.app().post(Msg::ViewerInput(neo::widgets::ViewportEvent::Pressed(neo::Point::new(200.0, 200.0), neo::PointerButton::Primary)));
    h.frame(Duration::from_millis(16), 1.0);
    h.app().post(Msg::ViewerInput(neo::widgets::ViewportEvent::Moved(neo::Point::new(130.0, 160.0))));
    h.frame(Duration::from_millis(16), 1.0);
    h.frame(Duration::from_millis(50), 1.0);
    h.app().post(Msg::ViewerInput(neo::widgets::ViewportEvent::Released(neo::Point::new(130.0, 160.0), neo::PointerButton::Primary)));
    h.frame(Duration::from_millis(16), 1.0);
    for _ in 0..3 {
        h.frame(Duration::from_millis(50), 1.0);
    }
    h.save_png(out.join("4-edited.png"), 1.0).map_err(|e| e.to_string())?;

    h.app().post(Msg::OpenSettings);
    h.frame(Duration::from_millis(16), 1.0);
    h.app().post(Msg::CheckServer);
    h.frame(Duration::from_millis(16), 1.0);
    std::thread::sleep(Duration::from_millis(500));
    h.frame(Duration::from_millis(50), 1.0);
    h.save_png(out.join("5-settings.png"), 1.0).map_err(|e| e.to_string())?;
    h.app().post(Msg::CloseSettings);
    h.frame(Duration::from_millis(16), 1.0);

    // The same sessions on a phone.
    let phone = GeneraApp::new(store.clone()).with_layout(Layout::Phone);
    let mut p = Harness::new(phone, Size::new(400.0, 860.0))?;
    // As on Android: no title bar, and the view clear of a status bar.
    p.set_full_screen(true);
    p.set_safe_area(Some(neo::Rect::new(0.0, 24.0, 400.0, 836.0)));
    for _ in 0..4 {
        p.frame(Duration::from_millis(50), 1.0);
    }
    p.save_png(out.join("6-phone.png"), 1.0).map_err(|e| e.to_string())?;
    p.send(Msg::ToggleDrawer);
    // The drawer slides out.
    for _ in 0..20 {
        p.frame(Duration::from_millis(20), 1.0);
    }
    p.save_png(out.join("7-phone-drawer.png"), 1.0).map_err(|e| e.to_string())?;

    let sessions = store.list();
    println!("{} session(s); turns: {:?}", sessions.len(), sessions.iter().map(|s| s.turns.iter().map(|t| (t.n, t.kind, t.state)).collect::<Vec<_>>()).collect::<Vec<_>>());
    println!("screenshots in {}", out.display());
    let _ = std::fs::remove_dir_all(&home);
    Ok(())
}

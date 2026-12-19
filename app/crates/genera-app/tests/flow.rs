//! The whole app against the mock server, with no window: a description
//! makes a picture, an instruction edits it, and both are kept on disk.
//! Needs a graphics adapter (lavapipe will do); without one it says so and
//! passes.

use std::time::{Duration, Instant};

use genera_app::{GeneraApp, Layout, Msg};
use genera_client::{AppSettings, Kind, Settings, Store, TurnState};
use neo::testing::Harness;
use neo::Size;

fn settle(h: &mut Harness<GeneraApp>) {
    let start = Instant::now();
    while h.app().is_waiting() && start.elapsed() < Duration::from_secs(30) {
        std::thread::sleep(Duration::from_millis(50));
        h.frame(Duration::from_millis(50), 1.0);
    }
    h.frame(Duration::from_millis(50), 1.0);
}

#[test]
fn describe_then_edit() {
    let mock = genera_mock::start("127.0.0.1:0", 0.3).unwrap();
    let home = std::env::temp_dir().join(format!("genera-flow-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&home);
    let store = Store::open(&home).unwrap();
    store.save_settings(&AppSettings { server: mock.url(), generation: Settings { size: 256, steps: 4, random_seed: false, seed: 3, ..Settings::default() }, open: None }).unwrap();

    let app = GeneraApp::new(store.clone()).with_layout(Layout::Desktop);
    let mut h = match Harness::new(app, Size::new(1000.0, 700.0)) {
        Ok(h) => h,
        Err(e) => {
            eprintln!("no graphics adapter, so not run: {e}");
            return;
        }
    };
    h.frame(Duration::ZERO, 1.0);

    h.app_mut().set_prompt("a red fox in the snow");
    h.app().post(Msg::Send);
    h.frame(Duration::from_millis(16), 1.0);
    assert!(h.app().is_waiting());
    settle(&mut h);

    h.app_mut().set_prompt("make it night");
    h.app().post(Msg::Send);
    h.frame(Duration::from_millis(16), 1.0);
    settle(&mut h);

    let s = store.list().into_iter().next().unwrap();
    assert_eq!(s.title, "a red fox in the snow");
    let turns: Vec<(Kind, TurnState, Option<u32>)> = s.turns.iter().map(|t| (t.kind, t.state, t.source)).collect();
    assert_eq!(turns, vec![(Kind::Generate, TurnState::Done, None), (Kind::Edit, TurnState::Done, Some(1))]);
    for t in &s.turns {
        let png = store.image(&s.id, t.image.as_ref().unwrap()).unwrap();
        assert!(png.starts_with(b"\x89PNG"));
    }
    // What the window shows: the frame is drawn, viewer and all.
    let pixels = h.render(1.0);
    assert_eq!(pixels.len(), 1000 * 700 * 4);
    let _ = std::fs::remove_dir_all(&home);
}

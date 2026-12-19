//! The phone layout under fingers, with no window: the menu button brings
//! the sessions out in a drawer, a tap on the dimmed rest puts it away, and
//! a session made there closes it. Laid out as Android lays it out: no
//! title bar, and the view below a status bar. Needs a graphics adapter
//! (lavapipe will do); without one it says so and passes.

use std::time::Duration;

use genera_app::{GeneraApp, Layout};
use genera_client::Store;
use neo::testing::Harness;
use neo::{Point, Rect, Size};

const STATUS_BAR: f32 = 24.0;

fn settle(h: &mut Harness<GeneraApp>) {
    for _ in 0..20 {
        h.frame(Duration::from_millis(25), 1.0);
    }
}

#[test]
fn the_sessions_slide_out_in_a_drawer() {
    let home = std::env::temp_dir().join(format!("genera-phone-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&home);
    let store = Store::open(&home).unwrap();
    let app = GeneraApp::new(store.clone()).with_layout(Layout::Phone);
    let mut h = match Harness::new(app, Size::new(400.0, 860.0)) {
        Ok(h) => h,
        Err(e) => {
            eprintln!("no graphics adapter, so not run: {e}");
            return;
        }
    };
    h.set_full_screen(true);
    h.set_safe_area(Some(Rect::new(0.0, STATUS_BAR, 400.0, 860.0 - STATUS_BAR)));
    settle(&mut h);

    // The menu button, at the left of the top row.
    let menu = Point::new(28.0, STATUS_BAR + 28.0);
    h.tap(menu);
    assert!(h.app().drawer_open());
    settle(&mut h);
    // The dimmed rest, to the right of the sheet.
    h.tap(Point::new(370.0, 500.0));
    assert!(!h.app().drawer_open());
    settle(&mut h);

    // Out again: "New session", under the drawer's heading, makes one and puts it away.
    h.tap(menu);
    settle(&mut h);
    let before = store.list().len();
    h.tap(Point::new(150.0, STATUS_BAR + 66.0));
    assert_eq!(store.list().len(), before + 1);
    assert!(!h.app().drawer_open());
    let _ = std::fs::remove_dir_all(&home);
}

//! Genera's app on Android.
//!
//! The system loads this library into an activity and starts it at
//! `android_main`, handing it the activity. The sessions are kept in the
//! app's own files, and the layout is the phone's.
//!
//! **Not yet buildable or runnable**, for want of two things upstream (see
//! docs/app.md, "Android"): Armature's clipboard crate, `arboard`, has no
//! Android backend, so Neo does not compile for Android; and Armature builds
//! its winit event loop with no Android activity, which winit needs to open
//! a window there. With the clipboard stubbed this builds into a package;
//! until Armature takes the activity (say a `neo::run_in(activity, app)`), it
//! would stop as it starts.

#[cfg(target_os = "android")]
#[no_mangle]
fn android_main(activity: mira::window::AndroidApp) {
    use genera_app::{GeneraApp, Layout};
    use genera_client::Store;

    android_logger::init_once(android_logger::Config::default().with_max_level(log::LevelFilter::Info).with_tag("genera"));
    let root = activity.internal_data_path().map(|p| p.join("genera")).unwrap_or_else(|| "/data/local/tmp/genera".into());
    // Mira takes the activity for its own files and window; the viewer is
    // hosted on Neo's device and opens no window of its own.
    mira::window::started_in(activity);
    let store = match Store::open(&root) {
        Ok(store) => store,
        Err(e) => {
            log::error!("cannot keep sessions in {}: {e}", root.display());
            return;
        }
    };
    // Upstream gap: this should hand `activity` to Neo (see above).
    if let Err(e) = neo::run(GeneraApp::new(store).with_layout(Layout::Phone)) {
        log::error!("genera: {e}");
    }
}

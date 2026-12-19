//! Genera's app on Android.
//!
//! The system loads this library into an activity and starts it at
//! `android_main`, handing it the activity. The sessions are kept in the
//! app's own files, and the layout is the phone's.
//!
//! Neo runs the app in the activity (`neo::run_in`): the view is kept clear
//! of the status bar and the soft keyboard, a finger is the pointer, and the
//! sessions are in a drawer that slides in from the left.

#[cfg(target_os = "android")]
#[no_mangle]
fn android_main(activity: mira::window::AndroidApp) {
    use genera_app::{GeneraApp, Layout};
    use genera_client::Store;

    android_logger::init_once(android_logger::Config::default().with_max_level(log::LevelFilter::Info).with_tag("genera"));
    // A phone has no terminal: what a panic says goes to the log too.
    std::panic::set_hook(Box::new(|panic| log::error!("{panic}")));
    let root = activity.internal_data_path().map(|p| p.join("genera")).unwrap_or_else(|| "/data/local/tmp/genera".into());
    // Mira takes the activity for its own files and window; the viewer is
    // hosted on Neo's device and opens no window of its own.
    mira::window::started_in(activity.clone());
    let store = match Store::open(&root) {
        Ok(store) => store,
        Err(e) => {
            log::error!("cannot keep sessions in {}: {e}", root.display());
            return;
        }
    };
    if let Err(e) = neo::run_in(activity, GeneraApp::new(store).with_layout(Layout::Phone)) {
        log::error!("genera: {e}");
    }
    // winit makes one event loop to a process, and Android may start this
    // library again in the same one: end it with the activity.
    std::process::exit(0);
}

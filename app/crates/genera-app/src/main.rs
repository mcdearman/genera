//! Genera's app on a desktop.
//!
//! ```sh
//! cargo run --release -p genera-app            # sessions in ~/.local/share/genera
//! GENERA_HOME=/tmp/g cargo run -p genera-app   # somewhere else
//! ```

use genera_app::GeneraApp;
use genera_client::Store;

fn main() {
    env_logger_lite();
    let root = Store::default_root();
    let store = match Store::open(&root) {
        Ok(store) => store,
        Err(e) => {
            eprintln!("genera: cannot use {}: {e}", root.display());
            std::process::exit(1);
        }
    };
    if let Err(e) = neo::run(GeneraApp::new(store)) {
        eprintln!("genera: {e}");
        std::process::exit(1);
    }
}

/// Mira logs through `log`; without a logger its lines go nowhere, which is
/// what a desktop app wants unless asked (`RUST_LOG` is not read here).
fn env_logger_lite() {}

//! Draws a picture through the viewer with no window, and saves the frame.
//!
//! ```sh
//! cargo run -p genera-viewer --example view_png -- picture.png out.png [yaw] [pitch]
//! ```

use genera_viewer::{headless_device, Orbit, Shown, Viewer};

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (Some(input), Some(output)) = (args.first(), args.get(1)) else {
        return Err("usage: view_png <picture.png> <out.png> [yaw] [pitch]".into());
    };
    let yaw = args.get(2).and_then(|a| a.parse().ok()).unwrap_or(0.0);
    let pitch = args.get(3).and_then(|a| a.parse().ok()).unwrap_or(0.0);
    let (device, queue) = headless_device()?;
    let mut viewer = Viewer::new();
    viewer.host(device, queue, 640, 480);
    viewer.show(Shown::Picture(std::fs::read(input).map_err(|e| e.to_string())?))?;
    viewer.set_orbit(Orbit { yaw, pitch, ..Orbit::default() });
    for _ in 0..3 {
        viewer.frame();
    }
    viewer.screenshot(output);
    println!("saved {output}");
    Ok(())
}

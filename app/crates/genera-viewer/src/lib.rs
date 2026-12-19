//! Genera's viewer: what Genera made, drawn by Mira's renderer.
//!
//! The viewer is a Mira game hosted on someone else's graphics device (Mira's
//! `App::host`): the app gives it the device its window draws with, steps it
//! once a frame, and shows the texture it drew into (`frame`). Today it shows
//! a picture, on a card lit like a print on a table, turned about with the
//! pointer; the same scene will take the meshes and scenes Genera makes when
//! it makes them (`Shown`).
//!
//! Controls (the app passes them on): drag to turn round the card, the wheel
//! to come closer, a double click to look at it straight on again.

use mira::prelude::*;

pub use wgpu;

/// What is on view.
#[derive(Clone, Debug, PartialEq)]
pub enum Shown {
    Nothing,
    /// A picture: its PNG or JPEG bytes.
    Picture(Vec<u8>),
}

/// Where the camera is: round the origin, at a distance.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Orbit {
    /// About the vertical, and up and down, in radians.
    pub yaw: f32,
    pub pitch: f32,
    pub distance: f32,
}

impl Default for Orbit {
    fn default() -> Self {
        Self { yaw: 0.0, pitch: 0.0, distance: 2.1 }
    }
}

impl Orbit {
    /// Turned by a drag of `dx`, `dy` logical pixels.
    pub fn dragged(self, dx: f32, dy: f32) -> Self {
        Self { yaw: (self.yaw - dx * 0.008).clamp(-1.4, 1.4), pitch: (self.pitch + dy * 0.008).clamp(-1.2, 1.2), ..self }
    }

    /// Brought closer by `notches` of the wheel (negative to go back).
    pub fn zoomed(self, notches: f32) -> Self {
        Self { distance: (self.distance * (1.0 - notches * 0.1)).clamp(0.6, 8.0), ..self }
    }

    pub fn eye(self) -> Vec3 {
        let (sy, cy) = self.yaw.sin_cos();
        let (sp, cp) = self.pitch.sin_cos();
        Vec3::new(sy * cp, sp, cy * cp) * self.distance
    }
}

/// The scene and the Mira app that draws it.
pub struct Viewer {
    app: App,
    camera: Entity,
    card: Entity,
    orbit: Orbit,
    hosted: bool,
    size: (u32, u32),
    shown: Shown,
}

/// The card's material when it shows nothing: a light grey.
fn blank() -> Material {
    Material { color: Color::rgb(0.55, 0.56, 0.6), roughness: 0.9, double_sided: true, ..Default::default() }
}

impl Default for Viewer {
    fn default() -> Self {
        Self::new()
    }
}

impl Viewer {
    pub fn new() -> Self {
        let mut app = App::new();
        app.add_plugins(DefaultPlugins);
        let world = &mut app.world;
        // A unit card facing the camera on +Z, its texture upright: u to the
        // right, v down.
        let mut quad = Mesh::default();
        quad.push_quad(Vec3::ZERO, Vec3::Z, Vec3::X * 0.5, Vec3::Y * 0.5);
        let quad = world.resource_mut::<Assets<Mesh>>().add(quad);
        let card = world.spawn((Transform::IDENTITY, Mesh3d(quad), blank(), Name::new("Card")));
        let orbit = Orbit::default();
        let camera = world.spawn((
            Transform::from_translation(orbit.eye()).looking_at(Vec3::ZERO, Vec3::Y),
            Camera { fov_y: 40f32.to_radians(), near: 0.05, ..Default::default() },
            Name::new("Camera"),
        ));
        // Light from over the viewer's shoulder, and enough all round that the
        // picture reads as it is, whichever way it is turned.
        world.spawn((
            Transform::IDENTITY.looking_at(Vec3::new(-0.3, -0.4, -1.0), Vec3::Y),
            DirectionalLight { color: Color::WHITE, intensity: 2.2, shadows: false },
            Name::new("Key light"),
        ));
        world.insert_resource(AmbientLight { color: Color::WHITE, intensity: 0.9 });
        world.insert_resource(PostProcess { exposure: 1.0, bloom: 0.0, vignette: 0.0, contrast: 1.2, taa: false, sharpen: 0.0, ..Default::default() });
        Self { app, camera, card, orbit, hosted: false, size: (0, 0), shown: Shown::Nothing }
    }

    /// Gives the viewer the device to draw with, and the size of its frames.
    /// Called once; later sizes go to [`resize`](Self::resize).
    pub fn host(&mut self, device: wgpu::Device, queue: wgpu::Queue, width: u32, height: u32) {
        let (width, height) = (width.max(1), height.max(1));
        self.app.host(device, queue, wgpu::TextureFormat::Rgba8UnormSrgb, width, height);
        self.hosted = true;
        self.size = (width, height);
    }

    pub fn is_hosted(&self) -> bool {
        self.hosted
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        let size = (width.max(1), height.max(1));
        if size != self.size && self.hosted {
            self.app.host_resized(size.0, size.1);
        }
        self.size = size;
    }

    pub fn size(&self) -> (u32, u32) {
        self.size
    }

    pub fn shown(&self) -> &Shown {
        &self.shown
    }

    /// Shows `what` in place of what was shown.
    pub fn show(&mut self, what: Shown) -> Result<(), String> {
        if what == self.shown {
            return Ok(());
        }
        let aspect = match &what {
            Shown::Nothing => {
                self.app.world.insert(self.card, blank());
                1.0
            }
            Shown::Picture(bytes) => {
                let image = Image::from_bytes(bytes, true).map_err(|e| format!("{e:#}"))?;
                let aspect = image.width as f32 / image.height.max(1) as f32;
                let texture = self.app.world.resource_mut::<Assets<Image>>().add(image);
                let material = Material { color: Color::WHITE, roughness: 1.0, base_color_texture: Some(texture), double_sided: true, ..Default::default() };
                self.app.world.insert(self.card, material);
                aspect
            }
        };
        // The card is a unit across its longer side.
        let (w, h) = if aspect >= 1.0 { (1.0, 1.0 / aspect) } else { (aspect, 1.0) };
        if let Some(t) = self.app.world.get_mut::<Transform>(self.card) {
            t.scale = Vec3::new(w, h, 1.0);
        }
        self.shown = what;
        Ok(())
    }

    pub fn orbit(&self) -> Orbit {
        self.orbit
    }

    pub fn set_orbit(&mut self, orbit: Orbit) {
        self.orbit = orbit;
        if let Some(t) = self.app.world.get_mut::<Transform>(self.camera) {
            *t = Transform::from_translation(orbit.eye()).looking_at(Vec3::ZERO, Vec3::Y);
        }
    }

    /// Steps the scene and draws a frame; returns the texture it was drawn
    /// into, once there is one. The texture is replaced when the size changes,
    /// so ask each frame.
    pub fn frame(&mut self) -> Option<wgpu::Texture> {
        if !self.hosted {
            return None;
        }
        self.app.update();
        mira::render::frame_texture(&self.app.world)
    }

    /// Saves the next frame as a PNG at `path` (Mira's screenshot): for
    /// checking the viewer on its own, with no window.
    pub fn screenshot(&mut self, path: impl Into<std::path::PathBuf>) {
        let path: std::path::PathBuf = path.into();
        self.app.world.resource_mut::<mira::render::Screenshot>().request(path);
        // Reading the frame back takes the device a moment.
        self.app.update();
        self.app.update();
    }
}

/// A device and queue of this machine's own, for a viewer with no window to
/// share one with.
pub fn headless_device() -> Result<(wgpu::Device, wgpu::Queue), String> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = pollster::block_on(instance.request_adapter(&Default::default())).map_err(|e| e.to_string())?;
    pollster::block_on(adapter.request_device(&Default::default())).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn orbit_stays_in_bounds() {
        let o = Orbit::default().dragged(10_000.0, -10_000.0).zoomed(100.0);
        assert!(o.yaw.abs() <= 1.4 && o.pitch.abs() <= 1.2 && o.distance >= 0.6);
        let front = Orbit::default().eye();
        assert!(front.x.abs() < 1e-6 && front.z > 0.0);
    }
}

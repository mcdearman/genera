//! Genera's app: sessions on the left, a conversation with the generator in
//! the middle, and what it made in a viewer drawn by Mira's renderer.
//!
//! A session is a chain of turns. The first description makes a picture;
//! each instruction after it edits the session's current picture (or, with
//! "New picture" chosen, makes a fresh one). The work is done by Genera's
//! server (docs/app.md), on whatever machine has the GPU; the app sends the
//! request, shows the job's progress, and keeps each picture with its session
//! on disk.
//!
//! On a phone (or a narrow window) the sessions are in a drawer, and the
//! viewer sits above the conversation.

use std::cell::RefCell;
use std::collections::HashMap;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use genera_client::{follow, AppSettings, Client, Health, Job, JobRequest, JobState, Kind, Session, Settings, Store, TurnState};
use genera_viewer::{Orbit, Shown, Viewer};
use neo::prelude::*;
use neo::widgets::{Action, Document, ViewportEvent};
use neo::{Graphics, Image, Rect};
use neo_desktop::ui::{modal, notice, section};

/// How the window is laid out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    /// Sessions, conversation and viewer side by side.
    Desktop,
    /// One column, the sessions in a drawer: phones and narrow windows.
    Phone,
}

/// The settings dialog's fields, as they are being changed.
#[derive(Clone, Debug, PartialEq)]
pub struct Draft {
    pub server: String,
    pub generation: Settings,
    pub seed_text: String,
}

#[derive(Clone, Debug)]
pub enum Msg {
    NewSession,
    Select(String),
    StartRename(String),
    RenameText(String),
    ConfirmRename,
    CancelRename,
    AskDelete(String),
    ConfirmDelete,
    CancelDelete,
    ToggleDrawer,
    CloseDrawer,

    Prompt(Action),
    Send,
    Fresh(bool),
    /// A job was taken by the server for turn `n` of a session.
    Submitted { session: String, n: u32, job: String },
    Progress { session: String, n: u32, job: Job },
    Finished { session: String, n: u32, outcome: Result<(Job, Option<Vec<u8>>), String> },
    Cancel { session: String, n: u32 },
    /// Show turn `n`'s picture in the viewer.
    View(u32),

    OpenSettings,
    CloseSettings,
    SaveSettings,
    DraftServer(String),
    DraftSize(usize),
    DraftSteps(f32),
    DraftCfg(f32),
    DraftSeed(String),
    DraftRandom(bool),
    CheckServer,
    Checked(Result<Health, String>),

    ViewerResized(Rect, f32),
    ViewerInput(ViewportEvent),
    ResetView,
    Geometry(f32),
}

/// The sizes the settings offer.
pub const SIZES: [u32; 4] = [512, 768, 1024, 1328];

/// A picture to show, and the texture it came from.
struct Pictured {
    texture: neo::wgpu::Texture,
    image: Image,
}

pub struct GeneraApp {
    store: Store,
    settings: AppSettings,
    sessions: Vec<Session>,
    open: Option<String>,
    prompt: Document,
    fresh: bool,
    /// How far each waiting turn has got: (session, turn) → (progress, stage).
    progress: HashMap<(String, u32), (f32, String)>,
    proxy: Option<Proxy<Msg>>,
    renaming: Option<(String, String)>,
    deleting: Option<String>,
    drawer: bool,
    pub layout: Layout,
    /// Pinned by the caller (a phone, a test); else it follows the window's width.
    layout_fixed: bool,
    draft: Option<Draft>,
    health: Option<Result<Health, String>>,
    status: Option<String>,

    viewer: Viewer,
    graphics: Option<Graphics>,
    /// The viewer's place, in physical pixels.
    viewer_px: (u32, u32),
    shown: Option<Pictured>,
    viewing: Option<u32>,
    /// Frames still to draw for the viewer to settle after a change.
    frames: u32,
    drag: Option<neo::Point>,
    last_press: Option<Instant>,
    pointer: neo::Point,

    /// Pictures decoded from the sessions' files, by path.
    pictures: RefCell<HashMap<PathBuf, Option<Image>>>,
}

/// The picture in a PNG, for showing in the conversation.
pub fn decode_png(bytes: &[u8]) -> Option<Image> {
    let mut decoder = png::Decoder::new(std::io::Cursor::new(bytes));
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = decoder.read_info().ok()?;
    let mut buf = vec![0; reader.output_buffer_size()];
    let info = reader.next_frame(&mut buf).ok()?;
    let px = &buf[..info.buffer_size()];
    let rgba: Vec<u8> = match info.color_type {
        png::ColorType::Rgb => px.chunks(3).flat_map(|p| [p[0], p[1], p[2], 255]).collect(),
        png::ColorType::Rgba => px.to_vec(),
        png::ColorType::Grayscale => px.iter().flat_map(|&g| [g, g, g, 255]).collect(),
        png::ColorType::GrayscaleAlpha => px.chunks(2).flat_map(|p| [p[0], p[0], p[0], p[1]]).collect(),
        png::ColorType::Indexed => return None,
    };
    Some(Image::new(info.width, info.height, rgba))
}

fn random_seed() -> u64 {
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
    // Meadow's integers are signed 64-bit: keep seeds well inside them.
    ((t ^ (t >> 29)).wrapping_mul(0x9E3779B97F4A7C15) % 2_147_483_647) as u64
}

impl GeneraApp {
    /// The app over the sessions in `store`.
    pub fn new(store: Store) -> Self {
        let settings = store.settings();
        let mut sessions = store.list();
        if sessions.is_empty() {
            if let Ok(s) = store.create() {
                sessions.push(s);
            }
        }
        let open = settings.open.clone().filter(|id| sessions.iter().any(|s| &s.id == id)).or_else(|| sessions.first().map(|s| s.id.clone()));
        let layout = if cfg!(target_os = "android") || std::env::var("GENERA_LAYOUT").is_ok_and(|l| l == "phone") { Layout::Phone } else { Layout::Desktop };
        let mut app = Self {
            store,
            settings,
            sessions,
            open,
            prompt: Document::new(""),
            fresh: false,
            progress: HashMap::new(),
            proxy: None,
            renaming: None,
            deleting: None,
            drawer: false,
            layout,
            layout_fixed: layout == Layout::Phone,
            draft: None,
            health: None,
            status: None,
            viewer: Viewer::new(),
            graphics: None,
            viewer_px: (0, 0),
            shown: None,
            viewing: None,
            frames: 0,
            drag: None,
            last_press: None,
            pointer: neo::Point::ZERO,
            pictures: RefCell::new(HashMap::new()),
        };
        app.show_current();
        app
    }

    /// Pins the layout, as a phone does.
    pub fn with_layout(mut self, layout: Layout) -> Self {
        self.layout = layout;
        self.layout_fixed = true;
        self
    }

    /// Puts `text` in the box the next request is written in.
    pub fn set_prompt(&mut self, text: &str) {
        self.prompt = Document::new(text);
    }

    /// Queues a message for `update`, as a widget would send it: for driving
    /// the app from a script or a test.
    pub fn post(&self, m: Msg) {
        if let Some(p) = &self.proxy {
            p.send(m);
        }
    }

    /// Whether the sessions' drawer is out (the phone layout).
    pub fn drawer_open(&self) -> bool {
        self.drawer
    }

    /// Whether a turn of the open session is waiting for the server.
    pub fn is_waiting(&self) -> bool {
        self.open_session().and_then(|s| s.waiting()).is_some()
    }

    pub fn store(&self) -> &Store {
        &self.store
    }

    pub fn sessions(&self) -> &[Session] {
        &self.sessions
    }

    pub fn open_session(&self) -> Option<&Session> {
        let id = self.open.as_ref()?;
        self.sessions.iter().find(|s| &s.id == id)
    }

    fn session_mut(&mut self, id: &str) -> Option<&mut Session> {
        self.sessions.iter_mut().find(|s| s.id == id)
    }

    fn client(&self) -> Client {
        Client::new(self.settings.server.clone())
    }

    fn save(&mut self, id: &str) {
        if let Some(s) = self.sessions.iter().find(|s| s.id == id) {
            if let Err(e) = self.store.save(s) {
                self.status = Some(format!("Cannot save the session: {e}"));
            }
        }
    }

    fn save_settings(&mut self) {
        self.settings.open = self.open.clone();
        if let Err(e) = self.store.save_settings(&self.settings) {
            self.status = Some(format!("Cannot save the settings: {e}"));
        }
    }

    fn picture(&self, session: &str, name: &str) -> Option<Image> {
        let path = self.store.image_path(session, name);
        self.pictures.borrow_mut().entry(path.clone()).or_insert_with(|| std::fs::read(&path).ok().and_then(|b| decode_png(&b))).clone()
    }

    /// Shows the open session's current picture in the viewer.
    fn show_current(&mut self) {
        let n = self.open_session().and_then(|s| s.current()).map(|t| t.n);
        self.view(n);
    }

    fn view(&mut self, n: Option<u32>) {
        self.viewing = n;
        let bytes = self.open_session().and_then(|s| {
            let t = s.turns.iter().find(|t| Some(t.n) == n)?;
            self.store.image(&s.id, t.image.as_ref()?).ok()
        });
        let shown = bytes.map_or(Shown::Nothing, Shown::Picture);
        if let Err(e) = self.viewer.show(shown) {
            self.status = Some(format!("The viewer cannot show it: {e}"));
        }
        self.frames = self.frames.max(3);
    }

    /// Takes up the turns that were waiting when the app last closed.
    fn resume(&mut self) {
        let mut stale = vec![];
        for s in &self.sessions {
            for t in &s.turns {
                if t.state == TurnState::Waiting {
                    match &t.job {
                        Some(job) if t.server == self.settings.server => self.watch(s.id.clone(), t.n, job.clone()),
                        _ => stale.push((s.id.clone(), t.n)),
                    }
                }
            }
        }
        for (id, n) in stale {
            if let Some(t) = self.session_mut(&id).and_then(|s| s.turn_mut(n)) {
                t.state = TurnState::Failed;
                t.error = Some("The app closed before the server took it.".into());
            }
            self.save(&id);
        }
    }

    /// Follows job `job` of turn `n` on a thread of its own.
    fn watch(&self, session: String, n: u32, job: String) {
        let Some(proxy) = self.proxy.clone() else { return };
        let client = self.client();
        std::thread::spawn(move || {
            let outcome = follow(&client, &job, Duration::from_millis(700), |j| proxy.send(Msg::Progress { session: session.clone(), n, job: j.clone() })).map_err(|e| e.to_string());
            proxy.send(Msg::Finished { session, n, outcome });
        });
    }

    /// Sends turn `n` of the open session to the server.
    fn submit(&mut self, session: String, n: u32) {
        let Some(s) = self.sessions.iter().find(|s| s.id == session) else { return };
        let Some(t) = s.turns.iter().find(|t| t.n == n) else { return };
        let mut request = if t.kind == Kind::Edit { JobRequest::edit(&t.prompt, &t.settings, t.seed) } else { JobRequest::generate(&t.prompt, &t.settings, t.seed) };
        // An edit starts from the picture before: by its job, where the same
        // server still has it; else the picture is sent.
        let source = t.source.and_then(|m| s.turns.iter().find(|u| u.n == m));
        let mut upload = None;
        if let Some(src) = source {
            match (&src.job, src.server == self.settings.server) {
                (Some(job), true) => request.source_job = Some(job.clone()),
                _ => upload = src.image.as_ref().and_then(|name| self.store.image(&s.id, name).ok()),
            }
        }
        let Some(proxy) = self.proxy.clone() else { return };
        let client = self.client();
        std::thread::spawn(move || {
            let sent = (|| {
                if let Some(png) = upload {
                    request.source_upload = Some(client.upload(&png)?);
                }
                client.submit(&request)
            })();
            match sent {
                Ok(job) => {
                    proxy.send(Msg::Submitted { session: session.clone(), n, job: job.id.clone() });
                    let outcome = follow(&client, &job.id, Duration::from_millis(700), |j| proxy.send(Msg::Progress { session: session.clone(), n, job: j.clone() })).map_err(|e| e.to_string());
                    proxy.send(Msg::Finished { session, n, outcome });
                }
                Err(e) => {
                    proxy.send(Msg::Finished { session, n, outcome: Err(e.to_string()) });
                }
            }
        });
    }

    fn send(&mut self) {
        let text = self.prompt.text().trim().to_owned();
        if text.is_empty() {
            return;
        }
        let Some(id) = self.open.clone() else { return };
        if self.open_session().and_then(|s| s.waiting()).is_some() {
            self.status = Some("Wait for this picture to finish, or stop it, before asking for another.".into());
            return;
        }
        let g = self.settings.generation.clone();
        let seed = if g.random_seed { random_seed() } else { g.seed };
        let server = self.settings.server.clone();
        let fresh = self.fresh;
        let Some(s) = self.session_mut(&id) else { return };
        let n = s.ask_as(&text, &g, seed, &server, fresh);
        self.prompt = Document::new("");
        self.fresh = false;
        self.status = None;
        self.progress.insert((id.clone(), n), (0.0, "sending".into()));
        self.save(&id);
        self.sort_sessions();
        self.submit(id, n);
    }

    fn sort_sessions(&mut self) {
        self.sessions.sort_by(|a, b| b.updated.cmp(&a.updated).then(b.id.cmp(&a.id)));
    }

    fn finished(&mut self, session: String, n: u32, outcome: Result<(Job, Option<Vec<u8>>), String>) {
        self.progress.remove(&(session.clone(), n));
        // A turn already stopped, or a session deleted meanwhile, takes nothing.
        let waiting = self.sessions.iter().find(|s| s.id == session).and_then(|s| s.turns.iter().find(|t| t.n == n)).is_some_and(|t| t.state == TurnState::Waiting);
        if !waiting {
            return;
        }
        let stored = match &outcome {
            Ok((_, Some(png))) => Some(self.store.put_image(&session, n, png).map_err(|e| e.to_string())),
            _ => None,
        };
        let Some(t) = self.session_mut(&session).and_then(|s| s.turn_mut(n)) else { return };
        match (outcome, stored) {
            (Ok((job, _)), Some(Ok(name))) if job.state == JobState::Done => {
                t.state = TurnState::Done;
                t.image = Some(name);
                t.job = Some(job.id);
            }
            (Ok((job, _)), Some(Err(e))) if job.state == JobState::Done => {
                t.state = TurnState::Failed;
                t.error = Some(format!("The picture was made but cannot be kept: {e}"));
            }
            (Ok((job, _)), _) if job.state == JobState::Cancelled => {
                t.state = TurnState::Cancelled;
            }
            (Ok((job, _)), _) => {
                t.state = TurnState::Failed;
                t.error = Some(job.error.unwrap_or_else(|| "The server gave no reason.".into()));
            }
            (Err(e), _) => {
                t.state = TurnState::Failed;
                t.error = Some(e);
            }
        }
        let done = t.state == TurnState::Done;
        if let Some(s) = self.session_mut(&session) {
            s.updated = genera_client::sessions::now();
        }
        self.save(&session);
        // The viewer follows the newest picture of the open session.
        if done && self.open.as_deref() == Some(session.as_str()) {
            self.view(Some(n));
        }
    }

    fn open_draft(&mut self) {
        let g = self.settings.generation.clone();
        self.draft = Some(Draft { server: self.settings.server.clone(), seed_text: g.seed.to_string(), generation: g });
        self.health = None;
    }

    fn check_server(&mut self, server: String) {
        let Some(proxy) = self.proxy.clone() else { return };
        self.health = None;
        std::thread::spawn(move || {
            proxy.send(Msg::Checked(Client::new(server).health().map_err(|e| e.to_string())));
        });
    }
}

impl App for GeneraApp {
    type Message = Msg;

    fn title(&self) -> String {
        match self.open_session() {
            Some(s) => format!("{} — Genera", s.title),
            None => "Genera".into(),
        }
    }

    fn window(&self) -> WindowSettings {
        WindowSettings { size: neo::Size::new(1280.0, 800.0), min_size: Some(neo::Size::new(380.0, 560.0)), app_id: Some("dev.genera.app".into()), ..Default::default() }
    }

    fn start(&mut self, proxy: Proxy<Msg>) {
        self.proxy = Some(proxy);
        self.resume();
    }

    fn graphics(&mut self, graphics: &Graphics) {
        self.graphics = Some(graphics.clone());
    }

    fn on_window_geometry(&self, geometry: neo::WindowGeometry) -> Option<Msg> {
        Some(Msg::Geometry(geometry.frame.w))
    }

    fn on_exit(&mut self) {
        self.save_settings();
    }

    fn step(&mut self, _now: Instant, _dt: Duration) -> bool {
        let Some(g) = &self.graphics else { return false };
        let (w, h) = self.viewer_px;
        if w == 0 || h == 0 {
            return false;
        }
        if !self.viewer.is_hosted() {
            self.viewer.host(g.device.clone(), g.queue.clone(), w, h);
            self.frames = self.frames.max(3);
        } else {
            self.viewer.resize(w, h);
        }
        if self.frames == 0 && self.drag.is_none() {
            return false;
        }
        self.frames = self.frames.saturating_sub(1);
        let Some(texture) = self.viewer.frame() else { return false };
        if self.shown.as_ref().map(|p| &p.texture) == Some(&texture) {
            // The same texture, drawn into again: the window shows the new frame.
            return true;
        }
        // The window's canvas holds colours as stored, so it is given the frame's
        // bytes and not what an sRGB view would make of them (as Mira's editor does).
        let view = texture.create_view(&neo::wgpu::TextureViewDescriptor { format: Some(texture.format().remove_srgb_suffix()), ..Default::default() });
        let image = Image::from_texture(view, texture.width(), texture.height());
        self.shown = Some(Pictured { texture, image });
        true
    }

    fn update(&mut self, m: Msg) {
        match m {
            Msg::NewSession => match self.store.create() {
                Ok(s) => {
                    self.open = Some(s.id.clone());
                    self.sessions.insert(0, s);
                    self.drawer = false;
                    self.save_settings();
                    self.show_current();
                }
                Err(e) => self.status = Some(format!("Cannot make a session: {e}")),
            },
            Msg::Select(id) => {
                self.open = Some(id);
                self.drawer = false;
                self.renaming = None;
                self.deleting = None;
                self.save_settings();
                self.show_current();
            }
            Msg::StartRename(id) => {
                let title = self.sessions.iter().find(|s| s.id == id).map(|s| s.title.clone()).unwrap_or_default();
                self.renaming = Some((id, title));
            }
            Msg::RenameText(t) => {
                if let Some((_, text)) = &mut self.renaming {
                    *text = t;
                }
            }
            Msg::ConfirmRename => {
                if let Some((id, title)) = self.renaming.take() {
                    match self.store.rename(&id, &title) {
                        Ok(renamed) => {
                            if let Some(s) = self.session_mut(&id) {
                                s.title = renamed.title;
                            }
                        }
                        Err(e) => self.status = Some(format!("Cannot rename: {e}")),
                    }
                }
            }
            Msg::CancelRename => self.renaming = None,
            Msg::AskDelete(id) => self.deleting = Some(id),
            Msg::CancelDelete => self.deleting = None,
            Msg::ConfirmDelete => {
                if let Some(id) = self.deleting.take() {
                    if let Err(e) = self.store.delete(&id) {
                        self.status = Some(format!("Cannot delete: {e}"));
                    }
                    self.sessions.retain(|s| s.id != id);
                    if self.sessions.is_empty() {
                        if let Ok(s) = self.store.create() {
                            self.sessions.push(s);
                        }
                    }
                    if self.open.as_deref() == Some(id.as_str()) {
                        self.open = self.sessions.first().map(|s| s.id.clone());
                        self.show_current();
                    }
                    self.save_settings();
                }
            }
            Msg::ToggleDrawer => self.drawer = !self.drawer,
            Msg::CloseDrawer => self.drawer = false,

            Msg::Prompt(action) => {
                self.prompt.apply(action);
            }
            Msg::Send => self.send(),
            Msg::Fresh(on) => self.fresh = on,
            Msg::Submitted { session, n, job } => {
                let turn = self.session_mut(&session).and_then(|s| s.turn_mut(n));
                match turn {
                    Some(t) if t.state == TurnState::Waiting => {
                        t.job = Some(job);
                        self.save(&session);
                    }
                    // Stopped (or deleted) before the server took it: stop it there too.
                    _ => {
                        let client = self.client();
                        std::thread::spawn(move || {
                            let _ = client.cancel(&job);
                        });
                    }
                }
            }
            Msg::Progress { session, n, job } => {
                let stage = match job.state {
                    JobState::Queued => "waiting for the GPU".to_owned(),
                    _ => job.stage.clone(),
                };
                self.progress.insert((session, n), (job.progress, stage));
            }
            Msg::Finished { session, n, outcome } => self.finished(session, n, outcome),
            Msg::Cancel { session, n } => {
                let job = self.sessions.iter().find(|s| s.id == session).and_then(|s| s.turns.iter().find(|t| t.n == n)).and_then(|t| t.job.clone());
                match job {
                    Some(job) => {
                        let client = self.client();
                        std::thread::spawn(move || {
                            let _ = client.cancel(&job);
                        });
                        self.progress.insert((session, n), (0.0, "stopping".into()));
                    }
                    // Not taken by the server yet: nothing to stop there.
                    None => self.finished(session, n, Ok((Job { id: String::new(), state: JobState::Cancelled, progress: 0.0, stage: String::new(), kind: None, prompt: None, size: None, steps: None, cfg: None, seed: None, source_job: None, created: None, result: None, error: None }, None))),
                }
            }
            Msg::View(n) => self.view(Some(n)),

            Msg::OpenSettings => self.open_draft(),
            Msg::CloseSettings => self.draft = None,
            Msg::SaveSettings => {
                if let Some(d) = self.draft.take() {
                    self.settings.server = d.server.trim().trim_end_matches('/').to_owned();
                    self.settings.generation = d.generation;
                    self.settings.generation.seed = d.seed_text.trim().parse().unwrap_or(self.settings.generation.seed);
                    self.save_settings();
                }
            }
            Msg::DraftServer(t) => {
                if let Some(d) = &mut self.draft {
                    d.server = t;
                }
            }
            Msg::DraftSize(i) => {
                if let Some(d) = &mut self.draft {
                    d.generation.size = SIZES[i.min(SIZES.len() - 1)];
                }
            }
            Msg::DraftSteps(v) => {
                if let Some(d) = &mut self.draft {
                    d.generation.steps = v.round().max(1.0) as u32;
                }
            }
            Msg::DraftCfg(v) => {
                if let Some(d) = &mut self.draft {
                    d.generation.cfg = (v * 2.0).round() / 2.0;
                }
            }
            Msg::DraftSeed(t) => {
                if let Some(d) = &mut self.draft {
                    d.seed_text = t.chars().filter(|c| c.is_ascii_digit()).take(10).collect();
                }
            }
            Msg::DraftRandom(on) => {
                if let Some(d) = &mut self.draft {
                    d.generation.random_seed = on;
                }
            }
            Msg::CheckServer => {
                let server = self.draft.as_ref().map_or(self.settings.server.clone(), |d| d.server.clone());
                self.check_server(server);
            }
            Msg::Checked(h) => self.health = Some(h),

            Msg::ViewerResized(rect, scale) => {
                self.viewer_px = ((rect.w * scale).round().max(1.0) as u32, (rect.h * scale).round().max(1.0) as u32);
                self.frames = self.frames.max(2);
            }
            Msg::ViewerInput(e) => match e {
                ViewportEvent::Pressed(p, _) => {
                    let now = Instant::now();
                    if self.last_press.is_some_and(|t| now - t < Duration::from_millis(350)) {
                        self.viewer.set_orbit(Orbit::default());
                        self.frames = self.frames.max(2);
                    }
                    self.last_press = Some(now);
                    self.drag = Some(p);
                }
                ViewportEvent::Moved(p) => {
                    if let Some(from) = self.drag {
                        self.viewer.set_orbit(self.viewer.orbit().dragged(p.x - from.x, p.y - from.y));
                        self.drag = Some(p);
                        self.frames = self.frames.max(1);
                    }
                    self.pointer = p;
                }
                ViewportEvent::Released(..) | ViewportEvent::AllReleased | ViewportEvent::Focused(false) => {
                    self.drag = None;
                    self.frames = self.frames.max(1);
                }
                ViewportEvent::Wheel(_, delta) => {
                    self.viewer.set_orbit(self.viewer.orbit().zoomed(delta.y.signum()));
                    self.frames = self.frames.max(1);
                }
                // Two fingers: spread to come closer, by as much as they spread.
                ViewportEvent::Pinch(_, factor) if factor > 0.0 => {
                    self.viewer.set_orbit(self.viewer.orbit().zoomed(10.0 * (1.0 - 1.0 / factor)));
                    self.frames = self.frames.max(1);
                }
                _ => {}
            },
            Msg::ResetView => {
                self.viewer.set_orbit(Orbit::default());
                self.frames = self.frames.max(2);
            }
            Msg::Geometry(width) => {
                if !self.layout_fixed {
                    self.layout = if width < 760.0 { Layout::Phone } else { Layout::Desktop };
                }
            }
        }
    }

    fn view(&self) -> Element<Msg> {
        let main = match self.layout {
            Layout::Desktop => row()
                .width(Length::Fill)
                .height(Length::Fill)
                .padding([0.0, 12.0, 12.0, 0.0])
                .spacing(12.0)
                .push(container(self.sidebar()).padding([6.0, 4.0, 12.0, 12.0]).width(260.0).height(Length::Fill))
                .push(container(self.conversation()).surface(Surface::Card).width(Length::Portion(5)).height(Length::Fill))
                .push(container(self.viewer_pane()).surface(Surface::Card).width(Length::Portion(4)).height(Length::Fill))
                .into(),
            Layout::Phone => {
                let top = row()
                    .spacing(8.0)
                    .align(Align::Center)
                    .padding([8.0, 10.0])
                    .push(icon_button(icons::MENU, 40.0).kind(ButtonKind::Ghost).on_press(Msg::ToggleDrawer))
                    .push(text(self.open_session().map_or("Genera".to_owned(), |s| s.title.clone())).role(TextRole::Title).no_wrap().width(Length::Fill))
                    .push(icon_button(icons::SETTINGS, 40.0).kind(ButtonKind::Ghost).on_press(Msg::OpenSettings));
                let body = column()
                    .width(Length::Fill)
                    .height(Length::Fill)
                    .push(top)
                    .push(container(self.viewer_pane()).surface(Surface::Card).width(Length::Fill).height(Length::Portion(2)))
                    .push(container(self.conversation()).width(Length::Fill).height(Length::Portion(3)));
                // The sessions slide in from the left, over the rest.
                let sessions = container(self.sidebar()).padding([10.0, 10.0, 12.0, 12.0]).width(Length::Fill).height(Length::Fill);
                drawer(body, sessions, self.drawer, Msg::CloseDrawer).width(300.0).into()
            }
        };
        let main = if let Some((id, _)) = self.deleting.as_ref().map(|id| (id, ())) {
            let title = self.sessions.iter().find(|s| &s.id == id).map_or(String::new(), |s| s.title.clone());
            let sheet = column()
                .spacing(14.0)
                .push(text(format!("Delete “{title}”?")).role(TextRole::Title))
                .push(text("Its conversation and pictures are removed from this device. Jobs on the server stay there.").tone(Tone::Muted))
                .push(row().spacing(8.0).push(Space::fill_x()).push(button("Cancel").on_press(Msg::CancelDelete)).push(button("Delete").kind(ButtonKind::Accent).on_press(Msg::ConfirmDelete)));
            modal(main, sheet, 400.0, Msg::CancelDelete)
        } else {
            main
        };
        match &self.draft {
            Some(d) => modal(main, self.settings_sheet(d), 480.0, Msg::CloseSettings),
            None => main,
        }
    }
}

impl GeneraApp {
    fn sidebar(&self) -> Element<Msg> {
        let mut list = column().spacing(2.0).width(Length::Fill);
        for s in &self.sessions {
            let selected = self.open.as_deref() == Some(s.id.as_str());
            if let Some((id, title)) = &self.renaming {
                if id == &s.id {
                    list = list.push(
                        row()
                            .spacing(4.0)
                            .align(Align::Center)
                            .push(text_input("Name", title.clone()).on_input(Msg::RenameText).on_submit(Msg::ConfirmRename).on_cancel(Msg::CancelRename).autofocus(true).width(Length::Fill))
                            .push(icon_button(icons::CHECK, 28.0).kind(ButtonKind::Ghost).on_press(Msg::ConfirmRename)),
                    );
                    continue;
                }
            }
            let waiting = s.waiting().is_some();
            let label = column()
                .spacing(2.0)
                .width(Length::Fill)
                .push(text(s.title.clone()).role(TextRole::Strong).no_wrap())
                .push(text(if waiting { "working…".to_owned() } else { format!("{} turn{}", s.turns.len(), if s.turns.len() == 1 { "" } else { "s" }) }).role(TextRole::Caption).tone(Tone::Muted));
            let mut item = row().spacing(4.0).align(Align::Center).width(Length::Fill).push(
                Button::new(row().spacing(10.0).align(Align::Center).push(icon(if waiting { icons::LOADER } else { icons::IMAGE }).size(16.0)).push(label))
                    .kind(ButtonKind::Ghost)
                    .selected(selected)
                    .on_press(Msg::Select(s.id.clone()))
                    .width(Length::Fill)
                    .padding([8.0, 8.0])
                    .align_x(Align::Start),
            );
            if selected {
                item = item
                    .push(icon_button(icons::PENCIL, 28.0).kind(ButtonKind::Ghost).on_press(Msg::StartRename(s.id.clone())))
                    .push(icon_button(icons::TRASH_2, 28.0).kind(ButtonKind::Ghost).on_press(Msg::AskDelete(s.id.clone())));
            }
            list = list.push(item);
        }
        column()
            .spacing(8.0)
            .width(Length::Fill)
            .height(Length::Fill)
            .push(
                row()
                    .align(Align::Center)
                    .padding([6.0, 4.0])
                    .push(icon(icons::SPARKLES).size(18.0).tone(Tone::Accent))
                    .push(Space::new(8.0, 1.0))
                    .push(text("Genera").role(TextRole::Title))
                    .push(Space::fill_x())
                    .push_if(self.layout == Layout::Desktop, || icon_button(icons::SETTINGS, 30.0).kind(ButtonKind::Ghost).on_press(Msg::OpenSettings).into()),
            )
            .push(button("New session").kind(ButtonKind::Accent).on_press(Msg::NewSession).width(Length::Fill))
            .push(section("Sessions"))
            .push(scrollable(list).height(Length::Fill))
            .push(self.server_line())
            .into()
    }

    fn server_line(&self) -> Element<Msg> {
        row()
            .spacing(6.0)
            .align(Align::Center)
            .padding([4.0, 6.0])
            .push(icon(icons::SERVER).size(13.0).tone(Tone::Muted))
            .push(text(self.settings.server.clone()).role(TextRole::Caption).tone(Tone::Muted).no_wrap())
            .into()
    }

    fn turn_view(&self, s: &Session, t: &genera_client::Turn) -> Element<Msg> {
        let what = match t.kind {
            Kind::Generate => "New picture",
            Kind::Edit => "Edit",
        };
        let asked = column()
            .width(Length::Fill)
            .align(Align::End)
            .spacing(4.0)
            .push(container(text(t.prompt.clone()).width(Length::Fill)).surface(Surface::Well).padding([12.0, 9.0]).max_width(520.0))
            .push(text(format!("{what} · {} px · {} steps · cfg {} · seed {}", t.settings.size, t.settings.steps, t.settings.cfg, t.seed)).role(TextRole::Caption).tone(Tone::Faint));
        let answer: Element<Msg> = match t.state {
            TurnState::Waiting => {
                let (p, stage) = self.progress.get(&(s.id.clone(), t.n)).cloned().unwrap_or((0.0, "waiting for the server".into()));
                column()
                    .spacing(6.0)
                    .width(Length::Fill)
                    .push(row().spacing(8.0).align(Align::Center).push(icon(icons::LOADER).size(14.0).tone(Tone::Accent)).push(text(format!("{} · {:.0}%", stage, p * 100.0)).role(TextRole::Caption).tone(Tone::Muted)).push(Space::fill_x()).push(button("Stop").kind(ButtonKind::Ghost).on_press(Msg::Cancel { session: s.id.clone(), n: t.n })))
                    .push(progress_bar(p).width(Length::Fill))
                    .into()
            }
            TurnState::Done => match t.image.as_ref().and_then(|name| self.picture(&s.id, name)) {
                Some(image) => {
                    let viewing = self.viewing == Some(t.n);
                    column()
                        .spacing(4.0)
                        .push(mouse_area(picture(&image).height(Length::Fixed(260.0))).on_press({
                            let n = t.n;
                            move || Msg::View(n)
                        }))
                        .push(text(if viewing { "In the viewer".to_owned() } else { "Click to view".to_owned() }).role(TextRole::Caption).tone(if viewing { Tone::Accent } else { Tone::Faint }))
                        .into()
                }
                None => notice(Tone::Warn, "The picture's file is missing."),
            },
            TurnState::Failed => column()
                .spacing(4.0)
                .width(Length::Fill)
                .push(notice(Tone::Bad, "It failed."))
                .push(text(t.error.clone().unwrap_or_default()).role(TextRole::Caption).tone(Tone::Muted).mono().width(Length::Fill))
                .into(),
            TurnState::Cancelled => text("Stopped.").role(TextRole::Caption).tone(Tone::Muted).into(),
        };
        column().spacing(10.0).width(Length::Fill).push(asked).push(answer).into()
    }

    fn conversation(&self) -> Element<Msg> {
        let Some(s) = self.open_session() else {
            return container(text("No session").tone(Tone::Muted)).center().width(Length::Fill).height(Length::Fill).into();
        };
        let mut turns = column().spacing(22.0).width(Length::Fill).padding([16.0, 16.0]);
        if s.turns.is_empty() {
            turns = turns.push(
                column()
                    .spacing(8.0)
                    .width(Length::Fill)
                    .padding([40.0, 0.0])
                    .align(Align::Center)
                    .push(icon(icons::WAND_SPARKLES).size(28.0).tone(Tone::Accent))
                    .push(text("Describe a scene").role(TextRole::Heading))
                    .push(text("Genera makes a picture of it. Then say what to change, and each instruction edits the picture before.").tone(Tone::Muted).align(Align::Center).width(Length::Fill)),
            );
        }
        for t in &s.turns {
            turns = turns.push(self.turn_view(s, t));
        }
        let editing = s.current().is_some() && !self.fresh;
        let placeholder = if editing { "Say what to change…" } else { "Describe the scene…" };
        let mut composer = column().spacing(8.0).width(Length::Fill).padding([10.0, 12.0, 12.0, 12.0]);
        if let Some(status) = &self.status {
            composer = composer.push(notice(Tone::Warn, status.clone()));
        }
        let mode = if s.current().is_some() {
            Some(segmented(["Edit this picture", "New picture"], Some(if self.fresh { 1 } else { 0 }), |i| Msg::Fresh(i == 1)))
        } else {
            None
        };
        let mut controls = row().spacing(8.0).align(Align::Center).width(Length::Fill);
        if let Some(mode) = mode {
            controls = controls.push(mode);
        }
        controls = controls.push(Space::fill_x()).push(icon_button(icons::ARROW_UP, 34.0).kind(ButtonKind::Accent).round().on_press(Msg::Send));
        composer = composer
            .push(container(prompt(&self.prompt, Msg::Prompt).on_submit(Msg::Send).placeholder(placeholder).max_lines(6)).surface(Surface::Inset).padding([10.0, 8.0]).width(Length::Fill))
            .push(controls);
        column().width(Length::Fill).height(Length::Fill).push(scrollable(turns).follow_end(true).height(Length::Fill)).push(Divider::horizontal()).push(composer).into()
    }

    fn viewer_pane(&self) -> Element<Msg> {
        let caption = match self.viewing.and_then(|n| self.open_session().and_then(|s| s.turns.iter().find(|t| t.n == n))) {
            Some(t) => format!("Turn {}: {}", t.n, t.prompt),
            None => "Nothing made yet".to_owned(),
        };
        let header = row()
            .spacing(8.0)
            .align(Align::Center)
            .padding([10.0, 12.0])
            .push(icon(icons::BOX).size(15.0).tone(Tone::Muted))
            .push(text(caption).role(TextRole::Strong).no_wrap().width(Length::Fill))
            .push(icon_button(icons::ROTATE_CCW, 28.0).kind(ButtonKind::Ghost).on_press(Msg::ResetView));
        let shown = viewport(self.shown.as_ref().map(|p| &p.image)).on_resize(Msg::ViewerResized).on_input(Msg::ViewerInput).playing(self.drag.is_some() || self.frames > 0);
        column()
            .width(Length::Fill)
            .height(Length::Fill)
            .push(header)
            .push(container(shown).width(Length::Fill).height(Length::Fill).padding([0.0, 10.0]))
            .push(container(text(if cfg!(target_os = "android") { "Drag to turn · pinch to zoom · double-tap to face it" } else { "Drag to turn · scroll to zoom · double-click to face it" }).role(TextRole::Caption).tone(Tone::Faint)).padding([6.0, 12.0, 10.0, 12.0]))
            .into()
    }

    fn settings_sheet(&self, d: &Draft) -> Element<Msg> {
        let g = &d.generation;
        let size_index = SIZES.iter().position(|s| *s == g.size);
        let health: Element<Msg> = match &self.health {
            None => text("").into(),
            Some(Ok(h)) => notice(Tone::Good, format!("{} {}{} · {}", h.name, h.version, if h.mock { " (mock: placeholder pictures)" } else { "" }, h.kinds.iter().map(|k| k.name()).collect::<Vec<_>>().join(", "))),
            Some(Err(e)) => notice(Tone::Bad, e.clone()),
        };
        let field = |label: &str, help: &str, control: Element<Msg>| -> Element<Msg> {
            column().spacing(6.0).width(Length::Fill).push(text(label.to_owned()).role(TextRole::Strong)).push(control).push_if(!help.is_empty(), || text(help.to_owned()).role(TextRole::Caption).tone(Tone::Muted).into()).into()
        };
        column()
            .spacing(16.0)
            .width(Length::Fill)
            .push(row().align(Align::Center).push(text("Settings").role(TextRole::Title)).push(Space::fill_x()).push(icon_button(icons::X, 28.0).kind(ButtonKind::Ghost).on_press(Msg::CloseSettings)))
            .push(field(
                "Server",
                "Genera's server: http://127.0.0.1:8770 for one on this machine (or the mock), or https://<Jarvis endpoint>/<token>/api.",
                column().spacing(6.0).push(row().spacing(8.0).push(text_input("http://127.0.0.1:8770", d.server.clone()).on_input(Msg::DraftServer).width(Length::Fill)).push(button("Check").on_press(Msg::CheckServer))).push(health).into(),
            ))
            .push(Divider::horizontal())
            .push(field("Size", "Pixels on a side.", segmented(SIZES.iter().map(|s| s.to_string()), size_index, Msg::DraftSize).width(Length::Fill).into()))
            .push(field(&format!("Steps: {}", g.steps), "More is slower and finer.", slider(4.0..=60.0, g.steps as f32, Msg::DraftSteps).step(1.0).width(Length::Fill).into()))
            .push(field(&format!("Guidance: {}", g.cfg), "How closely to follow the words; 1 turns guidance off.", slider(1.0..=10.0, g.cfg, Msg::DraftCfg).step(0.5).width(Length::Fill).into()))
            .push(field(
                "Seed",
                "The same seed and words make the same picture.",
                row().spacing(12.0).align(Align::Center).push(text_input("0", d.seed_text.clone()).on_input(Msg::DraftSeed).width(140.0)).push(checkbox("A new seed each time", g.random_seed, Msg::DraftRandom)).into(),
            ))
            .push(row().spacing(8.0).push(Space::fill_x()).push(button("Cancel").on_press(Msg::CloseSettings)).push(button("Save").kind(ButtonKind::Accent).on_press(Msg::SaveSettings)))
            .into()
    }
}

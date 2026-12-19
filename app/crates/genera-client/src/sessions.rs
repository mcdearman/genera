//! The app's sessions on disk. A session is a chain of turns: a description
//! that makes a picture, then instructions that each edit the picture before.
//!
//! ```text
//! <root>/settings.json             the app's settings (`AppSettings`)
//! <root>/sessions/<id>/session.json
//! <root>/sessions/<id>/turn-<n>.png the picture turn n made
//! ```

use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::api::{Kind, Settings};

/// How a turn stands.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TurnState {
    /// Sent, or about to be; waiting for the server.
    Waiting,
    Done,
    Failed,
    Cancelled,
}

/// One request and what came of it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Turn {
    /// Counts from 1 within its session.
    pub n: u32,
    pub kind: Kind,
    pub prompt: String,
    pub settings: Settings,
    /// The seed that was used.
    pub seed: u64,
    pub state: TurnState,
    /// The server that has it, and its job there.
    #[serde(default)]
    pub server: String,
    #[serde(default)]
    pub job: Option<String>,
    /// The picture it made, a file in the session's folder.
    #[serde(default)]
    pub image: Option<String>,
    #[serde(default)]
    pub error: Option<String>,
    /// The turn whose picture an edit started from.
    #[serde(default)]
    pub source: Option<u32>,
    /// Seconds since 1970.
    pub at: u64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Session {
    pub id: String,
    pub title: String,
    pub created: u64,
    pub updated: u64,
    pub turns: Vec<Turn>,
}

impl Session {
    /// The turn whose picture the next edit applies to: the last that made one.
    pub fn current(&self) -> Option<&Turn> {
        self.turns.iter().rev().find(|t| t.image.is_some())
    }

    /// The turn still waiting for the server, if one is.
    pub fn waiting(&self) -> Option<&Turn> {
        self.turns.iter().find(|t| t.state == TurnState::Waiting)
    }

    pub fn turn_mut(&mut self, n: u32) -> Option<&mut Turn> {
        self.turns.iter_mut().find(|t| t.n == n)
    }

    /// Adds a turn: an edit of the current picture if there is one, else a
    /// new picture. Returns its number.
    pub fn ask(&mut self, prompt: &str, settings: &Settings, seed: u64, server: &str) -> u32 {
        self.ask_as(prompt, settings, seed, server, false)
    }

    /// As [`ask`](Self::ask); with `fresh`, a new picture even when there is
    /// one to edit.
    pub fn ask_as(&mut self, prompt: &str, settings: &Settings, seed: u64, server: &str, fresh: bool) -> u32 {
        let n = self.turns.iter().map(|t| t.n).max().unwrap_or(0) + 1;
        let source = if fresh { None } else { self.current().map(|t| t.n) };
        let kind = if source.is_some() { Kind::Edit } else { Kind::Generate };
        if self.turns.is_empty() && self.title.starts_with("New session") {
            self.title = title_of(prompt);
        }
        self.turns.push(Turn {
            n,
            kind,
            prompt: prompt.to_owned(),
            settings: settings.clone(),
            seed,
            state: TurnState::Waiting,
            server: server.to_owned(),
            job: None,
            image: None,
            error: None,
            source,
            at: now(),
        });
        self.updated = now();
        n
    }
}

/// A short title from a session's first prompt.
pub fn title_of(prompt: &str) -> String {
    let words: Vec<&str> = prompt.split_whitespace().collect();
    let mut title = words.iter().take(6).copied().collect::<Vec<_>>().join(" ");
    if words.len() > 6 {
        title.push('…');
    }
    if title.is_empty() {
        "Untitled".into()
    } else {
        title
    }
}

/// Seconds since 1970.
pub fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

/// The app's settings.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AppSettings {
    /// Genera's server.
    pub server: String,
    pub generation: Settings,
    /// The session open when the app last closed.
    #[serde(default)]
    pub open: Option<String>,
}

impl Default for AppSettings {
    fn default() -> Self {
        Self { server: "http://127.0.0.1:8770".into(), generation: Settings::default(), open: None }
    }
}

/// Sessions and settings kept in a folder.
#[derive(Clone, Debug)]
pub struct Store {
    root: PathBuf,
}

impl Store {
    pub fn open(root: impl Into<PathBuf>) -> io::Result<Self> {
        let root = root.into();
        fs::create_dir_all(root.join("sessions"))?;
        Ok(Self { root })
    }

    /// Where the app keeps its things on this machine: `$GENERA_HOME`, else
    /// the user's data folder (`$XDG_DATA_HOME/genera`, `~/.local/share/genera`).
    pub fn default_root() -> PathBuf {
        if let Some(home) = std::env::var_os("GENERA_HOME") {
            return home.into();
        }
        if let Some(data) = std::env::var_os("XDG_DATA_HOME") {
            return PathBuf::from(data).join("genera");
        }
        if let Some(appdata) = std::env::var_os("APPDATA") {
            return PathBuf::from(appdata).join("genera");
        }
        let home = std::env::var_os("HOME").map(PathBuf::from).unwrap_or_else(|| PathBuf::from("."));
        if cfg!(target_os = "macos") {
            home.join("Library/Application Support/genera")
        } else {
            home.join(".local/share/genera")
        }
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    fn dir(&self, id: &str) -> PathBuf {
        self.root.join("sessions").join(id)
    }

    pub fn settings(&self) -> AppSettings {
        fs::read_to_string(self.root.join("settings.json")).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_default()
    }

    pub fn save_settings(&self, s: &AppSettings) -> io::Result<()> {
        write_atomic(&self.root.join("settings.json"), serde_json::to_string_pretty(s)?.as_bytes())
    }

    /// A new, empty session, saved.
    pub fn create(&self) -> io::Result<Session> {
        let t = now();
        let mut id = format!("s{t}");
        let mut k = 1;
        while self.dir(&id).exists() {
            k += 1;
            id = format!("s{t}-{k}");
        }
        let s = Session { id, title: "New session".into(), created: t, updated: t, turns: vec![] };
        self.save(&s)?;
        Ok(s)
    }

    pub fn save(&self, s: &Session) -> io::Result<()> {
        if !ok_id(&s.id) {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "bad session id"));
        }
        fs::create_dir_all(self.dir(&s.id))?;
        write_atomic(&self.dir(&s.id).join("session.json"), serde_json::to_string_pretty(s)?.as_bytes())
    }

    pub fn load(&self, id: &str) -> io::Result<Session> {
        if !ok_id(id) {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "bad session id"));
        }
        let text = fs::read_to_string(self.dir(id).join("session.json"))?;
        serde_json::from_str(&text).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
    }

    /// Every session, the most recently changed first. One that cannot be
    /// read is left out.
    pub fn list(&self) -> Vec<Session> {
        let mut all: Vec<Session> = fs::read_dir(self.root.join("sessions"))
            .into_iter()
            .flatten()
            .flatten()
            .filter_map(|e| e.file_name().to_str().map(str::to_owned))
            .filter_map(|id| self.load(&id).ok())
            .collect();
        all.sort_by(|a, b| b.updated.cmp(&a.updated).then(b.id.cmp(&a.id)));
        all
    }

    pub fn rename(&self, id: &str, title: &str) -> io::Result<Session> {
        let mut s = self.load(id)?;
        s.title = title.trim().to_owned();
        if s.title.is_empty() {
            s.title = "Untitled".into();
        }
        self.save(&s)?;
        Ok(s)
    }

    /// Removes a session and its pictures.
    pub fn delete(&self, id: &str) -> io::Result<()> {
        if !ok_id(id) {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "bad session id"));
        }
        fs::remove_dir_all(self.dir(id))
    }

    /// Keeps the picture turn `n` of session `id` made; returns its file name.
    pub fn put_image(&self, id: &str, n: u32, png: &[u8]) -> io::Result<String> {
        let name = format!("turn-{n}.png");
        write_atomic(&self.dir(id).join(&name), png)?;
        Ok(name)
    }

    pub fn image_path(&self, id: &str, name: &str) -> PathBuf {
        self.dir(id).join(name)
    }

    pub fn image(&self, id: &str, name: &str) -> io::Result<Vec<u8>> {
        fs::read(self.image_path(id, name))
    }
}

/// An id names a folder of ours and nothing else.
fn ok_id(id: &str) -> bool {
    !id.is_empty() && id.len() < 64 && id.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
}

/// Writes a file whole or not at all.
fn write_atomic(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let tmp = path.with_extension("tmp");
    fs::write(&tmp, bytes)?;
    fs::rename(tmp, path)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn store() -> (Store, PathBuf) {
        let dir = std::env::temp_dir().join(format!("genera-store-{}-{:?}", std::process::id(), std::thread::current().id()));
        let _ = fs::remove_dir_all(&dir);
        (Store::open(&dir).unwrap(), dir)
    }

    #[test]
    fn sessions_round_trip() {
        let (store, dir) = store();
        let mut s = store.create().unwrap();
        assert_eq!(s.title, "New session");
        let n = s.ask("a red fox sitting in fresh snow at golden hour", &Settings::default(), 7, "http://x");
        assert_eq!(n, 1);
        assert_eq!(s.title, "a red fox sitting in fresh…");
        assert_eq!(s.turns[0].kind, Kind::Generate);
        store.save(&s).unwrap();
        let back = store.load(&s.id).unwrap();
        assert_eq!(back, s);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn a_session_is_a_chain_of_edits() {
        let (store, dir) = store();
        let mut s = store.create().unwrap();
        let first = s.ask("a house", &Settings::default(), 1, "");
        // Until the first picture is made, another request is a new picture too.
        assert!(s.current().is_none());
        let name = store.put_image(&s.id, first, b"\x89PNG...").unwrap();
        let t = s.turn_mut(first).unwrap();
        t.image = Some(name.clone());
        t.state = TurnState::Done;
        let second = s.ask("make it night", &Settings::default(), 2, "");
        let t = s.turns.iter().find(|t| t.n == second).unwrap();
        assert_eq!(t.kind, Kind::Edit);
        assert_eq!(t.source, Some(first));
        assert_eq!(store.image(&s.id, &name).unwrap(), b"\x89PNG...");
        assert!(store.image_path(&s.id, &name).ends_with("turn-1.png"));
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn list_rename_delete() {
        let (store, dir) = store();
        let a = store.create().unwrap();
        let mut b = store.create().unwrap();
        assert_ne!(a.id, b.id);
        b.updated += 10;
        store.save(&b).unwrap();
        let ids: Vec<String> = store.list().into_iter().map(|s| s.id).collect();
        assert_eq!(ids, vec![b.id.clone(), a.id.clone()]);
        assert_eq!(store.rename(&a.id, "  Foxes ").unwrap().title, "Foxes");
        assert_eq!(store.load(&a.id).unwrap().title, "Foxes");
        store.delete(&a.id).unwrap();
        assert_eq!(store.list().len(), 1);
        assert!(store.load("../etc").is_err());
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn settings_default_and_persist() {
        let (store, dir) = store();
        assert_eq!(store.settings(), AppSettings::default());
        let mut s = AppSettings::default();
        s.server = "https://example.invalid/token/api".into();
        s.generation.steps = 12;
        store.save_settings(&s).unwrap();
        assert_eq!(store.settings(), s);
        let _ = fs::remove_dir_all(dir);
    }
}

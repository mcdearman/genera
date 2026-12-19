//! Genera's server API (docs/app.md): what is sent and what comes back.

use serde::{Deserialize, Serialize};

/// What a job makes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    /// A picture from a prompt.
    Generate,
    /// A picture changed by an instruction.
    Edit,
}

impl Kind {
    pub fn name(self) -> &'static str {
        match self {
            Kind::Generate => "generate",
            Kind::Edit => "edit",
        }
    }
}

/// How a picture is made: what the app's settings choose and every request carries.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Settings {
    /// Width and height in pixels, a multiple of 16 from 256 to 2048.
    pub size: u32,
    pub steps: u32,
    /// Classifier-free guidance; 1 turns it off.
    pub cfg: f32,
    pub seed: u64,
    /// A new seed for every request, rather than `seed`.
    #[serde(default)]
    pub random_seed: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self { size: 1024, steps: 30, cfg: 4.0, seed: 0, random_seed: true }
    }
}

/// A job asked of the server: `POST /v1/jobs`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct JobRequest {
    pub kind: Kind,
    /// The description, or for an edit the instruction.
    pub prompt: String,
    pub size: u32,
    pub steps: u32,
    pub cfg: f32,
    pub seed: u64,
    /// For an edit: the job whose picture it starts from, on the same server.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub source_job: Option<String>,
    /// For an edit: a picture uploaded with `POST /v1/uploads`.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub source_upload: Option<String>,
}

impl JobRequest {
    pub fn generate(prompt: impl Into<String>, s: &Settings, seed: u64) -> Self {
        Self { kind: Kind::Generate, prompt: prompt.into(), size: s.size, steps: s.steps, cfg: s.cfg, seed, source_job: None, source_upload: None }
    }

    pub fn edit(prompt: impl Into<String>, s: &Settings, seed: u64) -> Self {
        Self { kind: Kind::Edit, ..Self::generate(prompt, s, seed) }
    }
}

/// How a job stands.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum JobState {
    Queued,
    Running,
    Done,
    Failed,
    Cancelled,
}

impl JobState {
    /// It will not change again.
    pub fn is_over(self) -> bool {
        matches!(self, JobState::Done | JobState::Failed | JobState::Cancelled)
    }
}

/// A job as the server shows it: `GET /v1/jobs/{id}`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Job {
    pub id: String,
    pub state: JobState,
    /// From 0 to 1.
    #[serde(default)]
    pub progress: f32,
    /// What it is doing now, in a few words ("step 10", "VAE loaded").
    #[serde(default)]
    pub stage: String,
    #[serde(default)]
    pub kind: Option<Kind>,
    #[serde(default)]
    pub prompt: Option<String>,
    #[serde(default)]
    pub size: Option<u32>,
    #[serde(default)]
    pub steps: Option<u32>,
    #[serde(default)]
    pub cfg: Option<f32>,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub source_job: Option<String>,
    /// Seconds since 1970.
    #[serde(default)]
    pub created: Option<u64>,
    /// Where the picture is, from the server's root, once it is done.
    #[serde(default)]
    pub result: Option<String>,
    /// Why it failed: the end of its log.
    #[serde(default)]
    pub error: Option<String>,
}

/// `GET /v1/jobs`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct JobList {
    pub jobs: Vec<Job>,
}

/// `GET /v1/health`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Health {
    pub name: String,
    pub version: String,
    /// The kinds of job it takes.
    pub kinds: Vec<Kind>,
    /// It makes placeholders, not real pictures.
    #[serde(default)]
    pub mock: bool,
}

/// `POST /v1/uploads`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Upload {
    pub id: String,
}

/// What the server says went wrong: any answer that is not a 2xx.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ErrorBody {
    pub error: String,
}

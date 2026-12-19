//! A blocking client of Genera's server. The app calls it from threads of its
//! own, never from the interface's.

use std::io::Read;
use std::time::Duration;

use crate::api::{ErrorBody, Health, Job, JobList, JobRequest, Upload};

/// What went wrong talking to the server.
#[derive(Clone, Debug, PartialEq)]
pub enum Error {
    /// The server could not be reached.
    Unreachable(String),
    /// It answered with an error: the status and what it said.
    Server(u16, String),
    /// It answered with something that is not what the API says.
    Bad(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Unreachable(why) => write!(f, "cannot reach the server: {why}"),
            Error::Server(status, why) => write!(f, "the server said {status}: {why}"),
            Error::Bad(why) => write!(f, "the server's answer is not understood: {why}"),
        }
    }
}

impl std::error::Error for Error {}

/// Genera's server at `base`: `http://127.0.0.1:8770`, or behind a prefix such
/// as Jarvis Labs' `https://<endpoint>/<token>/api`.
#[derive(Clone, Debug)]
pub struct Client {
    base: String,
    agent: ureq::Agent,
}

/// The most a picture may be: 64 MiB.
const MOST: u64 = 64 << 20;

impl Client {
    pub fn new(base: impl Into<String>) -> Self {
        let agent = ureq::AgentBuilder::new().timeout_connect(Duration::from_secs(10)).timeout_read(Duration::from_secs(60)).build();
        Self { base: base.into().trim().trim_end_matches('/').to_owned(), agent }
    }

    pub fn base(&self) -> &str {
        &self.base
    }

    /// The address of `path`, which starts with a slash.
    pub fn url(&self, path: &str) -> String {
        format!("{}{}", self.base, path)
    }

    fn answer(r: Result<ureq::Response, ureq::Error>) -> Result<ureq::Response, Error> {
        match r {
            Ok(r) => Ok(r),
            Err(ureq::Error::Status(status, r)) => {
                let text = r.into_string().unwrap_or_default();
                let why = serde_json::from_str::<ErrorBody>(&text).map(|e| e.error).unwrap_or(text);
                Err(Error::Server(status, why))
            }
            Err(ureq::Error::Transport(t)) => Err(Error::Unreachable(t.to_string())),
        }
    }

    fn json<T: serde::de::DeserializeOwned>(r: ureq::Response) -> Result<T, Error> {
        let text = r.into_string().map_err(|e| Error::Bad(e.to_string()))?;
        serde_json::from_str(&text).map_err(|e| Error::Bad(format!("{e}: {}", text.chars().take(200).collect::<String>())))
    }

    pub fn health(&self) -> Result<Health, Error> {
        Self::json(Self::answer(self.agent.get(&self.url("/v1/health")).call())?)
    }

    pub fn submit(&self, request: &JobRequest) -> Result<Job, Error> {
        let body = serde_json::to_string(request).map_err(|e| Error::Bad(e.to_string()))?;
        Self::json(Self::answer(self.agent.post(&self.url("/v1/jobs")).set("Content-Type", "application/json").send_string(&body))?)
    }

    pub fn job(&self, id: &str) -> Result<Job, Error> {
        Self::json(Self::answer(self.agent.get(&self.url(&format!("/v1/jobs/{id}"))).call())?)
    }

    /// Every job the server has, newest first.
    pub fn jobs(&self) -> Result<Vec<Job>, Error> {
        Self::json::<JobList>(Self::answer(self.agent.get(&self.url("/v1/jobs")).call())?).map(|l| l.jobs)
    }

    pub fn cancel(&self, id: &str) -> Result<Job, Error> {
        Self::json(Self::answer(self.agent.delete(&self.url(&format!("/v1/jobs/{id}"))).call())?)
    }

    /// The picture a job made, as PNG bytes.
    pub fn result(&self, id: &str) -> Result<Vec<u8>, Error> {
        let r = Self::answer(self.agent.get(&self.url(&format!("/v1/jobs/{id}/result.png"))).call())?;
        let mut bytes = Vec::new();
        r.into_reader().take(MOST).read_to_end(&mut bytes).map_err(|e| Error::Unreachable(e.to_string()))?;
        if !bytes.starts_with(b"\x89PNG") {
            return Err(Error::Bad("the result is not a PNG".into()));
        }
        Ok(bytes)
    }

    /// Sends a picture for an edit to start from; returns its id.
    pub fn upload(&self, png: &[u8]) -> Result<String, Error> {
        Self::json::<Upload>(Self::answer(self.agent.post(&self.url("/v1/uploads")).set("Content-Type", "image/png").send_bytes(png))?).map(|u| u.id)
    }
}

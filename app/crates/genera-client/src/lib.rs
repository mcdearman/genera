//! Genera's server API, a client of it, and the app's sessions on disk. No
//! interface here: this is what the desktop app, the Android app and the
//! mock server share, and it is tested on its own.

pub mod api;
pub mod client;
pub mod sessions;

pub use api::{Health, Job, JobRequest, JobState, Kind, Settings};
pub use client::{Client, Error};
pub use sessions::{AppSettings, Session, Store, Turn, TurnState};

use std::time::Duration;

/// Waits for job `id` to end, asking how it stands every `every` and telling
/// `seen` each answer (`seen` returns false to stop waiting). Returns the job
/// as it ended, with its picture if it made one.
pub fn follow(client: &Client, id: &str, every: Duration, mut seen: impl FnMut(&Job) -> bool) -> Result<(Job, Option<Vec<u8>>), Error> {
    let mut misses = 0;
    loop {
        match client.job(id) {
            Ok(job) => {
                misses = 0;
                if !seen(&job) {
                    return Ok((job, None));
                }
                if job.state.is_over() {
                    let image = if job.state == JobState::Done { Some(client.result(id)?) } else { None };
                    return Ok((job, image));
                }
            }
            // A network that drops for a moment is waited out; a server that is gone is not.
            Err(Error::Unreachable(why)) => {
                misses += 1;
                if misses > 10 {
                    return Err(Error::Unreachable(why));
                }
            }
            Err(e) => return Err(e),
        }
        std::thread::sleep(every);
    }
}

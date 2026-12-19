//! A stand-in for Genera's server: the same API (docs/app.md), answered with
//! placeholder pictures, so that the app can be tried and tested on a machine
//! with no GPU and no Meadow.
//!
//! Jobs run one at a time, each taking `seconds` (3 to begin with) and moving
//! through the stages the real server reports. A generated picture is a
//! pattern in colours taken from the prompt; an edit is the picture it starts
//! from with a band in the instruction's colour across its middle, so that a
//! chain of edits can be told apart.

use std::collections::HashMap;
use std::io::{Cursor, Read};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use genera_client::api::{ErrorBody, Health, Job, JobList, JobRequest, JobState, Kind, Upload};
use tiny_http::{Header, Method, Response, Server};

struct MockJob {
    job: Job,
    request: JobRequest,
    /// When it was asked for: it starts then, or after the one before it.
    start: Instant,
    cancelled: bool,
    source: Option<Vec<u8>>,
    result: Option<Vec<u8>>,
}

#[derive(Default)]
struct State {
    jobs: Vec<MockJob>,
    uploads: HashMap<String, Vec<u8>>,
    next: u64,
}

/// A running mock server; it stops when dropped.
pub struct Mock {
    pub addr: String,
    server: Arc<Server>,
    _thread: thread::JoinHandle<()>,
}

impl Mock {
    /// The address to give the client: `http://127.0.0.1:<port>`.
    pub fn url(&self) -> String {
        format!("http://{}", self.addr)
    }
}

impl Drop for Mock {
    fn drop(&mut self) {
        self.server.unblock();
    }
}

/// Starts a mock server on `addr` (`127.0.0.1:0` for any free port) whose jobs
/// take `seconds` each.
pub fn start(addr: &str, seconds: f32) -> std::io::Result<Mock> {
    let server = Arc::new(Server::http(addr).map_err(|e| std::io::Error::other(e.to_string()))?);
    let addr = server.server_addr().to_ip().map(|a| a.to_string()).unwrap_or_else(|| addr.to_owned());
    let state = Arc::new(Mutex::new(State { next: 1, ..Default::default() }));
    let duration = Duration::from_secs_f32(seconds.max(0.05));
    let s = server.clone();
    let thread = thread::spawn(move || {
        for request in s.incoming_requests() {
            let state = state.clone();
            // Each request on its own thread, as a real server would.
            thread::spawn(move || answer(request, &state, duration));
        }
    });
    Ok(Mock { addr, server, _thread: thread })
}

fn json_response<T: serde::Serialize>(status: u16, body: &T) -> Response<Cursor<Vec<u8>>> {
    let bytes = serde_json::to_vec(body).unwrap_or_default();
    Response::from_data(bytes).with_status_code(status).with_header(Header::from_bytes("Content-Type", "application/json").unwrap())
}

fn error(status: u16, why: impl Into<String>) -> Response<Cursor<Vec<u8>>> {
    json_response(status, &ErrorBody { error: why.into() })
}

/// The stage the real server would be at, a fraction of the way through.
fn stage_at(progress: f32, steps: u32) -> String {
    if progress < 0.08 {
        "tokenizer".into()
    } else if progress < 0.15 {
        "text encoder loaded".into()
    } else if progress < 0.9 {
        format!("step {}", (((progress - 0.15) / 0.75) * steps as f32).ceil().max(1.0) as u32)
    } else {
        "VAE loaded".into()
    }
}

/// Brings every job up to now.
fn update(state: &mut State, duration: Duration) {
    let now = Instant::now();
    let mut free_at: Option<Instant> = None;
    for j in &mut state.jobs {
        if j.job.state.is_over() {
            continue;
        }
        let start = free_at.map_or(j.start, |f| f.max(j.start));
        if j.cancelled {
            j.job.state = JobState::Cancelled;
            j.job.stage = "cancelled".into();
            continue;
        }
        if now < start {
            j.job.state = JobState::Queued;
            j.job.progress = 0.0;
            j.job.stage = "queued".into();
        } else {
            let p = (now - start).as_secs_f32() / duration.as_secs_f32();
            if p >= 1.0 {
                match picture(&j.request, j.source.as_deref()) {
                    Ok(png) => {
                        j.result = Some(png);
                        j.job.state = JobState::Done;
                        j.job.progress = 1.0;
                        j.job.stage = "done".into();
                        j.job.result = Some(format!("/v1/jobs/{}/result.png", j.job.id));
                    }
                    Err(why) => {
                        j.job.state = JobState::Failed;
                        j.job.stage = "failed".into();
                        j.job.error = Some(why);
                    }
                }
            } else {
                j.job.state = JobState::Running;
                j.job.progress = p;
                j.job.stage = stage_at(p, j.request.steps);
            }
        }
        free_at = Some(start + duration);
    }
}

fn answer(mut request: tiny_http::Request, state: &Mutex<State>, duration: Duration) {
    let method = request.method().clone();
    let url = request.url().split('?').next().unwrap_or("").to_owned();
    let mut body = Vec::new();
    let _ = request.as_reader().take(64 << 20).read_to_end(&mut body);
    let parts: Vec<&str> = url.split('/').filter(|p| !p.is_empty()).collect();
    let mut state = state.lock().unwrap();
    update(&mut state, duration);
    let response = match (&method, parts.as_slice()) {
        (Method::Get, ["v1", "health"]) => json_response(200, &Health { name: "genera".into(), version: "0.1.0".into(), kinds: vec![Kind::Generate, Kind::Edit], mock: true }),
        (Method::Get, ["v1", "jobs"]) => json_response(200, &JobList { jobs: state.jobs.iter().rev().map(|j| j.job.clone()).collect() }),
        (Method::Post, ["v1", "uploads"]) => {
            if !body.starts_with(b"\x89PNG") {
                error(400, "the body is not a PNG")
            } else {
                let id = format!("u{}", state.next);
                state.next += 1;
                state.uploads.insert(id.clone(), body);
                json_response(201, &Upload { id })
            }
        }
        (Method::Post, ["v1", "jobs"]) => match serde_json::from_slice::<JobRequest>(&body) {
            Err(e) => error(400, format!("the body is not a job: {e}")),
            Ok(r) if r.prompt.trim().is_empty() => error(400, "the prompt is empty"),
            Ok(r) if r.size % 16 != 0 || !(256..=2048).contains(&r.size) => error(400, format!("size {} is not a multiple of 16 from 256 to 2048", r.size)),
            Ok(r) => {
                let source = match (&r.kind, &r.source_job, &r.source_upload) {
                    (Kind::Generate, _, _) => Ok(None),
                    (Kind::Edit, Some(job), _) => state.jobs.iter().find(|j| &j.job.id == job).and_then(|j| j.result.clone()).map(Some).ok_or(format!("job {job} has no result")),
                    (Kind::Edit, None, Some(up)) => state.uploads.get(up).cloned().map(Some).ok_or(format!("no upload {up}")),
                    (Kind::Edit, None, None) => Err("an edit needs source_job or source_upload".to_owned()),
                };
                match source {
                    Err(why) => error(400, why),
                    Ok(source) => {
                        let id = format!("m{:06}", state.next);
                        state.next += 1;
                        let job = Job {
                            id: id.clone(),
                            state: JobState::Queued,
                            progress: 0.0,
                            stage: "queued".into(),
                            kind: Some(r.kind),
                            prompt: Some(r.prompt.clone()),
                            size: Some(r.size),
                            steps: Some(r.steps),
                            cfg: Some(r.cfg),
                            seed: Some(r.seed),
                            source_job: r.source_job.clone(),
                            created: Some(genera_client::sessions::now()),
                            result: None,
                            error: None,
                        };
                        state.jobs.push(MockJob { job, request: r, start: Instant::now(), cancelled: false, source, result: None });
                        update(&mut state, duration);
                        json_response(201, &state.jobs.last().unwrap().job)
                    }
                }
            }
        },
        (Method::Get, ["v1", "jobs", id]) => match state.jobs.iter().find(|j| j.job.id == *id) {
            Some(j) => json_response(200, &j.job),
            None => error(404, format!("no job {id}")),
        },
        (Method::Delete, ["v1", "jobs", id]) => match state.jobs.iter().position(|j| j.job.id == *id) {
            Some(i) => {
                if !state.jobs[i].job.state.is_over() {
                    state.jobs[i].cancelled = true;
                }
                update(&mut state, duration);
                json_response(200, &state.jobs[i].job)
            }
            None => error(404, format!("no job {id}")),
        },
        (Method::Get, ["v1", "jobs", id, "result.png"]) => match state.jobs.iter().find(|j| j.job.id == *id).and_then(|j| j.result.clone()) {
            Some(png) => Response::from_data(png).with_header(Header::from_bytes("Content-Type", "image/png").unwrap()),
            None => error(404, format!("job {id} has no result")),
        },
        _ => error(404, format!("no such endpoint: {method} {url}")),
    };
    drop(state);
    let _ = request.respond(response);
}

/// Four colours from a text, the same each time.
fn colours(text: &str) -> [[f32; 3]; 4] {
    // FNV-1a, then a few rounds of mixing for each colour.
    let mut h: u64 = 0xcbf29ce484222325;
    for b in text.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    let mut out = [[0.0; 3]; 4];
    for c in &mut out {
        for v in c.iter_mut() {
            h ^= h >> 33;
            h = h.wrapping_mul(0xff51afd7ed558ccd);
            h ^= h >> 29;
            *v = (h & 0xff) as f32 / 255.0;
        }
    }
    out
}

/// The placeholder for a job: PNG bytes.
pub fn picture(r: &JobRequest, source: Option<&[u8]>) -> Result<Vec<u8>, String> {
    // Placeholders are kept small: the size asked for, up to 512.
    let (w, h, mut rgb) = match (r.kind, source) {
        (Kind::Edit, Some(png)) => decode(png)?,
        (Kind::Edit, None) => return Err("an edit needs a source".into()),
        (Kind::Generate, _) => {
            let size = r.size.min(512);
            let c = colours(&format!("{}#{}", r.prompt, r.seed));
            let mut rgb = Vec::with_capacity((size * size * 3) as usize);
            for y in 0..size {
                for x in 0..size {
                    let (u, v) = (x as f32 / size as f32, y as f32 / size as f32);
                    let d = ((u - 0.5).powi(2) + (v - 0.5).powi(2)).sqrt();
                    let t = 0.5 + 0.5 * (d * 28.0 + u * 3.0).sin();
                    let ring = if d < 0.3 { c[2] } else { c[3] };
                    for k in 0..3 {
                        let top = c[0][k] * (1.0 - v) + c[1][k] * v;
                        rgb.push(((top * (1.0 - 0.45 * t) + ring[k] * 0.45 * t) * 255.0) as u8);
                    }
                }
            }
            (size, size, rgb)
        }
    };
    if r.kind == Kind::Edit {
        let c = colours(&r.prompt)[0];
        for y in (h * 35 / 100)..(h * 65 / 100) {
            for x in 0..w {
                let i = ((y * w + x) * 3) as usize;
                for k in 0..3 {
                    rgb[i + k] = ((rgb[i + k] as f32 + c[k] * 255.0) / 2.0) as u8;
                }
            }
        }
    }
    encode(w, h, &rgb)
}

/// RGB bytes from a PNG.
pub fn decode(png: &[u8]) -> Result<(u32, u32, Vec<u8>), String> {
    let (w, h, rgba) = decode_rgba(png)?;
    Ok((w, h, rgba.chunks(4).flat_map(|p| [p[0], p[1], p[2]]).collect()))
}

/// RGBA bytes from a PNG of any kind.
pub fn decode_rgba(png: &[u8]) -> Result<(u32, u32, Vec<u8>), String> {
    let mut decoder = png::Decoder::new(Cursor::new(png));
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = decoder.read_info().map_err(|e| e.to_string())?;
    let mut buf = vec![0; reader.output_buffer_size()];
    let info = reader.next_frame(&mut buf).map_err(|e| e.to_string())?;
    let px = &buf[..info.buffer_size()];
    let rgba = match info.color_type {
        png::ColorType::Rgb => px.chunks(3).flat_map(|p| [p[0], p[1], p[2], 255]).collect(),
        png::ColorType::Rgba => px.to_vec(),
        png::ColorType::Grayscale => px.iter().flat_map(|&g| [g, g, g, 255]).collect(),
        png::ColorType::GrayscaleAlpha => px.chunks(2).flat_map(|p| [p[0], p[0], p[0], p[1]]).collect(),
        png::ColorType::Indexed => return Err("indexed PNG".into()),
    };
    Ok((info.width, info.height, rgba))
}

pub fn encode(w: u32, h: u32, rgb: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    {
        let mut e = png::Encoder::new(&mut out, w, h);
        e.set_color(png::ColorType::Rgb);
        e.set_depth(png::BitDepth::Eight);
        let mut writer = e.write_header().map_err(|e| e.to_string())?;
        writer.write_image_data(rgb).map_err(|e| e.to_string())?;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use genera_client::{follow, Client, Error, Settings};

    #[test]
    fn generate_then_edit_through_the_client() {
        let mock = start("127.0.0.1:0", 0.3).unwrap();
        let client = Client::new(mock.url());
        let health = client.health().unwrap();
        assert!(health.mock);
        assert_eq!(health.kinds, vec![Kind::Generate, Kind::Edit]);

        let s = Settings { size: 256, steps: 8, ..Settings::default() };
        let job = client.submit(&JobRequest::generate("a red fox", &s, 1)).unwrap();
        assert_eq!(job.prompt.as_deref(), Some("a red fox"));
        let mut seen = vec![];
        let (done, png) = follow(&client, &job.id, Duration::from_millis(50), |j| {
            seen.push(j.state);
            true
        })
        .unwrap();
        assert_eq!(done.state, JobState::Done);
        assert!(seen.contains(&JobState::Running));
        let png = png.unwrap();
        let (w, h, _) = decode(&png).unwrap();
        assert_eq!((w, h), (256, 256));

        let mut edit = JobRequest::edit("make it night", &s, 2);
        edit.source_job = Some(job.id.clone());
        let e = client.submit(&edit).unwrap();
        let (done, edited) = follow(&client, &e.id, Duration::from_millis(50), |_| true).unwrap();
        assert_eq!(done.state, JobState::Done);
        assert_ne!(edited.unwrap(), png);

        // An upload is a source too.
        let up = client.upload(&png).unwrap();
        let mut edit = JobRequest::edit("add a moon", &s, 3);
        edit.source_upload = Some(up);
        let e = client.submit(&edit).unwrap();
        assert!(matches!(e.state, JobState::Queued | JobState::Running));

        let jobs = client.jobs().unwrap();
        assert_eq!(jobs.len(), 3);
        assert_eq!(jobs[0].id, e.id);
    }

    #[test]
    fn errors_come_back_as_errors() {
        let mock = start("127.0.0.1:0", 0.2).unwrap();
        let client = Client::new(format!("{}/", mock.url()));
        let bad = JobRequest::generate("  ", &Settings::default(), 0);
        assert_eq!(client.submit(&bad), Err(Error::Server(400, "the prompt is empty".into())));
        let mut edit = JobRequest::edit("x", &Settings::default(), 0);
        edit.source_job = Some("nope".into());
        assert!(matches!(client.submit(&edit), Err(Error::Server(400, _))));
        assert!(matches!(client.job("nope"), Err(Error::Server(404, _))));
        assert!(matches!(Client::new("http://127.0.0.1:9").health(), Err(Error::Unreachable(_))));
    }

    #[test]
    fn a_job_can_be_cancelled() {
        let mock = start("127.0.0.1:0", 5.0).unwrap();
        let client = Client::new(mock.url());
        let job = client.submit(&JobRequest::generate("slow", &Settings { size: 256, ..Settings::default() }, 0)).unwrap();
        let next = client.submit(&JobRequest::generate("next", &Settings { size: 256, ..Settings::default() }, 0)).unwrap();
        assert_eq!(next.state, JobState::Queued);
        assert_eq!(client.cancel(&job.id).unwrap().state, JobState::Cancelled);
        let (done, png) = follow(&client, &job.id, Duration::from_millis(20), |_| true).unwrap();
        assert_eq!(done.state, JobState::Cancelled);
        assert!(png.is_none());
    }
}

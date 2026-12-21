# Genera's app

A desktop (and, once its toolkit can, Android) app for using Genera's
generator, written in Rust on the user's own stack: the interface is
[Neo](https://github.com/mcdearman/neo), and the viewer is drawn by
[Mira](https://github.com/mcdearman/mira)'s renderer.

- On the left, **sessions**: new, rename, delete. Each is kept on disk as JSON
  with its pictures.
- In the middle, the **conversation**. Describe a scene in the box at the
  bottom and Genera makes a picture of it; then say what to change, and each
  instruction **edits the session's current picture**, so a session is a chain
  of edits ("New picture" starts afresh inside the same session). Each turn
  shows the request, the job's progress while it runs (with Stop), and the
  picture it made.
- On the right, the **viewer**: the picture on a card in a Mira scene, turned
  with the pointer (drag to orbit, wheel to zoom, double-click to face it).
  When Genera makes meshes and scenes (roadmap stage 5) the same viewer shows
  them.
- **Settings** (the gear): the server's address, with a Check button, and the
  generation options: size, steps, guidance and seed (or a new seed each time).

On a phone or a window narrower than 760 px the layout is one column: the
viewer above the conversation, and the sessions in a drawer behind the menu
button.

![The app on a desktop, after a description and an edit, the card turned in the viewer](app/desktop.png)

Against the mock server: [a job in progress](app/generating.png),
[the settings](app/settings.png), [the phone layout](app/phone.png). The
desktop one is the real window (under Xvfb, drawn by lavapipe, driven with
xdotool); the others come from `examples/screenshot.rs`.

The app is a client. Generation runs where a GPU is, in **Genera's server**
(`idyll run . -- serve`), which this document describes below.

## Layout of the code

| Where | What |
| ----- | ---- |
| `app/Cargo.toml` | the app's own Cargo workspace |
| `app/crates/genera-client` | the API's types, a blocking client, and sessions on disk (no interface; unit-tested) |
| `app/crates/genera-mock` | `genera-mock`: the same API answered with placeholder pictures, for working without a GPU |
| `app/crates/genera-viewer` | the viewer: a Mira app hosted on the window's graphics device |
| `app/crates/genera-app` | the Neo app (`genera` binary), and `examples/screenshot.rs`, which drives it with no window |
| `app/android` | the Android library and its `cargo apk` manifest |
| `src/Server.idl` | the server: the `serve` command |
| `tools/genera_fake_job.py` | a stand-in for `generate`/`edit` that makes placeholders without a GPU |
| `tools/jarvis_serve.py` | the Jarvis instance's file server, which also passes `/api/` on to the server |

Neo and Mira are git dependencies at pinned revisions (Mira pins the same
Neo). To build against local clones instead, copy
`app/.cargo/config.toml.example` to `app/.cargo/config.toml`.

## Running it

Desktop (Linux needs the usual X11/Wayland and Vulkan libraries, with
`libxkbcommon-x11-0` on X11; Mira also links ALSA and udev, so
`libasound2-dev libudev-dev`):

```sh
cd app
cargo run -p genera-mock                   # a stand-in server on 127.0.0.1:8770, jobs take 3 s
cargo run --release -p genera-app          # the app; its default server is http://127.0.0.1:8770
```

Sessions and settings are kept in `$GENERA_HOME`, else
`$XDG_DATA_HOME/genera` or `~/.local/share/genera`
(`~/Library/Application Support/genera` on macOS, `%APPDATA%\genera` on
Windows): `settings.json`, and `sessions/<id>/session.json` with the pictures
as `sessions/<id>/turn-<n>.png`.

The real server, on a machine with a GPU and Qwen-Image's weights:

```sh
idyll run . -- serve /path/to/Qwen-Image 8770 edit=/path/to/Qwen-Image-Edit
```

The same server with no GPU, running the stand-in instead of the model (to
try the server itself):

```sh
idyll run . -- serve none 8770 edit=none runner="python3 tools/genera_fake_job.py"
```

Tests and the screenshots:

```sh
cd app
cargo test -p genera-client -p genera-mock -p genera-viewer -p genera-app
cargo run -p genera-app --example screenshot -- /tmp/shots          # against the mock
GENERA_SERVER=http://127.0.0.1:8770 cargo run -p genera-app --example screenshot -- /tmp/shots
cargo run -p genera-viewer --example view_png -- picture.png out.png 0.5 0.2   # the viewer alone
idyll test Server                                                      # the server's own tests (from the root)
```

The screenshot example renders on any graphics adapter, including lavapipe
(Mesa's software Vulkan) on a machine with no GPU.

## The server

`idyll run . -- serve <weights dir> [port] [key=value...]`

| key | default | |
| --- | ------- | - |
| `port` (or a bare number) | 8770 | |
| `host` | 127.0.0.1 | `0.0.0.0` to take connections from other machines (there is no authentication: see Jarvis below) |
| `edit` | none | Qwen-Image-Edit's weights; without it, edit jobs are refused |
| `state` | `runs/server` | where the jobs are kept |
| `runner` | `idyll run --release . --` | the command that runs `generate` and `edit` (the native build: about 35 s to start once built, where the bytecode build's `idyll run . --` takes about 80 s and runs slower; after `idyll build --release`, `target/release/native/Genera` starts at once) |

The server never touches the GPU itself. Each job runs as a command of its
own, one at a time: `<runner> generate <weights> <out.png> <prompt> size=…
steps=… cfg=… seed=…`, or `<runner> edit <edit weights> <source.png> <out.png>
<instruction> steps=… cfg=… seed=…`. Its output goes to the job's log, and its
progress is read from there (the lines `generate: …` and `edit: …` that the
commands print: loading, `step N`, decoding). So the server answers at once
while a job runs, a job that fails cannot take it down, and cancelling a job
stops its process. Jobs are folders, `state/jobs/<id>/` (`job.json`, `run.sh`,
`log.txt`, `started`, `exit`, `cancelled`, `source.png`, `result.png`), so a
restarted server still has every job and picture, and a job still running
when it restarts is followed to its end.

Each job loads the weights afresh (about 35 s for Qwen-Image on an A100) on
top of generating (about 43 s at 1024 px, 30 steps). Keeping the networks
loaded between jobs is the next step (see Known gaps).

### On Jarvis Labs

Jarvis Labs gives the instance one HTTPS endpoint, for port 6006, which the
agent's file server (`tools/jarvis_serve.py`) answers under its token. That
file server passes everything under `/<token>/api/` on to Genera's server on
the instance's port 8770, so the app reaches the server through the same
endpoint and behind the same token:

1. Start the server with a job in `jarvis/jobs.txt` (a `now` job runs at once
   beside the others), commit and push:

   ```
   serve-1 now idyll run . -- serve /home/hf/Qwen-Image 8770
   ```

   with `edit=/home/hf/Qwen-Image-Edit` once those weights are fetched. If the
   file server was started before this change, have it restarted to pick up
   the `/api/` route (the agent starts it again within a minute):
   `restart-serve-1 now pkill -f jarvis_serve.py`.
2. `tools/jarvis.sh api` prints the address to put in the app's settings:
   `https://<endpoint>/<token>/api`.

Training jobs and the server share the GPU, so a generation waits for memory
while a training run holds it; pause training, or run one or the other.

## The API

JSON over HTTP, under `/v1`, at the server's address (which may have a path
before it, as `…/<token>/api` does). Errors are a status that is not 2xx and
`{"error": "…"}`.

### `GET /v1/health`

```json
{"name": "genera", "version": "0.1.0", "kinds": ["generate", "edit"], "mock": false}
```

`kinds` lists `edit` only when the server has edit weights; `mock` is true for
the mock and for the stand-in runner.

### `POST /v1/jobs`

Asks for a picture. The body:

```json
{"kind": "generate", "prompt": "a red fox in the snow", "size": 1024, "steps": 30, "cfg": 4.0, "seed": 1}
```

or an edit, of the picture a job on this server made, or of one uploaded:

```json
{"kind": "edit", "prompt": "make it night", "source_job": "j1797712860989-3701", "steps": 30, "cfg": 4.0, "seed": 2}
{"kind": "edit", "prompt": "make it night", "source_upload": "u1797712867126-40453", "steps": 30, "cfg": 4.0, "seed": 2}
```

`size` is a multiple of 16 from 256 to 2048 (generation only: an edit keeps
its source's size). Answers `201` with the job (below), queued.

### `GET /v1/jobs/{id}`

```json
{
  "id": "j1797712952241-7886",
  "state": "running",
  "progress": 0.46,
  "stage": "step 25",
  "kind": "generate", "prompt": "a red fox in the snow",
  "size": 1024, "steps": 30, "cfg": 4.0, "seed": 1,
  "created": 1797712952,
  "result": null,
  "error": null
}
```

`state` is `queued`, `running`, `done`, `failed` or `cancelled`. `progress`
goes from 0 to 1: loading takes the first 15%, the steps run to 90%, decoding
the rest. `stage` is the last thing the job said. When `done`, `result` is the
picture's path (`/v1/jobs/{id}/result.png`); when `failed`, `error` holds the
end of its log. An edit also has `source_job`.

### `GET /v1/jobs`

`{"jobs": [job, …]}`, newest first.

### `GET /v1/jobs/{id}/result.png`

The picture, `image/png`. Also `source.png` (an edit's source) and `log` (the
job's output, as text).

### `DELETE /v1/jobs/{id}`

Cancels a job that is queued or running (its process is stopped); answers the
job. A job that has ended is left as it is.

### `POST /v1/uploads`

The body is a PNG (`Content-Type: image/png`, up to 32 MiB); answers `201`
`{"id": "u…"}`, to name as an edit's `source_upload`. The app uploads a
session's picture when the server it is talking to is not the one that made it.

## Android

`app/android` is the app as a library an Android activity loads
(`android_main`), with its `cargo apk` manifest (package `dev.genera.app`,
Android 8.0 / API 26 and up, the INTERNET permission), laid out for a phone
and keeping its sessions in the app's own files. It is built as Mira's games
are (Mira's docs/ANDROID.md):

```sh
# the Android SDK (platforms;android-34, build-tools;34.0.0) and NDK (r27c here),
# rustup target add aarch64-linux-android, cargo install cargo-apk
export ANDROID_HOME=<sdk> ANDROID_NDK_ROOT=<ndk>
cd app && cargo apk build -p genera-android --lib
```

**It does not build or run yet**, for two reasons upstream:

- Armature (under Neo) uses `arboard` for the clipboard, which has no Android
  backend, so Neo does not compile for Android. Everything else does:
  `genera-client` and `genera-viewer` (Mira) check for `aarch64-linux-android`
  as they are, and with `arboard` replaced by a stand-in with no clipboard (a
  `[patch.crates-io]` in a git-ignored `.cargo/config.toml`, for diagnosis
  only) the whole app compiles and `cargo apk build` makes a signed debug
  package (46 MB, `libgenera_android.so` exporting `android_main`).
- Neo's windows come from Armature, which makes its winit event loop with no
  Android activity, and winit cannot make one on Android without it; so even
  that package would stop as it starts.

See "What Neo and Mira lack".

## What Neo and Mira lack

Requests for upstream; nothing here works around them.

Neo / Armature:

1. **Android**: a way to run an app in an Android activity: `run` taking the
   `AndroidApp` that `android_main` is handed (winit's
   `EventLoopBuilderExtAndroid::with_android_app`), and the lifecycle around
   it (the surface going away when the app is put away, as Mira handles).
   Armature's clipboard (`arboard`) has no Android backend either: it needs
   a stand-in there, or Android's own clipboard through JNI.
2. Touch: taps and drags from a finger, and the soft keyboard shown when a
   text field takes focus (winit's `Ime` on Android).
3. A **drawer** (a side sheet that slides in from the edge over a scrim): the
   phone layout uses neo-desktop's centred `modal` for the sessions for now.
4. Driving an app from outside in the test harness: `Harness` has no way to
   send a message to the app's `update` except through the app's own `Proxy`
   (`GeneraApp::post`), and none to choose the layout a window size would.

Mira:

1. An **unlit material**, or an emissive texture: a picture on a card is lit
   and tone-mapped like anything else in the scene, so its colours shift a
   little (the viewer uses soft, even light to keep that small). Showing a
   texture as it is would make the viewer exact.
2. A neutral backdrop for a viewer (a plain colour or gradient instead of the
   sky), and an orbit camera controller (the app turns the camera itself).
3. Hosting without the audio and gamepad plugins: `DefaultPlugins` opens the
   sound device (ALSA complains on a machine without one) when a hosted
   viewer needs only rendering; a `RenderOnlyPlugins`, or a way to leave
   plugins out, would do.

## Known gaps

- The server loads the weights for every job; a worker that keeps them loaded
  (and a queue that batches) would take about 35 s off each request.
- `edit` is Genera's Qwen-Image-Edit port, which is being built; until it
  lands, edit jobs on the real server fail with the command's usage line.
  The mock and the stand-in runner make edits.
- Progress comes every 10 steps from `generate` (it prints `step 10`, `step
  20`, …).
- No authentication of the server's own: on Jarvis the token in the path is
  the guard; elsewhere it listens on 127.0.0.1 unless told otherwise.
- The app has no "start a local server" button yet; start `serve` in a
  terminal.
- 3D: the viewer's scene is ready for meshes (`Shown` grows a mesh/scene case
  and loads glTF through Mira) once Genera makes them.

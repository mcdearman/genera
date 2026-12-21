# Porting Genera from Meadow to Idyll

Meadow is being archived. Genera moves to [Idyll](https://github.com/idyll-org/Idyll)
with the same commands, files and results. Idyll compiles to Cut and runs on
Meadow's runtimes (Glade, Silo), so the runtime underneath stays the same.
What changes is the language, the standard library and the Torch binding.
MeadowTorch becomes IdyllTorch (`mcdearman/IdyllTorch`), which a separate
session ported.

The Rust app under `app/` stays in Rust. It only talks to `genera serve` over
HTTP.

## The toolchain

`idyll` is built from source with Idyll's install script
(`scripts/install.sh` in a checkout of `idyll-org/Idyll`, or piped from
curl), which builds the Rust driver. Programs run on Meadow's runtimes, so
`meadow` is needed too. IdyllTorch is tested with that build. The `edge`
and `nightly` releases from before 2026-12-21 ship the older compiler
written in Meadow (front/), which never finishes compiling IdyllTorch.

## How the port is laid out

- **One package, two manifests, during the move.** `Idyll.toml` sat beside
  `Meadow.toml`, and each module's `.idl` beside its `.mw` in `src/`.
  `idyll` reads only `.idl` files and `meadow` only `.mw` files, so both built
  from one checkout, and every command kept working, through Meadow, until
  its Idyll version existed.
- **A module moved whole, with its tests**: every `@test` that `src/X.mw` had
  (same names, same cases, same fixtures).
- **The end state, now reached.** Every module is in Idyll and `Main.idl` has
  every command. `Meadow.toml` and the `.mw` files are gone (git history keeps
  them), the Jarvis tools build Idyll and IdyllTorch and run jobs with
  `idyll run . --`, and the README and roadmap say Idyll.

## Translating Meadow to Idyll

| Meadow | Idyll |
| --- | --- |
| `fun f (x : T) = ...` | `f : T -> R ! effects` then `f x = ...`. Top-level signatures are written out. |
| `match e with \| p -> ...` | `case e of` with layout |
| anonymous records `{ a, b }` | `record` types declared per module (`Settings`, `Category`, `Tokenizer`, ...) |
| `[a, b]` (Vector literal) | `V.fromList #[a, b]`, or `List` where nothing needs random access |
| `#[a, b]` (array) | `#[a; b]` |
| `raise "why"` (`Std.Exn`) | `abort "why"` (`Abort`): unhandled, it prints and exits 1, as `raise` did through `main` |
| `toResult (\() -> ...)` in `main` | `handle ... with abort why k -> ...` |
| `run "sh" [...]`, `readBytes`, `writeBytes`, `metadata`, `P.currentDir` | `Sys`: a stopgap over libc through `Std.Ffi` (see below) |
| recursion on `Int` with no visible bound | `! Div`, or `@terminating` where it plainly ends |
| `+.` style float operators | plain `+`, through the `Add Float` instance |

Grades are left to inference except where a signature needs one.

## What Idyll does not have yet

These come up in the parts that don't need Torch. Under the standing rule for
this repository, they are requested from the Idyll session. Genera keeps
only a thin stopgap, in `src/Sys.idl`, until each one lands:

| Needed | Used by | Stopgap in `Sys` |
| --- | --- | --- |
| Running a subprocess and capturing its output and status (Meadow's `run`/`spawn`) | `collect`, `captions`, safetensors headers, `serve` | `system(3)` through `Std.Ffi`, with output redirected to a temporary file |
| Reading and writing bytes (`readBytes`, `writeBytes`) | safetensors headers and labels, `serve`'s PNGs | `fopen`/`fread`/`fwrite` through `Std.Ffi` |
| File metadata (size) | `collect` checks each converted photo | `stat` through the shell (`wc -c`) |
| The current directory | `serve` | `getcwd(3)` through `Std.Ffi` |
| An HTTP server (Meadow's `Std.Http`) | `serve` | `src/Http.idl`: HTTP/1.1 over C's sockets, one request per connection; bodies go to and from files in C, never through Idyll's arrays |
| Copying bytes through arrays in linear time (`arrayFromList` and `Array.map` are quadratic) | `serve`'s pictures | see `Http` above; small headers and labels still go through arrays |

## Opaque definitions

idyll 0.1.0-alpha (edge of 2026-12-20) writes each definition of a package
into the package's compiled interface fully unfolded, with every function it
calls inlined (`front/src/Compiled.mw`, `compiledOf`). When functions call
others more than once, through a few levels, that is exponential: a build
runs out of memory. Recursive definitions are exported as constants, so a
definition in the middle of a deep call chain is made one:

```
@terminating
shell : String -> String ! {Process, Fs, Time, Abort}
shell script =
  if False then shell script else
  ...
```

The self-call never runs, and `@terminating` says so. The Rust driver has
a blow-up of its own, reported upstream with the first: a recursive
function that calls a chain of functions which each call the next more than
once (a loop over a transformer's blocks calling `block`). The same guard on
the function the loop calls avoids it. Once it is fixed, the guards come out
(`grep -rn "if False then" src/`).

Two other checker costs are avoided the same way, by keeping expressions
small: a function with a large effect row handed to a higher-order function
(`L.map`, `Time.timed`) is written as plain recursion, and long list literals
and strings with many holes are built from parts.

## Order of work

### Now: no Torch needed

1. `Fields`: reading JSON configs.
2. `Categories`: the 369 categories.
3. `Unicode`: the tables (regenerated by `tools/unicode_tables.py`, which
   writes `.idl` too).
4. `Bpe`: the Qwen2 tokenizer, and the `tokens` command.
5. `Sys`: the stopgaps above.
6. `Safetensors`, the parts that are only headers and bytes (`write`,
   `writeI64`, `headerOf`, `withMetadata`, `metadataOf`). `save` and
   `writeF32`, which take tensors, join the same module once IdyllTorch is
   out, with the two Meadow tests that save tensors. A module that is part
   Torch moves the same way: its Torch-free part now, and the rest later.
7. `Collect`: the `collect` command.
8. `Server`: the whole of `serve`, on `Http`. One loop answers connections
   and looks at the jobs every quarter second, where Meadow had a thread for
   each.
9. `Main.idl`: the commands ported so far. The Torch commands stay on
   `meadow run . --` until they move.

### When IdyllTorch is on GitHub

These all use tensors. They move in dependency order, each with its tests and
the parity fixtures under `tests/fixtures/`:

1. `Nn`, `Images`, `Safetensors.save`, `Hub`
2. `Data`, `Dit`, `Flow`, `Train`: the class-conditional model and `train`,
   `sample`, `classes`
3. `Rewards`, `Grpo`, `EditTasks`: `rl`, `edit-tasks`
4. `Resample`, `QwenSchedule`, `QwenVae`, `QwenDit`, `QwenText`,
   `QwenVision`, `QwenImage`, `QwenEdit`: `generate`, `edit`
5. `Captions` (tokenizing shards), `TextEncoder`, `Latents`, `LatentDit`,
   `LatentFlow`, `TrainT2I`: the text-to-image pipeline and its commands

IdyllTorch will be at `mcdearman/IdyllTorch`. Once it is there, the
dependency becomes `Torch = { path = "../IdyllTorch" }` (or its git URL), as
MeadowTorch's is now.

### Last (done)

- `tools/jarvis.sh`, `tools/jarvis-agent.sh` and `tools/collect.sh` install
  Idyll (built from source), the Meadow runtime it runs on, and IdyllTorch's
  shim, and run jobs with `idyll run . --`. MeadowTorch is no longer
  installed.
- `serve`'s default `runner` is `idyll run . --`.
- README, ROADMAP and `docs/app.md`: Idyll in place of Meadow.
- `Meadow.toml` and every `.mw` are removed.

Both builds share one limitation: `edit` with a non-square output fails at
the final PNG, as `Images.savePng` takes square images.

## Running the tests

`idyll test` runs each test as a `meadow` process of its own, as many at
once as the machine has CPUs. With libtorch loaded each takes 2-3 GB, so on
a 16 GB machine run them two at a time, `taskset -c 0,1 idyll test`, or a
module at a time, `idyll test Rewards`. Tests that read fixtures go back to
the package root first (`Sys.fromStart`), since the driver runs them
elsewhere.

## Known differences, until upstream fixes land

- Idyll's `Std.Json` writes a float with six decimals (`4.000000`) and
  writes negative ones wrong (-0.25 as `-1.750000`), where Meadow's writes
  the shortest form (`4.0`, `-0.25`). Genera writes JSON with its own
  `Fields.render` and `Fields.renderIndented`, Meadow's format, until the fix
  lands (reported upstream), so its files are as Meadow wrote them.
- **Start-up and speed.** `idyll run . --` (the debug build, run as bytecode
  by Glade) takes about 80 s before the program starts, even with nothing to
  rebuild: about half in the driver, which lowers the package to Cut again
  on every run, and half in `meadow` loading that Cut (3.5 GB). Meadow's
  `meadow run` started in about 3 s. The release build, `idyll run --release
  . --`, compiles a native executable through Silo (about 10 minutes the
  first time on 4 cores), then takes about 35 s to start (the driver's
  lowering again) and runs at native speed: `train configs/smoke-cpu.json`
  in 2.3 s, to the same checkpoint bytes and pixels as the debug build and
  Meadow. `target/release/native/Genera` runs it with no start-up at all.
  So `serve`'s runner and the Jarvis jobs use `idyll run --release . --`. On
  tiny models the debug build ran 2-3x slower than Meadow's JIT.
- `serve` answers one request per connection (`Connection: close`) where
  Meadow's kept connections alive. Clients reconnect, as the app does.

## Checking that function is identical

- Every Meadow `@test` has an Idyll test of the same name and cases.
- The Python parity scripts under `tools/parity/` compare files that Genera
  writes, so they apply unchanged to the Idyll build.
- The Idyll and Meadow builds are run on the same inputs and their outputs
  compared byte for byte. So far:
  - `tokens` on the tokenizer fixtures: the same ids;
  - `collect` on `configs/collect-trial.json`: the same `dataset.json`,
    shards and metadata files;
  - `train` on `configs/smoke-cpu.json` (CPU, libtorch 2.16): the same loss
    and gradient norm at every logged step, all 70 checkpoint tensors
    byte-identical, and the same pixels in the sample grid (the PNGs differ
    only in ImageMagick's timestamps);
  - `edit-tasks data/trial <out> 40 5`: the same tasks (Idyll's `Std.Random`
    draws what Meadow's did), byte-identical tensors, and the same pixels
    in the contact sheet;
  - `generate` and `edit` on tiny random Qwen-shaped weights (the test
    fixtures' VAE and transformer, the real tokenizer), with and without
    guidance: the same pixels; `edit`'s `dump=` files byte-identical. Tests
    that need the real Qwen-Image weights skip without them, in both builds;
  - `rl` for 3 rounds from the smoke-cpu run: the same `rl.jsonl` (but the
    timings), the same `config.json`, and byte-identical checkpoint tensors.
  - `captions configs/captions-trial.json` (the real network): every meta
    file, shard, caption file and `dataset.json` byte-identical; `tokenize`
    on it with the real Qwen tokenizer: the same token files; `latents` with
    the fixture VAE: byte-identical latent files;
  - `text-model`: the same `config.json` (its weights are drawn unseeded, in
    both builds, so two runs of either differ); `text-check` on one tiny
    Qwen2: the same hidden values and top tokens;
  - `train-t2i` on a tiny config (fixture VAE, tiny Qwen2, micro-batches, 6
    steps): the same `metrics.jsonl` (but `images_per_sec`), `config.json`
    and `prompts.txt`, a byte-identical checkpoint (411 tensors, with EMA and
    AdamW's state) and the same sample pixels; resumed to step 8, the same
    again; `t2i` from it: the same pixels; `t2i-params`: the same lines.

## Status

The port is done. Every module and command is in Idyll, with every Meadow
`@test` under its Meadow name and with the same cases.

| Modules | Commands |
| --- | --- |
| Fields, Categories, Unicode, Bpe, Sys, Safetensors, Dataset, Collect, Http, Server | `collect`, `serve`, `tokens` |
| Nn, Images, Hub, Data, Dit, Flow, Train | `train`, `sample`, `classes` |
| Rewards, EditTasks, Grpo | `rl`, `edit-tasks` |
| Resample, QwenSchedule, QwenVae, QwenDit, QwenText, QwenVision, QwenImage, QwenEdit | `generate`, `edit` |
| Captions, TextEncoder, Latents, LatentDit, LatentFlow, TrainT2I | `captions`, `tokenize`, `latents`, `text-model`, `text-check`, `train-t2i`, `t2i`, `t2i-params` |

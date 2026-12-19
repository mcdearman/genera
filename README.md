# Genera

Generative models for images, and later 3D models and renderable scenes,
written in [Meadow](https://github.com/meadow-lang/meadow) on PyTorch through
[MeadowTorch](https://github.com/meadow-lang/MeadowTorch).

The first stage is a class-conditional image generator trained from scratch on
photos of everyday objects, animals, food, places and actions.
[ROADMAP.md](ROADMAP.md) covers the stages after it: text prompts, latent
models at higher resolution, editing images from instructions, and 3D.

## The model

A diffusion transformer on pixels, with the techniques today's image
generators share, at a size one GPU trains:

- **Rectified flow** (SD3, FLUX): straight paths between noise and image,
  sampled with Heun's method, with logit-normal training times.
- **x-prediction with a velocity loss** (JiT, "Back to Basics", Li & He 2025):
  the network predicts the clean image. This is what lets a plain transformer
  work directly on pixel patches with no autoencoder.
- **DiT blocks with adaLN-Zero** (Peebles & Xie): time and class modulate each
  block through a scale, shift and gate, and the gates start at zero.
- **2D rotary positions, QK-norm, SwiGLU** (FLUX, SD3, LLaMA).
- **Classifier-free guidance**: 10% of labels are dropped in training.
- **EMA weights**, warmup, gradient clipping and horizontal flips.

`src/Dit.mw` is the network, `src/Flow.mw` the objective and sampler,
`src/Train.mw` the training loop.

## Open weights: Qwen-Image

Genera also runs [Qwen-Image](https://huggingface.co/Qwen/Qwen-Image)
(Apache 2.0, ungated), a 20B text-to-image model, through its own Meadow
ports of each part. Each part matches diffusers and transformers on tiny
random-weight models (`tools/parity/`), and the whole pipeline matches
diffusers' `QwenImagePipeline` to within 1/255 from the same seed:

| file                  | what it is                                                        |
| --------------------- | ----------------------------------------------------------------- |
| `src/Bpe.mw`          | Qwen2's byte-level BPE tokenizer (`src/Unicode.mw`: its tables)    |
| `src/QwenText.mw`     | Qwen2.5-VL's language model as the text encoder, with the prompt template |
| `src/QwenDit.mw`      | the 20B MMDiT: 60 dual-stream blocks, 3-axis rotary positions      |
| `src/QwenVae.mw`      | the 16-channel VAE (Wan-style causal 3D convs, run on one frame)   |
| `src/QwenSchedule.mw` | the shifted flow-matching schedule, latent packing, true CFG       |
| `src/QwenImage.mw`    | the pipeline and the `generate` command                            |
| `src/Hub.mw`          | Hugging Face checkpoint layouts (sharded safetensors with an index) |

```sh
meadow run . -- generate /path/to/Qwen-Image out.png "a red fox in the snow" size=1024 steps=30 cfg=4.0 seed=1
```

On an A100-80GB in bf16, a 1024 px image takes about 43 s for 30 steps with
guidance, plus about 35 s to load the 58 GB of weights. The networks are
loaded one at a time, so they never share the GPU.

[Qwen-Image-Edit](https://huggingface.co/Qwen/Qwen-Image-Edit) (Apache 2.0,
ungated), the instruction editor built on it, runs the same way, matching
diffusers' `QwenImageEditPipeline` to within 1/255 on a tiny random model
(`tools/parity/qwen_edit_pipeline.py`). The source image goes in twice:
through Qwen2.5-VL's vision tower into the prompt, and as VAE latents after
the noise tokens.

| file                  | what it is                                                        |
| --------------------- | ----------------------------------------------------------------- |
| `src/QwenVision.mw`   | Qwen2.5-VL's vision tower (window attention, 2-D rope, merger) and image processor |
| `src/Resample.mw`     | Pillow's bicubic and Lanczos resize, to the bit                   |
| `src/QwenEdit.mw`     | the edit pipeline and the `edit` command                          |

```sh
meadow run . -- edit /path/to/Qwen-Image-Edit source.png out.png "make the sky purple" steps=50 cfg=4.0 seed=1
```

## The app

`app/` is Genera's app, in Rust on Neo and Mira: sessions on the left, a
conversation in which each instruction edits the picture before, and a viewer
drawn by Mira's renderer. It talks to Genera's server, which runs the
generator wherever the GPU is:

```sh
meadow run . -- serve /path/to/Qwen-Image 8770     # the server (or: cd app && cargo run -p genera-mock)
cd app && cargo run --release -p genera-app        # the app
```

[docs/app.md](docs/app.md) has the API, running the server on Jarvis Labs,
the Android build and what is still missing.

## The dataset

`collect` builds it from [Open Images V7](https://storage.googleapis.com/openimages/web/index.html):
nine million Flickr photos under CC BY 2.0, with labels people have verified.
`src/Categories.mw` picks 369 categories in ten groups: animals, food,
household items, objects, clothing, vehicles, places, nature, actions (running,
cooking, surfing, hugging…) and people. All of them are Open Images labels, and
the collector reports any it can't find. It takes up to
`per_class` photos of each category, balanced across categories. It
center-crops and resizes them, then writes safetensors shards of uint8 images
with their labels. Each shard keeps its image ids, so attribution can be
recovered. At the default 400 per category that is up to about 148k photos
at 128 px, about 7 GB.

The photos are by their Flickr authors under CC BY 2.0. Anything shared that
is built from the collected data needs their attribution, which Open Images'
image metadata records per image id.

## Running it

You need Meadow built from source (`scripts/install.sh` in a Meadow checkout),
a C++20 compiler, curl and ImageMagick. You also need MeadowTorch checked out
**beside this repository** as `../MeadowTorch`, with its shim built against a
libtorch:

```sh
git clone https://github.com/meadow-lang/MeadowTorch ../MeadowTorch
LIBTORCH=/path/to/libtorch ../MeadowTorch/shim/build.sh install
```

Then:

```sh
meadow test                                                     # unit tests (CPU)
meadow run . -- collect configs/collect-trial.json             # 120 photos, a few seconds
meadow run . -- train configs/smoke-cpu.json                    # a 40-step check on CPU
meadow run . -- collect configs/collect-openimages.json         # the real dataset (up to ~148k photos)
meadow run . -- train configs/dit-s-64.json                     # train, or resume a run
meadow run . -- sample runs/dit-s-64 16 dog "hot air balloon"   # images of named classes
meadow run . -- rl configs/rl-cpu.json                          # GRPO on a toy reward, from runs/learn-cpu
meadow run . -- classes data/openimages-128                     # the class names
```

A run writes `runs/<name>/metrics.jsonl`, sample grids in `samples/`, and
`checkpoint.safetensors`, which holds the weights and their EMA. Running the
same config again resumes from the checkpoint.

### On a Jarvis Labs GPU

`tools/jarvis.sh` drives a Jarvis Labs instance without SSH, because the
cloud sessions that develop Genera can only make HTTPS requests. `up` uploads
a startup script (`tools/jarvis-bootstrap.sh`, filled in with the branch and a
random token) that clones this repository from GitHub and starts
`tools/jarvis-agent.sh`. The agent installs Meadow and MeadowTorch, pulls the
branch every minute, runs the jobs listed in `jarvis/jobs.txt` that have not
run yet, and serves its logs and runs on port 6006 under the token. It needs
the API key in `JARVIS_API_KEY` or `JL_API_KEY`.

```sh
tools/jarvis.sh up A100-80GB       # create the instance with the startup script
# add jobs to jarvis/jobs.txt, commit, push: the agent picks them up
tools/jarvis.sh status             # running job, finished jobs, GPU
tools/jarvis.sh logs train-1       # the end of a job's log
tools/jarvis.sh pull dit-s-64      # metrics and sample grids
tools/jarvis.sh pause              # stop paying for the GPU
```

**Status:** not working yet. On the first attempts (2026-12-18) the startup
script never seemed to run: nothing answered on the instance's 6006 or 7860
endpoints (HTTP 502). Jarvis Labs doesn't document how startup scripts run.
The instance's own JupyterLab, whose password is shown only in the Jarvis
Labs dashboard, can show `/home/logs/bootstrap.log` and run the bootstrap by
hand. From a machine with SSH, `jl ssh <id>` does the same.

## Configs

| config                     | what                                                       |
| -------------------------- | ---------------------------------------------------------- |
| `collect-trial.json`       | 20 categories, 6 photos each, from the validation split    |
| `collect-openimages.json`  | all categories, 400 each, 128 px, from the training split  |
| `smoke-cpu.json`           | a tiny model for 40 steps on the trial data                |
| `learn-cpu.json`           | a small model for 2000 steps on the trial data             |
| `dit-s-64.json`            | DiT-S (~32M params), 64 px, patch 4: the first GPU run     |
| `dit-b-128.json`           | DiT-B (~130M params), 128 px, patch 8                      |
| `rl-cpu.json`              | Flow-GRPO on a toy reward from `learn-cpu`'s EMA, on CPU   |
| `rl-dit-s-64.json`         | the same from `dit-s-64`'s EMA, on a GPU                   |

## Layout

| file                    | what it does                                           |
| ----------------------- | ------------------------------------------------------ |
| `src/Main.mw`           | the commands                                           |
| `src/Categories.mw`     | the categories the dataset is made of                  |
| `src/Collect.mw`        | building the dataset from Open Images                  |
| `src/Data.mw`           | loading it, and drawing batches                        |
| `src/Dit.mw`            | the diffusion transformer                              |
| `src/Flow.mw`           | rectified flow: the loss and the sampler               |
| `src/Train.mw`          | training, checkpoints, sampling a run                  |
| `src/Grpo.mw`           | RL: SDE sampling with log-probabilities, GRPO update   |
| `src/Nn.mw`             | tensor helpers MeadowTorch has no single call for      |
| `src/Safetensors.mw`    | writing `.safetensors` files                           |
| `src/Images.mw`         | writing PNG grids                                      |
| `tools/jarvis.sh`       | training on Jarvis Labs                                |

## What MeadowTorch does not have yet

These have been requested upstream. Genera works around them for now, and
each workaround is marked where it is used:

- **Saving weights.** `Safetensors.mw` writes the files itself, through Meadow
  lists. That is slow for large models.
- **Setting the learning rate.** Warmup is done by scaling each AdamW update,
  which is exact. A resumed run starts the optimizer's moments afresh.
- **bf16 autocast and TF32.** Training runs in strict FP32 until then, which
  is several times slower on an A100 than it needs to be.
- **uint8 tensors and byte transfer.** Shards load as int64 for a moment.
- **`permute`, `clamp`, `silu`, RMSNorm, grad-norm clipping, in-place lerp.**
  These are composed from existing calls in `Nn.mw`.
- **Convolutions**, which the latent autoencoder needs (see the roadmap).

MeadowTorch 0.8.0 (main since 2026-12-19) has saving weights, the learning
rate, bf16 autocast, TF32, uint8 and byte transfer, the small ops and
convolutions. Training already turns on TF32 on CUDA. Moving the workarounds
above onto 0.8.0's calls comes next.

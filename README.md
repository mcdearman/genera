# Genera

Generative models for images, and later 3D models and renderable scenes,
written in [Idyll](https://github.com/idyll-org/Idyll) on PyTorch through
[IdyllTorch](https://github.com/mcdearman/IdyllTorch). (Genera was first
written in Meadow; [docs/idyll-port.md](docs/idyll-port.md) records the port.)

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

`src/Dit.idl` is the network, `src/Flow.idl` the objective and sampler,
`src/Train.idl` the training loop.

## Open weights: Qwen-Image

Genera also runs [Qwen-Image](https://huggingface.co/Qwen/Qwen-Image)
(Apache 2.0, ungated), a 20B text-to-image model, through its own Idyll
ports of each part. Each part matches diffusers and transformers on tiny
random-weight models (`tools/parity/`), and the whole pipeline matches
diffusers' `QwenImagePipeline` to within 1/255 from the same seed:

| file                  | what it is                                                        |
| --------------------- | ----------------------------------------------------------------- |
| `src/Bpe.idl`         | Qwen2's byte-level BPE tokenizer (`src/Unicode.idl`: its tables)    |
| `src/QwenText.idl`    | Qwen2.5-VL's language model as the text encoder, with the prompt template |
| `src/QwenDit.idl`     | the 20B MMDiT: 60 dual-stream blocks, 3-axis rotary positions      |
| `src/QwenVae.idl`     | the 16-channel VAE (Wan-style causal 3D convs, run on one frame)   |
| `src/QwenSchedule.idl` | the shifted flow-matching schedule, latent packing, true CFG       |
| `src/QwenImage.idl`   | the pipeline and the `generate` command                            |
| `src/Hub.idl`         | Hugging Face checkpoint layouts (sharded safetensors with an index) |

```sh
idyll run . -- generate /path/to/Qwen-Image out.png "a red fox in the snow" size=1024 steps=30 cfg=4.0 seed=1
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
| `src/QwenVision.idl`  | Qwen2.5-VL's vision tower (window attention, 2-D rope, merger) and image processor |
| `src/Resample.idl`    | Pillow's bicubic and Lanczos resize, to the bit                   |
| `src/QwenEdit.idl`    | the edit pipeline and the `edit` command                          |

```sh
idyll run . -- edit /path/to/Qwen-Image-Edit source.png out.png "make the sky purple" steps=50 cfg=4.0 seed=1
```

## The app

`app/` is Genera's app, in Rust on Neo and Mira: sessions on the left, a
conversation in which each instruction edits the picture before, and a viewer
drawn by Mira's renderer. It talks to Genera's server, which runs the
generator wherever the GPU is:

```sh
idyll run . -- serve /path/to/Qwen-Image 8770      # the server (or: cd app && cargo run -p genera-mock)
cd app && cargo run --release -p genera-app        # the app
```

[docs/app.md](docs/app.md) has the API, running the server on Jarvis Labs,
the Android build and what is still missing.

## The dataset

`collect` builds it from [Open Images V7](https://storage.googleapis.com/openimages/web/index.html):
nine million Flickr photos under CC BY 2.0, with labels people have verified.
`src/Categories.idl` picks 369 categories in ten groups: animals, food,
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

You need Idyll's driver built from source
(`cargo build --release --manifest-path idyll-driver/Cargo.toml --bin idyll`
in an [Idyll](https://github.com/idyll-org/Idyll) checkout, as its
`scripts/install.sh` does), and `meadow` on the PATH, whose runtime Idyll's
programs run on. You also need a C++20 compiler, curl and ImageMagick, and
IdyllTorch checked out **beside this repository** as `../IdyllTorch`, with its
shim built against a libtorch:

```sh
git clone https://github.com/mcdearman/IdyllTorch ../IdyllTorch
LIBTORCH=/path/to/libtorch ../IdyllTorch/shim/build.sh install
```

Then (`idyll test` runs every module's tests, each in its own process of
2-3 GB, one per core: `taskset -c 0,1 idyll test` keeps it to two):

```sh
idyll test Nn                                                   # one module's unit tests (CPU)
idyll run . -- collect configs/collect-trial.json               # 120 photos, a few seconds
idyll run . -- train configs/smoke-cpu.json                     # a 40-step check on CPU
idyll run . -- collect configs/collect-openimages.json          # the real dataset (up to ~148k photos)
idyll run . -- train configs/dit-s-64.json                      # train, or resume a run
idyll run . -- sample runs/dit-s-64 16 dog "hot air balloon"    # images of named classes
idyll run . -- rl configs/rl-cpu.json                           # GRPO on a toy reward, from runs/learn-cpu
idyll run . -- classes data/openimages-128                      # the class names
```

`idyll run . --` builds and runs the bytecode build, which takes about 80 s to
start. For long runs, `idyll run --release . --` runs a native build instead
(about 10 minutes to compile the first time, then about 35 s to start, and
faster), and `target/release/native/Genera <command>` runs that build with no
start-up at all.

A run writes `runs/<name>/metrics.jsonl`, sample grids in `samples/`, and
`checkpoint.safetensors`, which holds the weights and their EMA. Running the
same config again resumes from the checkpoint.

### On a Jarvis Labs GPU

`tools/jarvis.sh` drives a Jarvis Labs instance without SSH, because the
cloud sessions that develop Genera can only make HTTPS requests. `up` uploads
a startup script (`tools/jarvis-bootstrap.sh`, filled in with the branch and a
random token) that clones this repository from GitHub and starts
`tools/jarvis-agent.sh`. The agent installs Idyll and IdyllTorch, pulls the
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

## Text to image: LatentDit (stages 2 and 3)

The next model: a 252M-parameter **text-conditioned MMDiT on Qwen-Image's VAE
latents at 256 px**, trained from scratch on Open Images photos with
human-spoken captions, sized for about 30-35 hours of one A100-80GB.

- **Data** (`src/Captions.idl`, `tools/*.pl`): every Open Images training
  photo that [Localized Narratives](https://google.github.io/localized-narratives/)
  (CC BY 4.0) describes, 503,050 of them, all among the 1.74M the public
  bucket serves, with 506,070 narratives after light cleaning (35 words on
  average). Each photo also gets a label caption from its verified labels
  ("a photo of a dog, grass and a frisbee"), used for 20% of samples. 256 px
  center crops in uint8 shards with their ids, captions beside each shard.
- **Latents** (`src/Latents.idl`): Qwen-Image's 16-channel VAE, (16, 32, 32)
  per image in bfloat16, normalized per channel, plus the latents of the
  mirrored image: mirroring a latent is 41% (of its RMS) away from encoding the
  mirrored photo, measured on real weights, so flips are encoded. Narratives
  are tokenized as written and with left and right swapped, for the mirrors.
- **Text** (`src/TextEncoder.idl`): Qwen2.5-1.5B (Apache 2.0), frozen, run
  online in bfloat16; the states after 21 of its 28 layers, up to 128 tokens.
- **Model** (`src/LatentDit.idl`): dual-stream blocks with joint attention
  (SD3's MMDiT), patch 2 (256 image tokens), adaLN-Zero from the timestep and
  the pooled caption, 2D rope on image tokens and none on text, QK-norm,
  SwiGLU; dim 768, depth 12, 12 heads.
- **Objective** (`src/LatentFlow.idl`): rectified flow with v-prediction,
  logit-normal times with a resolution shift (1 at 256 px), 10% of captions
  dropped for guidance; Euler sampling with CFG.
- **Training** (`src/TrainT2I.idl`): bf16 autocast over fp32 weights, AdamW
  with warmup through `setLearningRate`, gradient clipping, EMA, micro-batches,
  `saveWeights` checkpoints, resume, sample grids decoded by the VAE.

```sh
idyll run . -- captions configs/collect-captions-256.json         # photos and captions
idyll run . -- tokenize data/captions-256 /home/hf/Qwen2.5-1.5B    # caption token ids
idyll run . -- latents data/captions-256 /home/hf/Qwen-Image/vae   # VAE latents (GPU)
idyll run . -- train-t2i configs/t2i-250m-256.json                 # train, or resume
idyll run . -- t2i runs/t2i-250m-256 out.png "a red fox in the snow" steps=30 cfg=4.0 seed=1
idyll run . -- t2i-params configs/t2i-250m-256.json                # the model's size
```

On a CPU, the same pipeline runs end to end on 384 validation photos at
128 px with a tiny random Qwen2 (and the real VAE, 254 MB):

```sh
idyll run . -- captions configs/captions-trial.json
idyll run . -- text-model data/tiny-qwen2        # then copy vocab.json, merges.txt and
                                                 # tokenizer_config.json of Qwen2.5 into it
mkdir -p data/qwen-image-vae && for f in config.json diffusion_pytorch_model.safetensors; do
  curl -sfL https://huggingface.co/Qwen/Qwen-Image/resolve/main/vae/$f -o data/qwen-image-vae/$f; done
idyll run . -- tokenize data/captions-trial data/tiny-qwen2
idyll run . -- latents data/captions-trial data/qwen-image-vae
idyll run . -- train-t2i configs/t2i-cpu.json    # 800 steps, about 2 minutes on 4 cores
```

### The GPU plan

Job lines for `jarvis/jobs.txt`, in order (the instance needs about 140 GB
free under /home: 100 GB of 256 px images, which can go once encoded, 33 GB
of latents; and about 40 GB of host memory, where training keeps the
latents):

```
t2i-fetch-1 now pip install -q -U huggingface_hub hf_transfer && HF_HUB_ENABLE_HF_TRANSFER=1 python -c "from huggingface_hub import snapshot_download as s; print(s('Qwen/Qwen2.5-1.5B', local_dir='/home/hf/Qwen2.5-1.5B', allow_patterns=['*.json','*.txt','*.safetensors']))" && idyll run --release . -- text-check /home/hf/Qwen2.5-1.5B "The capital of France is" && python tools/parity/qwen2_text.py /home/hf/Qwen2.5-1.5B "The capital of France is"
t2i-captions-1 sh idyll run --release . -- captions configs/collect-captions-256.json
t2i-tokenize-1 sh idyll build --release . && seq 0 7 | xargs -P 8 -I{} target/release/native/Genera tokenize data/captions-256 /home/hf/Qwen2.5-1.5B part={}/8
t2i-latents-1 sh idyll run --release . -- latents data/captions-256 /home/hf/Qwen-Image/vae batch=64 flips=1
t2i-probe-1 sh idyll run --release . -- train-t2i configs/t2i-250m-256-probe.json
t2i-mem-1 now until grep -q '"step":100,' runs/t2i-probe/metrics.jsonl 2>/dev/null; do sleep 20; done; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv; free -g
t2i-train-1 sh idyll run --release . -- train-t2i configs/t2i-250m-256.json
t2i-sample-1 sh idyll run --release . -- t2i runs/t2i-250m-256 runs/t2i-250m-256/samples/fox.png "A red fox sitting in the snow, and in the background there are trees." seed=1
```

| step | work | estimate | cost at $1.49/h |
| --- | --- | --- | --- |
| fetch | 3.1 GB of weights, a next-token check against transformers | 5 min | $0.1 |
| captions | 19 GB of metadata streamed, 503k photos downloaded and cropped | 1-3 h (CPU-bound: 52 photos/s on 4 cores here at 256 px) | $1.5-4.5 |
| tokenize | 1.5M captions, ~1 ms an image per process, 8 processes | 5 min | $0.1 |
| latents | 1M VAE encodes (with mirrors) at ~65 GFLOP each | 15-30 min | $0.5 |
| probe | 300 steps: throughput and memory, before committing | 20 min | $0.5 |
| train | 120k steps of 256 = 31M samples (~60 epochs, half of them mirrored) | 22-35 h | $33-52 |
| total | | 25-40 h | $37-60 |

The training estimate: a sample costs about 0.20 TFLOP in the transformer
(forward 68 GFLOP: 43 for the image stream's 256 tokens, 19 for ~120 padded
text tokens, 5 for attention; backward twice that) plus 0.12 TFLOP in the
text encoder, 0.32 TFLOP in all. `dit-s-64` measured 620 images/s in TF32,
55 GFLOP a sample, 34 TFLOP/s (22% of the A100's TF32 peak); at 25-40% of
the bf16 peak (larger matrices, bf16) a step runs 245-390 samples/s. The
probe's `images_per_sec` replaces this guess; set `steps` to what the budget
buys (35 h at 245/s is 120k steps).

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
| `collect-captions-256.json`| every narrated Open Images photo (503k), 256 px, captions  |
| `captions-trial.json`      | 384 validation photos with narratives, 128 px              |
| `t2i-cpu.json`             | a tiny text-to-image model on the trial captions, on CPU   |
| `t2i-250m-256.json`        | LatentDit (252M params) on 256 px latents, on an A100      |
| `t2i-250m-256-probe.json`  | the same for 300 steps: throughput and memory              |

## Layout

| file                    | what it does                                           |
| ----------------------- | ------------------------------------------------------ |
| `src/Main.idl`          | the commands                                           |
| `src/Categories.idl`    | the categories the dataset is made of                  |
| `src/Collect.idl`       | building the dataset from Open Images                  |
| `src/Data.idl`          | loading it, and drawing batches                        |
| `src/Dit.idl`           | the diffusion transformer                              |
| `src/Flow.idl`          | rectified flow: the loss and the sampler               |
| `src/Train.idl`         | training, checkpoints, sampling a run                  |
| `src/Grpo.idl`          | RL: SDE sampling with log-probabilities, GRPO update   |
| `src/Nn.idl`            | tensor helpers IdyllTorch has no single call for       |
| `src/Safetensors.idl`   | `.safetensors` files and their metadata                |
| `src/Images.idl`        | writing PNG grids                                      |
| `tools/jarvis.sh`       | training on Jarvis Labs                                |
| `src/Captions.idl`      | the caption dataset, and tokenizing it                 |
| `src/TextEncoder.idl`   | Qwen2.5-1.5B as the frozen text encoder                |
| `src/Latents.idl`       | VAE latents of the shards, and training batches        |
| `src/LatentDit.idl`     | the text-to-image MMDiT                                |
| `src/LatentFlow.idl`    | rectified flow in latent space: loss and sampler       |
| `src/TrainT2I.idl`      | text-to-image training, checkpoints, `t2i`             |

## What IdyllTorch does not have yet

Genera works around these for now, and each workaround is marked where it is
used:

- **String metadata in `saveWeights`.** `Safetensors.save` has IdyllTorch
  write the tensors, then writes the header again with the metadata in front
  of them (one copy of the file, by `tail`).
- **Linear-time lists into tensors.** `T.fromInts` copies its list in
  quadratic time, so `Nn.int64s` goes through the bytes instead.

Training keeps the dataset on the GPU as uint8 and runs the forward pass and
loss under bf16 autocast on CUDA (`"precision"` in a config's `train`:
`bf16`, `tf32` or `fp32`), with float32 weights, optimizer and EMA. The
learning rate is set on the optimizer for warmup, and checkpoints are written
from C: DiT-S's two copies of its weights in about 0.3 s, where they took two
minutes through lists.

# Building toward RL editing

The steps that lead to [rl-editing.md](rl-editing.md) (roadmap stage 6), in the
order they can be done. Each says what it needs and how it is checked.

## What exists

- **A generator of our own** (`src/Dit.idl`, `src/Flow.idl`): a 32.6M-parameter
  class-conditional flow DiT trained on 266k Open Images photos at 64 px. It is
  small and cheap (one A100 at ~620 images/s), so it is the right place to
  prove the RL machinery before spending GPU hours on a large model.
- **An open-weights generator** (`src/Qwen*.idl`): Qwen-Image, 20B, matching
  diffusers end to end, 1024 px in ~43 s on an A100. Its sibling
  Qwen-Image-Edit (Apache 2.0) is an instruction editor with the same
  transformer, which can be the supervised editing base instead of training
  one from scratch.
- **Mira** (mcdearman/mira) already runs a game with no window
  (`mira-play --headless`, `MIRA_HIDDEN=1`), imports glTF, and serves MCP
  over HTTP with `mira_screenshot` from any viewpoint. What it lacks for an
  RL loop is a batch path made for throughput: many meshes or edits, a few
  fixed cameras each, images back, with no game around them.

## 1. Supervised editing base (roadmap stage 4)

RL reinforces edits the model already makes some of the time. Two bases, the
cheap one first:

- **Qwen-Image-Edit, ported.** Its edit pipeline puts the source image in two
  places: through Qwen2.5-VL's vision tower into the text encoder's prompt (so
  the encoder needs the vision part `QwenText` leaves out), and as VAE latents
  appended to the image tokens with their own rope frame index. Checked like
  the other ports: tiny random models against diffusers' edit pipeline,
  within float32 rounding, then real weights on the GPU.
- **Genera's own editor**, later: inpainting and outpainting from masks are
  free training pairs on the photo dataset (the source image's latents as extra
  tokens, the mask as a channel). Instruction pairs come after text
  conditioning (stage 2).

## 2. The RL machinery, proven small

On Genera's own DiT, where a step costs milliseconds:

- **SDE sampling with log-probabilities** (Flow-GRPO, DanceGRPO): an SDE with
  the ODE's marginals, so each step is a Gaussian whose log-probability is a sum
  over pixels, kept per patch for later critique-level credit.
- **GRPO update**: group-relative advantages, clipped ratio, KL to the frozen
  starting model.
- **A checkable toy reward** that the current model meets only some of the
  time, so the reward curve must rise if the machinery works: for example
  "classifier-free images of class c whose mean colour is near a target", or a
  preservation task. Pass criterion: reward rises, KL stays bounded, samples
  still look like the class.

**Status (2026-12-19): built and run on CPU** (`src/Grpo.idl`, `idyll run . --
rl configs/rl-cpu.json`). The SDE is Flow-GRPO's, mapped to Genera's t (the
derivation is at the top of `Grpo.idl`; its step agrees with Flow-GRPO's code
to 4e-7), with tests for Euler at zero noise, the ODE's marginals on a
Gaussian whose velocity is exact, the log-density, advantages, the KL and the
clipping. From `learn-cpu` (1.3M parameters, 32 px) with the reward "left half
darker than right", 4 prompts x 8 and 10 SDE steps with guidance 2: the ODE
samples' reward went from -0.012 to 0.104 in 200 rounds (28% to 59% of images
meeting it), per-pixel KL steady at about 0.014, the images the same scenes
with darker left sides. Past that (300 rounds, 0.31, 91%) the scenes give way
to a dark-left, light-right layout: reward hacking that beta 0.04 does not
stop. "Bluer images" is hacked within 50 rounds at beta 0.04 and does not move
at beta 1. `configs/rl-dit-s-64.json` is the same on the GPU checkpoint.

## 3. Rewards that can be checked automatically

In Idyll (first written in Meadow), on tensors, each with tests:

- **Preservation**: change outside the edit mask (masked MSE/PSNR in pixels;
  in latents for speed).
- **Target match**: for tasks made from a known before/after, PSNR and SSIM in
  pixels; perceptual similarity from a pretrained feature network (DINOv2,
  Apache 2.0, ported like the others) once the cheap ones work.
- **Validity**: images finite and in range; for meshes (step 4), manifold and
  degenerate-face checks, done in Mira or a mesh library.
- **Synthetic tasks**: random known edits applied to dataset images (recolour a
  masked region, paste a patch from another image, shift brightness inside a
  mask), each with its exact target and mask, so every reward above has a
  ground truth.

The pixel rewards and the synthetic tasks are in `src/Rewards.idl` and
`src/EditTasks.idl` (`idyll run . -- edit-tasks <dataset dir> <out dir>
<count> [seed]`); PSNR and SSIM match scikit-image within 2e-6
(`tools/parity/rewards.py`). Perceptual similarity is still to come.

## 4. Headless render path (Mira)

For 3D and scene edits, rendering is in the inner loop. Needed from Mira:

- A batch renderer with no game: load a glTF (or a scene), render from N fixed
  cameras at a given size, write or return the images; run as one long-lived
  process that takes many requests, so start-up is paid once.
- Where it runs: on the GPU box beside training. Containers often have no
  Vulkan/graphics driver capability even with an NVIDIA GPU, so it must also
  work with Mesa's lavapipe (software Vulkan) and say which adapter it got.
- The first number to measure: renders per second at 256 px from 4 cameras,
  on lavapipe here and on the GPU instance.
- Mesh validity checks and a Chamfer distance between meshes, for the
  validity and target-match rewards.

## 5. Then

RL on the checkable rewards (stage 6, step 2 of its order of work), first on
Genera's own model with the synthetic image tasks, then on the editing base;
the vision judge and critique-level credit after that.

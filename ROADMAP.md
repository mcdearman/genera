# Roadmap

The goal is a model that generates realistic images, 3D models and renderable
scenes, and changes them based on what the user asks for. Each stage below
keeps the previous one's machinery: one flow-matching transformer, with more
kinds of tokens going into it.

## 1. Images from classes (now)

A pixel-space diffusion transformer, class-conditional, trained on up to about
148k Open Images photos across 369 categories (see README).

- [x] Dataset collector, model, objective, sampler, training loop, checkpoints
- [x] CPU smoke test: loss falls, samples, resume
- [x] First GPU run: `dit-s-64` on Jarvis Labs (266k photos, 50k steps, ~620 images/s on an A100-80GB with TF32, final loss 0.124)
- [ ] Measure: FID against held-out Open Images photos per resolution
- [x] Leaner training: uint8 data on the GPU, bf16 autocast, checkpoints from C, the learning rate set for warmup
- [ ] `dit-s-64-bf16`: the first run's recipe in bf16, to measure the speed-up
- [ ] `dit-b-128`

## Open weights (alongside the stages)

Frontier quality needs far more compute and data than a single-GPU budget
buys, so Genera also builds on open-weights models, ported to Idyll and
checked against their reference implementations:

- [x] Qwen-Image (20B, Apache 2.0) text-to-image: `generate`
- [x] Qwen-Image-Edit (Apache 2.0): instruction editing, the source image's
      latents as extra tokens (stage 4 below, without training from scratch):
      `edit`, matching diffusers on tiny models; not yet run on real weights
- [ ] LoRA fine-tuning of Qwen-Image in Idyll, within the GPU budget
- [ ] 3D from open weights: TRELLIS (MIT) image-to-3D

## 2. Images from text

- [x] Caption dataset: 503k narrated photos at 256 px, label captions (`captions`)
- [x] Text encoder: Qwen2.5-1.5B through `QwenText`, online in bf16 (`TextEncoder`)
- [x] MMDiT on latents, trainer and sampler (`LatentDit`, `train-t2i`, `t2i`); CPU proof
- [ ] Run `t2i-250m-256` on Jarvis Labs (README: the GPU plan)

Replace the class table with a text encoder, using the same conditioning path.

- Captions: Open Images' Localized Narratives (CC BY 4.0) describe about
  500k of its training photos in full sentences. Shorter captions can come from
  the labels already in each shard (`all_labels`).
- Encoder: a pretrained one loaded from safetensors, the way Cogito runs
  Pythia from Meadow (a tokenizer and forward pass written in Meadow; Genera's
  own is now `TextEncoder`, Qwen2.5 in Idyll). Its
  pooled embedding goes into adaLN, and its tokens join the image tokens in
  joint attention (MMDiT, as in SD3 and FLUX).
- Data: grow past 148k photos. The collector's `per_class` and category list
  scale it, and Open Images has 1.7M more boxed photos.

## 3. Latent space and higher resolution

- [x] Qwen-Image's VAE (ported, `QwenVae`) for latents instead of training one: `latents`
- [ ] 512 px: shift 2, from the 256 px checkpoint

Pixels at 64 to 128 px are the right start. Beyond 256 px a learned latent
space is far cheaper.

- An autoencoder with a 16-channel latent at 8x downsampling (FLUX, SD3),
  trained with reconstruction, perceptual and adversarial losses. This needs
  `conv2d`, `groupNorm` and `interpolate`, which IdyllTorch has.
- Train the transformer on latents at 256, then 512 px, with
  resolution-dependent time shift.

## 4. Editing images from instructions

In-context editing (FLUX Kontext, Qwen-Image-Edit): the source image's
tokens go into the same sequence as the image being generated, distinguished
by a position offset, with the instruction as text.

- Training pairs: inpainting and outpainting from masks (free), and
  instruction pairs generated from the model's own samples by prompt changes
  (InstructPix2Pix-style), filtered by a similarity check.
- The same mechanism takes a render as the source, which is the bridge to
  stage 5.

## 5. 3D models and scenes

Two routes, in this order:

- **Multi-view generation then reconstruction**: generate consistent views of
  an object, conditioned on camera poses given as Plücker-ray tokens. Then
  reconstruct 3D Gaussians or a mesh from the views with a feed-forward
  reconstruction model (LRM, as in Instant3D and Hunyuan3D). Training data is
  renders of CC-licensed 3D assets (Objaverse), made with a renderer driven from
  Idyll.
- **Native 3D latents**: a 3D autoencoder over sparse voxel or point latents
  (TRELLIS, Hunyuan3D-2) with the same flow transformer generating in that
  space, decoded to meshes or Gaussians for rendering.

Scenes come from composing objects in a layout the model generates, then
rendering them. Editing a scene is stage 4 applied to its renders and layout.

## 6. Reinforcement learning for editing

Once stages 4 and 5 can make edits some of the time, RL teaches the model to
make the edit the user asked for: attempts rendered in Mira, checkable rewards
first, and a vision judge whose written critiques decide which part of an edit
gets the credit. [docs/rl-editing.md](docs/rl-editing.md) has the strategy, and
[docs/rl-plan.md](docs/rl-plan.md) the steps toward it.

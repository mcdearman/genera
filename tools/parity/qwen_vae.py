"""Reference outputs for src/QwenVae.idl, from diffusers' AutoencoderKLQwenImage.

Builds a tiny Qwen-Image VAE with random weights (fixed seed, the real
config's temporal flags, norm gammas moved away from 1 so they are exercised),
saves it as a diffusers component directory, and saves fixed inputs and the
reference single-frame encode and decode outputs next to it:

  tests/fixtures/qwen_vae/vae/   config.json + diffusion_pytorch_model.safetensors
  tests/fixtures/qwen_vae/io/    io.safetensors: image, latents, noise, and
                                 enc_mean, enc_logvar, enc_sample, decoded,
                                 normalized, denormalized
  tests/fixtures/qwen_vae/real_config.json
                                 the real model's config, copied
  tests/fixtures/qwen_vae/real_shapes.json
                                 every tensor name and shape of the real
                                 config's model (built on the meta device)

Run from the repository root:
  /home/user/torchvenv/bin/python tools/parity/qwen_vae.py
"""

import json
import os

import torch
from safetensors.torch import save_file
from diffusers import AutoencoderKLQwenImage
from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
OUT = os.path.join(ROOT, "tests", "fixtures", "qwen_vae")
REAL_CONFIG = "/home/user/refs/qwen-image/vae/config.json"

torch.manual_seed(0)
real = json.load(open(REAL_CONFIG))

model = AutoencoderKLQwenImage(
    base_dim=8,
    z_dim=16,
    dim_mult=[1, 2, 2, 2],
    num_res_blocks=2,
    attn_scales=[],
    temperal_downsample=real["temperal_downsample"],
    latents_mean=real["latents_mean"],
    latents_std=real["latents_std"],
).eval()

with torch.no_grad():
    for name, p in model.named_parameters():
        if name.endswith("gamma"):
            p.copy_(1.0 + 0.3 * torch.randn_like(p))
        elif name.endswith("bias"):
            p.add_(0.05 * torch.randn_like(p))
    # Push a few of the decoder's outputs past the clamp to [-1, 1], so it is
    # exercised while most values are still compared unclamped.
    model.decoder.conv_out.weight.mul_(2.0)

model.save_pretrained(os.path.join(OUT, "vae"), safe_serialization=True)

image = torch.rand(2, 3, 32, 32) * 2 - 1
latents = torch.randn(2, 16, 4, 4)
noise = torch.randn(2, 16, 4, 4)

with torch.no_grad():
    h = model._encode(image.unsqueeze(2))  # (B, 2z, 1, h, w)
    dist = DiagonalGaussianDistribution(h)
    enc_mean = dist.mean[:, :, 0]
    enc_logvar = dist.logvar[:, :, 0]
    enc_sample = (dist.mean + dist.std * noise.unsqueeze(2))[:, :, 0]
    assert torch.equal(model.encode(image.unsqueeze(2)).latent_dist.mean[:, :, 0], enc_mean)
    decoded = model.decode(latents.unsqueeze(2)).sample[:, :, 0]

# The pipeline's latent normalization (pipeline_qwenimage.py and _img2img.py):
# encode side (z - mean) * (1 / std), decode side z / (1 / std) + mean.
mean = torch.tensor(real["latents_mean"]).view(1, 16, 1, 1)
inv_std = 1.0 / torch.tensor(real["latents_std"]).view(1, 16, 1, 1)
normalized = (enc_mean - mean) * inv_std
denormalized = latents / inv_std + mean

clipped = (decoded.abs() >= 1.0).float().mean().item()
print(f"decoded range [{decoded.min():.3f}, {decoded.max():.3f}], {clipped:.1%} at the clamp")

os.makedirs(os.path.join(OUT, "io"), exist_ok=True)
save_file(
    {
        "image": image,
        "latents": latents,
        "noise": noise,
        "enc_mean": enc_mean.contiguous(),
        "enc_logvar": enc_logvar.contiguous(),
        "enc_sample": enc_sample.contiguous(),
        "decoded": decoded.contiguous(),
        "normalized": normalized.contiguous(),
        "denormalized": denormalized.contiguous(),
    },
    os.path.join(OUT, "io", "io.safetensors"),
)

# The real model's tensor names and shapes, without allocating its weights.
with torch.device("meta"):
    full = AutoencoderKLQwenImage(**{k: v for k, v in real.items() if not k.startswith("_")})
with open(os.path.join(OUT, "real_config.json"), "w") as f:
    json.dump(real, f, indent=2)
shapes = {k: list(v.shape) for k, v in full.state_dict().items()}
with open(os.path.join(OUT, "real_shapes.json"), "w") as f:
    json.dump(shapes, f, indent=0)
print(f"{len(shapes)} tensors in the real model")

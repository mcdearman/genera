"""End-to-end check of `meadow run . -- generate` against diffusers' QwenImagePipeline.

Builds a complete, tiny Qwen-Image with random weights: the real tokenizer and
scheduler config, a 2-layer text encoder (with the real vocabulary, so real
token ids work), a 2-layer transformer and a small VAE. It saves them in the
published checkpoint's layout to <dir>, runs diffusers' pipeline on a prompt
with true CFG on the CPU in float32, and writes the image to <dir>/reference.png
and the raw values to <dir>/reference.npy. Then run Genera on the same
directory and compare:

  /home/user/torchvenv/bin/python tools/parity/qwen_pipeline.py <dir>
  meadow run . -- generate <dir> <dir>/genera.png "<prompt>" size=64 steps=4 seed=7
  /home/user/torchvenv/bin/python tools/parity/qwen_pipeline.py <dir> --compare

Both draw the starting noise from libtorch's CPU generator seeded the same
way, so the images should agree to within a level or two of 255.
"""

import json
import os
import shutil
import sys

import numpy as np
import torch
from PIL import Image
from safetensors.torch import save_file

REFS = "/home/user/refs/qwen-image"
PROMPT = "a red fox sitting in the snow, golden hour"
SIZE, STEPS, SEED, CFG = 64, 4, 7, 4.0
HIDDEN = 112


def build(out):
    from diffusers import AutoencoderKLQwenImage, FlowMatchEulerDiscreteScheduler, QwenImagePipeline, QwenImageTransformer2DModel
    from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration, Qwen2Tokenizer

    torch.manual_seed(0)
    text = dict(
        vocab_size=152064, hidden_size=HIDDEN, intermediate_size=160, num_hidden_layers=2,
        num_attention_heads=14, num_key_value_heads=2, rms_norm_eps=1e-6, rope_theta=1000000.0,
        rope_scaling={"type": "default", "rope_type": "default", "mrope_section": [2, 1, 1]},
        max_position_embeddings=2048, hidden_act="silu", tie_word_embeddings=False,
    )
    vision = dict(depth=1, hidden_size=32, intermediate_size=32, num_heads=2, out_hidden_size=HIDDEN)
    config = Qwen2_5_VLConfig(text_config=text, vision_config=vision)
    config._attn_implementation = "eager"
    encoder = Qwen2_5_VLForConditionalGeneration(config).eval()

    transformer = QwenImageTransformer2DModel(
        patch_size=2, in_channels=64, out_channels=16, num_layers=2, attention_head_dim=16,
        num_attention_heads=2, joint_attention_dim=HIDDEN, axes_dims_rope=(4, 6, 6),
    ).eval()
    real_vae = json.load(open(f"{REFS}/vae/config.json"))
    vae = AutoencoderKLQwenImage(
        base_dim=8, z_dim=16, dim_mult=[1, 2, 2, 2], num_res_blocks=1, attn_scales=[],
        temperal_downsample=real_vae["temperal_downsample"],
        latents_mean=real_vae["latents_mean"], latents_std=real_vae["latents_std"],
    ).eval()
    with torch.no_grad():
        for model in (encoder, transformer, vae):
            for name, p in model.named_parameters():
                if name.endswith("bias"):
                    p.add_(0.05 * torch.randn_like(p))
        for name, p in transformer.named_parameters():
            if "mod" in name or "norm_out" in name:
                p.copy_(0.3 * torch.randn_like(p))

    if os.path.exists(out):
        shutil.rmtree(out)
    os.makedirs(out)
    # The published layout: the language model's weights as `model.*`.
    os.makedirs(f"{out}/text_encoder")
    tensors = {}
    for name, t in encoder.state_dict().items():
        if name.startswith("model.language_model."):
            tensors["model." + name[len("model.language_model."):]] = t.contiguous().clone()
    save_file(tensors, f"{out}/text_encoder/model.safetensors")
    with open(f"{out}/text_encoder/config.json", "w") as f:
        json.dump({"model_type": "qwen2_5_vl", "text_config": dict(text, model_type="qwen2_5_vl_text")}, f, indent=2)
    transformer.save_pretrained(f"{out}/transformer", safe_serialization=True)
    vae.save_pretrained(f"{out}/vae", safe_serialization=True)
    shutil.copytree(f"{REFS}/tokenizer", f"{out}/tokenizer")
    shutil.copytree(f"{REFS}/scheduler", f"{out}/scheduler")

    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(f"{out}/scheduler")
    tokenizer = Qwen2Tokenizer.from_pretrained(f"{out}/tokenizer")
    pipe = QwenImagePipeline(scheduler=scheduler, vae=vae, text_encoder=encoder, tokenizer=tokenizer, transformer=transformer)
    with torch.no_grad():
        image = pipe(
            prompt=PROMPT, negative_prompt=" ", true_cfg_scale=CFG, height=SIZE, width=SIZE,
            num_inference_steps=STEPS, generator=torch.Generator().manual_seed(SEED), output_type="np",
        ).images[0]
    np.save(f"{out}/reference.npy", image)
    Image.fromarray((image * 255).round().astype(np.uint8)).save(f"{out}/reference.png")
    print(f"reference written to {out}; now run:")
    print(f'  meadow run . -- generate {out} {out}/genera.png "{PROMPT}" size={SIZE} steps={STEPS} seed={SEED} cfg={CFG}')


def compare(out):
    ref = np.asarray(Image.open(f"{out}/reference.png")).astype(int)
    got = np.asarray(Image.open(f"{out}/genera.png").convert("RGB")).astype(int)
    diff = np.abs(ref - got)
    print(f"shape {got.shape}, max diff {diff.max()} of 255, mean {diff.mean():.3f}, std of reference {ref.std():.1f}")
    sys.exit(0 if diff.max() <= 3 else 1)


if __name__ == "__main__":
    if "--compare" in sys.argv:
        compare(sys.argv[1])
    else:
        build(sys.argv[1])

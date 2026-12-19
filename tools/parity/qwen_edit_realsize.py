"""A random-weight Qwen-Image-Edit with the real vision tower's shape, for
reproducing real-weight mismatches on the CPU.

  /home/user/torchvenv/bin/python tools/parity/qwen_edit_realsize.py <dir> [depth]

The vision tower has Qwen2.5-VL-7B's config (width 1280, 16 heads of 80,
window 112, the real processor) but `depth` blocks (default 8, full attention
in blocks 3 and 7); the language model has the real head size (128) and mrope
sections (16, 24, 24) and vocabulary, but is 3 layers of width 512; the
transformer and VAE are tiny. Weights are random but scaled so activations
are not degenerate. Then, e.g.:

  meadow run . -- edit <dir> runs/qwen/fox.png <dir>/genera.png "Put a red knitted winter hat on the fox" steps=1 width=64 height=64 dump=<dir>/parts.safetensors dtype=bfloat16
  python tools/parity/qwen_edit_gpu_compare.py <dir> runs/qwen/fox.png "Put a red knitted winter hat on the fox" <dir>/parts.safetensors <dir> --device cpu --dtype bfloat16 --no-image --pil-processor
"""
import json
import os
import shutil
import sys

import torch
from safetensors.torch import save_file

REFS = "/home/user/refs/qwen-image-edit"


def main(out, depth):
    from diffusers import AutoencoderKLQwenImage, QwenImageTransformer2DModel
    from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration

    real = json.load(open(f"{REFS}/text_encoder/config.json"))
    vision = {k: v for k, v in real["vision_config"].items() if k not in ("torch_dtype",)}
    vision.update(depth=depth, fullatt_block_indexes=[i for i in range(depth) if i % 4 == 3], out_hidden_size=512)
    text = dict(
        vocab_size=152064, hidden_size=512, intermediate_size=1024, num_hidden_layers=3,
        num_attention_heads=4, num_key_value_heads=1, rms_norm_eps=1e-6, rope_theta=1000000.0,
        rope_scaling={"type": "default", "rope_type": "default", "mrope_section": [16, 24, 24]},
        max_position_embeddings=128000, hidden_act="silu", tie_word_embeddings=False,
    )
    ids = {k: real[k] for k in ("image_token_id", "video_token_id", "vision_start_token_id", "vision_end_token_id")}
    config = Qwen2_5_VLConfig(text_config=text, vision_config=vision, **ids)
    torch.manual_seed(0)
    encoder = Qwen2_5_VLForConditionalGeneration(config).eval()
    with torch.no_grad():
        for name, p in encoder.named_parameters():
            if "norm" in name or "ln_q" in name:
                p.copy_(1.0 + 0.2 * torch.randn_like(p))
            elif name.endswith("bias"):
                p.copy_(0.05 * torch.randn_like(p))
            elif p.ndim >= 2:
                fan_in = p[0].numel()
                p.copy_(torch.randn_like(p) * (1.5 / fan_in ** 0.5))
    transformer = QwenImageTransformer2DModel(
        patch_size=2, in_channels=64, out_channels=16, num_layers=1, attention_head_dim=16,
        num_attention_heads=2, joint_attention_dim=512, axes_dims_rope=(4, 6, 6),
    ).eval()
    real_vae = json.load(open(f"{REFS}/vae/config.json"))
    vae = AutoencoderKLQwenImage(
        base_dim=8, z_dim=16, dim_mult=[1, 2, 2, 2], num_res_blocks=1, attn_scales=[],
        temperal_downsample=real_vae["temperal_downsample"],
        latents_mean=real_vae["latents_mean"], latents_std=real_vae["latents_std"],
    ).eval()
    if os.path.exists(out):
        shutil.rmtree(out)
    os.makedirs(f"{out}/text_encoder")
    tensors = {}
    for name, t in encoder.state_dict().items():
        if name.startswith("model.language_model."):
            tensors["model." + name[len("model.language_model."):]] = t.contiguous().clone()
        elif name.startswith("model.visual."):
            tensors["visual." + name[len("model.visual."):]] = t.contiguous().clone()
        elif name == "lm_head.weight":
            tensors[name] = t.contiguous().clone()
    save_file(tensors, f"{out}/text_encoder/model.safetensors")
    with open(f"{out}/text_encoder/config.json", "w") as f:
        json.dump(
            dict(ids, architectures=["Qwen2_5_VLForConditionalGeneration"], model_type="qwen2_5_vl",
                 text_config=dict(text, model_type="qwen2_5_vl_text"), vision_config=dict(vision, model_type="qwen2_5_vl")),
            f, indent=2,
        )
    transformer.save_pretrained(f"{out}/transformer", safe_serialization=True)
    vae.save_pretrained(f"{out}/vae", safe_serialization=True)
    for d in ("processor", "tokenizer", "scheduler"):
        shutil.copytree(f"{REFS}/{d}", f"{out}/{d}")
    shutil.copy(f"{REFS}/model_index.json", f"{out}/model_index.json")
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 8)

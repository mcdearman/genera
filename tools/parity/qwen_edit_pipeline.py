"""End-to-end check of `meadow run . -- edit` against diffusers'
QwenImageEditPipeline.

Builds a complete, tiny Qwen-Image-Edit with random weights: the real
processor files (tokenizer and preprocessor config) and scheduler config, a
2-layer text encoder with a 4-block vision tower (the real vocabulary and
special token ids, so real prompts work), a 2-layer transformer and a small
VAE. It saves them in the published checkpoint's layout to <dir>, writes a
source image <dir>/source.png, runs diffusers' pipeline on it with true CFG on
the CPU in float32, and writes the result to <dir>/reference.png. Then run
Genera on the same directory and compare:

  /home/user/torchvenv/bin/python tools/parity/qwen_edit_pipeline.py <dir>
  meadow run . -- edit <dir> <dir>/source.png <dir>/genera.png "<instruction>" steps=4 seed=7 width=256 height=256 dump=<dir>/genera_parts.safetensors
  /home/user/torchvenv/bin/python tools/parity/qwen_edit_pipeline.py <dir> --compare

Two things are set up so the reference computes what the port does:

- transformers' image processor runs on its PIL backend (this venv has no
  torchvision); Genera's `Resample` is Pillow's resampler to the bit;
- the text encoder is passed `mm_token_type_ids`, which diffusers 0.43 leaves
  out, so that the image tokens get Qwen2.5-VL's 3-D rope positions as they
  did with the transformers 4.5x the model was released with. The pipeline is
  also run without it (<dir>/reference_1d.png) to show how much that changes.

The source is 1024 x 1024, the pipeline's working size for a square, so its
Lanczos resize is the identity; the processor still resizes it to 1036 x 1036
(bicubic). With `--source 600x800` (height x width) it is 600 x 800 instead,
which the pipeline first resizes to 1184 wide by 896 high (Lanczos). The output is
256 x 256 (the pipeline allows any multiple of 16).

It also writes tests/fixtures/qwen_edit/tokens.json: the processor's ids for
the template with images of a few sizes.
"""

import json
import os
import shutil
import sys

import numpy as np
import torch
from PIL import Image
from safetensors.torch import save_file

sys.path.insert(0, os.path.dirname(__file__))
from qwen_vision import processor_pil  # noqa: E402

REFS = "/home/user/refs/qwen-image-edit"
FIXTURES = os.path.join(os.path.dirname(__file__), "..", "..", "tests", "fixtures", "qwen_edit")
INSTRUCTION = "Turn the sky purple and add a small red boat"
STEPS, SEED, CFG, OUT_SIZE = 4, 7, 4.0, 256
HIDDEN = 112
IMAGE_TOKEN = 151655


def source_image(height=1024, width=1024):
    y, x = np.mgrid[0:height, 0:width].astype(np.float64)
    img = np.stack(
        [
            128 + 110 * np.sin(x / 70.0) * np.cos(y / 90.0),
            128 + 100 * np.cos((x + 2 * y) / 150.0),
            128 + 80 * np.sin((x - y) / 40.0),
        ],
        axis=-1,
    )
    img += np.random.RandomState(4).randn(*img.shape) * 6
    return np.clip(np.round(img), 0, 255).astype(np.uint8)


def with_3d_positions(encoder):
    """Pass mm_token_type_ids, as transformers 4.5x effectively did."""
    forward = encoder.forward

    def patched(*args, input_ids=None, **kwargs):
        if input_ids is not None and "mm_token_type_ids" not in kwargs:
            kwargs["mm_token_type_ids"] = (input_ids == IMAGE_TOKEN).long()
        return forward(*args, input_ids=input_ids, **kwargs)

    encoder.forward = patched
    return encoder


def build(out, source_size=(1024, 1024)):
    from diffusers import AutoencoderKLQwenImage, FlowMatchEulerDiscreteScheduler, QwenImageEditPipeline, QwenImageTransformer2DModel
    from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit import calculate_dimensions
    from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration, Qwen2Tokenizer

    torch.manual_seed(0)
    text = dict(
        vocab_size=152064, hidden_size=HIDDEN, intermediate_size=160, num_hidden_layers=2,
        num_attention_heads=14, num_key_value_heads=2, rms_norm_eps=1e-6, rope_theta=1000000.0,
        rope_scaling={"type": "default", "rope_type": "default", "mrope_section": [2, 1, 1]},
        max_position_embeddings=4096, hidden_act="silu", tie_word_embeddings=False,
    )
    vision = dict(
        depth=4, hidden_size=32, intermediate_size=48, num_heads=2, out_hidden_size=HIDDEN,
        patch_size=14, spatial_patch_size=14, temporal_patch_size=2, spatial_merge_size=2,
        window_size=112, fullatt_block_indexes=[1, 3], hidden_act="silu", in_channels=3, in_chans=3,
        tokens_per_second=2,
    )
    real = json.load(open(f"{REFS}/text_encoder/config.json"))
    ids = {k: real[k] for k in ("image_token_id", "video_token_id", "vision_start_token_id", "vision_end_token_id")}
    config = Qwen2_5_VLConfig(text_config=text, vision_config=vision, **ids)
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
        for name, p in encoder.named_parameters():
            if "visual" in name and not name.endswith("bias") and "norm" not in name and "ln_q" not in name:
                p.copy_(0.15 * torch.randn_like(p))
        for name, p in transformer.named_parameters():
            if "mod" in name or "norm_out" in name:
                p.copy_(0.3 * torch.randn_like(p))

    if os.path.exists(out):
        shutil.rmtree(out)
    os.makedirs(f"{out}/text_encoder")
    tensors = {}
    for name, t in encoder.state_dict().items():
        if name.startswith("model.language_model."):
            tensors["model." + name[len("model.language_model."):]] = t.contiguous().clone()
        elif name.startswith("model.visual."):
            tensors["visual." + name[len("model.visual."):]] = t.contiguous().clone()
    save_file(tensors, f"{out}/text_encoder/model.safetensors")
    with open(f"{out}/text_encoder/config.json", "w") as f:
        json.dump(
            dict(
                ids, model_type="qwen2_5_vl",
                text_config=dict(text, model_type="qwen2_5_vl_text"),
                vision_config=dict(vision, model_type="qwen2_5_vl"),
            ),
            f, indent=2,
        )
    transformer.save_pretrained(f"{out}/transformer", safe_serialization=True)
    vae.save_pretrained(f"{out}/vae", safe_serialization=True)
    shutil.copytree(f"{REFS}/processor", f"{out}/processor")
    shutil.copytree(f"{REFS}/scheduler", f"{out}/scheduler")
    source = Image.fromarray(source_image(*source_size))
    work_w, work_h, _ = calculate_dimensions(1024 * 1024, source.size[0] / source.size[1])
    source.save(f"{out}/source.png")

    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(f"{out}/scheduler")
    tokenizer = Qwen2Tokenizer.from_pretrained(f"{out}/processor")
    processor = processor_pil(tokenizer)
    pipe = QwenImageEditPipeline(
        scheduler=scheduler, vae=vae, text_encoder=encoder, tokenizer=tokenizer, processor=processor,
        transformer=transformer,
    )

    def run():
        with torch.no_grad():
            return pipe(
                image=source, prompt=INSTRUCTION, negative_prompt=" ", true_cfg_scale=CFG,
                height=OUT_SIZE, width=OUT_SIZE, num_inference_steps=STEPS,
                generator=torch.Generator().manual_seed(SEED), output_type="np",
            ).images[0]

    flat = run()
    with_3d_positions(encoder)
    image = run()
    # The intermediates `edit ... dump=<file>` writes, for a closer check than
    # the image (a tiny random transformer is not very sensitive to the text).
    with torch.no_grad():
        prompt_image = pipe.image_processor.resize(source, work_h, work_w)
        cond, _ = pipe.encode_prompt(image=prompt_image, prompt=INSTRUCTION, device="cpu")
        uncond, _ = pipe.encode_prompt(image=prompt_image, prompt=" ", device="cpu")
        pixels = pipe.image_processor.preprocess(prompt_image, work_h, work_w).unsqueeze(2)
        latents = pipe._encode_vae_image(pixels, generator=None)
        packed = pipe._pack_latents(latents, 1, 16, latents.shape[3], latents.shape[4])
    save_file(
        {"cond": cond.contiguous(), "uncond": uncond.contiguous(), "image_latents": packed.contiguous()},
        f"{out}/reference_parts.safetensors",
    )
    for name, img in (("reference", image), ("reference_1d", flat)):
        Image.fromarray((img * 255).round().astype(np.uint8)).save(f"{out}/{name}.png")
    levels = np.abs((image * 255).round() - (flat * 255).round())
    print(f"3-D vs 1-D image positions: max diff {levels.max():.0f} of 255, mean {levels.mean():.2f}")
    print(f"reference written to {out}; now run:")
    print(f'  meadow run . -- edit {out} {out}/source.png {out}/genera.png "{INSTRUCTION}" steps={STEPS} seed={SEED} cfg={CFG} width={OUT_SIZE} height={OUT_SIZE} dump={out}/genera_parts.safetensors')
    return tokenizer


def tokens(tokenizer):
    """The processor's ids for the edit template with images of a few sizes."""
    template = (
        "<|im_start|>system\nDescribe the key features of the input image (color, shape, size, texture, objects, "
        "background), then explain how the user's text instruction should alter or modify the image. Generate a new "
        "image that meets the user's requirements while maintaining consistency with the original input where "
        "appropriate.<|im_end|>\n<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>{}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    import diffusers.pipelines.qwenimage.pipeline_qwenimage_edit as m

    src = open(m.__file__).read()
    assert template.replace("\n", "\\n") in src and "prompt_template_encode_start_idx = 64" in src, "template changed"
    processor = processor_pil(tokenizer)
    cases = []
    for prompt, (h, w) in [
        ("Make the cat wear a tiny wizard hat", (56, 84)),
        ("把天空变成紫色，加上一只红色的小船 \U0001F6A3", (112, 56)),
        (" ", (28, 28)),
    ]:
        img = Image.fromarray(np.zeros((h, w, 3), np.uint8))
        out = processor(text=[template.format(prompt)], images=img, padding=True, return_tensors="pt")
        ids = out.input_ids[0].tolist()
        cases.append({"prompt": prompt, "image_tokens": ids.count(IMAGE_TOKEN), "ids": ids})
    os.makedirs(FIXTURES, exist_ok=True)
    with open(os.path.join(FIXTURES, "tokens.json"), "w") as f:
        json.dump({"drop": 64, "cases": cases}, f, ensure_ascii=False, indent=1)


def compare(out):
    ref = np.asarray(Image.open(f"{out}/reference.png")).astype(int)
    got = np.asarray(Image.open(f"{out}/genera.png").convert("RGB")).astype(int)
    diff = np.abs(ref - got)
    if os.path.exists(f"{out}/genera_parts.safetensors"):
        from safetensors.torch import load_file

        want, have = load_file(f"{out}/reference_parts.safetensors"), load_file(f"{out}/genera_parts.safetensors")
        for name in ("cond", "uncond", "image_latents"):
            a, b = want[name], have[name]
            err = (a - b).abs().max().item() if a.shape == b.shape else float("nan")
            print(f"{name}: shape {tuple(b.shape)} vs {tuple(a.shape)}, max abs error {err:.3g}, relative {err / a.abs().max().item():.3g}")
    print(f"shape {got.shape}, max diff {diff.max()} of 255, mean {diff.mean():.3f}, std of reference {ref.std():.1f}")
    flat = np.asarray(Image.open(f"{out}/reference_1d.png")).astype(int)
    print(f"(against the 1-D-position reference: max diff {np.abs(flat - got).max()}, mean {np.abs(flat - got).mean():.3f})")
    sys.exit(0 if diff.max() <= 3 else 1)


if __name__ == "__main__":
    if "--compare" in sys.argv:
        compare(sys.argv[1])
    else:
        # --source HxW: a source of another size, which the pipeline resizes
        # (Lanczos) to its working size first.
        size = (1024, 1024)
        if "--source" in sys.argv:
            size = tuple(int(v) for v in sys.argv[sys.argv.index("--source") + 1].split("x"))
        tok = build(sys.argv[1], size)
        tokens(tok)

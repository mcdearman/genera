"""Compare a whole edit trajectory with diffusers', from Genera's own starting noise.

  meadow run . -- edit <dir> <source.png> <out.png> "<instruction>" steps=N dump=<d>/parts.safetensors
  python tools/parity/qwen_edit_trajectory.py <dir> <source.png> "<instruction>" <d>/parts N <out dir>

Reads <d>/parts-step-0.safetensors (`start`, the packed starting noise) and each
<d>/parts-step-<i>.safetensors (`after`), runs diffusers' QwenImageEditPipeline
(bf16, 3-D image positions as in Genera) with latents=start, records its latents
after every step, and prints how far apart the two are at each step. Writes
diffusers' image from the same noise to <out dir>/diffusers-same-noise.png.
"""
import sys
import torch
from PIL import Image
from safetensors.torch import load_file
from diffusers import QwenImageEditPipeline

weights, source_path, instruction, stem, steps, out = sys.argv[1:7]
steps = int(steps)
pipe = QwenImageEditPipeline.from_pretrained(weights, torch_dtype=torch.bfloat16).to("cuda")
IMAGE_TOKEN = pipe.text_encoder.config.image_token_id
forward = pipe.text_encoder.forward


def patched(*args, input_ids=None, **kwargs):
    if input_ids is not None and "mm_token_type_ids" not in kwargs:
        kwargs["mm_token_type_ids"] = (input_ids == IMAGE_TOKEN).long()
    return forward(*args, input_ids=input_ids, **kwargs)


pipe.text_encoder.forward = patched
start = load_file(f"{stem}-step-0.safetensors")["start"].to("cuda", torch.bfloat16)
ours = [load_file(f"{stem}-step-{i}.safetensors")["after"] for i in range(steps)]
theirs = []


def record(pipe, i, t, kwargs):
    theirs.append(kwargs["latents"].float().cpu())
    return kwargs


with torch.no_grad():
    image = pipe(image=Image.open(source_path).convert("RGB"), prompt=instruction, negative_prompt=" ",
                 true_cfg_scale=4.0, num_inference_steps=steps, latents=start,
                 callback_on_step_end=record, callback_on_step_end_tensor_inputs=["latents"]).images[0]
image.save(f"{out}/diffusers-same-noise.png")
for i, (a, b) in enumerate(zip(ours, theirs)):
    d = (a - b).abs()
    print(f"step {i + 1}: max abs {d.max().item():.4g}, mean abs {d.mean().item():.4g}, "
          f"rms ours {a.pow(2).mean().sqrt().item():.4g} theirs {b.pow(2).mean().sqrt().item():.4g}, "
          f"cosine {torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0).item():.5f}")
print(f"{out}/diffusers-same-noise.png")

"""Run diffusers' Qwen-Image-Edit with several seeds and noise sources, to see whether artifacts depend on the draw.

  python tools/parity/qwen_edit_seeds.py <dir> <source.png> "<instruction>" <out dir> cpu:1 cuda:2 ...
"""
import sys
import torch
from PIL import Image
from diffusers import QwenImageEditPipeline

weights, source, instruction, out = sys.argv[1:5]
pipe = QwenImageEditPipeline.from_pretrained(weights, torch_dtype=torch.bfloat16).to("cuda")
for spec in sys.argv[5:]:
    device, seed = spec.split(":")
    with torch.no_grad():
        img = pipe(image=Image.open(source).convert("RGB"), prompt=instruction, negative_prompt=" ", true_cfg_scale=4.0,
                   num_inference_steps=50, generator=torch.Generator(device).manual_seed(int(seed))).images[0]
    path = f"{out}/diffusers-{device}-{seed}.png"
    img.save(path)
    print(path, flush=True)

"""Run diffusers' QwenImageEditPipeline on the GPU, for comparing with `meadow run . -- edit`.

  python tools/parity/qwen_edit_gpu_reference.py <Qwen-Image-Edit dir> <source.png> <out.png> "<instruction>" [seed]

Same defaults as Genera's edit command (50 steps, true CFG 4.0, negative " ").
The noise differs (different generators), so compare quality, not pixels.
"""
import sys
import torch
from PIL import Image
from diffusers import QwenImageEditPipeline

weights, source, out, instruction = sys.argv[1:5]
seed = int(sys.argv[5]) if len(sys.argv) > 5 else 0
pipe = QwenImageEditPipeline.from_pretrained(weights, torch_dtype=torch.bfloat16).to("cuda")
image = pipe(
    image=Image.open(source).convert("RGB"), prompt=instruction, negative_prompt=" ",
    true_cfg_scale=4.0, num_inference_steps=50, generator=torch.Generator("cuda").manual_seed(seed),
).images[0]
image.save(out)
print(out)

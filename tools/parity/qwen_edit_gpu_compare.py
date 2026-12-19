"""Compare `edit ... dump=<parts>` on real weights with diffusers on the GPU.

  python tools/parity/qwen_edit_gpu_compare.py <Qwen-Image-Edit dir> <source.png> "<instruction>" <genera parts.safetensors> <out dir>

Prints how far Genera's text states (cond, uncond) and packed source latents are
from diffusers' (bf16), with the image's rope positions 1-D (what diffusers does
with transformers 5) and 3-D (what Qwen2.5-VL does when told which tokens are
the image's, as with transformers 4.5x), and writes diffusers' edit with 3-D
positions to <out dir>/diffusers-3d.png.
"""
import sys
import torch
from PIL import Image
from safetensors.torch import load_file
from diffusers import QwenImageEditPipeline
from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit import calculate_dimensions

weights, source_path, instruction, parts_path, out = sys.argv[1:6]
pipe = QwenImageEditPipeline.from_pretrained(weights, torch_dtype=torch.bfloat16).to("cuda")
genera = load_file(parts_path)
source = Image.open(source_path).convert("RGB")
w, h, _ = calculate_dimensions(1024 * 1024, source.size[0] / source.size[1])
image = pipe.image_processor.resize(source, h, w)
IMAGE_TOKEN = pipe.text_encoder.config.image_token_id


def rel(name, a, b):
    a, b = a.float().cpu(), b.float().cpu()
    if a.shape != b.shape:
        print(f"{name}: shapes differ {tuple(a.shape)} vs {tuple(b.shape)}")
        return
    d = (a - b).abs().max().item()
    print(f"{name}: max abs {d:.4g}, largest {b.abs().max().item():.4g}, rel {d / b.abs().max().item():.4g}, mean abs {(a - b).abs().mean().item():.4g}")


with torch.no_grad():
    cond1, _ = pipe.encode_prompt(image=image, prompt=instruction, device="cuda")
    uncond1, _ = pipe.encode_prompt(image=image, prompt=" ", device="cuda")
    forward = pipe.text_encoder.forward

    def patched(*args, input_ids=None, **kwargs):
        if input_ids is not None and "mm_token_type_ids" not in kwargs:
            kwargs["mm_token_type_ids"] = (input_ids == IMAGE_TOKEN).long()
        return forward(*args, input_ids=input_ids, **kwargs)

    pipe.text_encoder.forward = patched
    cond3, _ = pipe.encode_prompt(image=image, prompt=instruction, device="cuda")
    uncond3, _ = pipe.encode_prompt(image=image, prompt=" ", device="cuda")
    pixels = pipe.image_processor.preprocess(image, h, w).unsqueeze(2).to("cuda", torch.bfloat16)
    latents = pipe._encode_vae_image(pixels, generator=None)
    packed = pipe._pack_latents(latents, 1, 16, latents.shape[3], latents.shape[4])

print("genera parts:", {k: tuple(v.shape) for k, v in genera.items()})
rel("cond vs diffusers 1-D", genera["cond"], cond1)
rel("cond vs diffusers 3-D", genera["cond"], cond3)
rel("diffusers 1-D vs 3-D", cond3, cond1)
rel("uncond vs diffusers 3-D", genera["uncond"], uncond3)
rel("source latents", genera["image_latents"], packed)

with torch.no_grad():
    img = pipe(image=source, prompt=instruction, negative_prompt=" ", true_cfg_scale=4.0, num_inference_steps=50,
               generator=torch.Generator("cuda").manual_seed(1)).images[0]
img.save(f"{out}/diffusers-3d.png")
print(f"{out}/diffusers-3d.png")

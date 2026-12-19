"""Does the way the starting noise is drawn change Qwen-Image-Edit's output? (diffusers only)

  python tools/parity/qwen_edit_noise.py <dir> <source.png> "<instruction>" <out dir> <seed>

a) noise as Genera draws it: torch.manual_seed(seed); randn float32 (1,16,h,w), packed, then bf16
b) bf16-native: randn(dtype=bf16) from a CPU generator, as diffusers' randn_tensor does, packed
c) like a) but packed after casting to bf16
Each passed as latents=; images and noise statistics printed.
"""
import sys
import torch
from PIL import Image
from diffusers import QwenImageEditPipeline

weights, source, instruction, out, seed = sys.argv[1:6]
seed = int(seed)
pipe = QwenImageEditPipeline.from_pretrained(weights, torch_dtype=torch.bfloat16).to("cuda")
h = w = 128
pack = lambda x: pipe._pack_latents(x.unsqueeze(2) if x.dim() == 4 else x, 1, 16, h, w)
torch.manual_seed(seed)
a = pack(torch.randn(1, 16, h, w)).to(torch.bfloat16)
b = pack(torch.randn(1, 1, 16, h, w, generator=torch.Generator("cpu").manual_seed(seed), dtype=torch.bfloat16))
torch.manual_seed(seed)
c = pack(torch.randn(1, 16, h, w).to(torch.bfloat16))
variants = [("a-genera-style", a), ("b-bf16-native", b), ("c-cast-then-pack", c)]
if len(sys.argv) > 6 and sys.argv[6] == "more":
    d = (a.float() * (b.float().std() / a.float().std())).to(torch.bfloat16)
    e = pack(torch.randn(1, 1, 16, h, w, generator=torch.Generator("cuda").manual_seed(seed), dtype=torch.bfloat16, device="cuda"))
    f = pack(torch.randn(1, 1, 16, h, w, generator=torch.Generator("cuda").manual_seed(seed), device="cuda")).to(torch.bfloat16)
    print("torch", torch.__version__)
    variants = [("d-float32-scaled-to-b", d), ("e-cuda-bf16", e), ("f-cuda-float32", f)]
for name, z in variants:
    f = z.float()
    print(name, tuple(z.shape), "mean %.4f std %.4f absmax %.3f" % (f.mean(), f.std(), f.abs().max()), flush=True)
    with torch.no_grad():
        img = pipe(image=Image.open(source).convert("RGB"), prompt=instruction, negative_prompt=" ", true_cfg_scale=4.0,
                   num_inference_steps=50, latents=z.to("cuda")).images[0]
    img.save(f"{out}/{name}-{seed}.png")
    print(f"{out}/{name}-{seed}.png", flush=True)

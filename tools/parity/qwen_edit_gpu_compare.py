"""Compare `edit ... dump=<parts>` on real weights with diffusers/transformers, step by step.

  python tools/parity/qwen_edit_gpu_compare.py <Qwen-Image-Edit dir> <source.png> "<instruction>" <genera parts.safetensors> <out dir>
      [--device cuda|cpu] [--dtype bfloat16|float32] [--no-image]

Genera's run must have used the same source and instruction, e.g.

  meadow run . -- edit <dir> <source.png> <out dir>/genera-1step.png "<instruction>" steps=1 dump=<out dir>/parts.safetensors vision32=1

which writes <parts> (cond, uncond, image_latents), <stem>-text.safetensors
(pixels, grid, image_embeds[, image_embeds_f32], input_ids, and the text
encoder's hidden states of the whole prompt: embeds, layer{i}, final) and
<stem>-dit.safetensors (the first step's latents, timestep, sigmas,
velocities and next latents).

Prints, in pipeline order, how far each of Genera's tensors is from the
reference's, so the first one that differs localizes the bug:

1. the processor: input ids (exact), the patch grid, the patches;
2. the vision tower: on the reference's patches, and on Genera's (isolating
   the tower from the processor); with `vision32=1`, Genera's float32 tower
   against transformers' float32 tower too;
3. the language model with the image (3-D positions, `mm_token_type_ids`
   passed): hidden states after the splice, after each tapped layer, after the
   final norm; and the same with Genera's spliced embeddings fed in as
   `inputs_embeds` (isolating the language model from the tower);
4. the text states and source latents the transformer gets, 1-D and 3-D;
5. the transformer's first step on Genera's own inputs (isolating it from
   the text encoder), and the guidance.

With --f32-lm the text encoder also runs in float32 (the transformer waits on
the CPU meanwhile), giving the bfloat16 noise floor to judge section 3 by.

Unless --no-image, it also writes diffusers' 50-step edit with 3-D positions to
<out dir>/diffusers-3d.png.
"""
import argparse
import copy
import os

import torch
from PIL import Image
from safetensors.torch import load_file
from diffusers import QwenImageEditPipeline
from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit import calculate_dimensions

ap = argparse.ArgumentParser()
ap.add_argument("weights")
ap.add_argument("source")
ap.add_argument("instruction")
ap.add_argument("parts")
ap.add_argument("out")
ap.add_argument("--device", default="cuda")
ap.add_argument("--dtype", default="bfloat16")
ap.add_argument("--no-image", action="store_true")
ap.add_argument("--f32-lm", action="store_true", help="also run the text encoder in float32, for the bfloat16 noise floor (moves the transformer to the CPU meanwhile)")
ap.add_argument("--pil-processor", action="store_true", help="use transformers' PIL image processor (no torchvision)")
args = ap.parse_args()
device, dtype = args.device, getattr(torch, args.dtype)

extra = {}
if args.pil_processor:
    import sys

    sys.path.insert(0, os.path.dirname(__file__))
    from transformers import Qwen2Tokenizer
    from qwen_vision import processor_pil

    extra = dict(processor=processor_pil(Qwen2Tokenizer.from_pretrained(f"{args.weights}/processor")))
pipe = QwenImageEditPipeline.from_pretrained(args.weights, torch_dtype=dtype, **extra).to(device)
genera = load_file(args.parts)
text_parts_path = (args.parts[: -len(".safetensors")] if args.parts.endswith(".safetensors") else args.parts) + "-text.safetensors"
parts = load_file(text_parts_path) if os.path.exists(text_parts_path) else None
source = Image.open(args.source).convert("RGB")
w, h, _ = calculate_dimensions(1024 * 1024, source.size[0] / source.size[1])
image = pipe.image_processor.resize(source, h, w)
encoder = pipe.text_encoder
IMAGE_TOKEN = encoder.config.image_token_id
print(f"image processor: {type(pipe.processor.image_processor).__name__}; attention: {encoder.config._attn_implementation}")


def rel(name, a, b):
    a, b = a.float().cpu(), b.float().cpu()
    if a.shape != b.shape:
        print(f"{name}: shapes differ {tuple(a.shape)} vs {tuple(b.shape)}")
        return
    d = (a - b).abs()
    big = b.abs().max().item()
    where = [int(i) for i in torch.unravel_index(d.flatten().argmax(), d.shape)]
    print(
        f"{name}: max abs {d.max().item():.4g} at {where}, largest {big:.4g}, "
        f"rel {d.max().item() / max(big, 1e-30):.4g}, mean abs {d.mean().item():.4g}"
    )
    if d.ndim == 3 and d.shape[1] > 1:
        per_token = d[0].amax(-1)
        top = per_token.topk(min(5, per_token.numel()))
        print(f"    worst tokens {top.indices.tolist()} ({[round(v, 3) for v in top.values.tolist()]})")


forward = encoder.forward


def with_3d(*a, input_ids=None, **kw):
    if input_ids is not None and "mm_token_type_ids" not in kw:
        kw["mm_token_type_ids"] = (input_ids == IMAGE_TOKEN).long()
    return forward(*a, input_ids=input_ids, **kw)


with torch.no_grad():
    cond1, _ = pipe.encode_prompt(image=image, prompt=args.instruction, device=device)
    encoder.forward = with_3d
    cond3, _ = pipe.encode_prompt(image=image, prompt=args.instruction, device=device)
    uncond3, _ = pipe.encode_prompt(image=image, prompt=" ", device=device)
    pixels = pipe.image_processor.preprocess(image, h, w).unsqueeze(2).to(device, dtype)
    latents = pipe._encode_vae_image(pixels, generator=None)
    packed = pipe._pack_latents(latents, 1, 16, latents.shape[3], latents.shape[4])

if parts is not None:
    print("== 1. processor")
    txt = pipe.prompt_template_encode.format(args.instruction)
    inputs = pipe.processor(text=[txt], images=image, padding=True, return_tensors="pt").to(device)
    ids = inputs["input_ids"]
    ours = parts["input_ids"].to(device).view(1, -1)
    same = ids.shape == ours.shape and bool((ids == ours).all())
    print(f"input ids: {'identical' if same else 'DIFFER'} ({ids.shape[1]} vs {ours.shape[1]})")
    print(f"grid: reference {inputs['image_grid_thw'].tolist()}, genera {parts['grid'].tolist()}")
    rel("pixels", parts["pixels"], inputs["pixel_values"])
    grid = inputs["image_grid_thw"]
    visual = encoder.model.visual
    print("== 2. vision tower")
    with torch.no_grad():
        ref_embeds = visual(inputs["pixel_values"].to(dtype), grid_thw=grid).pooler_output
        ref_on_ours = visual(parts["pixels"].to(device, dtype), grid_thw=grid).pooler_output
    rel("image embeds vs reference", parts["image_embeds"], ref_embeds)
    rel("image embeds vs reference on genera's pixels", parts["image_embeds"], ref_on_ours)
    if "image_embeds_f32" in parts:
        with torch.no_grad():
            visual32 = copy.deepcopy(visual).float()
            ref32 = visual32(parts["pixels"].to(device).float(), grid_thw=grid).pooler_output
            del visual32
        rel("float32 tower: genera vs reference", parts["image_embeds_f32"], ref32)
        rel("reference bf16 vs reference float32", ref_on_ours, ref32)
        rel("genera bf16 vs reference float32", parts["image_embeds"], ref32)
    print("== 3. language model with the image (3-D positions)")
    # transformers' last hidden state is after the final norm, so the last
    # layer's own output has no counterpart.
    layers = sorted(int(k[5:]) for k in parts if k.startswith("layer"))
    layers = [i for i in layers if i + 1 < encoder.config.text_config.num_hidden_layers]
    with torch.no_grad():
        out = encoder(
            input_ids=ours, attention_mask=torch.ones_like(ours), pixel_values=inputs["pixel_values"].to(dtype),
            image_grid_thw=grid, output_hidden_states=True,
        )
    hs = out.hidden_states
    rel("embeds (image spliced in)", parts["embeds"], hs[0])
    for i in layers:
        rel(f"after layer {i}", parts[f"layer{i}"], hs[i + 1])
    rel("final norm", parts["final"], hs[-1])
    print("-- the same, from genera's spliced embeddings (language model alone)")
    with torch.no_grad():
        types = (ours == IMAGE_TOKEN).long()
        positions, _ = encoder.model.get_rope_index(ours, types, image_grid_thw=grid)
        lm = encoder.model.language_model(
            inputs_embeds=parts["embeds"].to(device, dtype), position_ids=positions, output_hidden_states=True,
        )
    for i in layers:
        rel(f"after layer {i}", parts[f"layer{i}"], lm.hidden_states[i + 1])
    rel("final norm", parts["final"], lm.hidden_states[-1])
    if args.f32_lm:
        print("-- the bfloat16 noise floor: transformers' text encoder in float32 on the same inputs")
        pipe.transformer.to("cpu")
        if device == "cuda":
            torch.cuda.empty_cache()
        with torch.no_grad():
            encoder.forward = forward
            encoder32 = copy.deepcopy(encoder).float()
            out32 = encoder32(
                input_ids=ours, attention_mask=torch.ones_like(ours), pixel_values=inputs["pixel_values"].float(),
                image_grid_thw=grid, mm_token_type_ids=(ours == IMAGE_TOKEN).long(), output_hidden_states=True,
            )
            encoder.forward = with_3d
            del encoder32
        if device == "cuda":
            torch.cuda.empty_cache()
        pipe.transformer.to(device)
        hs32 = out32.hidden_states
        rel("embeds: reference bf16 vs float32", hs[0], hs32[0])
        rel("embeds: genera vs reference float32", parts["embeds"], hs32[0])
        for i in layers:
            rel(f"after layer {i}: reference bf16 vs float32", hs[i + 1], hs32[i + 1])
            rel(f"after layer {i}: genera vs reference float32", parts[f"layer{i}"], hs32[i + 1])
        rel("final norm: reference bf16 vs float32", hs[-1], hs32[-1])
        rel("final norm: genera vs reference float32", parts["final"], hs32[-1])
        del out32, hs32
    first = int((ours[0] == IMAGE_TOKEN).nonzero()[0])
    print(f"(image tokens are {first} .. {first + int(types.sum()) - 1} of {ours.shape[1]}; the text states start at 64)")

print("== 4. what the transformer gets")
print("genera parts:", {k: tuple(v.shape) for k, v in genera.items()})
rel("cond vs diffusers 1-D", genera["cond"], cond1)
rel("cond vs diffusers 3-D", genera["cond"], cond3)
rel("diffusers 1-D vs 3-D", cond3, cond1)
rel("uncond vs diffusers 3-D", genera["uncond"], uncond3)
rel("source latents", genera["image_latents"], packed)

dit_path = text_parts_path[: -len("-text.safetensors")] + "-dit.safetensors"
if os.path.exists(dit_path):
    print("== 5. the transformer's first step, on Genera's inputs")
    d = load_file(dit_path)
    z = d["latents"].to(device, dtype)
    n = z.shape[1]
    shapes = [[tuple(int(v) for v in row) for row in d["shapes"].tolist()]]
    hh, ww = shapes[0][0][1], shapes[0][0][2]
    t = d["timestep"].to(device, dtype)
    sig = d["sigmas"]
    print(f"timestep {t.item():.6f}, diffusers would pass bf16(sigma*1000)/1000 = {(sig[0:1] * 1000).to(dtype).item() / 1000:.6f}; output grid {hh} x {ww}")
    img = genera["image_latents"].to(device, dtype)
    with torch.no_grad():
        def run(states, timestep):
            out = pipe.transformer(
                hidden_states=torch.cat([z, img], 1), timestep=timestep, encoder_hidden_states=states,
                encoder_hidden_states_mask=None, img_shapes=shapes, return_dict=False,
            )[0]
            return out[:, :n]
        vc = run(genera["cond"].to(device, dtype), t)
        vu = run(genera["uncond"].to(device, dtype), t)
        t_diffusers = ((sig[0:1] * 1000).to(device).to(dtype)) / 1000
        vc_t = run(genera["cond"].to(device, dtype), t_diffusers)
        vc_ref = run(cond3.to(dtype), t)
    rel("velocity (cond) vs diffusers on the same inputs", d["velocity_cond"], vc)
    rel("velocity (uncond) vs diffusers on the same inputs", d["velocity_uncond"], vu)
    rel("diffusers: timestep as genera vs as the pipeline", vc, vc_t)
    rel("diffusers: genera's cond vs diffusers' 3-D cond", vc, vc_ref)
    comb = vu + 4.0 * (vc - vu)
    guided = comb * (vc.norm(dim=-1, keepdim=True) / comb.norm(dim=-1, keepdim=True))
    rel("guided velocity vs diffusers' formula", d["velocity"], guided)

if not args.no_image:
    with torch.no_grad():
        img = pipe(image=source, prompt=args.instruction, negative_prompt=" ", true_cfg_scale=4.0, num_inference_steps=50,
                   generator=torch.Generator(device).manual_seed(1)).images[0]
    img.save(f"{args.out}/diffusers-3d.png")
    print(f"{args.out}/diffusers-3d.png")

"""Reference outputs for `src/QwenDit.idl`: a tiny Qwen-Image transformer.

Builds a 2-block `diffusers.QwenImageTransformer2DModel` with random weights
(fixed seed), saves it as a diffusers component directory, runs it on fixed
inputs and saves the inputs and the output next to it, under
`tests/fixtures/qwen_dit/`:

    transformer/config.json                      the tiny config
    transformer/diffusion_pytorch_model.safetensors
    case.safetensors                             latents, text, timestep, expected
                                                 (float32), expected_bf16
    case.json                                    image height and width in patches, text length

The image is 4 x 6 patches, not square, so that a height/width mix-up shows,
and the timesteps are sigmas in [0, 1] as the pipeline passes them (it divides
the scheduler's 0..1000 timesteps by 1000; the model multiplies by 1000 inside
its sinusoidal embedding).

Run from the repository root:

    /home/user/torchvenv/bin/python tools/parity/qwen_dit.py
"""

import copy
import json
import os

import torch
from safetensors.torch import save_file
from diffusers import QwenImageTransformer2DModel

OUT = os.path.join(os.path.dirname(__file__), "..", "..", "tests", "fixtures", "qwen_dit")


def main():
    torch.manual_seed(0)
    model = QwenImageTransformer2DModel(
        patch_size=2,
        in_channels=64,
        out_channels=16,
        num_layers=2,
        attention_head_dim=16,
        num_attention_heads=2,
        joint_attention_dim=24,
        axes_dims_rope=(4, 6, 6),
    ).eval()

    # Every parameter random, with norms moved off their default of 1, so
    # that each weight is exercised; the modulation layers somewhat larger, so
    # that shift, scale and gate each change the answer visibly.
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "norm" in name:
                p.copy_(1.0 + 0.5 * torch.randn_like(p))
            elif "mod" in name or "norm_out" in name:
                p.copy_(0.3 * torch.randn_like(p))
            elif name.endswith("bias"):
                p.copy_(0.1 * torch.randn_like(p))
            else:
                p.copy_(torch.randn_like(p) / p.shape[-1] ** 0.5)

    batch, h, w, text = 2, 4, 6, 5
    latents = torch.randn(batch, h * w, 64)
    states = 2.0 * torch.randn(batch, text, 24)
    timestep = torch.tensor([0.7, 0.25])

    with torch.no_grad():
        expected = model(
            hidden_states=latents,
            encoder_hidden_states=states,
            encoder_hidden_states_mask=None,
            timestep=timestep,
            img_shapes=[[(1, h, w)]] * batch,
            return_dict=False,
        )[0]

    # The same in bfloat16, as the pipeline runs it on the GPU: weights and
    # inputs in bfloat16 (the timestep too: the pipeline makes it in the
    # latents' dtype).
    with torch.no_grad():
        expected_bf16 = copy.deepcopy(model).to(torch.bfloat16)(
            hidden_states=latents.bfloat16(),
            encoder_hidden_states=states.bfloat16(),
            encoder_hidden_states_mask=None,
            timestep=timestep.bfloat16(),
            img_shapes=[[(1, h, w)]] * batch,
            return_dict=False,
        )[0].float()

    model.save_pretrained(os.path.join(OUT, "transformer"), safe_serialization=True)
    save_file(
        {
            "latents": latents.contiguous(),
            "text": states.contiguous(),
            "timestep": timestep.contiguous(),
            "expected": expected.contiguous(),
            "expected_bf16": expected_bf16.contiguous(),
        },
        os.path.join(OUT, "case.safetensors"),
    )
    with open(os.path.join(OUT, "case.json"), "w") as f:
        json.dump({"height": h, "width": w, "text_length": text}, f, indent=2)
        f.write("\n")
    print("expected", tuple(expected.shape), "mean |x|", expected.abs().mean().item())
    print("bf16 vs float32: max abs", (expected_bf16 - expected).abs().max().item())


if __name__ == "__main__":
    main()

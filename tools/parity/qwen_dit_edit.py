"""Reference outputs for `src/QwenDit.idl` in Qwen-Image-Edit's mode: the
image tokens are the noisy latents of the output, 4 x 6 patches, followed by
the source image's latents, 6 x 8 patches, and `img_shapes` lists both.
diffusers gives the second image rope frame index 1 (the first has 0), and
starts the text's positions past the larger image (max(h/2, w/2) over both).

Uses the tiny transformer `tools/parity/qwen_dit.py` saved, and writes
`tests/fixtures/qwen_dit/edit_case.safetensors` (latents, text, timestep,
expected) and `edit_case.json` (the two shapes, the text length):

    /home/user/torchvenv/bin/python tools/parity/qwen_dit_edit.py

Qwen-Image-Edit's transformer config has none of the flags later edit models
add (`zero_cond_t` in 2511), so this is the whole of its difference.
"""

import json
import os

import torch
from safetensors.torch import save_file
from diffusers import QwenImageTransformer2DModel

OUT = os.path.join(os.path.dirname(__file__), "..", "..", "tests", "fixtures", "qwen_dit")


def main():
    model = QwenImageTransformer2DModel.from_pretrained(os.path.join(OUT, "transformer")).eval()
    torch.manual_seed(1)
    batch, text = 2, 5
    shapes = [(1, 4, 6), (1, 6, 8)]
    tokens = sum(f * h * w for f, h, w in shapes)
    latents = torch.randn(batch, tokens, 64)
    states = 2.0 * torch.randn(batch, text, 24)
    timestep = torch.tensor([0.6, 0.3])
    with torch.no_grad():
        expected = model(
            hidden_states=latents,
            encoder_hidden_states=states,
            encoder_hidden_states_mask=None,
            timestep=timestep,
            img_shapes=[shapes] * batch,
            return_dict=False,
        )[0]
    save_file(
        {
            "latents": latents.contiguous(),
            "text": states.contiguous(),
            "timestep": timestep.contiguous(),
            "expected": expected.contiguous(),
        },
        os.path.join(OUT, "edit_case.safetensors"),
    )
    with open(os.path.join(OUT, "edit_case.json"), "w") as f:
        json.dump({"shapes": shapes, "text_length": text}, f)
        f.write("\n")
    print("expected", tuple(expected.shape))


if __name__ == "__main__":
    main()

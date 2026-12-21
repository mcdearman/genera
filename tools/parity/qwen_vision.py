"""Reference fixtures for Genera's Qwen2.5-VL vision tower (src/QwenVision.idl)
and for the text encoder run with an image (src/QwenText.idl), as
Qwen-Image-Edit's pipeline runs them.

Run from the repository root:

    /home/user/torchvenv/bin/python tools/parity/qwen_vision.py

It writes, under tests/fixtures/qwen_vision/:

- model/config.json, model/model.safetensors: a tiny random
  Qwen2_5_VLForConditionalGeneration, vision tower and language model, saved
  under the published checkpoint's names (`visual.*`, `model.*`) with the
  real config's layout (`vision_config`, `text_config`). Its vision tower has
  the real one's structure at a toy width: patch 14, temporal patch 2, merge
  2, window 112 (4 x 4 merged units), full attention in blocks 1 and 3 of 4.
- expected.safetensors:
  - `source`: a 150 x 170 RGB image (uint8, (H, W, 3));
  - `pixel_values`, `image_grid_thw`: what Qwen2VLProcessor's image processor
    makes of it (resized to 140 x 168, a 10 x 12 grid of patches: windows of
    16, 8, 4 and 2 merged units);
  - `vision`: the vision tower's output for them, (30, 112);
  - `input_ids`: text ids with `<|vision_start|>`, 30 image tokens and
    `<|vision_end|>` inside;
  - `hidden`: the language model's last hidden states for them with the
    image, with the multimodal (3-D) rope positions of `get_rope_index`;
  - `positions`: those positions, (3, tokens);
  - `hidden_1d`: the same with plain 1-D positions, what diffusers 0.43 gets
    from transformers 5 (it does not pass `mm_token_type_ids`, so transformers
    falls back to 1-D positions); kept to measure how far apart the two are.

The image processor is transformers' PIL backend (this venv has no
torchvision), which resizes with PIL's bicubic filter on 8-bit images.
"""

import json
import os

import numpy as np
import torch
from safetensors.torch import save_file

OUT = os.path.join(os.path.dirname(__file__), "..", "..", "tests", "fixtures", "qwen_vision")
REFS = "/home/user/refs/qwen-image-edit"

# Token ids of the tiny vocabulary standing for the real special tokens.
VISION_START, VISION_END, IMAGE, VIDEO = 250, 251, 252, 253

TEXT = dict(
    vocab_size=256, hidden_size=112, intermediate_size=160, num_hidden_layers=2,
    num_attention_heads=14, num_key_value_heads=2, rms_norm_eps=1e-6, rope_theta=1000000.0,
    rope_scaling={"type": "default", "rope_type": "default", "mrope_section": [2, 1, 1]},
    max_position_embeddings=1024, hidden_act="silu", tie_word_embeddings=False,
)
VISION = dict(
    depth=4, hidden_size=32, intermediate_size=48, num_heads=2, out_hidden_size=112,
    patch_size=14, spatial_patch_size=14, temporal_patch_size=2, spatial_merge_size=2,
    window_size=112, fullatt_block_indexes=[1, 3], hidden_act="silu", in_channels=3, in_chans=3,
    tokens_per_second=2,
)


def processor_pil(tokenizer=None):
    """Qwen2VLProcessor with the PIL image processor and the real
    preprocessor config (no torchvision here, so no video processor)."""
    import transformers.processing_utils as pu
    from transformers import Qwen2VLProcessor
    from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import Qwen2VLImageProcessorPil

    config = json.load(open(f"{REFS}/processor/preprocessor_config.json"))
    config = {k: v for k, v in config.items() if k not in ("image_processor_type", "processor_class")}
    image_processor = Qwen2VLImageProcessorPil(**config)
    if tokenizer is None:
        return image_processor
    pu.ProcessorMixin.check_argument_for_proper_class = lambda self, name, arg: None
    return Qwen2VLProcessor(image_processor=image_processor, tokenizer=tokenizer)


def tiny_model():
    from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration

    config = Qwen2_5_VLConfig(
        text_config=TEXT, vision_config=VISION, image_token_id=IMAGE, video_token_id=VIDEO,
        vision_start_token_id=VISION_START, vision_end_token_id=VISION_END,
    )
    config._attn_implementation = "eager"
    torch.manual_seed(0)
    model = Qwen2_5_VLForConditionalGeneration(config).eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "norm" in name or "ln_q" in name:
                p.copy_(1.0 + 0.2 * torch.randn_like(p))
            elif name.endswith("bias"):
                p.copy_(0.1 * torch.randn_like(p))
            elif "visual" in name:
                # Default init leaves the tower's weights tiny; widen them so
                # attention is not uniform.
                p.copy_(0.15 * torch.randn_like(p))
    return model


def save_model(model):
    os.makedirs(os.path.join(OUT, "model"), exist_ok=True)
    tensors = {}
    for name, t in model.state_dict().items():
        if name.startswith("model.language_model."):
            tensors["model." + name[len("model.language_model."):]] = t.contiguous().clone()
        elif name.startswith("model.visual."):
            tensors["visual." + name[len("model.visual."):]] = t.contiguous().clone()
    save_file(tensors, os.path.join(OUT, "model", "model.safetensors"))
    config = {
        "model_type": "qwen2_5_vl",
        "image_token_id": IMAGE,
        "video_token_id": VIDEO,
        "vision_start_token_id": VISION_START,
        "vision_end_token_id": VISION_END,
        "text_config": dict(TEXT, model_type="qwen2_5_vl_text"),
        "vision_config": dict(VISION, model_type="qwen2_5_vl"),
    }
    with open(os.path.join(OUT, "model", "config.json"), "w") as f:
        json.dump(config, f, indent=2)


def source_image():
    """A smooth image with some detail, so the resize matters."""
    rng = np.random.RandomState(3)
    y, x = np.mgrid[0:150, 0:170].astype(np.float64)
    img = np.stack(
        [
            128 + 100 * np.sin(x / 9.0 + y / 23.0),
            128 + 90 * np.cos(y / 7.0 - x / 31.0),
            128 + 60 * np.sin((x + y) / 5.0),
        ],
        axis=-1,
    )
    img += rng.randn(*img.shape) * 12
    return np.clip(np.round(img), 0, 255).astype(np.uint8)


def main():
    from PIL import Image

    model = tiny_model()
    save_model(model)
    src = source_image()
    image_processor = processor_pil()
    processed = image_processor(images=Image.fromarray(src), return_tensors="pt")
    pixel_values, grid = processed["pixel_values"], processed["image_grid_thw"]
    assert grid.tolist() == [[1, 10, 12]], grid
    with torch.no_grad():
        vision = model.model.visual(pixel_values, grid_thw=grid).pooler_output
    count = vision.shape[0]
    assert count == 30

    ids = torch.randint(0, 240, (1, 20), generator=torch.Generator().manual_seed(1))
    ids = torch.cat(
        [ids[:, :7], torch.tensor([[VISION_START] + [IMAGE] * count + [VISION_END]]), ids[:, 7:]], dim=1
    )
    types = (ids == IMAGE).long()
    with torch.no_grad():
        out = model(
            input_ids=ids, attention_mask=torch.ones_like(ids), pixel_values=pixel_values,
            image_grid_thw=grid, mm_token_type_ids=types, output_hidden_states=True,
        )
        positions, _ = model.model.get_rope_index(ids, types, image_grid_thw=grid)
        model.model.rope_deltas = None
        flat = model(
            input_ids=ids, attention_mask=torch.ones_like(ids), pixel_values=pixel_values,
            image_grid_thw=grid, output_hidden_states=True,
        )
    hidden, hidden_1d = out.hidden_states[-1], flat.hidden_states[-1]
    diff = (hidden - hidden_1d).abs().max().item()
    print(f"3-D vs 1-D positions: max abs difference {diff:.4f} of max |hidden| {hidden.abs().max().item():.4f}")

    save_file(
        {
            "source": torch.from_numpy(src).contiguous(),
            "pixel_values": pixel_values.contiguous(),
            "image_grid_thw": grid.contiguous(),
            "vision": vision.contiguous(),
            "input_ids": ids.contiguous(),
            "positions": positions[:, 0].contiguous(),
            "hidden": hidden.contiguous(),
            "hidden_1d": hidden_1d.contiguous(),
        },
        os.path.join(OUT, "expected.safetensors"),
    )
    total = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(OUT) for f in fs)
    print(f"wrote {OUT}: {total} bytes; vision {tuple(vision.shape)}, hidden {tuple(hidden.shape)}")


if __name__ == "__main__":
    main()

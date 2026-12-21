"""Reference fixtures for Genera's Qwen-Image text encoder (src/QwenText.idl)
and its tokenizer (src/Bpe.idl).

Run from the repository root:

    /home/user/torchvenv/bin/python tools/parity/qwen_text.py [refs dir]

It writes, under tests/fixtures/qwen_text/:

- model/config.json, model/model.safetensors: a tiny random
  Qwen2_5_VLForConditionalGeneration's language model, saved under the names
  the real Qwen-Image checkpoint uses (`model.embed_tokens.weight`,
  `model.layers.N...`, `model.norm.weight`), with `text_config` nested as in
  the real config. The vision tower and `lm_head` are left out: the text
  encoder does not use them.
- expected.safetensors: `input_ids` and the reference's last hidden states for
  them (`hidden`), from the full VL model's forward with no image, so that it
  goes through the multimodal rope exactly as the pipeline does; and the same
  from the model cast to bfloat16 (`hidden_bf16`, stored as float32).
- tokens.json: prompts and the ids Qwen2TokenizerFast gives them from the real
  vocabulary in <refs dir>/tokenizer, and the ids of one prompt in the
  pipeline's chat template.
"""

import json
import os
import sys

import torch
from safetensors.torch import save_file

REFS = sys.argv[1] if len(sys.argv) > 1 else "/home/user/refs/qwen-image"
OUT = os.path.join(os.path.dirname(__file__), "..", "..", "tests", "fixtures", "qwen_text")


def tiny_model():
    from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration

    # The real model's structure at a toy size: GQA with several query heads
    # per KV head (14 / 2 here, 28 / 4 in the real one), q/k/v biases, no o
    # bias, rope theta 1e6, eps 1e-6. mrope_section sums to head_dim / 2.
    text = dict(
        vocab_size=256,
        hidden_size=112,
        intermediate_size=160,
        num_hidden_layers=2,
        num_attention_heads=14,
        num_key_value_heads=2,
        rms_norm_eps=1e-6,
        rope_theta=1000000.0,
        rope_scaling={"type": "default", "rope_type": "default", "mrope_section": [2, 1, 1]},
        max_position_embeddings=1024,
        hidden_act="silu",
        tie_word_embeddings=False,
    )
    vision = dict(depth=1, hidden_size=32, intermediate_size=32, num_heads=2, out_hidden_size=112)
    config = Qwen2_5_VLConfig(text_config=text, vision_config=vision)
    config._attn_implementation = "eager"
    torch.manual_seed(0)
    model = Qwen2_5_VLForConditionalGeneration(config).eval()
    # Random init leaves the norms at one and small weights; spread them so
    # every term of the forward pass matters.
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "layernorm" in name or name.endswith("norm.weight"):
                p.copy_(1.0 + 0.2 * torch.randn_like(p))
            elif name.endswith("bias"):
                p.copy_(0.1 * torch.randn_like(p))
    return model, text


def save_model(model, text):
    os.makedirs(os.path.join(OUT, "model"), exist_ok=True)
    tensors = {}
    for name, t in model.state_dict().items():
        # transformers 5 names the language model `model.language_model.*`;
        # the published checkpoint has it as `model.*`.
        if name.startswith("model.language_model."):
            tensors["model." + name[len("model.language_model."):]] = t.contiguous().clone()
    save_file(tensors, os.path.join(OUT, "model", "model.safetensors"))
    config = {"model_type": "qwen2_5_vl", "text_config": dict(text, model_type="qwen2_5_vl_text")}
    with open(os.path.join(OUT, "model", "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    return tensors


def expected(model):
    # 40 tokens: more than the 34 the pipeline's template drops, so the
    # prompt encoding can be checked on them too.
    ids = torch.randint(0, 256, (1, 40), generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        out = model(input_ids=ids, attention_mask=torch.ones_like(ids), output_hidden_states=True)
    hidden = out.hidden_states[-1]
    # hidden_states[-1] is the final norm's output, what the pipeline takes.
    last = model.model.language_model(input_ids=ids).last_hidden_state
    assert torch.allclose(hidden, last), "hidden_states[-1] is not the normed last state"
    # The same model run in bfloat16, as Qwen-Image runs its text encoder,
    # stored as float32: what the bf16 path should come near.
    import copy

    with torch.no_grad():
        half = copy.deepcopy(model).to(torch.bfloat16)
        hidden_bf16 = half(input_ids=ids, output_hidden_states=True).hidden_states[-1].float()
    save_file(
        {"input_ids": ids, "hidden": hidden.contiguous(), "hidden_bf16": hidden_bf16.contiguous()},
        os.path.join(OUT, "expected.safetensors"),
    )
    return ids, hidden


def check_one_d_rope(model, ids, hidden):
    """For text alone the multimodal rope is ordinary 1-D rope: the same model
    with every position the same in its three sections answers the same."""
    import transformers.models.qwen2_5_vl.modeling_qwen2_5_vl as m

    lm = model.model.language_model
    pos = torch.arange(ids.shape[1]).view(1, 1, -1).expand(3, 1, -1)
    with torch.no_grad():
        again = lm(input_ids=ids, position_ids=pos).last_hidden_state
        # And by hand: rotate_half rope with inv_freq = theta^(-2i/d).
        head = lm.config.hidden_size // lm.config.num_attention_heads
        inv = 1.0 / (lm.config.rope_parameters["rope_theta"] ** (torch.arange(0, head, 2).float() / head))
        ang = torch.arange(ids.shape[1]).float()[:, None] * inv[None, :]
        emb = torch.cat([ang, ang], dim=-1)
        cos, sin = lm.rotary_emb(again, pos)
        assert torch.allclose(cos[0], emb.cos(), atol=1e-6) and torch.allclose(sin[0], emb.sin(), atol=1e-6)
    assert torch.allclose(again, hidden, atol=1e-6)


PROMPTS = [
    "A cat sitting on a red sofa.",
    "Hello, world! It's 3:45pm -- isn't it? We'll see; they've gone, I'd say, you're right, I'm here.",
    "THE QUICK BROWN FOX'S DEN'S DOOR",
    "Numbers: 12345 and 3.14159, 1,000,000 or 007.",
    "  leading spaces,   runs of spaces   \n\nnew lines\n\n\n  and\ttabs\t\there  ",
    "trailing newline\n",
    "\r\n carriage\r\nreturns ",
    "Caf\u00e9 cr\u00e8me br\u00fbl\u00e9e, na\u00efve \u00fcber stra\u00dfe, \u00c5ngstr\u00f6m",
    "\u4e00\u53ea\u732b\u5750\u5728\u7ea2\u8272\u7684\u6c99\u53d1\u4e0a\u3002\u6c34\u58a8\u753b\u98ce\u683c",
    "\u65e5\u672c\u8a9e\u306e\u30c6\u30ad\u30b9\u30c8\u3068\ud55c\uad6d\uc5b4 \u0440\u0443\u0441\u0441\u043a\u0438\u0439 \u0627\u0644\u0639\u0631\u0628\u064a\u0629",
    "emoji \U0001F431\U0001F308 and \u2764\ufe0f! \U0001F468\u200d\U0001F469\u200d\U0001F467",
    "symbols: @#$%^&*()_+-=[]{}|\\;:'\",.<>/?`~ \u00a9\u00ae\u2122 \u20ac100 \u00bd \u2154 \u2460",
    "A poster that says \"OPEN 24/7\" in neon, 4K, ultra-detailed, f/1.8, 50mm.",
    "x" * 3 + "a" * 40 + " supercalifragilisticexpialidocious antidisestablishmentarianism",
    "\u00a0non-breaking\u00a0spaces\u3000ideographic\u2003em",
    "",
]

TEMPLATE_PROMPT = "A coffee shop entrance features a chalkboard sign reading \"Qwen Coffee \U0001F60A $2 per cup\"."


def tokens():
    from transformers import Qwen2TokenizerFast

    tok = Qwen2TokenizerFast.from_pretrained(os.path.join(REFS, "tokenizer"))
    from diffusers.pipelines.qwenimage.pipeline_qwenimage import QwenImagePipeline

    # The pipeline's template and drop index, read from the class itself.
    pipe = QwenImagePipeline.__new__(QwenImagePipeline)
    template = "<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, text, spatial relationships of the objects and background:<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"
    src = open(sys.modules[QwenImagePipeline.__module__].__file__).read()
    assert repr(template)[1:-1] in src or template.replace("\n", "\\n") in src, "template changed"
    ids = tok([template.format(TEMPLATE_PROMPT)], max_length=1024 + 34, truncation=True).input_ids[0]
    return {
        "prompts": [{"text": p, "ids": tok(p).input_ids} for p in PROMPTS],
        "template": {"prompt": TEMPLATE_PROMPT, "ids": ids, "drop": 34},
    }


def main():
    model, text = tiny_model()
    save_model(model, text)
    ids, hidden = expected(model)
    check_one_d_rope(model, ids, hidden)
    if os.path.isdir(os.path.join(REFS, "tokenizer")):
        with open(os.path.join(OUT, "tokens.json"), "w") as f:
            json.dump(tokens(), f, ensure_ascii=False, indent=1)
    total = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(OUT) for f in fs)
    print(f"wrote {OUT}: {total} bytes; hidden {tuple(hidden.shape)}")


if __name__ == "__main__":
    main()

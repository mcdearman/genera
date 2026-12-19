"""Qwen2.5-1.5B through transformers, to compare with `meadow run . -- text-check`.

    python tools/parity/qwen2_text.py /home/hf/Qwen2.5-1.5B "The capital of France is"

Prints the last token's final hidden state (after the final norm, the first
six values) and the five likeliest next tokens, which text-check prints too
from Genera's QwenText/TextEncoder. Run both in the same dtype (bf16 on CUDA)
to compare.
"""
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

path, prompt = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "The capital of France is"
device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.bfloat16 if device == "cuda" else torch.float32
tok = AutoTokenizer.from_pretrained(path)
model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=dtype).to(device).eval()
ids = tok(prompt, return_tensors="pt").input_ids.to(device)
print("ids:", ids[0].tolist())
with torch.no_grad():
    out = model(ids, output_hidden_states=True)
last = out.hidden_states[-1][0, -1].float()
print("last token's final hidden state, first six values:", last[:6].tolist())
top = out.logits[0, -1].float().topk(5).indices.tolist()
print(prompt, "->", tok.convert_ids_to_tokens(top))

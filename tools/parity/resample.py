"""Pillow's resizes, for Genera's src/Resample.idl.

    /home/user/torchvenv/bin/python tools/parity/resample.py

writes tests/fixtures/resample/cases.safetensors: a random 37 x 53 RGB image
(`source`, uint8 (H, W, 3)) and Pillow's `Image.resize` of it with the bicubic
and Lanczos filters, enlarged, shrunk, and enlarged one way while shrunk the
other.
"""

import os

import numpy as np
import torch
from PIL import Image
from safetensors.torch import save_file

OUT = os.path.join(os.path.dirname(__file__), "..", "..", "tests", "fixtures", "resample")

src = np.random.RandomState(5).randint(0, 256, (37, 53, 3)).astype(np.uint8)
img = Image.fromarray(src)
cases = {"source": src}
for name, f, (h, w) in [
    ("bicubic_up", Image.BICUBIC, (60, 71)),
    ("bicubic_down", Image.BICUBIC, (20, 29)),
    ("lanczos_up", Image.LANCZOS, (60, 71)),
    ("lanczos_down", Image.LANCZOS, (20, 29)),
    ("lanczos_mixed", Image.LANCZOS, (64, 32)),
    # Height shrinks by more than twice the width: Pillow >= 11 runs the
    # vertical pass first.
    ("bicubic_tall", Image.BICUBIC, (20, 50)),
    ("lanczos_tall", Image.LANCZOS, (20, 50)),
]:
    cases[name] = np.asarray(img.resize((w, h), resample=f))
os.makedirs(OUT, exist_ok=True)
save_file({k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in cases.items()}, os.path.join(OUT, "cases.safetensors"))
print("wrote", OUT)

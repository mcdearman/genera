"""Reference values for src/Rewards.idl, from scikit-image and scipy.

Makes a few small image pairs in [-1, 1] (not square, of different kinds of
difference) and masks, and saves them with the reference values:

  tests/fixtures/rewards/case.safetensors
    a, b        (4, 3, 24, 20) float32 images in [-1, 1]
    mask        (4, 1, 24, 20) float32 in [0, 1]
    psnr        (4) skimage.metrics.peak_signal_noise_ratio(a, b, data_range=2)
    ssim        (4) skimage.metrics.structural_similarity(a01, b01,
                    gaussian_weights=True, sigma=1.5,
                    use_sample_covariance=False, data_range=1, channel_axis=0)
    masked_mse  (4) sum((1 - m)(a - b)^2) / (3 sum(1 - m)), numpy
    ssim_inside (4) skimage's full SSIM map, cropped by 5, averaged with
                    weights scipy.ndimage.gaussian_filter(mask, 1.5), cropped

Run from the repository root:
  /home/user/torchvenv/bin/python tools/parity/rewards.py
"""

import os

import numpy as np
import torch
from safetensors.torch import save_file
from scipy.ndimage import gaussian_filter
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
OUT = os.path.join(ROOT, "tests", "fixtures", "rewards")

rng = np.random.default_rng(0)
n, h, w = 4, 24, 20

# Smooth random images, so SSIM sees structure rather than only noise.
a = np.stack([gaussian_filter(rng.uniform(-1, 1, (3, h, w)), (0, 1.5, 1.5)) * 3 for _ in range(n)])
a = np.clip(a, -1, 1)
b = np.empty_like(a)
b[0] = np.clip(a[0] + rng.normal(0, 0.05, a[0].shape), -1, 1)   # light noise
b[1] = np.clip(a[1] * 0.7 + 0.2, -1, 1)                         # contrast and brightness
b[2] = np.clip(a[2] + rng.normal(0, 0.4, a[2].shape), -1, 1)    # heavy noise
b[3] = np.clip(a[0][:, ::-1, :] * 1.0, -1, 1)                   # a different image
a = a.astype(np.float32)
b = b.astype(np.float32)

yy, xx = np.mgrid[0:h, 0:w]
mask = np.zeros((n, 1, h, w), np.float32)
mask[0, 0, 4:14, 3:12] = 1                                       # a box
mask[1, 0] = (((yy - 12) / 7.0) ** 2 + ((xx - 9) / 5.0) ** 2 <= 1)  # an ellipse
mask[2, 0, 0:4, 0:6] = 1                                         # a corner, within the border
mask[3, 0] = rng.uniform(0, 1, (h, w)) > 0.5                     # scattered pixels

A = a.astype(np.float64)
B = b.astype(np.float64)
M = mask.astype(np.float64)

psnr = [peak_signal_noise_ratio(A[i], B[i], data_range=2.0) for i in range(n)]
a01, b01 = (A + 1) / 2, (B + 1) / 2
ssim = []
ssim_inside = []
for i in range(n):
    s, full = structural_similarity(
        a01[i], b01[i], gaussian_weights=True, sigma=1.5, use_sample_covariance=False,
        data_range=1.0, channel_axis=0, full=True)
    ssim.append(s)
    crop = full[:, 5:-5, 5:-5]
    wgt = gaussian_filter(M[i, 0], 1.5, truncate=3.5)[5:-5, 5:-5]
    ssim_inside.append((crop * wgt).sum() / (3 * wgt.sum()))
keep = 1 - M
masked_mse = [((keep[i] * (A[i] - B[i]) ** 2).sum() / (3 * keep[i].sum())) for i in range(n)]

os.makedirs(OUT, exist_ok=True)
t = lambda x: torch.tensor(np.ascontiguousarray(x), dtype=torch.float32)
save_file({
    "a": t(a), "b": t(b), "mask": t(mask),
    "psnr": t(psnr), "ssim": t(ssim), "masked_mse": t(masked_mse), "ssim_inside": t(ssim_inside),
}, os.path.join(OUT, "case.safetensors"))
print("psnr", np.round(psnr, 6))
print("ssim", np.round(ssim, 6))
print("ssim_inside", np.round(ssim_inside, 6))
print("masked_mse", np.round(masked_mse, 6))

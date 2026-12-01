"""Load target images and save images / phase maps.

Built-in test images (no download; they ship with matplotlib or are generated):
  hopper  - photo of Grace Hopper (natural image, faces, texture)
  terrain - Jacksboro fault elevation map (smooth gradients)
  chart   - synthetic resolution chart: Siemens star, bar groups, intensity ramp (sharp edges)
Anything else is treated as a file path.
"""

import math
from pathlib import Path

import matplotlib.cbook as cbook
import numpy as np
import torch
from PIL import Image

BUILTIN_IMAGES = ("hopper", "terrain", "chart")


def _chart(n=512):
    y, x = np.mgrid[0:n, 0:n] / n
    img = np.zeros((n, n))
    # Siemens star: 36 spokes, finer towards the centre -> shows resolution limit vs radius.
    cy, cx, r = 0.4, 0.4, 0.33
    rr, th = np.hypot(x - cx, y - cy), np.arctan2(y - cy, x - cx)
    img[rr < r] = (np.sin(36 * th) > 0)[rr < r]
    # Bar groups with periods 2..32 px on the right.
    for i, period in enumerate([2, 4, 8, 16, 32]):
        rows = slice(int(n * (0.06 + 0.16 * i)), int(n * (0.06 + 0.16 * i + 0.12)))
        cols = np.arange(int(n * 0.8), int(n * 0.97))
        img[rows, cols] = ((cols // (period // 2)) % 2)[None, :]
    # Linear intensity ramp along the bottom.
    img[int(n * 0.84) : int(n * 0.95), int(n * 0.05) : int(n * 0.95)] = x[0, int(n * 0.05) : int(n * 0.95)]
    return Image.fromarray((img * 255).astype(np.uint8))


def _open(name):
    if name == "hopper":
        return Image.open(cbook.get_sample_data("grace_hopper.jpg"))
    if name == "terrain":
        e = cbook.get_sample_data("jacksboro_fault_dem.npz")["elevation"].astype(np.float64)
        return Image.fromarray(((e - e.min()) / (e.max() - e.min()) * 255).astype(np.uint8))
    if name == "chart":
        return _chart()
    return Image.open(name)


def load_image(name, size=(512, 512), color=False):
    """Grayscale (or RGB if color) image as a (1, 1 or 3, H, W) float32 tensor in [0, 1], centre-cropped to size's aspect and resized.

    ponytail: pixel values are used directly as linear intensity (no sRGB->linear gamma). Fine for
    comparing algorithms; add the conversion if we ever compare against perceptual/display numbers.
    """
    im = _open(name).convert("RGB" if color else "L")
    h, w = size
    W, H = im.size
    if W / H > w / h:  # too wide: crop width
        cw = round(H * w / h)
        im = im.crop(((W - cw) // 2, 0, (W - cw) // 2 + cw, H))
    else:
        ch = round(W * h / w)
        im = im.crop((0, (H - ch) // 2, W, (H - ch) // 2 + ch))
    im = im.resize((w, h), Image.Resampling.BICUBIC)
    a = torch.from_numpy(np.asarray(im, dtype=np.float32) / 255)
    return a.permute(2, 0, 1)[None] if color else a[None, None]


def wrap_phase(phase):
    """Wrap radians to [-pi, pi). Phase is 2*pi-periodic, so this doesn't change the light."""
    return torch.remainder(phase + math.pi, 2 * math.pi) - math.pi


def save_gray(path, img):
    """Save a (.., H, W) tensor in [0, 1] as an 8-bit PNG."""
    a = img.detach().cpu().squeeze().clamp(0, 1).numpy()
    Image.fromarray((a * 255).round().astype(np.uint8)).save(Path(path))


def save_phase(path, phase):
    """Save a phase map as the 8-bit pattern an SLM would show: [-pi, pi) -> 0..255."""
    save_gray(path, (wrap_phase(phase) + math.pi) / (2 * math.pi))

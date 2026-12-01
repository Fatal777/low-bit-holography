"""Physical and run parameters, plus device/seed helpers.

Defaults follow the Neural Holography setup (Peng et al. 2020): a 6.4 um pitch,
1080x1920 phase SLM lit by R/G/B lasers, image plane ~20 cm away. We develop on
512x512 crops with green light only.

TODO: check these numbers against the paper's Appendix B and note differences.
"""

import random
from dataclasses import dataclass

import numpy as np
import torch

WAVELENGTHS_M = {"r": 638e-9, "g": 520e-9, "b": 450e-9}
SLM_RESOLUTION_FULL = (1080, 1920)


@dataclass
class Config:
    wavelength_m: float = WAVELENGTHS_M["g"]
    pixel_pitch_m: float = 6.4e-6
    distance_m: float = 0.20
    resolution: tuple[int, int] = (512, 512)  # (H, W) dev crop
    seed: int = 0
    # Iterative algorithms (GS, SGD)
    iters: int = 500
    lr: float = 0.1  # Adam step size for SGD (radians). 0.05-0.1 work; 0.01 is too slow for 500 iters.
    # SGD init: uniform in +-(range * pi). Small range = nearly flat starting phase. A full-range
    # random start (1.0) makes a random-phase image field (speckle) and SGD stalls at ~18.5 dB
    # instead of ~26 dB on 'hopper' at 20 cm (200-iter sweep, 2026-12-01).
    init_phase_range: float = 0.1
    bits: int = 0  # SLM phase bit depth; 0 = continuous (ideal SLM)
    frames: int = 1  # time-multiplexed frames per image (SGD only)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

"""The smooth per-pixel update rule in experiments/phase4_steprule.py: lands on the SLM grid and lowers the loss."""

import math
import sys
from dataclasses import replace
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from phase4_steprule import optimise  # noqa: E402

from holo import Config  # noqa: E402
from holo.tinynet import holo_loss, recon_amp  # noqa: E402


def test_smooth_rule_on_grid_and_lowers_loss():
    torch.manual_seed(0)
    cfg = replace(Config(), bits=2)
    a = torch.rand(1, 1, 64, 64).sqrt()
    init = (torch.rand_like(a) * 2 - 1) * math.pi
    loss = lambda ph: holo_loss(recon_amp(torch.exp(1j * ph), cfg), a).item()  # noqa: E731
    out = optimise(a, cfg, init, 20, "soft", lr=0.4, soft=1.0)
    step = 2 * math.pi / 4
    assert torch.allclose(out / step, (out / step).round(), atol=1e-5)  # every pixel on one of the 4 levels
    assert loss(out) < 0.8 * loss(optimise(a, cfg, init, 0, "soft"))

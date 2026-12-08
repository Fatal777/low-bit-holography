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


def test_flip_unsticks_one_bit():
    """At 1 bit the straight-through gradient is perpendicular to the only possible jump; flips still descend."""
    torch.manual_seed(0)
    cfg = replace(Config(), bits=1)
    a = torch.rand(1, 1, 64, 64).sqrt()
    init = (torch.rand_like(a) * 2 - 1) * math.pi
    loss = lambda ph: holo_loss(recon_amp(torch.exp(1j * ph), cfg), a).item()  # noqa: E731
    out = optimise(a, cfg, init, 20, "flip", frac=0.1)
    assert torch.exp(1j * out).imag.abs().max() < 1e-5  # binary phase: the field is real (+1 or -1)
    assert loss(out) < 0.8 * loss(optimise(a, cfg, init, 0, "flip"))


def test_real_field_has_depth_mirrored_twin():
    """A 1-bit (real) SLM field gives the same intensity at +z and -z: the twin image behind the 1-bit ceiling."""
    from holo import Config
    from holo.propagation import propagate_asm

    cfg = Config()
    torch.manual_seed(0)
    u = torch.sign(torch.randn(1, 1, 64, 64)).to(torch.complex64)
    fwd = propagate_asm(u, cfg.distance_m, cfg.wavelength_m, cfg.pixel_pitch_m).abs()
    bwd = propagate_asm(u, -cfg.distance_m, cfg.wavelength_m, cfg.pixel_pitch_m).abs()
    assert torch.allclose(fwd, bwd, atol=1e-4 * fwd.max())
    v = torch.exp(1j * torch.rand(1, 1, 64, 64) * 6.28)  # a general phase field has no such symmetry
    assert not torch.allclose(propagate_asm(v, cfg.distance_m, cfg.wavelength_m, cfg.pixel_pitch_m).abs(),
                              propagate_asm(v, -cfg.distance_m, cfg.wavelength_m, cfg.pixel_pitch_m).abs(), atol=1e-2)


def test_anneal_one_bit_beats_flat_start():
    """The chord relaxation (u = tanh(x / tau) at 1 bit) ends on the binary grid and lowers the loss."""
    torch.manual_seed(0)
    cfg = replace(Config(), bits=1)
    a = torch.rand(1, 1, 64, 64).sqrt()
    init = (torch.rand_like(a) * 2 - 1) * 0.3
    loss = lambda ph: holo_loss(recon_amp(torch.exp(1j * ph), cfg), a).item()  # noqa: E731
    out = optimise(a, cfg, init, 50, "anneal", lr=0.05, tau_end=0.03)
    assert torch.exp(1j * out).imag.abs().max() < 1e-5
    assert loss(out) < 0.8 * loss(optimise(a, cfg, init, 0, "flip"))

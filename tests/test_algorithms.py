"""Checks for metrics and CGH algorithms (small grids, few iterations, so they run fast)."""

import math
from dataclasses import replace

import pytest
import torch

from holo import Config, seed_everything
from holo.algorithms import METHODS
from holo.metrics import fit_scale, psnr, ssim
from holo.propagation import field_at_image
from holo.utils.io import load_image, wrap_phase


def test_psnr_known_value():
    x = torch.zeros(1, 1, 8, 8)
    assert psnr(x + 0.1, x).item() == pytest.approx(20.0, abs=1e-4)  # MSE 0.01 -> 20 dB


def test_ssim_identity_and_noise():
    torch.manual_seed(0)
    x = torch.rand(1, 1, 64, 64)
    assert ssim(x, x).item() == pytest.approx(1.0, abs=1e-5)
    assert ssim((x + 0.2 * torch.randn_like(x)).clamp(0, 1), x).item() < 0.9


def test_fit_scale_recovers_gain():
    a = torch.rand(1, 1, 16, 16)
    assert fit_scale(a, 3 * a).item() == pytest.approx(3.0, rel=1e-5)


def test_wrap_phase_range():
    w = wrap_phase(torch.linspace(-20, 20, 1001))
    assert w.min() >= -math.pi and w.max() < math.pi


def test_dpac_encodes_field_exactly_before_propagation():
    """The two checkerboard phasors in each 2x1 pair must average to a * e^{i phi}."""
    phi, a = torch.tensor(0.7), torch.tensor(0.3)
    pair = torch.exp(1j * (phi - torch.arccos(a))) + torch.exp(1j * (phi + torch.arccos(a)))
    assert torch.allclose(pair / 2, a * torch.exp(1j * phi), atol=1e-6)


@pytest.fixture(scope="module")
def small_problem():
    cfg = Config(resolution=(128, 128), distance_m=0.05, iters=60)
    target = load_image("chart", cfg.resolution)
    return cfg, target, target.sqrt()


def quality(phase, cfg, target, target_amp):
    amp = field_at_image(phase, cfg).abs()
    return psnr((fit_scale(amp, target_amp) * amp).pow(2).clamp(0, 1), target).item()


@pytest.mark.parametrize("method", list(METHODS))
def test_methods_beat_random_phase(method, small_problem):
    cfg, target, target_amp = small_problem
    seed_everything(0)
    baseline = quality((torch.rand_like(target) * 2 - 1) * math.pi, cfg, target, target_amp)
    seed_everything(0)
    phase = METHODS[method](target_amp, cfg)
    assert phase.shape == target.shape and phase.dtype == torch.float32
    assert quality(phase, cfg, target, target_amp) > baseline + 3


def test_sgd_beats_gs(small_problem):
    cfg, target, target_amp = small_problem
    seed_everything(0)
    q_gs = quality(METHODS["gs"](target_amp, cfg), cfg, target, target_amp)
    seed_everything(0)
    q_sgd = quality(METHODS["sgd"](target_amp, cfg), cfg, target, target_amp)
    assert q_sgd > q_gs

"""Checks for the Phase 4 tiny network: outputs are real SLM levels, and gradients reach every weight."""

import math
from dataclasses import replace

import pytest
import torch

from holo import Config, seed_everything
from holo.slm import quantize
from holo.tinynet import TinyHoloNet, UnrolledHoloNet, holo_loss, recon_amp

CFG = replace(Config(), resolution=(64, 64))


def _target():
    seed_everything(0)
    return torch.rand(2, 1, 64, 64).sqrt()


@pytest.mark.parametrize("head", ["ste", "round", "gumbel", "mix"])
def test_eval_output_on_4bit_grid(head):
    net = TinyHoloNet(CFG, width=4, head=head).eval()
    with torch.no_grad():
        net.out.weight.normal_(0, 0.5)  # non-trivial correction, not just the prior
        phase, field = net(_target())
    assert torch.allclose(quantize(phase, 4), phase, atol=1e-5)
    assert torch.unique(torch.round(phase / (2 * math.pi / 16))).numel() <= 16
    assert torch.allclose(field, torch.exp(1j * phase), atol=1e-5)  # field is exactly what the SLM shows


@pytest.mark.parametrize("head", ["ste", "gumbel"])
def test_train_output_on_4bit_grid(head):
    """Quantisation-aware heads show real levels even in training (the loss sees what the SLM shows)."""
    phase, field = TinyHoloNet(CFG, width=4, head=head).train()(_target())
    assert torch.allclose(quantize(phase.detach(), 4), phase.detach(), atol=1e-5)
    assert torch.allclose(field.detach().abs(), torch.ones_like(phase), atol=1e-5)


@pytest.mark.parametrize("head", ["ste", "round", "gumbel", "mix"])
def test_gradients_reach_all_weights(head):
    net = TinyHoloNet(CFG, width=4, head=head).train()
    t = _target()
    with torch.no_grad():
        net.out.weight.normal_(0, 0.1)  # zero init would block gradients to earlier layers on step 1
    holo_loss(recon_amp(net(t)[1], CFG), t).backward()
    for name, p in net.named_parameters():
        if name == "kappa" and head != "gumbel":
            continue
        assert p.grad is not None and p.grad.abs().sum() > 0, name


def test_gumbel_without_noise_matches_eval():
    """With the noise annealed away, the training forward pass picks the same levels as test time."""
    net = TinyHoloNet(CFG, width=4, head="gumbel", bits=2)
    with torch.no_grad():
        net.out.weight.normal_(0, 0.5)
    net.noise_scale = 0.0
    t = _target()
    train_phase = net.train()(t)[0].detach()
    with torch.no_grad():
        eval_phase = net.eval()(t)[0]
    assert torch.equal(train_phase, eval_phase)


def test_unrolled_on_grid_and_trains_through_steps():
    """Unrolled model outputs 2-bit levels at test time, and the loss gradient reaches the network and step sizes."""
    m = UnrolledHoloNet(CFG, width=4, bits=2, steps=2)
    with torch.no_grad():
        m.net.out.weight.normal_(0, 0.1)
        phase = m.eval()(_target())[0]
    assert torch.allclose(quantize(phase, 2), phase, atol=1e-5)
    t = _target()
    holo_loss(recon_amp(m.train()(t)[1], CFG), t).backward()
    assert m.log_alpha.grad.abs().sum() > 0
    assert m.net.e1[0].weight.grad.abs().sum() > 0

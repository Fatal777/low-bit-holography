"""Gradient-descent phase optimisation, the "Neural Holography" idea (Peng et al. 2020).

The forward model P_z (FFT, multiply, inverse FFT) is differentiable, so treat the SLM
phase as a trainable tensor and let autograd + Adam minimise

    loss = MSE( s * |P_z(exp(i*phi))|,  target_amp )

s is one global brightness scale. We solve it in closed form each step
(s = <|u|, a> / <|u|, |u|>, the least-squares fit), so the optimiser only has to get
the *shape* right. s is detached: at the optimum dLoss/ds = 0, so letting gradients
flow through s would change nothing (envelope theorem).

Unlike GS, this optimises exactly the quantity we care about and can trade a little
error in one place for less elsewhere (e.g. dump unwanted light outside the window),
which is why it reaches better minima.

Phase 3 extensions (all optional, defaults reproduce the plain 2D case):
  cfg.bits    - SLM bit depth; the forward pass uses the quantised phase (straight-through estimator).
  cfg.frames  - K frames optimised jointly so their *time-averaged* intensity matches the target
                (time-multiplexed holography, Choi et al. 2022).
  planes      - list of (distance_m, mask) to optimise several depths at once; each plane's loss only
                counts pixels inside its mask (where that plane's content should be in focus).
"""

import math

import torch
import torch.nn.functional as F

from holo.metrics import fit_scale
from holo.propagation import perceived_amp
from holo.slm import quantize, quantize_ste


def sgd(target_amp, cfg, planes=None, init=None):
    """Returns the (quantised, if cfg.bits) phase of shape (cfg.frames, C, H, W).

    init: optional starting phase (e.g. a network's output) instead of the small random start.
    """
    planes = planes or [(cfg.distance_m, None)]
    masks = torch.cat([torch.ones_like(target_amp) if m is None else m.expand_as(target_amp) for _, m in planes])
    target = target_amp * masks  # (P, C, H, W)
    shape = (cfg.frames, *target_amp.shape[1:])
    if init is None:
        init = (torch.rand(shape, device=target_amp.device) * 2 - 1) * math.pi * cfg.init_phase_range
    phase = init.detach().clone().expand(shape).contiguous().requires_grad_()
    opt = torch.optim.Adam([phase], lr=cfg.lr)
    for _ in range(cfg.iters):
        slm = quantize_ste(phase, cfg.bits)
        amp = torch.cat([perceived_amp(slm, cfg, z) for z, _ in planes]) * masks
        loss = F.mse_loss(fit_scale(amp, target).detach() * amp, target)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return quantize(phase.detach(), cfg.bits)

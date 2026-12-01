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
"""

import math

import torch
import torch.nn.functional as F

from holo.metrics import fit_scale
from holo.propagation import field_at_image


def sgd(target_amp, cfg):
    phase = ((torch.rand_like(target_amp) * 2 - 1) * math.pi * cfg.init_phase_range).requires_grad_()
    opt = torch.optim.Adam([phase], lr=cfg.lr)
    for _ in range(cfg.iters):
        amp = field_at_image(phase, cfg).abs()
        loss = F.mse_loss(fit_scale(amp, target_amp).detach() * amp, target_amp)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return phase.detach()

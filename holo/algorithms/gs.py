"""Gerchberg-Saxton (GS), 1972: alternating projections between the SLM and image planes.

The idea: we know two facts about the field we want, one in each plane.
  - At the SLM: its amplitude must be 1 everywhere (phase-only device, uniform laser).
  - At the image: its amplitude must equal the target amplitude.
Neither plane constrains the phase. So bounce back and forth, each time keeping the
phase we have and overwriting the amplitude with the known one:

    image  = P_z(exp(i*phi))                         # forward
    image  = target_amp * exp(i*angle(image))        # enforce image amplitude
    slm    = P_-z(image)                             # backward
    phi    = angle(slm)                              # enforce SLM amplitude = 1

Each step is a projection onto a constraint set; the error never increases, but the
sets aren't convex, so GS stalls in a local minimum (usually with speckle).
"""

import math

import torch

from holo.propagation import field_at_image, propagate_asm


def gs(target_amp, cfg):
    phase = (torch.rand_like(target_amp) * 2 - 1) * math.pi  # random start, classic GS
    for _ in range(cfg.iters):
        image = field_at_image(phase, cfg)
        image = target_amp * torch.exp(1j * image.angle())
        phase = propagate_asm(image, -cfg.distance_m, cfg.wavelength_m, cfg.pixel_pitch_m).angle()
    return phase

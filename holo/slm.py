"""SLM hardware limits: finite phase levels (bit depth).

A real SLM pixel can't show any phase; it has 2^bits evenly spaced levels across one
full cycle (2*pi). An 8-bit SLM has 256 levels (step 0.025 rad, basically continuous);
a 2-bit one only 4 (0, pi/2, pi, 3pi/2), which is a very coarse approximation.
Fast SLMs (e.g. micro-mirror based, kHz frame rates) often have few levels, which
is why low-bit hologram quality matters.

Optimising through quantisation: rounding has zero gradient almost everywhere, so
autograd can't learn through it directly. The straight-through estimator (STE) cheats:
the forward pass uses the rounded phase (so the loss sees what the SLM really shows),
the backward pass pretends rounding was the identity (so gradients reach the
underlying continuous phase). Simple and works well in practice.
"""

import math

import torch


def quantize(phase, bits):
    """Round to the nearest of 2^bits levels k * 2*pi/2^bits, wrapped to [-pi, pi). bits=0 = continuous."""
    if not bits:
        return phase
    levels = 2**bits
    step = 2 * math.pi / levels
    # Wrap the integer level index, not the float phase, so each level is exactly one value.
    k = torch.remainder((phase / step).round() + levels // 2, levels) - levels // 2  # in [-L/2, L/2)
    return k * step


def quantize_ste(phase, bits):
    """Quantised value in the forward pass, identity gradient in the backward pass."""
    if not bits:
        return phase
    return phase + (quantize(phase, bits) - phase).detach()


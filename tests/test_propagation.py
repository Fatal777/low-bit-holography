"""Physics checks for the angular spectrum method (ASM).

Most tests use a Gaussian beam because it is the one field whose propagation
has a clean closed-form answer, and it stays compact (doesn't hit the grid edges).
"""

import math

import pytest
import torch

from holo.propagation import propagate_asm

WL = 520e-9  # green, m
DX = 6.4e-6  # SLM pixel pitch, m
N = 512


def coords(n=N, dx=DX):
    x = (torch.arange(n, dtype=torch.float64) - n // 2) * dx
    return torch.meshgrid(x, x, indexing="ij")  # Y, X


def gaussian(w0):
    """Field amplitude exp(-r^2/w0^2), so intensity is exp(-2 r^2/w0^2): w0 is the 1/e^2 intensity radius."""
    Y, X = coords()
    return torch.exp(-(X**2 + Y**2) / w0**2).to(torch.complex64)[None, None]


def energy(u):
    return (u.abs() ** 2).sum().item()


def test_energy_conservation():
    u0 = gaussian(100e-6)
    u1 = propagate_asm(u0, 0.05, WL, DX)
    assert energy(u1) == pytest.approx(energy(u0), rel=1e-4)


def test_reversibility():
    u0 = gaussian(100e-6)
    back = propagate_asm(propagate_asm(u0, 0.20, WL, DX), -0.20, WL, DX)
    assert torch.allclose(back, u0, atol=1e-4)


def test_z0_is_identity():
    torch.manual_seed(0)
    u0 = torch.randn(1, 1, N, N, dtype=torch.complex64)  # random field: every frequency present
    assert torch.allclose(propagate_asm(u0, 0.0, WL, DX), u0, atol=1e-5)


@pytest.mark.parametrize("z", [0.02, 0.05, 0.10, 0.20])
def test_gaussian_beam_width(z):
    """Analytic Gaussian beam: w(z) = w0 * sqrt(1 + (z/zR)^2), Rayleigh range zR = pi w0^2 / lambda."""
    w0 = 50e-6
    I = propagate_asm(gaussian(w0), z, WL, DX).abs()[0, 0].double() ** 2
    Y, X = coords()
    # For intensity exp(-2x^2/w^2) the variance along x is w^2/4, so w = 2*std.
    mx = (I * X).sum() / I.sum()
    w_sim = 2 * torch.sqrt((I * (X - mx) ** 2).sum() / I.sum()).item()
    zR = math.pi * w0**2 / WL
    w_true = w0 * math.sqrt(1 + (z / zR) ** 2)
    assert w_sim == pytest.approx(w_true, rel=0.01)


def square(a=0.25e-3):
    """Square aperture of half-width ~a (0.5 mm): sharp edges = rich frequency content."""
    Y, X = coords()
    return ((X.abs() < a) & (Y.abs() < a)).to(torch.complex64)


def rel_err(I, I_ref):
    return ((I - I_ref).norm() / I_ref.norm()).item()


def test_square_matches_analytic_fresnel():
    """Exact Fresnel-integral solution for a square aperture (valid here: angles are tiny).

    Separable: u(x, y) = e(x) e(y) / (2i) with e(x) = [C + iS](s(a - x)) - [C + iS](s(-a - x)),
    s = sqrt(2 / (lambda z)), C/S = Fresnel integrals. Intensity |u|^2 = |e(x) e(y)|^2 / 4.
    """
    sp = pytest.importorskip("scipy.special")
    z = 0.05
    x = coords()[1][0]
    a = (x.abs() < 0.25e-3).sum().item() * DX / 2  # half-width of the *sampled* aperture
    s = math.sqrt(2 / (WL * z))
    S1, C1 = sp.fresnel(s * (a - x.numpy()))
    S2, C2 = sp.fresnel(s * (-a - x.numpy()))
    e = torch.tensor((C1 - C2) + 1j * (S1 - S2))
    I_true = (e[:, None] * e[None, :]).abs() ** 2 / 4
    I = propagate_asm(square()[None, None], z, WL, DX)[0, 0].abs().double() ** 2
    assert rel_err(I, I_true) < 0.01


def test_matches_odak():
    """Cross-check against odak's band-limited ASM.

    Tolerance is 5%, not ~0.1%, on purpose: odak 0.2.7 samples its transfer function on a
    linspace grid offset by ~half a frequency bin from the FFT's true frequencies (k / (N*pitch)).
    Rebuilding odak's kernel on that grid reproduces odak to 0.1%; against the analytic
    Fresnel solution above, ours is off by ~0.3% and odak by ~3.8%.
    """
    wave = pytest.importorskip("odak.learn.wave")
    u0, z = square(), 0.05
    ours = propagate_asm(u0[None, None], z, WL, DX)[0, 0]
    theirs = wave.propagate_beam(
        u0, 2 * math.pi / WL, z, DX, WL,
        propagation_type="Bandlimited Angular Spectrum", zero_padding=[True, False, True],
    )
    assert rel_err(ours.abs() ** 2, theirs.abs() ** 2) < 0.05

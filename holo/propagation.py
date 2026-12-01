"""Free-space propagation of coherent light with the angular spectrum method (ASM).

The physics in plain words
--------------------------
A monochromatic (single-wavelength) light field in a plane is described by a
complex number per pixel: the magnitude is the wave's amplitude (sqrt of
brightness), the angle is its phase (where in its oscillation the wave is).

Key idea: any field can be written as a sum of *plane waves*, each one tilted at
a different angle. A plane wave tilted so it repeats every 1/fx metres across the
plane has *spatial frequency* fx (cycles per metre). So the 2D Fourier transform
of the field = "how much of each tilted plane wave it contains". This list of
plane waves is called the field's **angular spectrum**.

Plane waves are easy to propagate: travelling a distance z, a wave tilted with
frequencies (fx, fy) just picks up a phase delay 2*pi*z*fz, where
fz = sqrt(1/lambda^2 - fx^2 - fy^2) is its frequency along the propagation axis
(the three components must satisfy fx^2 + fy^2 + fz^2 = 1/lambda^2, because the
total wave has wavelength lambda). So propagation is

    u_z = IFFT( FFT(u_0) * H ),   H(fx, fy) = exp(i * 2*pi * z * fz)

H is the **transfer function**. This is exact for scalar waves; no small-angle
(Fresnel) approximation. Negative z just runs the same thing backwards.

If fx^2 + fy^2 > 1/lambda^2, fz is imaginary: that component is **evanescent**,
it decays within a wavelength and never reaches the image plane, so we zero it.
(With a 6.4 um pitch and visible light this never happens: the finest pattern
the grid can hold, 1/(2*pitch) ~ 78 cycles/mm, is far below 1/lambda ~ 1900.)

Why zero-pad
------------
The FFT treats the image as if it tiles the plane periodically. Multiplying by H
in frequency space is a *circular* convolution in real space: light that spreads
off the right edge re-enters on the left. Padding the field with zeros to 2x its
size (1/4 of it is real content) gives spreading light empty space to land in,
so the wrap-around doesn't pollute the region we crop back out. That's the
light that actually reaches our window; light that leaves it is lost, as it
would be in a real system with a finite sensor.

Why band-limit (Matsushima & Shimobaba, 2009)
---------------------------------------------
H's phase 2*pi*z*fz changes faster with fx the larger z is. Once it changes by
more than pi between neighbouring frequency samples, the sampled H is aliased:
it describes light leaving at angles so steep it would travel further sideways
than our (padded) window is wide. Aliased H puts that light in the wrong place
as ghost copies and noise. Fix: only keep frequencies with

    |fx| < f_limit = 1 / (lambda * sqrt((2 * df * z)^2 + 1)),   df = 1 / (N_padded * pitch)

(df is the frequency-sample spacing). Equivalently: drop plane waves whose angle
would carry them out of the computational window within distance z. At our
defaults (512 px padded to 1024, 6.4 um, 520 nm, 20 cm) f_limit ~ 31 cycles/mm,
well under the grid's 78 cycles/mm Nyquist limit, so this matters in practice.

Numerical note: the phase 2*pi*z*fz is huge (~2.4 million rad at 20 cm). float32
has only ~7 significant digits, which would leave ~0.1 rad of rounding error per
frequency, so we build H in float64 and cast to complex64 at the end.
"""

import math
from functools import lru_cache

import torch
import torch.nn.functional as F


@lru_cache(maxsize=16)  # iterative methods call this hundreds of times with the same arguments
def transfer_function(shape, z, wavelength, pitch, band_limit=True, device=None):
    """ASM transfer function H(fx, fy) for an (H, W) grid, in unshifted FFT order (complex64).

    Built on the CPU in float64 and moved to `device` at the end: Apple's MPS GPU backend has no float64.
    """
    ny, nx = shape
    fy = torch.fft.fftfreq(ny, d=pitch, dtype=torch.float64)
    fx = torch.fft.fftfreq(nx, d=pitch, dtype=torch.float64)
    FY, FX = torch.meshgrid(fy, fx, indexing="ij")
    fz_sq = 1 / wavelength**2 - FX**2 - FY**2
    keep = fz_sq > 0  # evanescent components dropped
    if band_limit:
        fy_lim = 1 / (wavelength * math.sqrt((2 * z / (ny * pitch)) ** 2 + 1))
        fx_lim = 1 / (wavelength * math.sqrt((2 * z / (nx * pitch)) ** 2 + 1))
        keep &= (FX.abs() < fx_lim) & (FY.abs() < fy_lim)
    phase = 2 * math.pi * z * torch.sqrt(fz_sq.clamp(min=0))
    return torch.polar(keep.double(), phase).to(torch.complex64).to(device)


def propagate_asm(field, z, wavelength, pitch, pad=True, band_limit=True):
    """Propagate a complex field a distance z (metres; negative = backwards) through free space.

    field: complex tensor (..., H, W), e.g. (B, C, H, W). Returns the same shape.
    pad: zero-pad to 2x (avoids circular wrap-around). band_limit: Matsushima-Shimobaba
    anti-aliasing. See module docstring for the physics.
    """
    ny, nx = field.shape[-2:]
    if pad:
        py, px = ny // 2, nx // 2
        field = F.pad(field, (px, nx - px, py, ny - py))
    H = transfer_function(field.shape[-2:], z, wavelength, pitch, band_limit, field.device)
    out = torch.fft.ifft2(torch.fft.fft2(field) * H)
    if pad:
        out = out[..., py : py + ny, px : px + nx]
    return out


def field_at_image(phase, cfg, z=None):
    """Simulated display: a unit-amplitude plane wave hits the phase-only SLM, giving the field
    exp(i*phase) right after it, which then travels z (default cfg.distance_m) to the image plane."""
    z = cfg.distance_m if z is None else z
    return propagate_asm(torch.exp(1j * phase), z, cfg.wavelength_m, cfg.pixel_pitch_m)


def perceived_amp(phase, cfg, z=None):
    """Amplitude the eye perceives from K frames shown in quick succession (phase: (K, C, H, W)).

    The eye integrates *intensity* over time, so frames add as sqrt(mean_k |u_k|^2), not as fields.
    Different frames are never shown at the same instant, so they can't interfere with each other.
    """
    u = field_at_image(phase, cfg, z)
    if u.shape[0] == 1:
        return u.abs()
    return ((u.abs() ** 2).mean(0, keepdim=True) + 1e-12).sqrt()  # eps keeps sqrt's gradient finite at 0

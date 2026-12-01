"""Phase 1 exit figure: diffraction of a square aperture at several distances.

Top row: |field| (amplitude) from our ASM. Bottom row: intensity along the centre
line, ASM (solid) vs the analytic Fresnel-integral solution (dashed).

Run: python experiments/square_aperture.py
"""

import json
import math
from dataclasses import asdict
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from scipy.special import fresnel

from holo import Config, propagate_asm, seed_everything

DISTANCES_M = [0.0, 0.01, 0.05, 0.20, 0.50]
HALF_WIDTH_M = 0.25e-3  # 0.5 mm square


def analytic_line_intensity(x, a, z, wavelength):
    """Fresnel solution |u(x, 0)|^2 for a square of half-width a, unit input amplitude."""
    def edge(xx):
        if z == 0:
            return (xx.abs() < a).to(torch.complex128) * (1 + 1j)  # |.|^2/2 per axis -> 1 inside
        s = math.sqrt(2 / (wavelength * z))
        S1, C1 = fresnel(s * (a - xx.numpy()))
        S2, C2 = fresnel(s * (-a - xx.numpy()))
        return torch.tensor((C1 - C2) + 1j * (S1 - S2))
    return ((edge(x) * edge(torch.zeros(1))).abs() ** 2 / 4).numpy()


def main():
    cfg = Config()
    seed_everything(cfg.seed)
    n = cfg.resolution[0]
    dx = cfg.pixel_pitch_m
    x = (torch.arange(n, dtype=torch.float64) - n // 2) * dx
    Y, X = torch.meshgrid(x, x, indexing="ij")
    u0 = ((X.abs() < HALF_WIDTH_M) & (Y.abs() < HALF_WIDTH_M)).to(torch.complex64)[None, None]
    a = (x.abs() < HALF_WIDTH_M).sum().item() * dx / 2  # half-width actually sampled

    out_dir = Path("results") / f"{date.today():%Y-%m-%d}_square-aperture"
    out_dir.mkdir(parents=True, exist_ok=True)

    extent_mm = [x[0] * 1e3, x[-1] * 1e3, x[-1] * 1e3, x[0] * 1e3]
    fig, axes = plt.subplots(2, len(DISTANCES_M), figsize=(4 * len(DISTANCES_M), 7.5))
    metrics = {}
    for i, z in enumerate(DISTANCES_M):
        u = propagate_asm(u0, z, cfg.wavelength_m, dx)[0, 0]
        amp = u.abs()
        fresnel_number = a**2 / (cfg.wavelength_m * z) if z else math.inf
        axes[0, i].imshow(amp, cmap="gray", extent=extent_mm)
        axes[0, i].set_title(f"z = {z * 100:g} cm   (N_F = {fresnel_number:.2g})")
        axes[0, i].set_xlabel("x (mm)")

        I_line = (amp[n // 2] ** 2).numpy()
        I_true = analytic_line_intensity(x, a, z, cfg.wavelength_m)
        err = float(((I_line - I_true) ** 2).sum() ** 0.5 / (I_true**2).sum() ** 0.5)
        metrics[f"{z:g}"] = {"fresnel_number": fresnel_number, "centre_line_rel_err": err}
        axes[1, i].plot(x * 1e3, I_line, label="our ASM")
        axes[1, i].plot(x * 1e3, I_true, "--", label="analytic Fresnel")
        axes[1, i].set_title(f"centre line, rel. err {err:.1%}")
        axes[1, i].set_xlabel("x (mm)")
    axes[0, 0].set_ylabel("y (mm)  —  |field|")
    axes[1, 0].set_ylabel("intensity (input = 1)")
    axes[1, 0].legend()
    fig.suptitle(f"0.5 mm square aperture, λ = {cfg.wavelength_m * 1e9:.0f} nm, pitch = {dx * 1e6:.1f} µm, {n}×{n}")
    fig.tight_layout()
    fig.savefig(out_dir / "square_aperture.png", dpi=110)

    (out_dir / "config.json").write_text(
        json.dumps({**asdict(cfg), "distances_m": DISTANCES_M, "half_width_m": HALF_WIDTH_M}, indent=2)
    )
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
    print(f"saved to {out_dir}")


if __name__ == "__main__":
    main()

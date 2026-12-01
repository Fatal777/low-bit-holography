"""Figures: per-run panel (target / reconstruction / phase / error) and a method comparison grid."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from holo.utils.io import wrap_phase


def _np(t):
    return t.detach().cpu().squeeze().numpy()


def run_figure(path, target, recon, phase, title=""):
    fig, ax = plt.subplots(1, 4, figsize=(16, 4.4))
    ax[0].imshow(_np(target), cmap="gray", vmin=0, vmax=1)
    ax[0].set_title("target intensity")
    ax[1].imshow(_np(recon), cmap="gray", vmin=0, vmax=1)
    ax[1].set_title("reconstruction")
    im = ax[2].imshow(_np(wrap_phase(phase)), cmap="twilight", vmin=-3.1416, vmax=3.1416)
    ax[2].set_title("SLM phase (rad)")
    fig.colorbar(im, ax=ax[2], fraction=0.046)
    im = ax[3].imshow(_np(recon - target), cmap="RdBu_r", vmin=-0.5, vmax=0.5)
    ax[3].set_title("error (recon - target)")
    fig.colorbar(im, ax=ax[3], fraction=0.046)
    for a in ax:
        a.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def comparison_figure(path, rows, methods):
    """rows: list of (image_name, target, {method: (recon, metrics_dict)})."""
    fig, ax = plt.subplots(len(rows), len(methods) + 1, figsize=(3.6 * (len(methods) + 1), 3.8 * len(rows)), squeeze=False)
    for r, (name, target, results) in enumerate(rows):
        ax[r, 0].imshow(_np(target), cmap="gray", vmin=0, vmax=1)
        ax[r, 0].set_title(f"{name}: target")
        for c, m in enumerate(methods, start=1):
            recon, met = results[m]
            ax[r, c].imshow(_np(recon), cmap="gray", vmin=0, vmax=1)
            ax[r, c].set_title(f"{m.upper()}  {met['psnr']:.1f} dB / SSIM {met['ssim']:.2f}")
    for a in ax.flat:
        a.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)

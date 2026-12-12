"""Phase 4: example reconstructions and SSIM for the main methods at 1 and 2 bits.

Re-runs the K = 500, random-start optimisations with the hyperparameters already picked on the validation images
(read from the saved metrics, so no new tuning), and evaluates the trained STE and mix networks. It reports
per-image PSNR and SSIM on the 20 test images and draws side-by-side reconstructions. LPIPS needs the optional 'perceptual' dependencies (pyproject.toml).

  .venv/bin/python experiments/phase4_examples.py
"""

import json
import math
from dataclasses import replace
from datetime import date
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

import lpips

from holo import Config, seed_everything
from holo.metrics import psnr, ssim
from holo.tinynet import TinyHoloNet, recon_amp
from phase4_steprule import optimise
from phase4_train import centre_crop, load_images, perceived, pick_device

R = Path("results")
K = 500
# (label, kind, source): kind "opt" = iterative rule (source = metrics dir, rule); kind "net" = network ckpt dir
METHODS = {
    1: [("STE network", "net", ("2026-12-08_phase4-ste-w8-b1-c512-s10k", "ste")),
        ("mix network", "net", ("2026-12-08_phase4-mix-w8-b1-c512-s10k", "mix")),
        ("Adam-STE, 500 steps", "opt", ("2026-12-08_phase4-steprule-b1", "adam-cos")),
        ("flip, 500 steps", "opt", ("2026-12-08_phase4-steprule-b1-flatstart", "flip")),
        ("anneal, 500 steps", "opt", ("2026-12-08_phase4-steprule-b1-anneal-wide", "anneal"))],
    2: [("STE network", "net", ("2026-12-01_phase4-ste-w8-b2-c512-s10k", "ste")),
        ("mix network", "net", ("2026-12-08_phase4-mix-w8-b2-c512-s10k", "mix")),
        ("Adam-STE, 500 steps", "opt", ("2026-12-08_phase4-steprule-b2", "adam-cos")),
        ("soft, 500 steps", "opt", ("2026-12-08_phase4-steprule-b2", "soft")),
        ("anneal, 500 steps", "opt", ("2026-12-08_phase4-steprule-b2-anneal-wide", "anneal"))],
}
SHOW = (3, 11)  # test images drawn in the figure


def main():
    dev = pick_device("auto")
    out = R / f"{date.today()}_phase4-examples"
    out.mkdir(parents=True, exist_ok=True)
    test = torch.cat([centre_crop(im) for im in load_images("~/datasets/DIV2K/DIV2K_valid_HR")[-20:]]).to(dev)
    # LPIPS (AlexNet, lower is better) wants RGB in [-1, 1]: repeat the grey channel
    lp_net = lpips.LPIPS(net="alex", verbose=False).to(dev).eval()
    lp = lambda x, y: lp_net(x.repeat(1, 3, 1, 1) * 2 - 1, y.repeat(1, 3, 1, 1) * 2 - 1).item()  # noqa: E731
    res, rows = {}, ["| bits | method | PSNR (dB) | SSIM | LPIPS | saved PSNR (check) |", "|---|---|---|---|---|---|"]
    for bits, methods in METHODS.items():
        cfg = replace(Config(), bits=bits)
        recons = {}
        for label, kind, (src, rule) in methods:
            if kind == "net":
                net = TinyHoloNet(cfg, 8, rule, bits).to(dev).eval()
                net.load_state_dict(torch.load(R / src / "ckpt.pt", map_location=dev)["net"])
                with torch.no_grad():
                    phase = torch.cat([net(c.sqrt())[0] for c in test.split(5)])
                saved = json.loads((R / src / "metrics.json").read_text())
                saved = saved.get("final", saved)["psnr"] if isinstance(saved, dict) else None
            else:
                m = json.loads((R / src / "metrics.json").read_text())[f"random|{K}|{rule}"]
                seed_everything(cfg.seed)
                init = (torch.rand(test.shape, device=dev) * 2 - 1) * math.pi * cfg.init_phase_range
                phase = torch.cat([optimise(c.sqrt(), cfg, s, K, rule, **m["hp"])
                                   for c, s in zip(test.split(5), init.split(5))])
                saved = m["test"]
            levels = torch.unique(torch.round(phase / (2 * math.pi / 2**bits)))
            assert levels.numel() <= 2**bits, f"{label}: not an {bits}-bit hologram"
            amps = recon_amp(torch.exp(1j * phase), cfg)
            img = torch.cat([perceived(amps[i : i + 1], t) for i, t in enumerate(test.split(1))])
            p = [psnr(img[i : i + 1], test[i : i + 1]).item() for i in range(len(test))]
            s = [ssim(img[i : i + 1], test[i : i + 1]).item() for i in range(len(test))]
            with torch.no_grad():
                q = [lp(img[i : i + 1], test[i : i + 1]) for i in range(len(test))]
            res[f"{bits}bit|{label}"] = {"psnr": float(np.mean(p)), "ssim": float(np.mean(s)),
                                         "lpips": float(np.mean(q)),
                                         "psnr_per_image": p, "ssim_per_image": s, "lpips_per_image": q,
                                         "saved_psnr": saved}
            check = "-" if saved is None else f"{saved:.2f}"
            rows.append(f"| {bits} | {label} | {np.mean(p):.2f} | {np.mean(s):.3f} | {np.mean(q):.3f} | {check} |")
            print(rows[-1], flush=True)
            recons[label] = img[list(SHOW)].cpu()

        fig, axs = plt.subplots(len(SHOW), len(methods) + 1, figsize=(2.6 * (len(methods) + 1), 3.0 * len(SHOW)))
        for r, i in enumerate(SHOW):
            axs[r, 0].imshow(test[i, 0].cpu(), cmap="gray", vmin=0, vmax=1)
            axs[r, 0].set_title("target" if r == 0 else "", fontsize=9)
            for c, (label, *_) in enumerate(methods, 1):
                key = f"{bits}bit|{label}"
                axs[r, c].imshow(recons[label][r, 0], cmap="gray", vmin=0, vmax=1)
                nums = f"{res[key]['psnr_per_image'][i]:.1f} dB / {res[key]['ssim_per_image'][i]:.2f}"
                axs[r, c].set_title(f"{label}\n{nums}" if r == 0 else nums, fontsize=8)
        for ax in axs.flat:
            ax.axis("off")
        fig.suptitle(f"{bits}-bit phase holograms (PSNR / SSIM per image)", fontsize=10)
        fig.tight_layout()
        fig.savefig(out / f"examples_{bits}bit.png", dpi=120)
        plt.close(fig)

    (out / "metrics.json").write_text(json.dumps(res, indent=2))
    (out / "table.md").write_text("Test set, 20 DIV2K crops, mean over images\n\n" + "\n".join(rows) + "\n")


if __name__ == "__main__":
    main()

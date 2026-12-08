"""Phase 4: how well does each first-order estimate predict the loss change of a real one-level jump?

An N-bit SLM pixel can only jump between levels spaced by d = 2*pi / 2^N. Two first-order predictions of the
loss change dL for one pixel jumping one level up or down:

  tangent (straight-through) : dL ~ (dL/dphi) * (+-d). It linearises in the *phase*, i.e. it moves the field
                               u = exp(i*phi) along the tangent i*u.
  chord                      : dL ~ Re(conj(dL/du) * (u_new - u)). It linearises in the *field*, along the
                               straight line from u to the level the pixel actually lands on.

The chord u*(exp(+-i*d) - 1) makes an angle of d/2 with the tangent: 90 deg at 1 bit (the tangent prediction
is identically zero for a jump to -u), 45 deg at 2 bits, 11.25 deg at 4 bits. So the tangent, which every
straight-through method uses, should become uninformative as the bit depth falls. This script checks that by
flipping single pixels and measuring the true dL.

  .venv/bin/python experiments/phase4_geometry.py
"""

import argparse
import json
import math
from dataclasses import replace
from datetime import date
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from holo import Config, seed_everything
from holo.tinynet import holo_loss, recon_amp
from phase4_steprule import flip
from phase4_train import centre_crop, load_images, pick_device


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bits", type=int, nargs="+", default=[1, 2, 4])
    ap.add_argument("--pixels", type=int, default=300, help="random pixels probed per image and state")
    ap.add_argument("--images", type=int, default=3, help="test images used (from the 20 held-out ones)")
    ap.add_argument("--data", default="~/datasets/DIV2K/DIV2K_valid_HR")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    device = pick_device(args.device)
    out = Path(f"results/{date.today()}_phase4-geometry")
    out.mkdir(parents=True, exist_ok=True)
    tests = [centre_crop(im).to(device) for im in load_images(args.data)[-20:][: args.images]]

    res = {}
    for bits in args.bits:
        cfg = replace(Config(), bits=bits)
        d = 2 * math.pi / 2**bits
        for state in ("random", "optimised"):  # a random level pattern, and one after 20 flip steps
            pred_t, pred_c, true = [], [], []
            for i, t in enumerate(tests):
                a = t.sqrt()
                seed_everything(i)
                ph = torch.randint(2**bits, a.shape, device=device).float() * d - math.pi
                if state == "optimised":
                    ph = flip(a, cfg, ph, 20, 0.3)
                ph = ph.requires_grad_()
                u = torch.exp(1j * ph)
                loss = holo_loss(recon_amp(u, cfg), a)
                g_phi, g_u = torch.autograd.grad(loss, (ph, u))
                with torch.no_grad():
                    L0 = loss.item()
                    idx = torch.randperm(a.numel(), device=device)[: args.pixels]
                    for j in idx.tolist():
                        for s in ((1,) if bits == 1 else (1, -1)):
                            p2 = ph.detach().flatten().clone()
                            p2[j] += s * d
                            u2 = torch.exp(1j * p2.view_as(ph))
                            true.append(holo_loss(recon_amp(u2, cfg), a).item() - L0)
                            pred_t.append((g_phi.flatten()[j] * s * d).item())
                            pred_c.append((g_u.flatten()[j].conj() * (u2.flatten()[j] - u.flatten()[j])).real.item())
            true, pred_t, pred_c = map(np.array, (true, pred_t, pred_c))
            key = f"{bits}bit-{state}"
            res[key] = {
                "chord_tangent_angle_deg": math.degrees(d / 2),
                "spearman_tangent": spearman(pred_t, true), "spearman_chord": spearman(pred_c, true),
                # of the jumps that truly lower the loss, how many does each estimate also call improving?
                "recall_tangent": float(((pred_t < 0) & (true < 0)).sum() / max(1, (true < 0).sum())),
                "recall_chord": float(((pred_c < 0) & (true < 0)).sum() / max(1, (true < 0).sum())),
                "n": int(len(true)),
            }
            print(key, json.dumps({k: round(v, 3) for k, v in res[key].items()}), flush=True)
            if state == "optimised":
                fig, axs = plt.subplots(1, 2, figsize=(8, 3.5), sharey=True)
                for ax, p, name in zip(axs, (pred_t, pred_c), ("tangent (straight-through)", "chord (jump)")):
                    ax.scatter(p, true, s=4, alpha=0.5)
                    lim = np.abs(true).max() * 1.1
                    ax.plot([-lim, lim], [-lim, lim], "k--", lw=0.8)
                    ax.set(title=f"{bits}-bit: {name}", xlabel="predicted loss change", ylim=(-lim, lim))
                axs[0].set_ylabel("true loss change (one pixel, one level)")
                fig.tight_layout()
                fig.savefig(out / f"predicted_vs_true_{bits}bit.png", dpi=130)
                plt.close(fig)

    (out / "metrics.json").write_text(json.dumps(res, indent=2))
    rows = ["| bits | state | chord-tangent angle | Spearman tangent | Spearman chord | recall tangent | recall chord |",
            "|---|---|---|---|---|---|---|"]
    for k, v in res.items():
        b, s = k.split("-")
        rows.append(f"| {b} | {s} | {v['chord_tangent_angle_deg']:.2f} deg | {v['spearman_tangent']:.2f} | "
                    f"{v['spearman_chord']:.2f} | {v['recall_tangent']:.2f} | {v['recall_chord']:.2f} |")
    (out / "table.md").write_text("\n".join(rows) + "\n")
    print("\n".join(rows))


if __name__ == "__main__":
    main()

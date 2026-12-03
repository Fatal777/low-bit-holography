"""Phase 4: network start + a few quantisation-aware SGD steps. Quality vs time at 2 bits.

The tiny networks stop at ~14 dB at 2 bits; SGD-STE reaches ~21 dB but needs 500 steps (seconds).
Question: if SGD-STE starts from the network's output instead of a random phase, how many steps does
it need to reach a given quality? Each SGD step = one forward + one backward propagation.

Starts compared, all followed by K steps of SGD-STE (Adam, lr 0.1, 2-bit):
  random      - the usual small random phase (plain SGD-STE, the reference)
  dpac        - continuous DPAC phase (fast closed-form start)
  net_ste     - the ste network's phase *before* rounding (keeps how close each pixel is to flipping level)
  net_round   - the round network's continuous phase
  net_gumbel  - the gumbel network's chosen levels (it has no continuous phase)

  .venv/bin/python experiments/phase4_refine.py
"""

import argparse
import json
import time
from dataclasses import asdict, replace
from datetime import date
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from holo import Config, seed_everything
from holo.algorithms import dpac, sgd
from holo.metrics import psnr, ssim
from holo.tinynet import TinyHoloNet, recon_amp
from phase4_train import centre_crop, load_images, perceived, pick_device, sync

CKPT = "results/2026-12-01_phase4-{}-w8-b2-c512-s10k/ckpt.pt"


def load_net(head, cfg, device):
    """Trained net. For ste/round, return a 'round' net in train mode: same weights, continuous phase output."""
    net = TinyHoloNet(cfg, 8, "gumbel" if head == "gumbel" else "round", 2).to(device)
    net.load_state_dict(torch.load(CKPT.format(head), map_location=device)["net"])
    return net.eval() if head == "gumbel" else net.train()  # no dropout/batch-norm, so train mode only skips rounding


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, nargs="+", default=[0, 1, 2, 5, 10, 20, 50, 100, 500])
    ap.add_argument("--n-test", type=int, default=20)
    ap.add_argument("--data", default="~/datasets/DIV2K/DIV2K_valid_HR")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--lr", type=float, default=0.1, help="Adam step size (~radians each pixel moves per step)")
    ap.add_argument("--starts", nargs="+", default=["random", "dpac", "net_ste", "net_round", "net_gumbel"])
    args = ap.parse_args()
    cfg, device = replace(Config(), bits=2, lr=args.lr), pick_device(args.device)
    out = Path(f"results/{date.today()}_phase4-refine-b2" + ("" if args.lr == 0.1 else f"-lr{args.lr:g}"))
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({"args": vars(args), "cfg": asdict(cfg)}, indent=2))

    tests = [centre_crop(im).to(device) for im in load_images(args.data)[-args.n_test :]]
    nets = {h: load_net(h, cfg, device) for h in ("ste", "round", "gumbel")}
    starts = {
        "random": lambda a: None,
        "dpac": lambda a: dpac(a, cfg),
        **{f"net_{h}": (lambda a, n=n: n(a)[0]) for h, n in nets.items()},
    }
    starts = {k: starts[k] for k in args.starts}
    per = {}
    for i, t in enumerate(tests):
        a = t.sqrt()
        for name, start in starts.items():
            for k in args.steps:
                seed_everything(cfg.seed)
                sync(device)
                t0 = time.perf_counter()
                with torch.no_grad():
                    init = start(a)
                phase = sgd(a, replace(cfg, iters=k), init=init)
                sync(device)
                dt = time.perf_counter() - t0
                I = perceived(recon_amp(torch.exp(1j * phase), cfg), t)
                per.setdefault(f"{name}@{k}", []).append(
                    {"psnr": psnr(I, t).item(), "ssim": ssim(I, t).item(), "sec": dt})
        print(f"image {i + 1}/{len(tests)}: " + ", ".join(f"{n} {per[f'{n}@{args.steps[-1]}'][-1]['psnr']:.1f}"
                                                         for n in starts), flush=True)

    mean = {k: {m: float(np.mean([r[m] for r in v])) for m in v[0]} for k, v in per.items()}
    (out / "metrics.json").write_text(json.dumps({"mean": mean, "per_image": per}, indent=2))

    rows = ["| start | " + " | ".join(f"{k} steps" for k in args.steps) + " |", "|---" * (len(args.steps) + 1) + "|"]
    fig, ax = plt.subplots(figsize=(6, 4))
    for name in starts:
        ms = [mean[f"{name}@{k}"] for k in args.steps]
        rows.append(f"| {name} | " + " | ".join(f"{m['psnr']:.2f}" for m in ms) + " |")
        ax.plot([max(m["sec"], 1e-3) * 1000 for m in ms], [m["psnr"] for m in ms], "o-", label=name)
    ax.set(xscale="log", xlabel=f"time per 512x512 hologram on {device} (ms)", ylabel="PSNR (dB)",
           title="2-bit: start + K SGD-STE steps")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "psnr_vs_time.png", dpi=150)
    times = "| start | " + " | ".join(f"{mean[f'{n}@{k}']['sec'] * 1000:.0f}" for n in ["random"] for k in args.steps)
    (out / "table.md").write_text("PSNR (dB), mean of 20 DIV2K test crops\n\n" + "\n".join(rows) +
                                  "\n\nms per hologram (random start)\n\n" + times + " |\n")
    print("\n".join(rows))


if __name__ == "__main__":
    main()

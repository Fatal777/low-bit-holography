"""Phase 4: does the update rule matter for plain iterative low-bit (2-bit) hologram optimisation?

Inside the unrolled network, replacing the sign-like per-pixel step g/|g| with the smooth step
g / (|g| + soft * rms(g)) gained +1.2 dB. Question: is that a property of the network, or of quantised
phase optimisation in general? Here there is no network, only K gradient steps from a start phase:

  adam        - Adam, constant lr (the classic SGD-STE baseline; lr 0.1 is the default elsewhere)
  adam-cos    - Adam with cosine-decayed lr (so both rules get a decaying schedule)
  soft        - phi <- phi - a_k * g / (|g| + soft * rms(g)), a_k = a0 * cosine decay over the K steps

Every rule uses the same straight-through quantised loss. Hyperparameters (lr, a0, soft) are chosen per K on
5 validation images (held-out training images), then the chosen setting is scored on the 20 test images.

  .venv/bin/python experiments/phase4_steprule.py
"""

import argparse
import itertools
import json
import math
from dataclasses import asdict, replace
from datetime import date
from pathlib import Path

import numpy as np
import torch

from holo import Config, seed_everything
from holo.metrics import psnr
from holo.slm import quantize, quantize_ste
from holo.tinynet import TinyHoloNet, holo_loss, recon_amp
from phase4_train import centre_crop, load_images, perceived, pick_device


def optimise(a, cfg, init, K, rule, lr=0.1, soft=0.3):
    """K quantisation-aware steps on target amplitude a (B,1,H,W). Returns the quantised phase."""
    phi = init.detach().clone().requires_grad_()
    if rule.startswith("adam"):
        opt = torch.optim.Adam([phi], lr=lr)
    for k in range(K):
        decay = 0.5 * (1 + math.cos(math.pi * k / K))
        loss = holo_loss(recon_amp(torch.exp(1j * quantize_ste(phi, cfg.bits)), cfg), a)
        (g,) = torch.autograd.grad(loss, phi)
        if rule.startswith("adam"):
            for grp in opt.param_groups:
                grp["lr"] = lr * (decay if rule == "adam-cos" else 1.0)
            phi.grad = g
            opt.step()
        else:
            rms = g.pow(2).mean((1, 2, 3), keepdim=True).sqrt() + 1e-12
            with torch.no_grad():
                phi -= lr * decay * g / (g.abs() + soft * rms)
    return quantize(phi.detach(), cfg.bits)


def score(phase, imgs, cfg):
    """Per-image PSNR (per-image brightness fit, like every other Phase 4 number)."""
    amps = recon_amp(torch.exp(1j * phase), cfg)
    return [psnr(perceived(amps[i : i + 1], t), t).item() for i, t in enumerate(imgs.split(1))]


GRID = {
    "adam": [dict(lr=lr) for lr in (0.01, 0.02, 0.03, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6)],
    "adam-cos": [dict(lr=lr) for lr in (0.02, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6)],
    "soft": [dict(lr=a, soft=s) for a, s in itertools.product((0.05, 0.1, 0.2, 0.4, 0.8, 1.6), (1e-3, 0.1, 0.3, 1.0, 3.0, 10.0))],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, nargs="+", default=[5, 20, 100, 500])
    ap.add_argument("--starts", nargs="+", default=["random", "net"])
    ap.add_argument("--rules", nargs="+", default=list(GRID))
    ap.add_argument("--bits", type=int, default=2)
    ap.add_argument("--n-test", type=int, default=20)
    ap.add_argument("--n-val", type=int, default=5)
    ap.add_argument("--net-ckpt", default=None, help="round-head network for the net start (default: per bit depth)")
    ap.add_argument("--data", default="~/datasets/DIV2K/DIV2K_valid_HR")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--set", nargs="*", default=[], help="Config overrides, e.g. distance_m=0.05")
    ap.add_argument("--tag", default="", help="suffix for the results folder")
    args = ap.parse_args()
    cfg, device = replace(Config(), bits=args.bits), pick_device(args.device)
    for kv in args.set:
        k, v = kv.split("=")
        cfg = replace(cfg, **{k: type(getattr(cfg, k))(v)})
    out = Path(f"results/{date.today()}_phase4-steprule-b{args.bits}{args.tag}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({"args": vars(args), "cfg": asdict(cfg), "grid": GRID}, indent=2))

    images = load_images(args.data)
    train = [im for im in images[: -args.n_test] if min(im.shape) >= 512]
    sets = {"val": torch.cat([centre_crop(im) for im in train[-args.n_val :]]).to(device),
            "test": torch.cat([centre_crop(im) for im in images[-args.n_test :]]).to(device)}

    net = TinyHoloNet(cfg, 8, "round", args.bits).to(device)  # train mode = continuous phase, no rounding
    ckpt = args.net_ckpt or {2: "results/2026-12-01_phase4-round-w8-b2-c512-s10k/ckpt.pt",
                             4: "results/2026-12-01_phase4-round-w8-b4-c512/ckpt.pt"}.get(args.bits)
    if ckpt is None:
        args.starts = [s for s in args.starts if s != "net"]  # no trained network at this bit depth
    else:
        net.load_state_dict(torch.load(ckpt, map_location=device)["net"])

    def start(name, imgs):
        if name == "net":
            with torch.no_grad():
                return net(imgs.sqrt())[0]
        seed_everything(cfg.seed)
        return (torch.rand(imgs.shape, device=device) * 2 - 1) * math.pi * cfg.init_phase_range

    def run(split, s, K, rule, hp, chunk=5):
        imgs, res = sets[split], []
        for c in imgs.split(chunk):  # chunks keep memory bounded on MPS
            res.append(optimise(c.sqrt(), cfg, start(s, c), K, rule, **hp))
        return score(torch.cat(res), imgs, cfg)

    results = {}
    for s, K, rule in itertools.product(args.starts, args.steps, args.rules):
        val = [(float(np.mean(run("val", s, K, rule, hp))), hp) for hp in GRID[rule]]
        best_val, hp = max(val, key=lambda v: v[0])
        per_image = run("test", s, K, rule, hp)
        test = float(np.mean(per_image))
        results[f"{s}|{K}|{rule}"] = {"hp": hp, "val": best_val, "test": test, "test_per_image": per_image, "val_all": val}
        print(f"{s:6s} K={K:3d} {rule:8s} best {hp} val {best_val:.2f} test {test:.2f}", flush=True)
        (out / "metrics.json").write_text(json.dumps(results, indent=2))

    rows = ["| start | rule | " + " | ".join(f"K={K}" for K in args.steps) + " |", "|---" * (len(args.steps) + 2) + "|"]
    for s, rule in itertools.product(args.starts, args.rules):
        rows.append(f"| {s} | {rule} | " + " | ".join(f"{results[f'{s}|{K}|{rule}']['test']:.2f}" for K in args.steps) + " |")
    (out / "table.md").write_text(f"{args.bits}-bit test PSNR (dB), {args.n_test} DIV2K crops; hyperparameters "
                                  f"picked per K on {args.n_val} validation images\n\n" + "\n".join(rows) + "\n")
    print("\n".join(rows))


if __name__ == "__main__":
    main()

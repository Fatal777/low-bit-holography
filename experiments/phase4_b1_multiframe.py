"""Phase 4: time-multiplexed 1-bit holograms. Can several fast binary frames beat the single-frame twin-image limit?

Why: 1-bit (binary) SLMs such as ferroelectric LCoS switch at kHz rates, so at 60 Hz video several binary frames
fit in one video frame and the eye averages their intensities. A single 1-bit frame is a real field, which
always carries a depth-mirrored twin image (see experiments/phase4_b1_baselines.py): even an unconstrained
real field stops at ~17.5 dB here. Each frame's twin is different, so averaging F jointly optimised frames
can cancel part of that background.

Methods, for F frames (each method sees the same random binary starts):
  joint anneal      - experiments/phase4_steprule.anneal (u = tanh(x / tau), tau annealed) on all F frames jointly
  joint flips       - experiments/phase4_steprule.flip on all F frames at once, loss on the averaged intensity
  independent flips - each frame flip-optimised alone for the target, then averaged (no joint optimisation)
  continuous TM     - F phase-only frames, Adam on the averaged intensity, no bit limit (reference ceiling)
  continuous TM, rounded to 1 bit
  real-field TM     - F unconstrained real fields jointly, Adam started from the joint-anneal solution. Plain Adam
                      on real fields gets stuck in poor minima (results/*_phase4-b1-baselines), so this is a lower
                      bound on the best real fields, not a true ceiling.
The flip fraction and anneal settings are picked on 5 validation images from FRACS, then scored on the 20 test images.

  .venv/bin/python experiments/phase4_b1_multiframe.py
"""

import argparse
import json
import math
from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
import torch

from holo import Config, seed_everything
from holo.metrics import psnr
from holo.slm import quantize
from holo.tinynet import holo_loss
from phase4_steprule import anneal, flip, perceived_amp
from phase4_train import centre_crop, load_images, perceived, pick_device

FRACS = (0.1, 0.3, 0.5)
ANNEAL = [dict(lr=lr, tau_end=t) for lr in (0.05, 0.1) for t in (0.03, 0.01)]


def score(field, imgs, cfg):
    amps = perceived_amp(field, cfg)
    return [psnr(perceived(amps[i : i + 1], t), t).item() for i, t in enumerate(imgs.split(1))]


def adam(a, cfg, x0, make_field, steps=500, lr=0.05):
    x = x0.clone().requires_grad_()
    opt = torch.optim.Adam([x], lr=lr)
    for _ in range(steps):
        loss = holo_loss(perceived_amp(make_field(x), cfg), a)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return x.detach()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--steps", type=int, default=100, help="flip steps")
    ap.add_argument("--data", default="~/datasets/DIV2K/DIV2K_valid_HR")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    cfg, dev = replace(Config(), bits=1), pick_device(args.device)
    out = Path(f"results/{date.today()}_phase4-b1-multiframe")
    out.mkdir(parents=True, exist_ok=True)
    images = load_images(args.data)
    train = [im for im in images[:-20] if min(im.shape) >= 512]
    sets = {"val": torch.cat([centre_crop(im) for im in train[-5:]]).to(dev),
            "test": torch.cat([centre_crop(im) for im in images[-20:]]).to(dev)}

    def starts(imgs, F):
        seed_everything(cfg.seed)
        return (torch.rand(imgs.shape[0], F, *imgs.shape[2:], device=dev) * 2 - 1) * math.pi

    def chunked(fn, imgs, F, chunk=5):
        return torch.cat([fn(c.sqrt(), s) for c, s in zip(imgs.split(chunk), starts(imgs, F).split(chunk))])

    res = {}
    for F in args.frames:
        r = {}
        val = {f: np.mean(score(torch.exp(1j * chunked(lambda a, s: flip(a, cfg, s, args.steps, f), sets["val"], F)),
                                sets["val"], cfg)) for f in FRACS}
        frac = max(val, key=val.get)
        test = sets["test"]
        av = [(np.mean(score(torch.exp(1j * chunked(lambda a, s: anneal(a, cfg, s * 0.1, 500, **hp), sets["val"], F)),
                             sets["val"], cfg)), hp) for hp in ANNEAL]
        hp = max(av, key=lambda v: v[0])[1]
        r["joint anneal (500 steps)"] = chunked(lambda a, s: anneal(a, cfg, s * 0.1, 500, **hp), test, F)
        r["joint flips"] = chunked(lambda a, s: flip(a, cfg, s, args.steps, frac), test, F)
        r["independent flips"] = chunked(
            lambda a, s: torch.cat([flip(a, cfg, s[:, f : f + 1], args.steps, frac) for f in range(F)], 1), test, F)
        cont = chunked(lambda a, s: adam(a, cfg, s * cfg.init_phase_range, lambda x: torch.exp(1j * x)), test, F)
        r["continuous TM (no bit limit)"] = cont
        r["continuous TM rounded to 1 bit"] = quantize(cont, 1)
        fields = {k: torch.exp(1j * v) for k, v in r.items()}
        ann = fields["joint anneal (500 steps)"].real
        fields["real-field TM (from anneal)"] = torch.cat([adam(c.sqrt(), cfg, x0, lambda x: x.to(torch.complex64))
                                                           for c, x0 in zip(test.split(5), ann.split(5))]).to(torch.complex64)
        res[F] = {"frac": frac, "val_by_frac": val, "anneal_hp": hp}
        for k, v in fields.items():
            per = score(v, test, cfg)
            res[F][k] = {"test": float(np.mean(per)), "test_per_image": per}
            print(f"F={F} {k:32s} {np.mean(per):.2f}", flush=True)
        (out / "metrics.json").write_text(json.dumps(res, indent=2))

    keys = [k for k in res[args.frames[0]] if isinstance(res[args.frames[0]][k], dict) and "test" in res[args.frames[0]][k]]
    rows = ["| method | " + " | ".join(f"F={F}" for F in args.frames) + " |", "|---" * (len(args.frames) + 1) + "|"]
    rows += [f"| {k} | " + " | ".join(f"{res[F][k]['test']:.2f}" for F in args.frames) + " |" for k in keys]
    (out / "table.md").write_text(f"1-bit, F time-multiplexed frames, test PSNR (dB) on 20 DIV2K crops, "
                                  f"{args.steps} flip steps\n\n" + "\n".join(rows) + "\n")
    print("\n".join(rows))


if __name__ == "__main__":
    main()

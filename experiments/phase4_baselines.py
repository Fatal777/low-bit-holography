"""Phase 4 reference baselines on the same 20 held-out DIV2K test crops the network is evaluated on.

Per bit depth: DPAC rounded, SGD (continuous) then rounded, quantisation-aware SGD (STE). Plus continuous SGD as
the "no quantisation" ceiling. SGD is the slow, high-quality reference a fast network should approach.

  .venv/bin/python experiments/phase4_baselines.py --bits 4 2 --device cpu
"""

import argparse
import json
import time
from dataclasses import asdict, replace
from datetime import date
from pathlib import Path

import numpy as np
import torch

from holo import Config, seed_everything
from holo.algorithms import dpac, sgd
from holo.metrics import psnr, ssim
from holo.slm import quantize
from holo.tinynet import recon_amp
from phase4_train import centre_crop, load_images, perceived, pick_device


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bits", type=int, nargs="+", default=[4, 2])
    ap.add_argument("--n-test", type=int, default=20)
    ap.add_argument("--data", default="~/datasets/DIV2K/DIV2K_valid_HR")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    cfg, device = Config(), pick_device(args.device)
    out = Path(f"results/{date.today()}_phase4-baselines")
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({"args": vars(args), "cfg": asdict(cfg)}, indent=2))

    tests = [centre_crop(im).to(device) for im in load_images(args.data)[-args.n_test :]]
    per = {}

    def record(key, phase, t, runtime):
        I = perceived(recon_amp(torch.exp(1j * phase), cfg), t)
        per.setdefault(key, []).append({"psnr": psnr(I, t).item(), "ssim": ssim(I, t).item(), "runtime_s": runtime})

    for i, t in enumerate(tests):
        a = t.sqrt()
        seed_everything(cfg.seed)
        t0 = time.perf_counter()
        cont = sgd(a, cfg)
        record("sgd_continuous", cont, t, time.perf_counter() - t0)
        t0 = time.perf_counter()
        dp = dpac(a, cfg)
        dp_time = time.perf_counter() - t0
        for b in args.bits:
            record(f"dpac_round_{b}", quantize(dp, b), t, dp_time)
            record(f"sgd_round_{b}", quantize(cont, b), t, per["sgd_continuous"][-1]["runtime_s"])
            seed_everything(cfg.seed)
            t0 = time.perf_counter()
            ste = sgd(a, replace(cfg, bits=b))
            record(f"sgd_ste_{b}", ste, t, time.perf_counter() - t0)
        print(f"image {i + 1}/{len(tests)}: " + ", ".join(f"{k} {v[-1]['psnr']:.2f}" for k, v in per.items()), flush=True)

    mean = {k: {m: float(np.mean([r[m] for r in v])) for m in v[0]} for k, v in per.items()}
    (out / "metrics.json").write_text(json.dumps({"mean": mean, "per_image": per}, indent=2))
    print(json.dumps(mean, indent=2))


if __name__ == "__main__":
    main()

"""Run CGH methods on 2D targets and save reconstructions, phase maps, error maps, metrics, runtime.

Examples:
  python experiments/run_2d.py                                   # all methods, built-in images
  python experiments/run_2d.py --method sgd --images hopper
  python experiments/run_2d.py --config my.yaml --set distance_m=0.05 iters=200 --name z5cm

Output: results/<date>_<name>/ with config.json, metrics.json, table.md, comparison.png and
per-run <image>_<method>_{recon,phase}.png + <image>_<method>_panel.png.
"""

import argparse
import json
import time
from dataclasses import asdict, fields, replace
from datetime import date
from pathlib import Path

import torch
import yaml

from holo import Config, get_device, seed_everything
from holo.algorithms import METHODS
from holo.metrics import fit_scale, psnr, ssim
from holo.propagation import field_at_image
from holo.utils.io import BUILTIN_IMAGES, load_image, save_gray, save_phase
from holo.utils.viz import comparison_figure, run_figure


def load_config(path, overrides):
    cfg = Config(**(yaml.safe_load(Path(path).read_text()) or {})) if path else Config()
    types = {f.name: type(getattr(cfg, f.name)) for f in fields(cfg)}
    for kv in overrides:
        k, v = kv.split("=", 1)
        cfg = replace(cfg, **{k: types[k](v)})
    return cfg


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--method", choices=[*METHODS, "all"], default="all")
    p.add_argument("--images", nargs="+", default=list(BUILTIN_IMAGES))
    p.add_argument("--config", help="YAML file with Config fields")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override Config fields")
    p.add_argument("--name", help="results folder suffix (default: 2d-<method>)")
    args = p.parse_args()

    cfg = load_config(args.config, args.set)
    device = get_device()
    methods = list(METHODS) if args.method == "all" else [args.method]
    out = Path("results") / f"{date.today():%Y-%m-%d}_{args.name or '2d-' + args.method}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({**asdict(cfg), "methods": methods, "images": args.images, "device": str(device)}, indent=2))

    metrics, rows = {}, []
    for name in args.images:
        target = load_image(name, cfg.resolution).to(device)
        target_amp = target.sqrt()
        results = {}
        for m in methods:
            seed_everything(cfg.seed)
            t0 = time.perf_counter()
            phase = METHODS[m](target_amp, cfg)
            if device.type == "cuda":
                torch.cuda.synchronize()
            runtime = time.perf_counter() - t0
            with torch.no_grad():
                amp = field_at_image(phase, cfg).abs()
                recon = (fit_scale(amp, target_amp) * amp).pow(2).clamp(0, 1)
                met = {"psnr": psnr(recon, target).item(), "ssim": ssim(recon, target).item(), "runtime_s": runtime}
            metrics.setdefault(name, {})[m] = met
            results[m] = (recon, met)
            stem = out / f"{name}_{m}"
            save_gray(f"{stem}_recon.png", recon)
            save_phase(f"{stem}_phase.png", phase)
            run_figure(f"{stem}_panel.png", target, recon, phase, f"{name} / {m.upper()}: {met['psnr']:.2f} dB, SSIM {met['ssim']:.3f}, {runtime:.1f} s")
            print(f"{name:8s} {m:5s} PSNR {met['psnr']:6.2f} dB  SSIM {met['ssim']:.3f}  {runtime:6.2f} s", flush=True)
        rows.append((name, target, results))

    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    lines = ["| image | method | PSNR (dB) | SSIM | time (s) |", "|---|---|---|---|---|"]
    lines += [f"| {n} | {m} | {v['psnr']:.2f} | {v['ssim']:.3f} | {v['runtime_s']:.2f} |" for n, r in metrics.items() for m, v in r.items()]
    (out / "table.md").write_text("\n".join(lines) + "\n")
    if len(methods) > 1:
        comparison_figure(out / "comparison.png", rows, methods)
    print(f"saved to {out}")


if __name__ == "__main__":
    main()

"""Phase 3 experiments: make the simulated display more realistic.

  --part bits        PSNR vs SLM bit depth: quantise-after (naive) vs quantisation-aware SGD (STE)
  --part colour      full colour: R, G, B each optimised with its own wavelength, then combined
  --part multiplane  3-plane target (chart regions at 3 depths), masked loss vs single-plane SGD
  --part tm          time multiplexing: K jointly optimised frames vs K, at several bit depths,
                     plus averaging K independent GS frames (plain speckle averaging)

Output: results/<date>_phase3-<part>/ with config.json, metrics.json and figures.
"""

import argparse
import json
import time
from dataclasses import asdict, replace
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from holo import Config, seed_everything
from holo.algorithms import gs, sgd
from holo.config import WAVELENGTHS_M
from holo.metrics import fit_scale, psnr, ssim
from holo.propagation import perceived_amp
from holo.slm import quantize
from holo.utils.io import BUILTIN_IMAGES, load_image


def recon(phase, cfg, target, z=None, mask=None):
    """Perceived intensity, brightness-fitted to the target (inside mask if given), clamped to [0, 1]."""
    with torch.no_grad():
        amp, a = perceived_amp(phase, cfg, z), target.sqrt()
        m = torch.ones_like(target) if mask is None else mask
        return (fit_scale(amp * m, a * m) * amp).pow(2).clamp(0, 1)


def score(I, target, mask=None):
    if mask is None:
        return {"psnr": psnr(I, target).item(), "ssim": ssim(I, target).item()}
    m = mask.bool().expand_as(target)
    return {"psnr": psnr(I[m], target[m]).item()}


def run_sgd(target, cfg, seed_offset=0, **kw):
    seed_everything(cfg.seed + seed_offset)
    t0 = time.perf_counter()
    phase = sgd(target.sqrt(), cfg, **kw)
    return phase, time.perf_counter() - t0


def show(ax, img, title):
    ax.imshow(img.squeeze().permute(1, 2, 0) if img.shape[1] == 3 else img.squeeze(), cmap="gray", vmin=0, vmax=1)
    ax.set_title(title, fontsize=10)
    ax.axis("off")


def part_bits(cfg, out, args):
    bits_list = [8, 6, 4, 2, 1]
    res, keep = {}, {}
    for name in BUILTIN_IMAGES:
        t = load_image(name, cfg.resolution)
        cont, _ = run_sgd(t, cfg)
        r = {"continuous": score(recon(cont, cfg, t), t)}
        for b in bits_list:
            naive = quantize(cont, b)
            ste, _ = run_sgd(t, replace(cfg, bits=b))
            r[f"naive_{b}"] = score(recon(naive, cfg, t), t)
            r[f"ste_{b}"] = score(recon(ste, cfg, t), t)
            print(f"{name:8s} {b} bit: naive {r[f'naive_{b}']['psnr']:.2f} dB, STE {r[f'ste_{b}']['psnr']:.2f} dB", flush=True)
            if name == "hopper" and b == 2:
                keep = {"continuous": recon(cont, cfg, t), "naive": recon(naive, cfg, t), "ste": recon(ste, cfg, t), "target": t}
        res[name] = r

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for c, (name, r) in zip(["C0", "C1", "C2"], res.items()):
        ax.plot(bits_list, [r[f"ste_{b}"]["psnr"] for b in bits_list], "o-", color=c, label=f"{name}: quantisation-aware (STE)")
        ax.plot(bits_list, [r[f"naive_{b}"]["psnr"] for b in bits_list], "s--", color=c, alpha=0.7, label=f"{name}: quantise after")
        ax.axhline(r["continuous"]["psnr"], color=c, ls=":", lw=1)
    ax.set_xlabel("SLM bit depth (levels = 2^bits)")
    ax.set_ylabel("PSNR (dB)")
    ax.set_xticks(bits_list)
    ax.set_title(f"Quality vs bit depth, z = {cfg.distance_m * 100:g} cm (dotted: continuous phase)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "psnr_vs_bits.png", dpi=110)

    fig, ax = plt.subplots(1, 4, figsize=(15, 4))
    r = res["hopper"]
    show(ax[0], keep["target"], "target")
    show(ax[1], keep["continuous"], f"continuous: {r['continuous']['psnr']:.1f} dB")
    show(ax[2], keep["naive"], f"2-bit, quantise after: {r['naive_2']['psnr']:.1f} dB")
    show(ax[3], keep["ste"], f"2-bit, STE: {r['ste_2']['psnr']:.1f} dB")
    fig.tight_layout()
    fig.savefig(out / "hopper_2bit.png", dpi=100)
    return res


def part_colour(cfg, out, args):
    t = load_image("hopper", cfg.resolution, color=True)
    correct, naive, res = [], [], {}
    for c, key in enumerate("rgb"):
        tc, cfg_c = t[:, c : c + 1], replace(cfg, wavelength_m=WAVELENGTHS_M[key])
        ph, _ = run_sgd(tc, cfg_c)
        # "naive": hologram computed assuming green light, but shown with this channel's laser.
        ph_g = ph if key == "g" else run_sgd(tc, replace(cfg, wavelength_m=WAVELENGTHS_M["g"]))[0]
        correct.append(recon(ph, cfg_c, tc))
        naive.append(recon(ph_g, cfg_c, tc))
        res[key] = {"own_wavelength": score(correct[-1], tc), "computed_for_green": score(naive[-1], tc)}
        print(key, res[key], flush=True)
    rgb, rgb_naive = torch.cat(correct, 1), torch.cat(naive, 1)
    res["rgb"] = {"own_wavelength": score(rgb, t), "computed_for_green": score(rgb_naive, t)}
    print("rgb", res["rgb"], flush=True)

    fig, ax = plt.subplots(1, 3, figsize=(12, 4.3))
    show(ax[0], t, "target")
    show(ax[1], rgb, f"each channel with its own λ: {res['rgb']['own_wavelength']['psnr']:.1f} dB")
    show(ax[2], rgb_naive, f"all computed for 520 nm: {res['rgb']['computed_for_green']['psnr']:.1f} dB")
    fig.tight_layout()
    fig.savefig(out / "colour.png", dpi=100)
    return res


def chart_depth_masks(n):
    """Split the synthetic chart into 3 depth regions (geometry matches io._chart)."""
    y, x = torch.meshgrid(torch.arange(n) / n, torch.arange(n) / n, indexing="ij")
    near = torch.hypot(x - 0.4, y - 0.4) < 0.33  # Siemens star
    mid = (x >= 0.78) & (y < 0.84)  # bar groups
    far = ~(near | mid)  # ramp + background
    return [m.float()[None, None] for m in (near, mid, far)]


def part_multiplane(cfg, out, args):
    t = load_image("chart", cfg.resolution)
    masks = chart_depth_masks(cfg.resolution[0])
    zs = [cfg.distance_m - args.dz, cfg.distance_m, cfg.distance_m + args.dz]
    labels = ["star (near)", "bars (mid)", "ramp+bg (far)"]
    single, t_single = run_sgd(t, cfg)
    multi, t_multi = run_sgd(t, cfg, planes=list(zip(zs, masks)))
    res = {"planes_m": zs, "runtime_s": {"single": t_single, "multi": t_multi}}
    fig, ax = plt.subplots(3, 3, figsize=(12, 12.5))
    for j, (z, m, lab) in enumerate(zip(zs, masks, labels)):
        ax[0, j].imshow(t.squeeze() * (0.25 + 0.75 * m.squeeze()), cmap="gray", vmin=0, vmax=1)
        ax[0, j].set_title(f"focus at {z * 100:g} cm: {lab} should be sharp", fontsize=10)
        ax[0, j].axis("off")
        for row, (name, ph) in enumerate([("single-plane SGD", single), ("3-plane SGD", multi)], start=1):
            I = recon(ph, cfg, t, z, m)
            s = score(I, t, m)
            res.setdefault(name, {})[f"{z:g}"] = s
            show(ax[row, j], I, f"{name}: {s['psnr']:.1f} dB in {lab.split()[0]}")
            print(f"{name:16s} z={z:g}: {s['psnr']:.2f} dB (in-focus region)", flush=True)
    fig.tight_layout()
    fig.savefig(out / "multiplane.png", dpi=90)
    return res


def part_tm(cfg, out, args):
    t = load_image("hopper", cfg.resolution)
    Ks, res = [1, 2, 4, 8], {}
    for b in args.tm_bits:
        for K in Ks:
            ph, dt = run_sgd(t, replace(cfg, bits=b, frames=K))
            res.setdefault(f"sgd_{b}bit", {})[K] = {**score(recon(ph, cfg, t), t), "runtime_s": dt}
            print(f"SGD {b}-bit K={K}: {res[f'sgd_{b}bit'][K]['psnr']:.2f} dB ({dt:.0f} s)", flush=True)
    frames = []
    for k in range(max(Ks)):  # independent GS holograms from different random starts
        seed_everything(cfg.seed + k)
        frames.append(gs(t.sqrt(), cfg))
    for K in range(1, max(Ks) + 1):
        res.setdefault("gs_independent", {})[K] = score(recon(torch.cat(frames[:K]), cfg, t), t)
    print("GS independent:", {K: round(v["psnr"], 2) for K, v in res["gs_independent"].items()}, flush=True)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for b in args.tm_bits:
        r = res[f"sgd_{b}bit"]
        ax.plot(Ks, [r[K]["psnr"] for K in Ks], "o-", label=f"SGD, frames optimised jointly, {b or 'continuous'}{'-bit' if b else ''}")
    g = res["gs_independent"]
    ax.plot(list(g), [v["psnr"] for v in g.values()], "s--", color="gray", label="GS, independent frames averaged (continuous)")
    ax.set_xscale("log", base=2)
    ax.set_xticks(Ks, [str(k) for k in Ks])
    ax.set_xlabel("frames K averaged by the eye")
    ax.set_ylabel("PSNR (dB)")
    ax.set_title(f"Time multiplexing, hopper, z = {cfg.distance_m * 100:g} cm")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "psnr_vs_frames.png", dpi=110)
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--part", choices=["bits", "colour", "multiplane", "tm"], required=True)
    p.add_argument("--dz", type=float, default=0.01, help="multiplane: plane spacing in metres")
    p.add_argument("--tm-bits", type=int, nargs="+", default=[0, 2, 1], help="tm: bit depths (0 = continuous)")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override Config fields")
    args = p.parse_args()
    cfg = Config()
    for kv in args.set:
        k, v = kv.split("=", 1)
        cfg = replace(cfg, **{k: type(getattr(cfg, k))(v)})
    out = Path("results") / f"{date.today():%Y-%m-%d}_phase3-{args.part}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({**asdict(cfg), **vars(args)}, indent=2))
    res = globals()[f"part_{args.part}"](cfg, out, args)
    (out / "metrics.json").write_text(json.dumps(res, indent=2))
    print(f"saved to {out}")


if __name__ == "__main__":
    main()

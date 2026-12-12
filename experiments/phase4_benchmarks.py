"""Phase 4: head-to-head against two published low-bit setups, rebuilt in our simulator.

Neither paper reports simulated numbers that can be compared directly. Choi et al. 2022 (TMNH) shows simulated
results only as plots, and Sha et al. 2024 reports numbers only for optical captures. So we rebuild each paper's
*setup* and *method* from its text, run our chord relaxation ("anneal") in the same setup, and score everything with
the same metric on the same images. All code is our own; no code from either paper is used.

Setup "tmnh" (Choi et al. 2022, Sec. 4 and Supplement S1-S3):
  TI DLP6750Q1 phase SLM: 10.8 um pitch, 4 bits (16 levels), green 517.7 nm, ASM propagation; 1 and 8
  time-multiplexed frames (intensities averaged); 2000 iterations. We also run 2 bits to show the trend.
  Assumptions, as the paper does not state them for its simulations: z = 8.6 cm (its held-out calibration plane);
  512x512 crops instead of the full 1280x800 panel; uniform levels.
  Methods:
    naive      - Adam on continuous phase, quantise at the end (the paper's "Naive")
    adam-ste   - Adam with straight-through rounding (stands in for the paper's projected gradient descent)
    tmnh-gs    - straight-through Gumbel-softmax over the levels with the paper's temperature schedule,
                 tau = 4 * exp(-ln2 * t/T), i.e. 4 -> 2. Our implementation; the paper's own score function
                 (Eqs. 6-8, width w not given) is not reproduced: logits are free per-pixel parameters.
    anneal     - ours (experiments/phase4_steprule.anneal), tau 1 -> tau_end.

Setup "sha" (Sha et al. 2024):
  Binary phase {0, pi}, Fourier (far-field) holography, n in {1, 4, 24} sub-frames; 1000 iterations. Pitch and
  wavelength only rescale the far-field image, so they do not matter here. A binary-phase field is real, so its
  far-field intensity is point-symmetric; like the paper we symmetrise the target (top half = image crop, bottom
  half = the same crop rotated by 180 deg).
  Methods:
    ospr       - one-step phase retrieval (Cable et al. 2004): per frame, random phase on the target, inverse FFT,
                 binarise the real part.
    sha        - sigmoid relaxation phase = pi * sigmoid(x), L-BFGS (strong Wolfe), relative-entropy loss, random
                 start, rounded to {0, pi} at the end. Sub-frames are combined by averaging intensities (physical);
                 the paper writes an average of amplitudes.
    adam-ste   - as above
    anneal     - ours; at 1 bit the relaxed field is u = tanh(x / tau), on the chord between the two levels.

Note the geometry: the sigmoid-phase relaxation keeps |u| = 1, so its relaxed field moves along the unit circle
(tangent), not the chord. Learning rates (and anneal's tau_end) are picked per method on 3 validation images
from the DIV2K training set; the schedules and iteration counts are the papers'. Scores: PSNR and SSIM after the
per-image brightness fit, 20 test images.

  .venv/bin/python experiments/phase4_benchmarks.py --setup tmnh
  .venv/bin/python experiments/phase4_benchmarks.py --setup sha
"""

import argparse
import json
import math
from dataclasses import asdict, replace
from datetime import date
from pathlib import Path

import numpy as np
import torch

from holo import Config, seed_everything
from holo.metrics import psnr, ssim
from holo.slm import quantize, quantize_ste
from holo.tinynet import holo_loss
from phase4_steprule import anneal, perceived_amp
from phase4_train import centre_crop, perceived, pick_device, split_images

GRID = {
    "naive": [dict(lr=lr) for lr in (0.02, 0.1, 0.5)],
    "adam-ste": [dict(lr=lr) for lr in (0.02, 0.1, 0.5)],
    "tmnh-gs": [dict(lr=lr) for lr in (0.05, 0.2, 0.8)],
    "anneal": [dict(lr=lr, tau_end=t) for lr in (0.05, 0.2, 0.8) for t in (0.1, 0.03)],
    "sha": [{}],  # L-BFGS with line search: no step size to tune
    "ospr": [{}],
}


def far_field_amp(field):
    """Perceived far-field amplitude of (B, F, H, W) SLM frames: sqrt(mean_f |FFT u_f|^2), centred."""
    I = torch.fft.fftshift(torch.fft.fft2(field, norm="ortho"), dim=(-2, -1)).abs().pow(2)
    return (I.mean(1, keepdim=True) + 1e-12).sqrt()


def adam_q(a, amp_fn, init, K, lr, bits, ste):
    """Adam with cosine-decayed lr on a continuous phase; straight-through rounding if ste, else round at the end."""
    phi = init.clone().requires_grad_()
    opt = torch.optim.Adam([phi], lr=lr)
    for k in range(K):
        for g in opt.param_groups:
            g["lr"] = lr * 0.5 * (1 + math.cos(math.pi * k / K))
        p = quantize_ste(phi, bits) if ste else phi
        loss = holo_loss(amp_fn(torch.exp(1j * p)), a)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return quantize(phi.detach(), bits)


def sha(a, init, K):
    """Sha et al. 2024: phase = pi * sigmoid(x), L-BFGS on relative entropy, then round to {0, pi}; one image at a
    time (L-BFGS line searches would otherwise couple the images)."""
    out = []
    for ai, xi in zip(a.split(1), init.split(1)):
        x = xi.clone().requires_grad_()
        T = ai.pow(2) / ai.pow(2).sum()
        opt = torch.optim.LBFGS([x], lr=1, max_iter=K, history_size=100, line_search_fn="strong_wolfe",
                                tolerance_grad=0, tolerance_change=0)

        def closure():
            opt.zero_grad()
            R = far_field_amp(torch.exp(1j * math.pi * torch.sigmoid(x))).pow(2)
            R = R / R.sum()
            loss = (T * (T.clamp_min(1e-12) / R.clamp_min(1e-12)).log()).sum()  # KL(T || R)
            loss.backward()
            return loss

        opt.step(closure)
        out.append(torch.where(torch.sigmoid(x.detach()) < 0.5, 0.0, math.pi))
    return torch.cat(out)


def ospr(a, F, gen):
    """One-step phase retrieval: binarise the real part of the inverse FFT of target x random phase, per frame."""
    psi = torch.rand(a.shape[0], F, *a.shape[2:], generator=gen).to(a.device) * 2 * math.pi
    h = torch.fft.ifft2(torch.fft.ifftshift(a * torch.exp(1j * psi), dim=(-2, -1)), norm="ortho")
    return torch.where(h.real < 0, math.pi, 0.0)


def symmetrise(t):
    """Target for a real (binary-phase) far-field hologram: the middle 256 rows on top, rotated copy below."""
    top = t[..., 128:384, :]
    return torch.cat([top, top.flip(-2, -1)], -2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setup", required=True, choices=["tmnh", "sha"])
    ap.add_argument("--bits", type=int, nargs="+", default=None, help="default: 4 2 (tmnh), 1 (sha)")
    ap.add_argument("--frames", type=int, nargs="+", default=None, help="default: 1 8 (tmnh), 1 4 24 (sha)")
    ap.add_argument("--n-test", type=int, default=20)
    ap.add_argument("--n-val", type=int, default=3)
    ap.add_argument("--data", default="~/datasets/DIV2K/DIV2K_valid_HR")
    ap.add_argument("--train-data", default="~/datasets/DIV2K/DIV2K_train_HR")
    ap.add_argument("--iters", type=int, default=None, help="override the papers' iteration counts (smoke tests)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    dev = pick_device(args.device)
    tm = args.setup == "tmnh"
    bits_list = args.bits or ([4, 2] if tm else [1])
    frames = args.frames or ([1, 8] if tm else [1, 4, 24])
    K = args.iters or (2000 if tm else 1000)
    methods = ["naive", "adam-ste", "tmnh-gs", "anneal"] if tm else ["ospr", "sha", "adam-ste", "anneal"]
    out = Path(f"results/{date.today()}_phase4-bench-{args.setup}{args.tag}")
    out.mkdir(parents=True, exist_ok=True)

    _, vals, tests = split_images(args.data, args.n_test, args.n_val, 512, args.train_data)
    sets = {"val": torch.cat([centre_crop(im) for im in vals]).to(dev),
            "test": torch.cat([centre_crop(im) for im in tests]).to(dev)}
    if not tm:
        sets = {k: symmetrise(v) for k, v in sets.items()}

    res = {}
    for bits in bits_list:
        cfg = replace(Config(), bits=bits)
        if tm:
            cfg = replace(cfg, wavelength_m=517.7e-9, pixel_pitch_m=10.8e-6, distance_m=0.086)
        amp_fn = (lambda f: perceived_amp(f, cfg)) if tm else far_field_amp
        (out / "config.json").write_text(json.dumps({"args": vars(args), "cfg": asdict(cfg), "K": K, "grid": GRID}))

        def solve(method, imgs, F, hp):
            seed_everything(cfg.seed)
            gen = torch.Generator().manual_seed(cfg.seed)
            phases = []
            for c in imgs.split(5):
                a = c.sqrt()
                shape = (c.shape[0], F, *c.shape[2:])
                if tm:  # near-flat start (best for ASM at this distance), as in the rest of Phase 4
                    init = (torch.rand(shape, generator=gen) * 2 - 1).to(dev) * math.pi * cfg.init_phase_range
                else:  # far field: a flat phase sends all light to the centre, so start fully random
                    init = (torch.rand(shape, generator=gen) * 2 - 1).to(dev) * math.pi
                if method == "naive":
                    phases.append(adam_q(a, amp_fn, init, K, hp["lr"], bits, ste=False))
                elif method == "adam-ste":
                    phases.append(adam_q(a, amp_fn, init, K, hp["lr"], bits, ste=True))
                elif method == "tmnh-gs":  # tau 4 -> 2 (tau0 = 4, final ratio 0.5)
                    phases.append(anneal(a, cfg, init, K, hp["lr"], 0.5, gumbel=True, tau0=4.0, amp_fn=amp_fn))
                elif method == "anneal":
                    phases.append(anneal(a, cfg, init, K, hp["lr"], hp["tau_end"], amp_fn=amp_fn))
                elif method == "sha":
                    phases.append(sha(a, torch.randn(shape, generator=gen).to(dev), K))
                elif method == "ospr":
                    phases.append(ospr(a, F, gen))
            ph = torch.cat(phases)
            assert torch.unique(torch.round(ph / (2 * math.pi / 2**bits))).numel() <= 2**bits
            amps = amp_fn(torch.exp(1j * ph))
            img = torch.cat([perceived(amps[i : i + 1], t) for i, t in enumerate(imgs.split(1))])
            p = [psnr(img[i : i + 1], imgs[i : i + 1]).item() for i in range(len(imgs))]
            s = [ssim(img[i : i + 1], imgs[i : i + 1]).item() for i in range(len(imgs))]
            return p, s

        for F in frames:
            for m in methods:
                val = [(np.mean(solve(m, sets["val"], F, hp)[0]), hp) for hp in GRID[m]] if len(GRID[m]) > 1 \
                    else [(None, GRID[m][0])]
                hp = max(val, key=lambda v: v[0])[1] if len(val) > 1 else val[0][1]
                p, s = solve(m, sets["test"], F, hp)
                key = f"{bits}bit|F{F}|{m}"
                res[key] = {"hp": hp, "psnr": float(np.mean(p)), "ssim": float(np.mean(s)),
                            "psnr_per_image": p, "ssim_per_image": s}
                print(f"{key:24s} {hp} PSNR {np.mean(p):.2f} SSIM {np.mean(s):.3f}", flush=True)
                (out / "metrics.json").write_text(json.dumps(res, indent=2))

    rows = ["| bits | frames | " + " | ".join(methods) + " |", "|---" * (len(methods) + 2) + "|"]
    for bits in bits_list:
        for F in frames:
            rows.append(f"| {bits} | {F} | " + " | ".join(
                f"{res[f'{bits}bit|F{F}|{m}']['psnr']:.2f} / {res[f'{bits}bit|F{F}|{m}']['ssim']:.3f}"
                for m in methods) + " |")
    (out / "table.md").write_text(f"Setup {args.setup}, test PSNR (dB) / SSIM, {args.n_test} DIV2K crops, "
                                  f"{K} iterations\n\n" + "\n".join(rows) + "\n")
    print("\n".join(rows))


if __name__ == "__main__":
    main()

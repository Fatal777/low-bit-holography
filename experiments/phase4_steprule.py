"""Phase 4: does the update rule matter for plain iterative low-bit (2-bit) hologram optimisation?

Inside the unrolled network, replacing the sign-like per-pixel step g/|g| with the smooth step
g / (|g| + soft * rms(g)) gained +1.2 dB. Question: is that a property of the network, or of quantised
phase optimisation in general? Here there is no network, only K gradient steps from a start phase:

  adam        - Adam, constant lr (the classic SGD-STE baseline; lr 0.1 is the default elsewhere)
  adam-cos    - Adam with cosine-decayed lr (so both rules get a decaying schedule)
  soft        - phi <- phi - a_k * g / (|g| + soft * rms(g)), a_k = a0 * cosine decay over the K steps
  flip        - discrete: no continuous phase at all. Each step predicts, for every pixel, the loss change of
                jumping to a neighbouring level, dL ~ Re(conj(dL/du) * (u_new - u)) (first order in the field u,
                along the actual jump), and makes the best fraction p_k of the jumps that lower the loss
                (p_k = p0 * cosine decay).
  anneal      - relax each pixel to a softmax-weighted mix of the levels and anneal the temperature (see anneal()).
                The relaxed field moves along chords between levels. At 1 bit: u = tanh(x / tau).
  gumbel      - prior-art variant of anneal: straight-through Gumbel-softmax (Choi et al. 2022), own implementation.

Why "flip" exists: the straight-through gradient is the loss slope for a *small* phase change, which moves
u = exp(i*phi) along the tangent i*u. The SLM can only jump to the next level. At 1 bit the jump is u -> -u,
exactly perpendicular to the tangent, so the gradient says nothing about which pixels to flip and every
gradient rule stays where it started (results/2026-12-08_phase4-steprule-b1*). At 2 bits the jump is 45 deg
off the tangent; at 4 bits about 11 deg, so gradients become reliable as the bit depth grows.

Results (20 test crops): anneal is the best rule at 1 and 2 bits and ties at 4 bits, as the geometry predicts.
1 bit, 500 steps: anneal 20.8 dB, gumbel 20.8, flip 15.9, every tangent rule 8.6-11.8. 2 bits, from the net
start: anneal 23.2 / 24.4 / 24.9 dB at 20 / 100 / 500 steps (wins 20/20 images vs soft and adam-cos), gumbel
17.1 / 20.4 / 22.8 (its noise scrambles a good start). At 5 steps from the net start, soft is still best.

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
from phase4_train import centre_crop, load_images, perceived, pick_device, split_images


def perceived_amp(field, cfg):
    """Image-plane amplitude. field (B, F, H, W) with F > 1 = F time-multiplexed SLM frames: the eye averages
    their intensities, so the perceived amplitude is sqrt(mean_f |P_z u_f|^2)."""
    if field.shape[1] == 1:
        return recon_amp(field, cfg)
    return (recon_amp(field, cfg).pow(2).mean(1, keepdim=True) + 1e-12).sqrt()


def flip(a, cfg, init, K, frac):
    """K discrete steps that jump the most useful fraction of pixels to a neighbouring level (see docstring).
    init (B, F, H, W): F > 1 optimises F time-multiplexed frames jointly (the fraction is over all frames)."""
    L = 2**cfg.bits
    step = 2 * math.pi / L
    ph = quantize(init, cfg.bits)
    for k in range(K):
        p = frac * 0.5 * (1 + math.cos(math.pi * k / K))
        u = torch.exp(1j * ph).requires_grad_()
        (g,) = torch.autograd.grad(holo_loss(perceived_amp(u, cfg), a), u)
        with torch.no_grad():  # predicted loss change of each jump; keep the better of the two neighbours
            d = [((g.conj() * (torch.exp(1j * (ph + s * step)) - u)).real, s) for s in ((1,) if L == 2 else (1, -1))]
            best = torch.stack([x for x, _ in d]).min(0)
            sign = torch.tensor([s for _, s in d], device=ph.device, dtype=ph.dtype)[best.indices]
            n = max(1, int(p * best.values[0].numel()))
            # sort, not kthvalue: kthvalue leaks ~24 MB per call on MPS (torch 2.12)
            thr = best.values.flatten(1).sort(1).values[:, n - 1].view(-1, 1, 1, 1)
            ph = quantize(ph + ((best.values <= thr) & (best.values < 0)) * sign * step, cfg.bits)
    return ph


def anneal(a, cfg, init, K, lr, tau_end, gumbel=False, tau0=1.0, amp_fn=None):
    """Relax each pixel to a weighted mix of the SLM levels, field = sum_k w_k exp(i*level_k) with
    w = softmax(logits / tau), and anneal tau from 1 to tau_end over K Adam steps; then take the top level.

    The relaxed field moves *inside* the polygon spanned by the levels, i.e. along the chords between them,
    not along the tangent of the unit circle. At 1 bit this is u = tanh(x / tau), a real amplitude in
    [-1, 1] that is pushed to +-1 as tau falls. Logits start at cos(level_k - init), so the start favours
    the level nearest the init phase.

    gumbel=True is the prior-art variant (straight-through Gumbel-softmax with annealed temperature, as used
    in Time-multiplexed Neural Holography, Choi et al. 2022; our own implementation): Gumbel noise is added to
    the logits, the forward pass uses the hard top level, the backward pass the soft mix.

    tau0: starting temperature (tau falls geometrically from tau0 to tau0 * tau_end). amp_fn: field -> perceived
    amplitude, for other propagation models (default: ASM, perceived_amp)."""
    amp_fn = amp_fn or (lambda f: perceived_amp(f, cfg))
    levels = torch.arange(-(2**cfg.bits) // 2, 2**cfg.bits // 2, device=init.device) * (2 * math.pi / 2**cfg.bits)
    lv = levels.view(1, -1, 1, 1, 1)  # (1, L, 1, 1, 1) against logits (B, L, F, H, W)
    logits = torch.cos(lv - init.unsqueeze(1)).requires_grad_()
    opt = torch.optim.Adam([logits], lr=lr)
    for k in range(K):
        tau = tau0 * tau_end ** (k / max(1, K - 1))
        z = logits - torch.empty_like(logits).exponential_().log() if gumbel else logits
        w = (z / tau).softmax(1)
        if gumbel:
            hard = torch.nn.functional.one_hot(w.argmax(1), w.shape[1]).movedim(-1, 1).to(w.dtype)
            w = hard - w.detach() + w
        field = (w * torch.exp(1j * lv)).sum(1)
        loss = holo_loss(amp_fn(field), a)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return levels[logits.detach().argmax(1)]


def optimise(a, cfg, init, K, rule, lr=0.1, soft=0.3, frac=0.1, tau_end=0.03):
    """K quantisation-aware steps on target amplitude a (B,1,H,W). Returns the quantised phase."""
    if rule == "flip":
        return flip(a, cfg, init, K, frac)
    if rule in ("anneal", "gumbel"):
        return anneal(a, cfg, init, K, lr, tau_end, gumbel=rule == "gumbel")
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
    "flip": [dict(frac=f) for f in (0.01, 0.03, 0.1, 0.2, 0.3, 0.5, 0.8)],
    "gumbel": [dict(lr=lr, tau_end=t) for lr, t in itertools.product((0.05, 0.1, 0.2, 0.4, 0.8), (1.0, 0.3, 0.1, 0.03))],
    "anneal": [dict(lr=lr, tau_end=t) for lr, t in itertools.product((0.05, 0.1, 0.2, 0.4, 0.8), (0.1, 0.03, 0.01))],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, nargs="+", default=[5, 20, 100, 500])
    ap.add_argument("--starts", nargs="+", default=["random", "net"])
    ap.add_argument("--rules", nargs="+", default=["adam", "adam-cos", "soft"])
    ap.add_argument("--bits", type=int, default=2)
    ap.add_argument("--n-test", type=int, default=20)
    ap.add_argument("--n-val", type=int, default=5)
    ap.add_argument("--net-ckpt", default=None, help="round-head network for the net start (default: per bit depth)")
    ap.add_argument("--data", default="~/datasets/DIV2K/DIV2K_valid_HR")
    ap.add_argument("--train-data", default=None, help="clean split: validation from this folder (see split_images)")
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

    _, vals, tests = split_images(args.data, args.n_test, args.n_val, 512, args.train_data)
    sets = {"val": torch.cat([centre_crop(im) for im in vals]).to(device),
            "test": torch.cat([centre_crop(im) for im in tests]).to(device)}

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

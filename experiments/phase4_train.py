"""Phase 4: train the tiny native-4-bit hologram network (holo/tinynet.py) on DIV2K.

  .venv/bin/python experiments/phase4_train.py --head ste --width 8 --steps 2000
  .venv/bin/python experiments/phase4_train.py --head gumbel --width 8 --crop 512 --set distance_m=0.05

Data: DIV2K validation HR images (100 PNGs, ~/datasets/DIV2K/DIV2K_valid_HR), grayscale, downscaled 2x.
The last --n-test images are held out; evaluation uses their centre 512x512 crop.
Training is resumable: rerun the same command and it continues from results/<dir>/ckpt.pt.

Reported per eval: PSNR/SSIM of the network (intensity, per-image brightness fit) and of the fast
classical baseline DPAC rounded to the same bit depth. Latency = one 512x512 forward pass on the device.
"""

import argparse
import json
import time
from dataclasses import asdict, replace
from datetime import date
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from holo import Config, seed_everything
from holo.algorithms import dpac
from holo.metrics import psnr, ssim
from holo.slm import quantize
from holo.tinynet import TinyHoloNet, UnrolledHoloNet, holo_loss, recon_amp
from holo.utils.io import save_gray


def pick_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def load_images(folder):
    """All PNGs as grayscale uint8 tensors, downscaled 2x (keeps detail at a scale holograms can show)."""
    out = []
    for p in sorted(Path(folder).expanduser().glob("*.png")):
        im = Image.open(p).convert("L")
        im = im.resize((im.width // 2, im.height // 2), Image.Resampling.BICUBIC)
        out.append(torch.from_numpy(np.asarray(im).copy()))
    return out


def split_images(data, n_test, n_val, crop, train_data=None):
    """(train, val, test) lists of raw images.

    Legacy (train_data=None): everything comes from `data`; the last n_test images are the test set and the last
    n_val usable images before them are validation, the rest train.
    Clean (train_data given, e.g. DIV2K_train_HR): train and validation come only from `train_data` (validation =
    its last n_val usable images, never trained on); test = the last n_test images of `data` (all of them if
    n_test >= its size), so no test or validation image is ever seen in training.
    """
    images = load_images(data)
    assert images, f"no images found in {data}"
    if train_data:
        pool = [im for im in load_images(train_data) if min(im.shape) >= crop]
        tests = images[-n_test:]
    else:
        assert len(images) > n_test
        pool = [im for im in images[:-n_test] if min(im.shape) >= crop]  # e.g. 0830 is 408 px tall
        tests = images[-n_test:]
    vals = pool[len(pool) - n_val :] if n_val else []
    return pool[: len(pool) - n_val], vals, tests


def random_batch(images, n, crop, gen):
    batch = []
    for i in torch.randint(len(images), (n,), generator=gen).tolist():
        im = images[i]
        y = torch.randint(im.shape[0] - crop + 1, (1,), generator=gen).item()
        x = torch.randint(im.shape[1] - crop + 1, (1,), generator=gen).item()
        c = im[y : y + crop, x : x + crop]
        if torch.rand(1, generator=gen).item() < 0.5:
            c = c.flip(1)
        batch.append(c)
    return torch.stack(batch)[:, None].float() / 255  # intensity in [0, 1]


def centre_crop(im, n=512):
    y, x = (im.shape[0] - n) // 2, (im.shape[1] - n) // 2
    return im[None, None, y : y + n, x : x + n].float() / 255


def perceived(amp, target_int):
    """Intensity the viewer sees, after the per-image brightness fit, clamped to [0, 1]."""
    a = target_int.sqrt()
    s = (amp * a).sum() / (amp * amp).sum()
    return (s * amp).pow(2).clamp(0, 1)


@torch.no_grad()
def evaluate(net, tests, cfg, device, bits):
    net.eval()
    m = {"psnr": [], "ssim": [], "dpac_psnr": [], "dpac_ssim": []}
    for t in tests:
        t = t.to(device)
        I = perceived(recon_amp(net(t.sqrt())[1], cfg), t)
        m["psnr"].append(psnr(I, t).item())
        m["ssim"].append(ssim(I, t).item())
        ph = quantize(dpac(t.sqrt(), cfg), bits)
        Id = perceived(recon_amp(torch.exp(1j * ph), cfg), t)
        m["dpac_psnr"].append(psnr(Id, t).item())
        m["dpac_ssim"].append(ssim(Id, t).item())
    net.train()
    return {k: float(np.mean(v)) for k, v in m.items()}, I


@torch.no_grad()
def latency_ms(net, device, n=512, runs=20):
    net.eval()
    x = torch.rand(1, 1, n, n, device=device)
    for _ in range(3):
        net(x)
    sync(device)
    t0 = time.perf_counter()
    for _ in range(runs):
        net(x)
    sync(device)
    net.train()
    return (time.perf_counter() - t0) / runs * 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--head", default="ste", choices=["ste", "round", "gumbel", "mix", "unrolled"])
    ap.add_argument("--unroll", type=int, default=2, help="unrolled head: built-in gradient steps")
    ap.add_argument("--step-scale", default="pixel", choices=["pixel", "rms"], help="unrolled head: step normalisation")
    ap.add_argument("--soft", type=float, default=1e-3,
                    help="unrolled head: step = g / (|g| + soft * rms(g)); small = sign-like, large = smooth")
    ap.add_argument("--first-order", action="store_true", help="unrolled head: don't backprop through the step directions")
    ap.add_argument("--init-ckpt", default=None, help="start the network from this ckpt.pt (e.g. a trained round net)")
    ap.add_argument("--width", type=int, default=8)
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--tau", type=float, default=1.0)
    ap.add_argument("--tau-end", type=float, default=0.03, help="mix head: tau is annealed from --tau to this")
    ap.add_argument("--noise-anneal", type=float, default=0.5,
                    help="gumbel: noise scale goes 1 -> 0 linearly over this fraction of --steps (0 = no noise)")
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--alpha-lr", type=float, default=None, help="unrolled head: learning rate for the step sizes")
    ap.add_argument("--schedule", default="const", choices=["const", "cosine"], help="learning-rate schedule")
    ap.add_argument("--clip", type=float, default=0.0, help="gradient-norm clipping (0 = off)")
    ap.add_argument("--n-val", type=int, default=0,
                    help="hold out this many training images; keep the checkpoint with the best validation PSNR")
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--n-test", type=int, default=20)
    ap.add_argument("--data", default="~/datasets/DIV2K/DIV2K_valid_HR")
    ap.add_argument("--train-data", default=None,
                    help="separate training folder (e.g. ~/datasets/DIV2K/DIV2K_train_HR): clean split, see split_images")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default=None, help="results dir (default results/<date>_phase4-<head>-w<width>-b<bits>)")
    ap.add_argument("--set", nargs="*", default=[], help="Config overrides, e.g. distance_m=0.05")
    args = ap.parse_args()

    cfg = Config()
    for kv in args.set:
        k, v = kv.split("=")
        cfg = replace(cfg, **{k: type(getattr(cfg, k))(v)})
    seed_everything(cfg.seed)
    device = pick_device(args.device)
    out = Path(args.out or f"results/{date.today()}_phase4-{args.head}-w{args.width}-b{args.bits}")
    out.mkdir(parents=True, exist_ok=True)

    # validation picks the checkpoint, so the test set stays untouched
    train, vals, tests = split_images(args.data, args.n_test, args.n_val, args.crop, args.train_data)
    vals, tests = [centre_crop(im) for im in vals], [centre_crop(im) for im in tests]

    if args.head == "unrolled":
        net = UnrolledHoloNet(cfg, args.width, args.bits, args.unroll, scale=args.step_scale,
                              second_order=not args.first_order, soft=args.soft).to(device)
    else:
        net = TinyHoloNet(cfg, args.width, args.head, args.bits, args.tau).to(device)
    if args.init_ckpt:
        inner = net.net if args.head == "unrolled" else net
        inner.load_state_dict(torch.load(args.init_ckpt, map_location=device)["net"])
    alpha = [p for n, p in net.named_parameters() if n == "log_alpha"]
    rest = [p for n, p in net.named_parameters() if n != "log_alpha"]
    opt = torch.optim.Adam([{"params": rest}, {"params": alpha, "lr": args.alpha_lr or args.lr}], lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps) if args.schedule == "cosine" else None
    gen = torch.Generator().manual_seed(cfg.seed)
    step, history, best = 0, [], -1.0
    ckpt = out / "ckpt.pt"
    if ckpt.exists():
        s = torch.load(ckpt, map_location=device)
        net.load_state_dict(s["net"])
        opt.load_state_dict(s["opt"])
        gen.set_state(s["gen"])
        step, history, best = s["step"], s["history"], s.get("best", -1.0)
        if sched:
            sched.load_state_dict(s["sched"])
        print(f"resumed from step {step}")

    n_params = sum(p.numel() for p in net.parameters())
    (out / "config.json").write_text(json.dumps({"args": vars(args), "cfg": asdict(cfg), "params": n_params}, indent=2))
    print(f"{n_params} params on {device}, {len(train)} train / {len(vals)} val / {len(tests)} test images -> {out}")

    t0, running = time.perf_counter(), 0.0
    while step < args.steps:
        t = random_batch(train, args.batch, args.crop, gen).to(device)
        if args.head == "mix":
            net.tau = args.tau * (args.tau_end / args.tau) ** (step / args.steps)
        if args.head == "gumbel":
            net.noise_scale = max(0.0, 1 - step / (args.noise_anneal * args.steps)) if args.noise_anneal else 0.0
        loss = holo_loss(recon_amp(net(t.sqrt())[1], cfg), t.sqrt())
        opt.zero_grad()
        loss.backward()
        if args.clip:
            torch.nn.utils.clip_grad_norm_(net.parameters(), args.clip)
        opt.step()
        if sched:
            sched.step()
        step += 1
        running += loss.item()
        if step % args.eval_every == 0 or step == args.steps:
            metrics, I = evaluate(net, tests, cfg, device, args.bits)
            rec = {"step": step, "train_loss": running / args.eval_every, "sec": time.perf_counter() - t0, **metrics}
            if vals:
                rec["val_psnr"] = evaluate(net, vals, cfg, device, args.bits)[0]["psnr"]
                if rec["val_psnr"] > best:
                    best = rec["val_psnr"]
                    torch.save({"net": net.state_dict(), "step": step}, out / "best.pt")
            history.append(rec)
            running = 0.0
            print(json.dumps(rec))
            torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "gen": gen.get_state(),
                        "step": step, "history": history, "best": best,
                        **({"sched": sched.state_dict()} if sched else {})}, ckpt)
            save_gray(out / "last_test_recon.png", I)

    final = {"params": n_params, "latency_ms_512": latency_ms(net, device), "device": str(device), **history[-1]}
    if vals:  # report the test score of the checkpoint validation chose, not the last one
        b = torch.load(out / "best.pt", map_location=device)
        net.load_state_dict(b["net"])
        final["best"] = {"step": b["step"], "val_psnr": best, **evaluate(net, tests, cfg, device, args.bits)[0]}
    (out / "metrics.json").write_text(json.dumps({"final": final, "history": history}, indent=2))
    print("final", json.dumps(final))


if __name__ == "__main__":
    main()

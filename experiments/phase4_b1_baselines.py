"""Phase 4: 1-bit reference points on the 20 test crops: continuous SGD (500 Adam steps) then rounded to 1 bit,
DPAC rounded to 1 bit, flips started from the rounded SGD phase, and the real-field ceiling. Compare with
results/*_phase4-steprule-b1-flatstart (flips from a flat start).

Real fields: a 1-bit pixel shows +1 or -1, so the SLM field is real. For a real field u the propagated field
obeys P_z(u) = conj(P_-z(u)), so the image at +z has the same intensity as at -z (a depth-mirrored twin
image). This does NOT cap quality at the level plain gradient descent on a real field reaches (~17.6 dB from
any start we tried): that optimiser gets stuck. The annealed relaxation (phase4_steprule.anneal) finds binary
fields at ~21 dB, and Adam on an unconstrained real field started from that binary solution climbs further.
So "real field from anneal" is a lower bound on the real-field optimum, not a ceiling.
"""
import json
import math
from datetime import date
from pathlib import Path

import torch
import numpy as np
from dataclasses import replace
from holo import Config, seed_everything
from holo.algorithms import sgd, dpac
from holo.slm import quantize
from phase4_steprule import anneal, flip, score
from phase4_train import load_images, centre_crop, perceived, pick_device
from holo.metrics import psnr
from holo.tinynet import holo_loss, recon_amp
dev = pick_device("auto"); cfg0 = Config(); cfg1 = replace(cfg0, bits=1)
test = torch.cat([centre_crop(im) for im in load_images("~/datasets/DIV2K/DIV2K_valid_HR")[-20:]]).to(dev)
cont, dp = [], []
for t in test.split(1):
    seed_everything(0); cont.append(sgd(t.sqrt(), cfg0)); dp.append(dpac(t.sqrt(), cfg0))
cont, dp = torch.cat(cont), torch.cat(dp)
res = {}
res["continuous SGD (no quantisation ceiling)"] = np.mean(score(cont, test, cfg0))
res["SGD then round to 1 bit"] = np.mean(score(quantize(cont, 1), test, cfg1))
res["DPAC round to 1 bit"] = np.mean(score(quantize(dp, 1), test, cfg1))
seed_everything(cfg1.seed)
init = (torch.rand(test.shape, device=dev) * 2 - 1) * math.pi * cfg1.init_phase_range
ann = torch.cat([anneal(t.sqrt(), cfg1, s, 500, 0.2, 0.1) for t, s in zip(test.split(5), init.split(5))])
res["anneal 500 steps (lr 0.2, tau_end 0.1)"] = np.mean(score(ann, test, cfg1))
for name, x0 in (("plain Adam, small random start", torch.randn(test.shape, device=dev) * 0.1),
                 ("Adam from the anneal solution", torch.exp(1j * ann).real)):
    x = x0.clone().requires_grad_()
    opt = torch.optim.Adam([x], lr=0.05)
    for _ in range(1000):
        loss = holo_loss(recon_amp(x.to(torch.complex64), cfg1), test.sqrt())
        opt.zero_grad(); loss.backward(); opt.step()
    amps = recon_amp(x.detach().to(torch.complex64), cfg1)
    res[f"real field (any amplitude), {name}"] = np.mean(
        [psnr(perceived(amps[i : i + 1], t), t).item() for i, t in enumerate(test.split(1))])
for K in (20, 100):
    out = torch.cat([flip(t.sqrt(), cfg1, s, K, 0.5) for t, s in zip(test.split(5), cont.split(5))])
    res[f"SGD-round + {K} flips (frac 0.5)"] = np.mean(score(out, test, cfg1))
out_dir = Path(f"results/{date.today()}_phase4-b1-baselines")
out_dir.mkdir(parents=True, exist_ok=True)
(out_dir / "metrics.json").write_text(json.dumps({k: float(v) for k, v in res.items()}, indent=2))
print(json.dumps({k: round(float(v), 2) for k, v in res.items()}, indent=2))

"""Phase 4: 1-bit reference points on the 20 test crops: continuous SGD (500 Adam steps) then rounded to 1 bit,
DPAC rounded to 1 bit, and flips started from the rounded SGD phase. Compare with
results/*_phase4-steprule-b1-flatstart (flips from a flat start).

  .venv/bin/python experiments/phase4_b1_baselines.py
"""
import json
from datetime import date
from pathlib import Path

import torch
import numpy as np
from dataclasses import replace
from holo import Config, seed_everything
from holo.algorithms import sgd, dpac
from holo.slm import quantize
from phase4_steprule import flip, score
from phase4_train import load_images, centre_crop, pick_device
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
for K in (20, 100):
    out = torch.cat([flip(t.sqrt(), cfg1, s, K, 0.5) for t, s in zip(test.split(5), cont.split(5))])
    res[f"SGD-round + {K} flips (frac 0.5)"] = np.mean(score(out, test, cfg1))
out_dir = Path(f"results/{date.today()}_phase4-b1-baselines")
out_dir.mkdir(parents=True, exist_ok=True)
(out_dir / "metrics.json").write_text(json.dumps({k: float(v) for k, v in res.items()}, indent=2))
print(json.dumps({k: round(float(v), 2) for k, v in res.items()}, indent=2))

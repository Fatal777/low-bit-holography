"""Phase 4: wall-clock cost per update step of each rule (one 512x512 image), so step counts compare fairly.

Each rule needs one forward and one backward propagation per step; flip adds a sort to find its threshold; anneal works on 2^bits logits per pixel.

  .venv/bin/python experiments/phase4_timing.py
"""

import json
import math
import time
from dataclasses import replace
from datetime import date
from pathlib import Path

import torch

from holo import Config, seed_everything
from phase4_steprule import optimise
from phase4_train import pick_device


def sync(dev):
    if dev.type == "mps":
        torch.mps.synchronize()
    elif dev.type == "cuda":
        torch.cuda.synchronize()


def main():
    dev = pick_device("auto")
    seed_everything(0)
    a = torch.rand(1, 1, 512, 512, device=dev).sqrt()
    init = (torch.rand_like(a) * 2 - 1) * math.pi * 0.1
    res = {"device": str(dev)}
    for bits in (1, 2, 4):
        cfg = replace(Config(), bits=bits)
        for rule in ("adam", "soft", "flip", "anneal"):
            optimise(a, cfg, init, 5, rule)  # warm-up
            times = []
            for _ in range(5):
                sync(dev)
                t = time.perf_counter()
                optimise(a, cfg, init, 20, rule)
                sync(dev)
                times.append((time.perf_counter() - t) / 20 * 1e3)
            res[f"{bits}bit-{rule}"] = sorted(times)[2]  # median ms per step
            print(f"{bits}-bit {rule:5s} {res[f'{bits}bit-{rule}']:.2f} ms/step", flush=True)
    out = Path(f"results/{date.today()}_phase4-timing")
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

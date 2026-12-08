# holo: computer-generated holography for AR glasses (simulation)

**Paper (draft):** [Tangents or Chords? Why Straight-Through Gradients Fail for Low-Bit Phase Holograms](paper/phase4_draft.md)

A learning and research project: rebuild the classic CGH algorithms (GS, DPAC, SGD) on top of a tested
angular-spectrum propagator, then do one small original piece of work. See `CLAUDE.md` for the full brief.

## Setup

Requires Python 3.11+.

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev,crosscheck]"
```

On a machine that already has these exact versions installed globally, `python3 -m venv --system-site-packages .venv`
reuses them instead of downloading PyTorch again.

## Run

```bash
.venv/bin/python -m pytest                       # physics tests
.venv/bin/python experiments/square_aperture.py  # Phase 1 figure -> results/<date>_square-aperture/
.venv/bin/python experiments/run_2d.py           # Phase 2: GS vs DPAC vs SGD on 3 images
.venv/bin/python experiments/run_2d.py --method sgd --images hopper --set distance_m=0.05 iters=200
```

Per-run images (`*_recon.png`, `*_phase.png`, `*_panel.png`) are saved but not committed (large and regenerable
from `config.json` + seed). `comparison.png`, `table.md`, `metrics.json` and `config.json` are committed.

## Layout

- `holo/propagation.py`: band-limited angular spectrum method (`propagate_asm`) and `field_at_image` (the simulated display).
- `holo/algorithms/`: `gs.py`, `dpac.py`, `sgd.py`. Each docstring explains the method.
- `holo/metrics.py`: PSNR, SSIM, global brightness fit. `holo/utils/`: image loading (built-in test images), figures.
- `holo/config.py`: default physical and algorithm parameters, device and seed helpers.
- `tests/`: pytest checks. `results/`: one folder per experiment.

## Status

- Phase 0 (scaffold): done.
- Phase 1 (ASM + tests): done. Tests check energy conservation, reversibility, z = 0, Gaussian beam width,
  the analytic Fresnel solution for a square, and a cross-check against odak.
- Phase 2 (GS, DPAC, SGD): done. See `results/2026-12-01_2d-compare-z20cm/` and `..._z5cm/`.
  SGD is best everywhere. At 20 cm DPAC beats GS, because the band limit acts as the low-pass filter DPAC needs;
  at 5 cm (no such filtering) the expected order SGD > GS > DPAC appears.
- Phase 3 (bit depth, colour, multi-plane, time multiplexing): done. See `results/phase3_summary.md`.
- Phase 4 (low-bit phase holograms: tangent vs chord, chord relaxation): draft write-up in [paper/phase4_draft.md](paper/phase4_draft.md).

## License note

Stanford's `neural-holography` / `holographic-AR-glasses` code is CC BY-NC. It is used as reference only and none of it is copied here.

# holo: computer-generated holography for AR glasses (simulation)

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
```

## Layout

- `holo/propagation.py`: band-limited angular spectrum method (`propagate_asm`). The docstring explains the physics.
- `holo/config.py`: default physical parameters (520 nm, 6.4 µm pitch, 20 cm, 512×512), device and seed helpers.
- `holo/algorithms/`, `holo/metrics.py`, `holo/utils/`, `experiments/run_2d.py`: Phase 2 (stubs for now).
- `tests/`: pytest physics checks. `results/`: one folder per experiment with config, metrics and figures.

## Status

- Phase 0 (scaffold): done.
- Phase 1 (ASM + tests): done. Tests check energy conservation, reversibility, z = 0, Gaussian beam width,
  the analytic Fresnel solution for a square, and a cross-check against odak.

## License note

Stanford's `neural-holography` / `holographic-AR-glasses` code is CC BY-NC. It is used as reference only and none of it is copied here.

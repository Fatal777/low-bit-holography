# Phase 3 summary: making the simulated display realistic

Date: 2026-12-01. Code: `experiments/phase3.py`, `holo/slm.py`, `holo/algorithms/sgd.py`.
Setup unless stated: green 520 nm, 6.4 µm pitch, 512×512, image plane 20 cm away, SGD with Adam (lr 0.1, 500 iterations,
start phase uniform in ±0.1π). Quality is PSNR/SSIM on intensity after one global brightness fit (per colour channel
for colour). Rerun any part with `python experiments/phase3.py --part bits|colour|multiplane|tm`.

Reminder from Phase 2: at 20 cm a 512-pixel window only passes spatial frequencies below 31.5 cycles/mm, so fine
detail (2–4 px bars) can't be reproduced by any method. The chart image is always limited by this.

## 1. SLM bit depth

`results/2026-12-01_phase3-bits/` — ![](2026-12-01_phase3-bits/psnr_vs_bits.png)

| bits | hopper: quantise after / STE | terrain: quantise after / STE | chart: quantise after / STE |
|---|---|---|---|
| continuous | 26.55 | 41.68 | 14.63 |
| 8 | 26.55 / 26.54 | 41.68 / 41.67 | 14.63 / 14.61 |
| 6 | 26.53 / 26.50 | 40.87 / 41.07 | 14.62 / 14.56 |
| 4 | 26.08 / 26.22 | 34.71 / **36.76** | 14.44 / 14.50 |
| 2 | 19.03 / **22.90** | 17.54 / **24.68** | 11.59 / **14.04** |
| 1 | **11.82** / 9.01 | **14.28** / 9.72 | **6.98** / 6.45 |

"Quantise after" = optimise continuous phase, then round to the SLM's levels. "STE" = quantisation-aware SGD: the
forward pass uses the rounded phase, the backward pass treats rounding as the identity (straight-through estimator).

- 6–8 bits are effectively continuous. 4 bits costs little, except on smooth content (terrain), where STE recovers 2 dB.
- At 2 bits STE gains 3.9–7.1 dB: optimising *through* the quantiser is what makes coarse SLMs usable.
- **At 1 bit STE fails**: it is worse than plain rounding. With 2 levels (0 and π), the nearly flat starting phase
  rounds to 0 everywhere, and identity gradients struggle to push pixels across the π/2 halfway point. Choi et al.
  (2022) use Gumbel-softmax instead of STE, which likely avoids this. Binary phase also has a physics limit: the
  field e^{iφ} ∈ {−1, +1} is real, so its image always contains a mirrored "twin" copy.

## 2. Full colour

`results/2026-12-01_phase3-colour/` — ![](2026-12-01_phase3-colour/colour.png)

| channel (λ) | own wavelength | computed for 520 nm |
|---|---|---|
| R (638 nm) | 25.57 dB / 0.735 | 11.53 dB / 0.233 |
| G (520 nm) | 26.38 / 0.767 | same |
| B (450 nm) | 27.40 / 0.791 | 11.06 / 0.136 |
| RGB | **26.39 / 0.764** | 12.99 / 0.379 |

- Each channel is optimised separately with its own wavelength and shown with its own laser, then combined.
  In a real display this is done one colour after another (field-sequential).
- A phase pattern only works for the wavelength it was computed for: the same pattern under red or blue light
  diffracts at different angles and the image falls apart (−14 to −16 dB).
- Assumption: the SLM's phase is calibrated per wavelength (real SLMs need a lookup table per laser for this).
- Blue scores slightly higher than red: shorter wavelengths have a looser band limit at the same distance.

## 3. Multi-plane (3D)

`results/2026-12-01_phase3-multiplane/` — ![](2026-12-01_phase3-multiplane/multiplane.png)

The chart is split into three depth regions: Siemens star at 19 cm, bar groups at 20 cm, ramp and background at 21 cm.
The 3-plane SGD loss at each plane only counts that plane's region (where it should be in focus). PSNR inside the
in-focus region:

| plane | single-plane SGD (optimised for 20 cm only) | 3-plane SGD |
|---|---|---|
| 19 cm (star) | 4.9 dB | **12.5 dB** |
| 20 cm (bars) | 11.4 | 11.7 |
| 21 cm (ramp + background) | 16.8 | **27.9** |

Runtime: 15 s single-plane vs 44 s for 3 planes (3 propagations per step).

- 1 cm of refocus is enough to destroy a single-plane hologram: the image is a speckled blur at 19 and 21 cm. The
  3-plane hologram puts each region in focus at its own depth and leaves it blurred elsewhere: those are the focus
  cues that address the vergence–accommodation conflict.
- The bars don't improve: they're limited by the 20 cm band limit, not by depth.
- Light outside each plane's region is unconstrained, so the optimiser dumps stray light there, mostly at the edges
  (visible at 19 cm). A real 3D target would need a defocus model for those regions (Choi et al. 2021/2022 render
  focal stacks from RGBD) instead of leaving them free.

## 4. Time multiplexing and speckle

`results/2026-12-01_phase3-tm/` — ![](2026-12-01_phase3-tm/psnr_vs_frames.png)

The eye averages the intensity of K frames shown in quick succession. "Jointly" = all K phase patterns optimised
together so that their *average* intensity matches the target. Hopper, PSNR in dB:

| frames K | continuous, joint | 2-bit, joint | 1-bit, joint | GS, independent frames averaged |
|---|---|---|---|---|
| 1 | 26.55 | 22.90 | 9.01 | 15.34 |
| 2 | 28.77 | 26.07 | 9.61 | 17.53 |
| 4 | 30.43 | 28.12 | 10.17 | 19.42 |
| 8 | 30.99 | **29.43** | 10.48 | 20.97 |

- **8 frames at 2 bits beat 1 frame of continuous phase (29.4 vs 26.6 dB).** That is the core claim of
  Time-multiplexed Neural Holography (Choi et al. 2022, shown there at 4 bits), reproduced in our simulation.
- Averaging independent GS holograms is plain speckle averaging: each frame has its own random speckle, so the
  noise power drops roughly like 1/K (ideally +3 dB per doubling; we see +2.2, +1.9, +1.6 dB, because part of the
  error isn't speckle). Jointly optimised frames do much better because they cooperate instead of just averaging out.
- 1-bit stays broken at every K: the STE problem from section 1.
- Runtimes in this run are unreliable: it shared the machine with Phase 4 training.

## Caveats

- One distance (20 cm) and a 512×512 window: absolute numbers are limited by the band limit (see Phase 2).
- Pixel values are used as linear intensity (no sRGB gamma).
- Single seed per configuration; differences under ~0.3 dB are within noise.

## What this means for Phase 4

The low-bit regime (1–2 bits) is where quantisation-aware optimisation matters most, and STE breaks at 1 bit. Phase 4
(a tiny network that outputs native low-bit phase) should compare STE against Gumbel-softmax at 1–2 bits, not only at 4.

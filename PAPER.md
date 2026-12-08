# Chords, Not Tangents: Why Straight-Through Gradients Fail for 1–2-Bit Phase Holograms, and a Simple Fix

**Saad H Ilkal**, independent research · Preprint / technical report, December 2026 · Work in progress, not peer reviewed

Code and every result folder cited below are in this repository.

---

## Abstract

Holographic displays for AR glasses use a phase-only spatial light modulator (SLM). Cheap, fast SLMs offer only a few phase levels: 1, 2 or 4 bits. The standard way to optimise a hologram for such a device is to optimise a continuous phase and pass gradients "straight through" the quantiser (the straight-through estimator, STE). We show, in simulation, that this breaks down in a predictable way as the bit depth falls. On the unit circle of SLM fields, the STE gradient points along the **tangent**, but the only moves the SLM can actually make are jumps along the **chord** to a neighbouring level. The angle between the two is exactly π/2^b. That is 90° at 1 bit, so the STE gradient carries no information about the only possible move. We measure this directly. The STE's predicted loss change has rank correlation 0.01–0.04 with the true change at 1 bit, 0.67–0.68 at 2 bits and 0.98 at 4 bits, while a chord-based prediction scores 1.00 at every bit depth. Following this geometry, we use a noise-free **chord relaxation**: each pixel is a softmax-weighted mix of its allowed level fields, with a temperature annealed towards zero. On 20 held-out DIV2K crops (520 nm, 20 cm, 512×512), it reaches 20.8 dB at 1 bit, where every STE-style rule stays at 8.6–11.8 dB. At 2 bits it gains 1–5 dB over tuned STE baselines and wins on all 20 test images at 20 or more steps. At 4 bits it is within 0.5 dB of the best rule, as the geometry predicts. The same relaxation used as a network training head raises a 30k-parameter hologram network from 14.2 to 17.4 dB at 2 bits and from 8.9 to 15.1 dB at 1 bit. Annealed relaxations are not new (Gumbel-softmax in Choi et al. 2022, a sigmoid in Sha et al. 2024). Our contribution is the measured geometric explanation of *when and why* STE fails, and a controlled comparison across bit depths, distances, wavelengths and both per-image optimisation and network training.

---

## 1. Introduction

Display glasses today show a flat image at one fixed focus distance. Your eyes point at one depth but focus at another, which causes eye strain. This is the vergence–accommodation conflict. Holographic displays could fix it: instead of showing a picture, they recreate the light *wave*, so that different parts of the scene come into focus at different depths. The device that shapes the wave is a phase-only SLM, a grid of pixels that each delay laser light by a chosen amount.

Computer-generated holography (CGH) is the problem of choosing those delays. Given a target image, find the SLM phase pattern φ such that

$$\left|\,P_z\!\left(e^{i\varphi}\right)\right|^2 \approx \text{target},$$

where $P_z$ models light travelling a distance z from the SLM to the image. Since Neural Holography (Peng et al., 2020), the best results come from treating φ as a parameter and running gradient descent through a differentiable model of $P_z$.

Real SLMs, however, cannot show any phase. Fast or cheap ones (for example, ferroelectric binary SLMs, or MEMS devices) offer only $N = 2^b$ levels. The usual fix is the straight-through estimator: quantise in the forward pass, and pretend the quantiser is the identity in the backward pass. This works well at 4 bits and above. Earlier work (Choi et al., 2022) already observed that low bit depths need something else and used Gumbel-softmax.

This report asks a narrower question: **why** does STE fail at low bit depth, can the failure be measured, and does a fix designed from that measurement work across settings? The project was done entirely in simulation, as a way to learn the field by rebuilding the classic methods first (Section 3) before attempting anything new (Sections 4–6).

**Contributions**

1. A simple geometric account of STE failure for N-level phase SLMs: the tangent-vs-chord angle is π/N. We measure its effect per pixel, by rank-correlating predicted against true loss changes (Section 4).
2. Two update rules that follow the chord instead of the tangent: a discrete **flip** rule, and a noise-free annealed **chord relaxation**. We compare them against tuned Adam/STE baselines, a smooth per-pixel step, and our own implementation of Gumbel-softmax (Section 5).
3. Evidence that the advantage follows the geometry. It is large at 1 bit, clear at 2 bits and about zero at 4 bits. It holds at a second distance (5 cm), a second wavelength (638 nm), with time multiplexing, and as a network training head (Sections 5–6).
4. A from-scratch, tested open implementation (band-limited ASM, GS, DPAC, SGD, quantisation, colour, multi-plane, time multiplexing), with no code copied from CC BY-NC sources.

---

## 2. Background and related work

**Propagation.** We use the band-limited angular spectrum method (ASM) of Matsushima & Shimobaba (2009). The field is moved to the frequency domain, multiplied by the free-space transfer function $H(f_x,f_y)=\exp\!\big(i2\pi z\sqrt{1/\lambda^2-f_x^2-f_y^2}\big)$, and moved back. Frequencies that would alias at distance z are removed.

**Classic CGH.** Gerchberg–Saxton (GS) bounces between the SLM and image planes, keeping the phase and replacing the amplitude. Double-phase amplitude coding (DPAC) writes a complex field as two interleaved phase-only patterns in closed form: it is very fast but loses quality. SGD with autodiff ("Neural Holography", Peng et al., SIGGRAPH Asia 2020) gives a large quality jump and introduced HoloNet, a network that predicts phase in real time.

**Low-bit SLMs.** Time-multiplexed Neural Holography (Choi et al., SIGGRAPH 2022) shows several fast low-bit frames that the eye averages, and optimises with a Gumbel-softmax relaxation. Sha et al. (Scientific Reports, 2024) optimise binary-phase holograms with L-BFGS through a sigmoid relaxation. Holographic AR glasses with waveguides (Gopakumar et al., Nature 2024; Jang et al., Nature Communications 2024) motivate the target application.

**What is and isn't new here.** Annealed or stochastic relaxations of the quantiser are known (above). We did not find (a) a per-pixel measurement of how well the STE gradient predicts real level jumps as a function of bit depth, or (b) a controlled side-by-side of STE, smooth-step, flip, Gumbel and noise-free chord relaxation across 1/2/4 bits, two distances, two wavelengths, time multiplexing and network training. That comparison, and the geometric explanation tying it together, is the contribution. The literature search was not exhaustive, and corrections are welcome.

---

## 3. Rebuilding the baselines (Phases 1–3)

**Setup used throughout** (unless stated): green laser λ = 520 nm, SLM pixel pitch 6.4 µm, propagation distance z = 20 cm, 512×512 window, band-limited ASM. Loss: MSE between the scaled reconstructed amplitude and the target amplitude, with the scale solved in closed form. Pixel values are treated as linear intensity. Hardware: a laptop (Apple M3 Pro, PyTorch MPS backend).

**Physics tests.** The propagator passes 40 pytest checks in total. These include energy conservation, reversibility ($P_{-z}P_z u = u$), the z = 0 identity, Gaussian-beam width against the analytic formula, the analytic Fresnel solution for a square aperture, and a cross-check against the `odak` library.

**Phase 2: GS vs DPAC vs SGD** (`results/2026-12-01_2d-compare-z20cm/`, continuous phase):

| image | GS | DPAC | SGD |
|---|---|---|---|
| hopper | 15.34 dB | 19.03 | **26.55** |
| terrain | 15.39 | 22.11 | **41.74** |
| chart | 12.28 | 12.95 | **14.63** |

SGD is best everywhere, as expected. At 20 cm, DPAC beats GS, because the band limit acts as the low-pass filter DPAC needs. At 5 cm the textbook order SGD > GS > DPAC appears.

![GS vs DPAC vs SGD at 20 cm](results/2026-12-01_2d-compare-z20cm/comparison.png)

**Phase 3: realism** (`results/phase3_summary.md`). Full colour (R/G/B optimised separately: 26.4 dB combined), 3-plane focal stacks (each region in focus only at its own depth), and time multiplexing. Jointly optimised frames reproduce the central claim of Choi et al. 2022: **8 frames at 2 bits (29.4 dB) beat 1 frame of continuous phase (26.6 dB)**. The same experiment exposed the problem this report studies. **At 1 bit, STE stays broken for any number of frames (9.0–10.5 dB).**

![Time multiplexing](results/2026-12-01_phase3-tm/psnr_vs_frames.png)

---

## 4. Why STE fails: tangent vs chord

An N-level phase SLM can only produce fields $u = e^{i\theta_k}$ with $\theta_k = 2\pi k/N$. Those are N points on the unit circle.

STE optimises a continuous φ and uses $\partial u/\partial\varphi = iu$. So the gradient step moves u along the **tangent** to the circle. But after quantisation, the only change the SLM can make to a pixel is a jump to a neighbouring level:

$$\Delta u = u\,\big(e^{i2\pi/N}-1\big),$$

which points along the **chord** between two level points. The angle between the tangent and the chord is

$$\angle(\text{tangent},\text{chord}) = \pi/N = \pi/2^b \quad\Rightarrow\quad 90^\circ \text{ (1 bit)},\; 45^\circ \text{ (2 bits)},\; 11.25^\circ \text{ (4 bits)}.$$

At 1 bit the two levels are +1 and −1. The only jump, u → −u, is exactly perpendicular to the tangent iu, so the STE gradient's first-order prediction for that jump is zero. Whatever the gradient says, it is not information about the move the hardware can make.

**Measurement** (`experiments/phase4_geometry.py`, `results/2026-12-08_phase4-geometry/`). For single-pixel, one-level jumps, we compare the first-order predicted loss change with the true change from re-running the forward model. The tangent (STE) prediction is $\mathrm{Re}\big(\overline{g}\cdot iu\big)\Delta\theta$. The chord prediction is $\mathrm{Re}\big(\overline{g}\cdot\Delta u\big)$, where g = ∂L/∂u. We do this at a random state and at an optimised state:

| bits | chord–tangent angle | Spearman ρ, tangent | Spearman ρ, chord | recall of improving jumps, tangent | recall, chord |
|---|---|---|---|---|---|
| 1 | 90° | 0.01–0.04 | **1.00** | 0.49–0.53 | **1.00** |
| 2 | 45° | 0.67–0.68 | **1.00** | 0.76–0.78 | **1.00** |
| 4 | 11.25° | 0.98 | **1.00** | 0.95–1.00 | **1.00** |

At 1 bit, STE is no better than a coin flip at picking which pixels to change. At 4 bits it is nearly perfect. This predicts where a chord-aware method should help (1–2 bits) and where it should not matter (4 bits). The next section tests that prediction.

![Predicted vs true loss change, 1 bit](results/2026-12-08_phase4-geometry/predicted_vs_true_1bit.png)

---

## 5. Chord-following update rules

**Rules compared** (all in `experiments/phase4_steprule.py`):

- **adam / adam-cos.** Continuous phase plus STE, Adam with a constant or cosine learning rate. This is the standard baseline, tuned per step count (it beat the earlier under-tuned SGD-STE baseline by 1.3–3 dB).
- **soft.** A smooth per-pixel step $\varphi \leftarrow \varphi - a_k\, g/(|g| + c\cdot\mathrm{rms}(g))$, with STE.
- **flip** (discrete, no continuous phase). Predict each pixel's loss change for the actual chord jump to each neighbouring level. Then make the best fraction of the improving jumps.
- **gumbel.** Straight-through Gumbel-softmax over levels, as in Choi et al. 2022 (our own implementation).
- **anneal** (chord relaxation, ours). Each pixel holds logits $x_{p,k}$ over the N levels. The field is the mix $u_p=\sum_k \mathrm{softmax}(x_p/\tau)_k\, e^{i\theta_k}$, a point on the chords inside the circle. The temperature τ is annealed towards zero, so each pixel is pushed onto one level, and the final hologram is the argmax, a true N-level pattern. At 1 bit this reduces to $u = \tanh(x/\tau)$. It differs from Gumbel-softmax only by having **no sampling noise**.

**Protocol.** 20 held-out DIV2K crops for testing and 5 others for validation. Hyperparameters are chosen per step budget K on the validation set only. Starts are either random (near-flat) or a trained network's output ("net"). We report PSNR of the final, truly quantised hologram.

**1 bit** (random start, `results/2026-12-08_phase4-steprule-b1*`):

| rule | K=20 | K=100 | K=500 |
|---|---|---|---|
| any STE rule (adam, adam-cos, soft) | 8.6–11.8 | 8.6–11.8 | 8.6–11.8 |
| continuous SGD, then rounded | | | 11.0 |
| DPAC, rounded | | | 9.8 |
| flip | 14.99 | 15.60 | 15.91 |
| gumbel (prior art) | 17.50 | 19.56 | 20.83 |
| **anneal (ours)** | 16.71 | 19.11 | **20.79** |

STE rules never leave their start. Flips work but plateau. The two relaxations tie at 1 bit.

**2 bits** (`results/2026-12-08_phase4-steprule-b2-anneal/`, `-gumbel/`):

| start | rule | K=5 | K=20 | K=100 | K=500 |
|---|---|---|---|---|---|
| random | adam-cos | 14.22 | 16.54 | 21.93 | 23.63 |
| random | soft | 16.23 | 20.86 | 22.67 | 23.17 |
| random | gumbel | 15.23 | 19.17 | 22.02 | 23.45 |
| random | **anneal** | **17.59** | **21.71** | **23.74** | **24.61** |
| net | adam-cos | 15.86 | 17.99 | 22.73 | 23.96 |
| net | soft | **19.18** | 22.26 | 23.10 | 23.25 |
| net | gumbel | 15.11 | 17.06 | 20.38 | 22.82 |
| net | **anneal** | 18.97 | **23.19** | **24.36** | **24.87** |

At K ≥ 20, anneal beats both soft and adam-cos on all 20 test images. From a good network start, Gumbel is 2–6 dB worse than anneal: its sampling noise scrambles the start. The smooth step still wins at 5 steps from the net start.

**4 bits** (`results/2026-12-08_phase4-steprule-b4-anneal/`): anneal is within 0.5 dB of the best rule at every K (for example, 25.17 vs 25.37 for adam-cos at K = 500 from random). That is the expected outcome when the tangent is already a good approximation (11.25°).

**Does it hold elsewhere?** Anneal wins all 12 cells of {1, 2 bits} × {20, 100, 500 steps} × {z = 5 cm, λ = 638 nm}:

| setting (K=500) | anneal | next best |
|---|---|---|
| 1 bit, red 638 nm | 20.45 | 15.72 (flip) |
| 2 bits, red 638 nm | 23.72 | 23.10 (Adam) |
| 2 bits, z = 5 cm | 17.50 | 15.56 (soft) |
| 1 bit, z = 5 cm | 15.39 | 15.16 (flip) |

The 1-bit, 5 cm margin is small. Every method scores low there.

**Time multiplexing at 1 bit** (`results/2026-12-08_phase4-b1-multiframe/`), with F frames jointly optimised:

| method | F=1 | F=2 | F=4 | F=8 |
|---|---|---|---|---|
| joint anneal | **20.56** | **25.09** | **26.04** | **25.91** |
| joint flips | 15.02 | 19.42 | 22.10 | 23.76 |
| continuous TM, rounded to 1 bit | 11.83 | 12.78 | 13.10 | 13.17 |

Four 1-bit frames reach 26.0 dB. That is slightly above one frame of unconstrained continuous phase (25.2 dB in the same setup).

**Cost.** Per step at 512² on the laptop: Adam/soft 2.9–3.0 ms, and anneal 3.3, 4.0 and 8.7 ms at 1, 2 and 4 bits. Comparing by step count is therefore fair at 1–2 bits.

---

## 6. Chord relaxation as a network training head

For real-time use, a network must output the hologram directly. We train TinyHoloNet, a small CNN with about 30k parameters and width 8, on 512×512 DIV2K crops for 10k steps. We compare output heads that turn the network's prediction into an N-level pattern. The **mix** head uses the chord relaxation above during training (τ annealed to 0.03) and argmax at test time, so the test outputs are true N-level holograms.

| bits | mix (ours) | STE | Gumbel | round | DPAC, rounded |
|---|---|---|---|---|---|
| 2 | **17.44** | 14.19 | 13.92 | 13.75 | 12.49 |
| 1 | **15.10** | 8.89 | — | — | 9.82 |

At 1 bit, the STE-trained network is worse than closed-form DPAC. That matches the 90° geometry. The mix head was still improving at 10k steps (16.1 → 17.4 dB over the last 2k steps), so these numbers are a lower bound. The network runs in roughly 8 ms per 512² frame, but it is still far below per-image optimisation (15.1 vs 20.8 dB at 1 bit).

We also tried unrolling K quantisation-aware steps inside the network ("UnrolledHoloNet"). It reached 17.7–18.9 dB at 2 bits with 5 steps once training was stabilised (first-order unrolling, small learning rates, the smooth step). Those runs are in `results/2026-12-0{6,7}_phase4-unrolled*`.

---

## 7. Notes, negative results and corrections

- **A corrected claim.** An earlier commit reported a 17.5 dB "real-field ceiling" at 1 bit. It was attributed to the twin image: a real field satisfies $|P_z u| = |P_{-z} u|$. That limit was an optimiser failure, not physics. Started from the anneal solution, an unconstrained real field reaches 23.4 dB. The twin-image symmetry is real, but it does not cap quality at 17.5 dB.
- At 1 bit, every gradient rule from a full-range random start stays at 8.55 dB. Starting near-flat is 4–5 dB better than a full-range start at 2 bits for every rule.
- Flip polishing after soft/Adam at 2 bits gains ≤ 0.1 dB. A single-sideband Fourier filter does not lift 1-bit quality, because it halves the bandwidth.
- Seeds 1 and 2 change the step-rule results by ≤ 0.2 dB.

## 8. Limitations

- **Simulation only.** There is no SLM, camera or camera-in-the-loop calibration, and real devices add phase non-linearity, fringing and aberrations.
- One dataset (DIV2K, grayscale, downscaled 2×), 20 test crops, PSNR only (no perceptual metric), one 512×512 window and a band-limited distance of 20 cm. Most results are from a single seed.
- Hyperparameter grids are small and were tuned on 5 validation images. The flat plateau of the multi-frame result after 4 frames may come from this.
- The relaxation itself is close to known methods. At 1 bit it ties Gumbel-softmax, and the clear gain over Gumbel is at 2 bits from a warm start.
- The network experiments use a very small model and short training runs.

## 9. Conclusion

For few-level phase SLMs, the STE gradient points along the tangent of the unit circle, but the hardware can only move along chords. The angle between them, π/2^b, predicts how badly STE does. We measured this per pixel: STE is about as good as chance at choosing jumps at 1 bit and near-perfect at 4 bits. A noise-free relaxation that keeps the field on the chords turns that diagnosis into quality. Gains are large at 1 bit, 1–5 dB at 2 bits, and none at 4 bits. They hold across two distances, two wavelengths, time multiplexing and network training. The next steps are a perceptual metric, longer network training, and testing on a real binary or 2-bit SLM.

---

## Reproducing

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[dev,crosscheck]"
.venv/bin/python -m pytest                                 # physics + algorithm tests
.venv/bin/python experiments/run_2d.py                     # Phase 2
.venv/bin/python experiments/phase3.py                     # Phase 3
.venv/bin/python experiments/phase4_geometry.py            # Section 4
.venv/bin/python experiments/phase4_steprule.py --help     # Section 5
.venv/bin/python experiments/phase4_train.py --help        # Section 6 (needs DIV2K valid HR in ~/datasets/DIV2K)
```

Every number above comes from a `metrics.json` / `table.md` in `results/`, and each folder's `config.json` records the settings. DIV2K images are not redistributed here.

## References

1. Matsushima, K., Shimobaba, T. *Band-limited angular spectrum method for numerical simulation of free-space propagation in far and near fields.* Optics Express, 2009.
2. Gerchberg, R. W., Saxton, W. O. *A practical algorithm for the determination of phase from image and diffraction plane pictures.* Optik, 1972.
3. Peng, Y., Choi, S., Padmanaban, N., Wetzstein, G. *Neural Holography with Camera-in-the-loop Training.* ACM SIGGRAPH Asia 2020.
4. Choi, S., Gopakumar, M., Peng, Y., Kim, J., O'Toole, M., Wetzstein, G. *Time-multiplexed Neural Holography.* ACM SIGGRAPH 2022. arXiv:2205.02367.
5. Sha et al. Binary-phase hologram generation with L-BFGS and a sigmoid relaxation. Scientific Reports, 2024.
6. Gopakumar, M. et al. *Full-colour 3D holographic augmented-reality displays with metasurface waveguides.* Nature, 2024.
7. Jang, C., Bang, K., Chae, M., Lee, B., Lanman, D. *Waveguide holography for 3D augmented reality glasses.* Nature Communications, 2024.
8. Bengio, Y., Léonard, N., Courville, A. *Estimating or propagating gradients through stochastic neurons for conditional computation.* arXiv:1308.3432, 2013.
9. Jang, E., Gu, S., Poole, B. *Categorical reparameterization with Gumbel-softmax.* ICLR 2017.
10. Agustsson, E., Timofte, R. *NTIRE 2017 challenge on single image super-resolution: Dataset and study (DIV2K).* CVPR Workshops, 2017.
11. Akşit, K. et al. *Odak* (open-source computational light toolkit). https://github.com/kaanaksit/odak

**Acknowledgements.** Experiments were designed, run and analysed with help from an AI coding assistant (Claude). Stanford's `neural-holography` and `holographic-AR-glasses` code (CC BY-NC) was read for reference only; no code was copied.

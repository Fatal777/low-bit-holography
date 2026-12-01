# Project: Computer-Generated Holography for AR Glasses (simulation-first)

This file is the project brief. Read it fully before doing any work in this repo.

## About me

- I'm Saad. Background: BTech in AI/ML, working as a software engineer. Strong in Python, PyTorch, and ML.
- **I'm new to optics and wave physics.** When you implement something physical (propagation, sampling, coherence), explain the physics in plain words in the docstring and in your reply. Short derivations are welcome. Don't assume I know Fourier optics terms. Define them the first time.
- Goal: learn this field properly and do a small piece of original work I can write up (arXiv / portfolio). This is a research and learning project, not a product.

---

## 1. The problem we're trying to solve

### 1.1 Why glasses displays are hard
Display glasses (Meta Ray-Ban Display, Orion, Android XR glasses) put a tiny display near the eye and use an optical "combiner", usually a **waveguide**, to send its image into your eye while you still see the real world. Today's waveguide displays have three big limits:

1. **Fixed focus.** The virtual image sits at one focal distance, usually optical infinity. Real objects sit at many depths. Your eyes converge on one depth but focus on another. This is the **vergence–accommodation conflict (VAC)**. It causes eye strain and makes virtual objects look like they're floating instead of sitting in the world.
2. **Small field of view and eyebox.** The image covers a small part of your vision, and you only see it when your eye is in a small zone (the eyebox).
3. **Bulk, weight, and power.** Correcting optics with glass and lenses adds weight. Glasses need to be about 50 g and look normal.

### 1.2 Why holography is the promising answer
A **holographic display** doesn't show a picture of light. It recreates the light *wave* itself (amplitude and phase) as if it came from a real 3D scene. A device called a **phase-only spatial light modulator (SLM)** delays the phase of coherent laser light differently at each pixel. Choose the right phase pattern and the light self-organises into the image you want, at the depth you want. That gives:
- **True focus cues** (fixes VAC): different parts of the image can be in focus at different depths.
- **Aberration correction in software** instead of heavy glass.
- **Thinner optics** when combined with waveguides (see Meta's *Waveguide Holography* and Stanford/Nvidia's *metasurface waveguide* Nature 2024 paper).

### 1.3 The core computational problem (what we will actually work on)
**Computer-generated holography (CGH):** given a target image (2D, or later RGBD / a 3D focal stack), find the SLM phase pattern `φ` such that

```
| P_z( exp(i·φ) ) |²  ≈  target_intensity
```

where `P_z` is the physics of light travelling a distance `z` from the SLM to the image plane (we'll use the **angular spectrum method**, ASM).

This is a **non-convex phase retrieval problem**. Only the phase is controllable, and only the intensity is observed. It's a natural fit for gradient-based optimisation and neural networks, which is why ML people can contribute here.

### 1.4 What makes it hard (the open sub-problems)
| Sub-problem | Why it matters |
|---|---|
| **Image quality** | Speckle noise, ringing, ghosting, low contrast. Holograms still look worse than normal displays. |
| **Speed** | Iterative optimisation (SGD) takes seconds per frame. Glasses need ≥60 fps per colour, on a low-power chip. |
| **Model mismatch** | The simulated `P_z` differs from real optics (SLM non-linearity, lens aberrations, laser imperfections). Stanford fixes this with "camera-in-the-loop" (CITL) calibration, which needs hardware. |
| **Hardware limits** | Cheap or fast SLMs have few phase levels (e.g. 4-bit). Pixel pitch limits field of view × eyebox (the **étendue** limit). |
| **3D content** | Producing correct focus cues for depth-varying scenes without artifacts at depth edges. |
| **Perceptual quality** | PSNR isn't what the eye cares about. Perceptual and foveated losses could spend the limited "budget" where the eye looks. |

### 1.5 Where the field is (the lineage we'll follow)
1. **Gerchberg–Saxton (GS, 1972):** iterative projection between SLM and image planes. Simple, decent, slow-ish, stuck in local minima.
2. **Double-phase amplitude coding (DPAC):** one-shot, closed-form encoding of a complex field into phase-only. Fast but loses quality and light.
3. **SGD with autodiff, "Neural Holography" (Peng et al., SIGGRAPH Asia 2020):** treat the phase as a learnable parameter and backprop through ASM. Big quality jump. They also introduced **HoloNet**, a CNN that predicts the phase in real time, and CITL calibration.
4. **Time-multiplexed Neural Holography (Choi et al., SIGGRAPH 2022):** use several fast frames from low-bit SLMs, averaged by the eye, to get better quality and 3D.
5. **Holographic AR glasses with metasurface waveguides (Gopakumar et al., Nature 2024):** full-colour 3D holography through a compact waveguide.
6. **Waveguide Holography (Jang et al., Meta, Nature Communications 2024):** holography through pupil-replicating waveguides with a large, steerable eyebox.

### 1.6 Our scope
- **Simulation only.** We have no SLM, laser, or camera. Everything here is reproducible in software.
- Phase 1–3 = learn by rebuilding the classics ourselves. Phase 4 = one small original contribution.

---

## 2. Rules for working in this repo

### 2.1 Licensing: important
- Stanford's `neural-holography` and `holographic-AR-glasses` code is **CC BY-NC (non-commercial)**. **Do not copy their code into this repo.** Read it for reference only, write our own implementation, and cite the papers.
- `odak` (UCL) is MPL-2.0. We may depend on it via pip (e.g. to cross-check our ASM), but our core code is our own.

### 2.2 Conventions
- **Language/stack:** Python 3.11+, PyTorch (complex64 tensors), NumPy, matplotlib, pytest. Optional: `odak`, `kornia` or `torchmetrics` for SSIM, `lpips`.
- **Units:** SI everywhere (metres, not mm). Name constants clearly (`wavelength_m`, `pixel_pitch_m`).
- **Tensor shape:** `(B, C, H, W)`, complex fields as complex64. Phase in radians, wrapped to `[-π, π)` only when exporting to an "SLM".
- **Device:** auto-select CUDA if available, else CPU. Everything must run on CPU at 512×512 for development.
- **Reproducibility:** seed everything. Every experiment saves its config (YAML/JSON), metrics, and figures to `results/<YYYY-MM-DD>_<short-name>/`.
- **Padding:** ASM must zero-pad (2× by default) to avoid circular-convolution wrap-around. Explain this in the docstring.
- **Source of truth is `.py` files.** Notebooks are fine for exploration in `notebooks/` but must import from the package.

### 2.3 Default physical parameters (configurable)
Based on the setup used in the Neural Holography paper. Verify against the paper's Appendix B and note any differences.
- Wavelengths: R 638 nm, G 520 nm, B 450 nm. Start with **green only**.
- SLM pixel pitch: 6.4 µm. SLM resolution: 1080 × 1920. Use 512 × 512 crops for dev.
- Propagation distance: ~20 cm (sweep later).
- Target images: a few standard test images. Ask me before downloading any dataset. DIV2K is the usual choice for training later.

### 2.4 How to work with me
- Work in **small, reviewable steps**. After each step, tell me what you built, what the result shows, and what's next.
- Write **tests before or alongside** physics code (see §3 Phase 1 tests).
- Ask before installing big dependencies or downloading datasets.
- If a result looks "too good" or "too bad", stop and check the physics (sampling, padding, units) before tuning.
- Commit after each working step with a clear message.

---

## 3. Phased plan

### Phase 0: Scaffold (first session)
- Create the package layout:
  ```
  holo/
    __init__.py
    config.py          # dataclass for physical + run params
    propagation.py     # ASM (band-limited), helpers
    algorithms/
      gs.py            # Gerchberg–Saxton
      dpac.py          # double-phase amplitude coding
      sgd.py           # gradient-descent phase optimisation
    metrics.py         # PSNR, SSIM (+ optional LPIPS)
    utils/
      io.py            # load/save images, phase maps
      viz.py           # side-by-side figures, phase maps, error maps
  experiments/
    run_2d.py          # CLI: --method gs|dpac|sgd --config ...
  tests/
  notebooks/
  results/
  pyproject.toml
  README.md
  ```
- `pyproject.toml` with pinned versions. `README.md` with setup steps.

### Phase 1: Physics core (ASM) with tests
Implement `propagate_asm(field, z, wavelength, pitch, pad=True, band_limit=True)`:
- Transfer function `H(fx, fy) = exp(i·2π·z·sqrt(1/λ² − fx² − fy²))`, with evanescent components zeroed.
- **Band-limited ASM** (Matsushima & Shimobaba, 2009) to avoid aliasing at long distances. Explain the limit in the docstring.
- Support negative `z` (back-propagation).

**Required tests (pytest):**
1. **Energy conservation:** total intensity before ≈ after propagation (Parseval), within tolerance, for a field that doesn't hit the edges.
2. **Reversibility:** `P_{-z}(P_z(u)) ≈ u`.
3. **z = 0 identity.**
4. **Known analytic case:** propagate a Gaussian beam and compare its width with the analytic Gaussian-beam formula.
5. **Cross-check:** compare with `odak`'s ASM output for the same inputs (if odak is installed; skip otherwise).

**Exit criteria:** all tests pass, plus a figure showing a square aperture's diffraction pattern at several distances.

### Phase 2: Classic CGH algorithms (2D, green)
1. **GS:** iterate SLM ↔ image plane, keep phase, replace amplitude with constraints.
2. **DPAC:** propagate target back to the SLM plane, encode the complex field as two interleaved phases `φ ± arccos(a)` (checkerboard), with amplitude normalisation.
3. **SGD:** `phase` as `nn.Parameter`, loss = MSE between `s·|P_z(e^{iφ})|` and target amplitude. Solve for the scale `s` in closed form per step (or learn it). Adam optimiser.
- `experiments/run_2d.py` runs any method and saves reconstruction, phase map, error map, PSNR/SSIM, and runtime.

**Exit criteria:** one comparison figure + table (GS vs DPAC vs SGD: PSNR, SSIM, time) on 3+ test images. Expect SGD > GS > DPAC in quality. If not, debug.

### Phase 3: Make it realistic
- **Quantisation:** simulate an N-bit SLM (8, 6, 4, 2 bits). Add quantisation-aware SGD (straight-through estimator or Gumbel-softmax). Plot PSNR vs bit depth.
- **Full colour:** run R, G, B separately (each with its own wavelength) and combine.
- **Multi-plane / 3D:** target = focal stack at 2–3 depths. Loss over all planes.
- **Speckle and time-multiplexing:** average K frames and plot quality vs K.

**Exit criteria:** a short write-up (`results/phase3_summary.md`) with plots for bit depth, colour, and multi-plane.

### Phase 4: Small original contribution (choose one with me)
Candidates. Each must be doable in simulation on one GPU:
1. **Tiny real-time network:** a HoloNet-style model under a parameter/latency budget, distilled from SGD outputs. Report the quality–speed tradeoff curve.
2. **Low-bit SLM quality:** a better method for 2–4-bit phase hologram optimisation.
3. **Perceptual / foveated loss:** spend quality where the eye looks. Evaluate with LPIPS or FLIP plus a simple gaze-contingent metric.
4. **RGBD → hologram speed:** fast 3D CGH from a single RGBD image with good depth-edge behaviour.

**Exit criteria:** a reproducible experiment, baselines from Phase 2–3, and a 4–6 page draft write-up.

### Compute
- Phases 0–2 run on CPU (laptop is fine).
- Phase 3+ and any network training will want an NVIDIA GPU (≥8 GB VRAM) or a rented cloud GPU. Make all scripts device-agnostic and resumable (checkpoints) so they can move to a cloud GPU easily.

---

## 4. Glossary (keep adding to it)
- **SLM (spatial light modulator):** a pixel array that changes the phase (or amplitude) of light passing through or reflecting off it.
- **Phase-only hologram:** we control only the delay of light, not its brightness, per pixel.
- **ASM (angular spectrum method):** compute propagation by decomposing a field into plane waves (FFT), shifting each wave's phase by distance travelled, and recombining (inverse FFT).
- **Band-limiting:** dropping spatial frequencies the sampling grid can't represent at a given distance, to avoid aliasing.
- **Speckle:** grainy noise from interference of coherent light with random phase.
- **Étendue:** the product of display area and angular spread. It's fixed by the SLM pixel count and pitch, which forces a tradeoff between field of view and eyebox.
- **VAC (vergence–accommodation conflict):** mismatch between where the eyes point and where they focus.
- **CITL (camera-in-the-loop):** calibrating the simulation model using photos of the real display. Out of scope for us (no hardware).
- **Focal stack:** images of a scene focused at several depths. Used as targets for 3D holograms.

## 5. References
- Peng, Choi, Padmanaban, Wetzstein. *Neural Holography with Camera-in-the-loop Training.* SIGGRAPH Asia 2020. Code (reference only, CC BY-NC): https://github.com/computational-imaging/neural-holography
- Choi, Gopakumar, Peng, Kim, O'Toole, Wetzstein. *Time-multiplexed Neural Holography.* SIGGRAPH 2022. https://arxiv.org/abs/2205.02367
- Gopakumar et al. *Full-colour 3D holographic augmented-reality displays with metasurface waveguides.* Nature 2024. https://www.nature.com/articles/s41586-024-07386-0 · Code: https://github.com/computational-imaging/holographic-AR-glasses
- Jang, Bang, Chae, Lee, Lanman. *Waveguide holography for 3D augmented reality glasses.* Nature Communications 2024. https://www.nature.com/articles/s41467-023-44032-1 · arXiv: https://arxiv.org/abs/2211.02784
- Odak (UCL Computational Light Lab): https://github.com/kaanaksit/odak · Docs and Computational Light course: https://kaanaksit.github.io/odak
- Matsushima & Shimobaba. *Band-limited angular spectrum method for numerical simulation of free-space propagation in far and near fields.* Optics Express, 2009.
- Goodman. *Introduction to Fourier Optics* (textbook). Chapters on scalar diffraction and the angular spectrum.

## 6. First instruction for Claude Code
Start with **Phase 0**, then **Phase 1**. Before writing code, give me a 5-line plan and the exact package versions you intend to pin. After Phase 1 tests pass, show me the square-aperture figure and explain in plain words what I'm looking at.

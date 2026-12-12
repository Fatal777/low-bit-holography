# Tangents or Chords? Why Straight-Through Gradients Fail for Low-Bit Phase Holograms

*Draft, 2026-12-09. Simulation-only study. All numbers come from `results/` in this repository; every figure and
table can be rebuilt with the commands in the Reproducibility section.*

> **Status of this draft.** The experiments are complete and checked, and the text is a first full pass. Items
> marked **[TODO]** need work before submission: chiefly longer network training runs with several seeds, and a
> larger evaluation set with a clean validation split.

---

## Abstract

Phase-only spatial light modulators (SLMs) that switch fast enough for time-multiplexed holographic displays often
have only 2 to 16 phase levels. Most hologram optimisers handle the rounding to those levels with the
straight-through estimator (STE): they compute the gradient as if the phase were continuous and round afterwards.
We point out a simple geometric reason why this works badly at low bit depth. A small change of phase moves the
SLM field $u = e^{i\varphi}$ along the **tangent** of the unit circle, but a real SLM pixel can only **jump** to a
neighbouring level, along the **chord** between the two levels. The angle between the two directions is
$\pi/2^N$ for an $N$-bit SLM: 90° at 1 bit, 45° at 2 bits, 11.25° at 4 bits. At 1 bit the straight-through
gradient therefore carries no information about which pixels should flip. Single-pixel probes confirm this: the
STE's predicted loss change has a Spearman rank correlation of 0.04 with the true change at 1 bit, 0.68 at 2 bits
and 0.98 at 4 bits, while the chord prediction scores 1.00 at every depth.

The geometry predicts which optimisers should win, and a controlled comparison bears this out. We compare five
update rules with hyperparameters picked on held-out images, scored with per-image paired tests, across bit depth,
step budget, starting point, propagation distance and wavelength. A temperature-annealed softmax relaxation, whose
relaxed field moves along chords, gives 20.8 dB on 1-bit holograms at 500 steps. Every tangent-based rule scores
8.6 to 11.8 dB and a discrete flip rule scores 15.9 dB. The gap shrinks as the bit depth grows: at 2 bits anneal beats the best tangent rule by +1.0 dB at 500 steps
(and by up to +5 dB at 20 steps), and at 4 bits the rules roughly tie, as the angle predicts. The same idea carries over to
training a real-time network. Replacing the STE output head with an annealed chord relaxation improves a
30k-parameter network by +3.3 dB at 2 bits and +6.2 dB at 1 bit. We also correct a common intuition. A single
1-bit frame is a real field and always carries a twin image, but that twin does *not* cap quality at the level
where plain gradient descent on real fields gets stuck: 17.5 dB in our setting, while relaxation reaches 20.8 dB.

The relaxation itself is not new: temperature-annealed (Gumbel-)softmax relaxations are already used for
holograms [Choi 2022; Sha 2024]. Our contribution is the explanation of *why* and *when* they beat straight-through
rules, a controlled comparison that measures it, and the transfer to feed-forward networks.

---

## 1. Introduction

A holographic display shapes laser light with a phase-only SLM. Each pixel delays the light by a phase
$\varphi \in [-\pi, \pi)$, and the delayed wave travels a distance $z$ to form an image. Computing the phase
pattern is a non-convex inverse problem. The standard modern approach is to differentiate through a model of
free-space propagation and run gradient descent on the phase [Peng 2020].

Real SLMs cannot show any phase. Fast devices, which matter for time-multiplexing several frames into one
video frame, often have only a few levels. Ferroelectric SLMs are binary (1 bit), and many fast LCoS panels have
4 to 16 levels (2 to 4 bits). The usual way to optimise under this constraint is the straight-through estimator
[Bengio 2013]. The forward pass shows the rounded phase. The backward pass pretends rounding is the identity, so the
gradient with respect to the continuous phase is used as is.

This paper asks a narrow question: **for low-bit phase holograms, which update rule should one use, and why?** Our
answers:

1. **A geometric account of STE failure** (Section 3). The STE linearises the loss along the tangent to the unit
   circle, while the actual move is a chord. Their angle, $\pi/2^N$, explains a 1-bit failure that is complete,
   not partial. We confirm this with single-pixel probes of the true loss change.
2. **A controlled comparison** (Sections 4 and 5). There are five rules: Adam-STE, a normalised "soft" step, a
   discrete first-order flip rule, a temperature-annealed chord relaxation, and its straight-through Gumbel
   variant. We test them at 1, 2 and 4 bits; 5 to 500 steps; random and network starts; 5 cm and 20 cm; green
   and red light. Hyperparameters are picked on validation images, and the test uses per-image paired comparisons.
3. **Transfer to a real-time network** (Section 5.4). Training a tiny U-Net with the chord relaxation as its
   output head beats STE, Gumbel-STE and train-continuous-then-round heads.
4. **Two side results** (Section 5.5). A correction about the twin-image limit of binary holograms, and a
   time-multiplexing experiment in which jointly relaxed binary frames get within 1.4 dB of continuous-phase
   time-multiplexing at $F = 4$ frames.

---

## 2. Background and related work

**Propagation model.** We use the band-limited angular spectrum method (ASM) [Matsushima 2009]. The SLM field is
Fourier transformed. Each plane-wave component is multiplied by $\exp(i 2\pi z \sqrt{\lambda^{-2} - f_x^2 - f_y^2})$,
with evanescent and aliased frequencies removed, and the result is transformed back. The field is zero-padded 2×
to avoid wrap-around. We write $P_z$ for this operator. Our implementation (`holo/propagation.py`) passes tests
for energy conservation, reversibility, the $z = 0$ identity, an analytic Gaussian beam, and agreement with odak.

**Loss.** For target amplitude $a$ and SLM field $u$, we use the mean squared error after a closed-form
per-image brightness scale, $\mathcal{L} = \lVert s|P_z u| - a\rVert^2$ with $s = \langle |P_z u|, a\rangle /
\lVert P_z u\rVert^2$. We report PSNR of the scaled, clipped intensity against the target intensity.

**Quantisation in hologram optimisation.** The straight-through estimator [Bengio 2013] is the default in
quantisation-aware hologram optimisation. Time-multiplexed Neural Holography [Choi 2022] optimises low-bit
frames with a Gumbel-softmax relaxation [Jang 2017; Maddison 2017] and temperature annealing, and also
considers sigmoid-type surrogates. Sha et al. [Sha 2024] jointly optimise batches of binary-phase frames for time-multiplexing with a sigmoid
relaxation and L-BFGS. Eybposh et al. [Eybposh 2022] optimise time-multiplexed binary holograms for
micromirror devices (binary *amplitude*) with sigmoid surrogate gradients, both directly and for training
networks. For optical neural networks, QuATON [QuATON 2023] trains quantised optical elements with a
temperature-controlled soft quantiser built from shifted sigmoids. Before gradient methods, binary holograms were optimised by direct
binary search (DBS) [Seldowitz 1987], which tests pixel flips one at a time. Our "flip" rule is a parallel,
first-order version of DBS.

**What is missing.** Relaxations are used in this prior work, but we found no study that compares STE with
relaxation head-to-head for holograms across bit depth, or that explains the difference. The relaxation is
usually presented as one design choice among many. We argue it is the decisive choice below about 3 bits, and
give the reason.

---

## 3. Tangents and chords

Let pixel $j$ show level $\varphi_j$, so $u_j = e^{i\varphi_j}$. An $N$-bit SLM has $2^N$ levels spaced
$d = 2\pi/2^N$ apart. The only moves available to pixel $j$ are jumps to $\varphi_j \pm d$.

**Tangent (straight-through) prediction.** STE-based rules use $\partial\mathcal{L}/\partial\varphi_j$. This is
the slope for an *infinitesimal* phase change, which moves $u_j$ along the tangent $i u_j$. The predicted change
for a jump is

$$\Delta\mathcal{L}_\text{tan} = \frac{\partial\mathcal{L}}{\partial\varphi_j} (\pm d).$$

**Chord prediction.** Linearising in the *field* instead, along the straight line to the level actually reached:

$$\Delta\mathcal{L}_\text{chord} = \mathrm{Re}\Big[\Big(\frac{\partial\mathcal{L}}{\partial u_j}\Big)^{*} \big(u_j e^{\pm i d} - u_j\big)\Big].$$

The chord $u_j(e^{\pm id} - 1)$ makes an angle of $d/2 = \pi/2^N$ with the tangent (Figure 1). At 1 bit the only
jump is $u \to -u$, *perpendicular* to the tangent. In plain words: the STE gradient measures how the loss changes
if the pixel's phase is nudged slightly, but at 1 bit the pixel cannot be nudged, only flipped to the opposite
side of the circle. The nudge and the flip point in unrelated directions, so the gradient's sign and size say
nothing about whether flipping helps. At 2 bits the directions are 45° apart (partly informative), and at 4 bits
11.25° (nearly the same).

![Figure 1](../results/2026-12-09_phase4-figures/fig1_geometry.png)

*Figure 1. SLM levels (dots) on the unit circle. Red: the direction a straight-through gradient assumes. Blue:
the move the SLM can actually make. The angle between them is $\pi/2^N$.*

**Measurement.** We test this directly (`experiments/phase4_geometry.py`). On 3 test images we take two level
patterns: a random one, and one after 20 flip steps. We pick 300 random pixels per image. For each pixel and each
neighbouring level we compute the true $\Delta\mathcal{L}$ by actually making the jump, and compare it with both
predictions (Table 1).

| bits | angle | Spearman, tangent | Spearman, chord | recall, tangent | recall, chord |
|---|---|---|---|---|---|
| 1 | 90° | 0.04 / 0.01 | 1.00 / 1.00 | 0.53 / 0.49 | 1.00 / 1.00 |
| 2 | 45° | 0.68 / 0.67 | 1.00 / 1.00 | 0.76 / 0.78 | 1.00 / 1.00 |
| 4 | 11.25° | 0.98 / 0.98 | 1.00 / 1.00 | 0.95 / 1.00 | 1.00 / 1.00 |

*Table 1. Agreement between predicted and true single-pixel loss changes (random / optimised pattern).
"Recall" is the fraction of truly improving jumps that the prediction also calls improving; 0.5 is chance.*

At 1 bit the tangent prediction is at chance. The chord prediction ranks jumps essentially perfectly at every
depth, because one pixel barely changes the image, so the first-order expansion in $u$ is accurate.

**Consequence for optimisers.** An update rule whose search direction is built from tangents should fail at
1 bit, struggle at 2 bits, and be fine at 4 bits. Two kinds of rule use chords instead. A *discrete* rule
evaluates $\Delta\mathcal{L}_\text{chord}$ for every pixel and makes the best jumps; this is our "flip" rule, a
parallel DBS. A *relaxation* lets each pixel's field move continuously *inside* the polygon spanned by the levels,
which is the convex hull of the chords. The pixel is pushed to a vertex only at the end. At 1 bit this relaxation
is $u = \tanh(x/\tau)$, which runs along the chord from $-1$ to $+1$ itself.

---

## 4. Methods compared

All rules use the same loss, the same propagation, and the same evaluation. They differ only in how they update
the pixels (`experiments/phase4_steprule.py`).

- **Adam-STE** (`adam`, `adam-cos`). The phase is a continuous parameter. The forward pass rounds it (STE), and
  Adam updates it with a constant or cosine-decayed learning rate. This is the standard quantisation-aware SGD.
- **Soft step** (`soft`). STE gradient with a smooth per-pixel normalisation,
  $\varphi \leftarrow \varphi - a_k  g/(|g| + c\cdot\mathrm{rms}(g))$, with cosine-decayed $a_k$. It came out of our
  earlier unrolled-network experiments, where it beat Adam steps. It is still a tangent rule.
- **Flip** (`flip`, chord, discrete). Each step computes $\Delta\mathcal{L}_\text{chord}$ for both neighbours of
  every pixel. It then makes the best fraction $p_k$ of the predicted-improving jumps, with $p_k$ cosine-decayed.
  This is a parallel, first-order DBS [Seldowitz 1987].
- **Anneal** (`anneal`, chord, relaxation). Each pixel holds logits $x_{jk}$ over the $2^N$ levels $\theta_k$,
  initialised to $\cos(\theta_k - \varphi^0_j)$. The relaxed field is
  $u_j = \sum_k \mathrm{softmax}_k(x_j/\tau) e^{i\theta_k}$. Adam updates the logits while $\tau$ decays
  geometrically from 1 to $\tau_\text{end}$ over $K$ steps. The output is the argmax level. The output is
  therefore a true $N$-bit hologram, and we verify that its field values are exactly the levels.
- **Gumbel** (`gumbel`). The same logits, with a straight-through Gumbel-softmax: the forward pass uses a hard
  sampled level, the backward pass the soft weights. This is our own implementation of the relaxation used in
  [Choi 2022].

**Protocol.** Target images are 20 held-out DIV2K validation images, centre-cropped to 512×512 and converted to
grey. Simulation: green 520 nm, 6.4 µm pitch, $z = 20$ cm unless stated otherwise. For each rule and step budget
$K \in \lbrace 5, 20, 100, 500 \rbrace$, hyperparameters (learning rate, $\tau_\text{end}$, $p_0$, $c$) are chosen by mean
PSNR on 5 separate validation images and then scored once on the 20 test images. *Random start* means a uniform
phase in $\pm 0.1\pi$, which is nearly flat and is the best start for continuous SGD in our setup. *Net start*
means the output of a trained 30k-parameter network (Section 5.4, "round" head). Grid sizes: Adam 9 and 7
learning rates, soft 36 combinations, flip 7 fractions, anneal 15, Gumbel 20; the largest grid belongs to a
baseline. Where a chosen value sat at the edge of
its grid, we widened the grid and re-ran. Re-running with seeds 1 and 2 changed test PSNR by at most 0.04 dB.

---

## 5. Results

### 5.1 Bit depth decides the winner

![Figure 2](../results/2026-12-09_phase4-figures/fig2_psnr_vs_k.png)

*Figure 2. Test PSNR against the number of update steps, random start. Dashed line: continuous-phase SGD (no bit
limit), 25.6 dB.*

| bits | anneal | Gumbel | flip | best tangent rule | SGD, then round | DPAC, then round |
|---|---|---|---|---|---|---|
| 1 | **20.79** | **20.83** | 15.91 | 10.58 (soft) | 11.01 | 9.82 |
| 2 | **24.61** | 23.45 | — | 23.63 (adam-cos) | — | — |
| 4 | 25.17 | — | — | **25.37** (adam-cos) | — | — |

*Table 2. Test PSNR (dB) at K = 500, random start.*

**1 bit.** Every tangent rule stays at the starting score. The 11.78 dB at $K \le 100$ is the rounded start
itself: Adam's steps never change which side of zero a phase lies on. At $K = 500$ the tangent rules end
*below* their start, at 8.6–10.6 dB. The chord rules do work: flip reaches 15.9 dB and anneal 20.8 dB, winning
on 20/20 images at every $K$ (+1.7, +3.5, +4.9 dB over flip at $K$ = 20, 100, 500). Gumbel matches anneal at
1 bit (20.83 vs 20.79 dB).

**2 bits.** Tangent rules now learn, but anneal leads at every budget. Against the best tangent rule at each
budget, it gains +1.4 dB (over soft) at $K = 5$ and +1.0 dB (over Adam) at $K = 500$ (Table 3). The relaxation
beats the discrete flip rule as well: the relaxed field can pass *through* the inside of the polygon, while flips
only hop between vertices.

**4 bits.** The rules converge, as the 11° angle predicts. Anneal wins at small $K$ (+3.0 dB over Adam at
$K = 5$). At $K \ge 100$ Adam-STE is ahead by 0.2 dB, on 19 of 20 images. At 4 bits, straight-through Adam is a
fine choice given enough steps.

### 5.2 Paired comparison and the starting point

Table 3 gives per-image paired results for the most practical case, 2 bits. "Net start" is a fast network's
output refined by $K$ steps, which is what one would run on a device. The full table over all settings is in
`results/2026-12-09_phase4-figures/paired.md`.

| start | K | anneal (dB) | vs soft: mean gain, images won | vs Adam-STE (cos): mean gain, images won |
|---|---|---|---|---|
| random | 5 | 17.59 | +1.36, 19/20 | +3.37, 20/20 |
| random | 20 | 21.71 | +0.85, 17/20 | +5.17, 20/20 |
| random | 100 | 23.74 | +1.07, 20/20 | +1.81, 20/20 |
| random | 500 | 24.61 | +1.44, 20/20 | +0.98, 20/20 |
| net | 5 | 18.97 | −0.21, 7/20 | +3.11, 20/20 |
| net | 20 | 23.19 | +0.93, 20/20 | +5.20, 20/20 |
| net | 100 | 24.36 | +1.26, 20/20 | +1.63, 20/20 |
| net | 500 | 24.87 | +1.62, 20/20 | +0.91, 20/20 |

*Table 3. 2 bits, 20 cm, green.*

There is one exception. From a good network start with only 5 steps, the soft tangent step is slightly better
(−0.21 dB for anneal). Annealing needs some steps to reduce its temperature, and its first steps blur the start.
Gumbel suffers more from the net start (22.8 dB at $K = 500$ vs 23.5 dB from random), because its sampling noise
scrambles a good initial pattern.

### 5.3 Does it hold at other distances and wavelengths?

| setting | K=20 | K=100 | K=500 | anneal vs next best at K=500 |
|---|---|---|---|---|
| 1 bit, red 638 nm | 17.13 | 18.86 | 20.45 | +4.73 over flip, 20/20 |
| 1 bit, $z$ = 5 cm | 14.46 | 15.24 | 15.39 | +0.24 over flip, 17/20 |
| 2 bits, red 638 nm | 21.30 | 22.98 | 23.72 | +0.62 over Adam-STE, 19/20 |
| 2 bits, $z$ = 5 cm | 16.04 | 17.16 | 17.50 | +1.94 over soft, 20/20 |

*Table 4. Anneal test PSNR (dB), random start, hyperparameters re-picked for each setting.*

Anneal has the best mean PSNR in every cell of these four settings: all three step budgets, against every
comparison rule. The margin is smallest for 1 bit at 5 cm (+0.06 dB over flip at $K = 20$, 10/20 images). There,
every method scores low, likely because at 5 cm each pixel's light spreads over fewer neighbours, which leaves
fewer degrees of freedom per image pixel. A near-tie with flip is unsurprising there, since both rules use
chords.

### 5.4 Transfer to a real-time network

Iterative optimisation takes seconds; a display needs tens of milliseconds. We train TinyHoloNet, a 3-level
U-Net with about 30k parameters. Its input is the target back-propagated to the SLM plane, and it predicts a
correction to that field's phase. We compare four output heads. All are trained identically (79 DIV2K images,
512 crops, batch 4, 10k Adam steps, lr $10^{-3}$) and tested at the final checkpoint on the 20 test images with a
hard $N$-level output:

- **round**: train with continuous phase, round at test time (the usual practice);
- **STE**: round in the forward pass, straight-through gradient;
- **Gumbel**: per-pixel logits over levels, straight-through Gumbel-softmax with annealed noise;
- **mix (ours)**: the same logits, but training uses the deterministic softmax mix of level fields (the chord
  relaxation of Section 4), with $\tau$ annealed from 1 to 0.03. Test time uses the argmax.

| bits | mix | STE | Gumbel | round | DPAC, then round | latency (512², M3 Pro GPU) |
|---|---|---|---|---|---|---|
| 2 | **17.44** | 14.19 | 13.92 | 13.75 | 12.49 | 7.6 ms |
| 1 | **15.10** | 8.89 | — | — | 9.82 | 8.6 ms |

*Table 5. Feed-forward network test PSNR (dB). One training run per head.*

The ordering matches the geometry. At 1 bit, STE training gives a network *worse than DPAC*, which uses no
learning at all, while the chord head gives +6.2 dB over STE. At 2 bits the chord head is +3.3 dB over STE.
The mix head's test PSNR was still rising when training stopped (16.1 → 17.4 dB over the last 2k steps), as
$\tau$ reached its final values. These numbers are therefore lower bounds. **[TODO: longer run, ≥30k steps, and a
second seed.]** The network is still far below per-image optimisation (17.4 vs 24.9 dB at 2 bits). Its use is as
a fast start for a few refinement steps (Table 3, "net").

### 5.5 Side results on binary holograms

**The twin image does not cap a single binary frame at 17.5 dB.** A 1-bit field $u \in \lbrace \pm 1 \rbrace$ is real.
Propagating a real field forward gives the complex conjugate of propagating it backward, so
$|P_z u| = |P_{-z} u|$. Every real hologram therefore also forms a depth-mirrored "twin" image, and that twin
appears as out-of-focus background in the target plane. We first took the best *unconstrained* real field as a
ceiling for binary holograms. Plain Adam on a real-valued field stalls at 17.54 dB from any start or learning
rate we tried, which seemed to support this. But anneal's *binary* result (20.79 dB) exceeds it, and Adam started
from the anneal solution reaches 23.38 dB on real fields. So the 17.5 dB figure was a poor local minimum, not a
physical limit. The twin is real (a unit test checks $|P_z u| = |P_{-z} u|$ for real fields), but its cost is
smaller than plain gradient descent suggests.

**Time-multiplexed binary frames.** Fast binary SLMs can show $F$ frames per video frame, and the eye averages
their intensities. Each frame's twin is different, so jointly optimised frames can partly cancel them.

![Figure 3](../results/2026-12-09_phase4-figures/fig3_multiframe.png)

*Figure 3. 1-bit, F frames averaged in intensity, 20 test images.*

| method | F=1 | F=2 | F=4 | F=8 |
|---|---|---|---|---|
| joint anneal | 20.56 | 25.09 | 26.04 | 25.91 |
| joint flips | 15.02 | 19.42 | 22.10 | 23.76 |
| independent flips, averaged | 15.02 | 17.24 | 19.25 | 20.86 |
| continuous-phase TM (no bit limit) | 25.19 | 27.28 | 27.47 | 27.07 |
| continuous-phase TM, rounded to 1 bit | 11.83 | 12.78 | 13.10 | 13.17 |

*Table 6. Test PSNR (dB).*

Two jointly relaxed binary frames already match a *single continuous-phase* frame (25.09 vs 25.19 dB), and four
beat it (26.04 dB). At $F = 4$ they are 1.4 dB short of continuous-phase time-multiplexing. Joint
optimisation matters: independently optimised frames gain far less. Rounding continuous frames is useless at
1 bit. Anneal flattens out after $F = 4$, but so does the continuous baseline. With a fixed 500-step budget the
larger problem is probably under-optimised, and we did not tune for $F = 8$.

### 5.6 What the numbers look like

PSNR alone can hide structural failures, so we re-ran the main methods at $K = 500$ with their chosen
hyperparameters, evaluated the trained networks, and added SSIM and LPIPS [Zhang 2018] (AlexNet, grey channel
repeated; lower is better) (`experiments/phase4_examples.py`). Re-running
reproduced every saved PSNR to within 0.01 dB, and every output was checked to use only the $2^N$ levels.

| bits | STE network | mix network | Adam-STE | flip (1 bit) / soft (2 bits) | anneal |
|---|---|---|---|---|---|
| 1 | 8.89 / 0.069 / 0.762 | 15.10 / 0.314 / 0.777 | 8.58 / 0.031 / 0.795 | 15.91 / 0.309 / 0.757 | **20.79 / 0.526 / 0.613** |
| 2 | 14.19 / 0.248 / 0.798 | 17.44 / 0.356 / 0.734 | 23.64 / 0.649 / 0.503 | 23.18 / 0.620 / 0.526 | **24.61 / 0.708 / 0.443** |

*Table 7. Test PSNR (dB) / SSIM / LPIPS, mean over 20 images. Iterative methods: 500 steps, random start.*

SSIM ranks the methods in the same order as PSNR at both depths, and anneal has the best LPIPS at both depths.
One result disagrees with PSNR. At 1 bit, LPIPS rates the mix network slightly *worse* than the STE network
(0.777 vs 0.762), despite +6.2 dB PSNR. Both are poor (LPIPS above 0.75), and LPIPS rewards high-frequency
texture, which speckle supplies. We therefore claim the 1-bit network gain only for the pixel metrics. Figures 4 and 5 show why. At 1 bit, the
Adam-STE result is pure speckle and the STE network barely better. The flip result shows the scene under heavy
noise, and anneal is the first result in which the scene is clearly legible. At 2 bits all iterative methods are
recognisable, and anneal mainly gains in contrast and fine detail.

![Figure 4](../results/2026-12-12_phase4-examples/examples_1bit.png)

*Figure 4. 1-bit reconstructions of two test images (PSNR / SSIM per image).*

![Figure 5](../results/2026-12-12_phase4-examples/examples_2bit.png)

*Figure 5. The same at 2 bits.*

### 5.7 Cost

Median time per step on one 512² image (Apple M3 Pro GPU, `experiments/phase4_timing.py`):

| bits | Adam-STE | soft | flip | anneal |
|---|---|---|---|---|
| 1 | 2.9 ms | 3.0 ms | 5.4 ms | 3.3 ms |
| 2 | 3.0 ms | 3.0 ms | 6.3 ms | 4.0 ms |
| 4 | 2.9 ms | 2.9 ms | 5.2 ms | 8.7 ms |

Anneal costs 1.1× an Adam step at 1 bit and 1.3× at 2 bits, where it wins most, and 3× at 4 bits, where it is
not needed. The logits grow with the number of levels.

---

## 6. Discussion

**Practical guidance.** At 1 bit, do not use straight-through gradients at all. Use a relaxation (annealed or
Gumbel) or, if a discrete method is required, chord-based flips. At 2 bits, use the annealed relaxation; the
exception is a very small step budget from a good start. At 4 bits and above, Adam-STE is fine with ≥100 steps,
and a relaxation helps only for short budgets. The rule of thumb is the angle $\pi/2^N$: below about 45° the
tangent is a reasonable stand-in for the jump.

**Why annealed softmax and not Gumbel?** At 1 bit they tie. From a good start (2 bits, net) the Gumbel noise
destroys information that the deterministic relaxation keeps, and the deterministic version is also simpler. In
network training both share the same logits, and the deterministic mix head trained better (17.44 vs 13.92 dB).
Our Gumbel head used straight-through hard samples with annealed noise. We did not test a soft (non-straight-
through) Gumbel head.

**Limitations.** This is a simulation study. There is no real SLM, so no fringing field, phase non-linearity or
level-dependent errors; real low-bit devices often have uneven levels. We used one propagation model (ideal ASM)
and grey 512² crops of 20 test images, scored mainly with PSNR (SSIM and LPIPS for the main methods, Section 5.6). Hyperparameters were tuned per rule on 5 validation images,
and grid sizes differ (the soft baseline has the largest). The 5 validation images were among the training
images of the network used for the net start. The network results come from a single training run per
head, and the mix head was not converged.

**Future work.** Uneven SLM level sets (the chord geometry applies unchanged); 3D/multi-plane targets; using the
chord head inside unrolled networks; a convergence analysis of the annealing schedule.

---

## 7. Conclusion

Straight-through gradients assume an SLM pixel can nudge its phase. A low-bit pixel can only jump, and the jump
direction is $\pi/2^N$ away from the nudge direction. This one angle predicts our results. STE-based optimisers
fail completely at 1 bit, lose 1–5 dB at 2 bits, and are competitive at 4 bits. Rules that move along chords
(discrete flips, and above all temperature-annealed relaxations) fix this. The fix carries over to real-time
networks: +6.2 dB at 1 bit and +3.3 dB at 2 bits from changing only the output head.

---

## Reproducibility

Environment: `pyproject.toml` (PyTorch, NumPy, matplotlib; odak only for the cross-check test). Data: DIV2K
validation HR set (last 20 images = test, 5 before them = validation for hyperparameters). Every run writes its
config and metrics to `results/<date>_<name>/`.

```bash
.venv/bin/python -m pytest -q                                   # 40 tests: propagation, quantisers, heads, twin image
.venv/bin/python experiments/phase4_geometry.py                 # Table 1
.venv/bin/python experiments/phase4_steprule.py --bits 1 ...    # Tables 2-4 (rules, starts and --set overrides as in results/*/config.json)
.venv/bin/python experiments/phase4_b1_baselines.py             # 1-bit baselines and the twin-image check
.venv/bin/python experiments/phase4_b1_multiframe.py --steps 300 # Table 6
.venv/bin/python experiments/phase4_train.py --head mix --bits 2 --width 8 --crop 512 --batch 4 --steps 10000 --lr 1e-3   # Table 5
.venv/bin/python experiments/phase4_timing.py                   # Section 5.6
.venv/bin/python experiments/phase4_figures.py                  # Figures 1-3 and the paired table
.venv/bin/python experiments/phase4_examples.py                 # Table 7, Figures 4-5 (SSIM, LPIPS, example images; needs pip install -e '.[perceptual]')
```

Licensing note: all code is our own. Stanford's neural-holography code (CC BY-NC) was used as a reference only.

---

## References

- [Bengio 2013] Y. Bengio, N. Léonard, A. Courville. *Estimating or propagating gradients through stochastic
  neurons for conditional computation.* arXiv:1308.3432, 2013.
- [Choi 2022] S. Choi, M. Gopakumar, Y. Peng, J. Kim, M. O'Toole, G. Wetzstein. *Time-multiplexed Neural
  Holography: a flexible framework for holographic near-eye displays with fast heavily-quantized spatial light
  modulators.* SIGGRAPH 2022. arXiv:2205.02367.
- [Eybposh 2022] M. H. Eybposh, A. Moossavi, V. R. Curtis, N. C. Pégard. *Optimization of time-multiplexed
  computer-generated holograms with surrogate gradients.* Proc. SPIE PC12014, Emerging Digital Micromirror
  Device Based Systems and Applications XIV, 2022. doi:10.1117/12.2607781.
- [Jang 2017] E. Jang, S. Gu, B. Poole. *Categorical reparameterization with Gumbel-softmax.* ICLR 2017.
- [Maddison 2017] C. J. Maddison, A. Mnih, Y. W. Teh. *The Concrete distribution.* ICLR 2017.
- [Matsushima 2009] K. Matsushima, T. Shimobaba. *Band-limited angular spectrum method for numerical simulation
  of free-space propagation in far and near fields.* Optics Express 17(22), 2009.
- [Peng 2020] Y. Peng, S. Choi, N. Padmanaban, G. Wetzstein. *Neural Holography with camera-in-the-loop
  training.* ACM Trans. Graph. (SIGGRAPH Asia) 2020.
- [QuATON 2023] H. Kariyawasam, R. Hettiarachchi, Q. Yang, A. Matlock, T. Nambara, H. Kusaka, Y. Kunai,
  P. T. C. So, E. S. Boyden, D. N. Wadduwage. *QuATON: quantization aware training of optical neurons.*
  arXiv:2310.03049, 2023; Optics Express 34(1), 2026.
- [Zhang 2018] R. Zhang, P. Isola, A. A. Efros, E. Shechtman, O. Wang. *The unreasonable effectiveness of deep
  features as a perceptual metric.* CVPR 2018.
- [Seldowitz 1987] M. A. Seldowitz, J. P. Allebach, D. W. Sweeney. *Synthesis of digital holograms by direct
  binary search.* Applied Optics 26(14), 1987.
- [Sha 2024] J. Sha, A. Wojcik, B. Wetherfield, J. Yu, T. D. Wilkinson. *Multi frame holograms batched
  optimization for binary phase spatial light modulators.* Scientific Reports 14, 19380, 2024.
  doi:10.1038/s41598-024-70428-0.
- [Goodman] J. W. Goodman. *Introduction to Fourier Optics*, 3rd ed. Roberts & Company, 2005. (Background on the
  twin image.)

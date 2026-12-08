"""Phase 4: a tiny feed-forward network whose output is a native N-bit (default 4-bit) SLM phase.

The idea
--------
Real-time hologram networks (HoloNet, Peng et al. 2020, and successors) output a continuous
phase, which is rounded to the SLM's 2^bits levels afterwards. At 4 bits (16 levels) that
rounding costs a lot of quality. Iterative quantisation-aware solvers (Choi et al. 2022) avoid
the loss but take seconds per frame. Here the network's *output* is already one of the 16
levels at every pixel, and it is trained through the quantiser, so it learns to place the
rounding error where it hurts the image least.

Why the network starts with a physics step (no learned weights)
---------------------------------------------------------------
Light from one SLM pixel spreads sideways as it travels. At 20 cm with green light and a 6.4 um
pitch, it can land up to ~1000 pixels away. A tiny CNN only sees a few dozen pixels around each
output pixel, so it cannot learn that long-range spreading itself. Instead we do it exactly with
our angular spectrum propagator: back-propagate the target from the image plane to the SLM plane,
u = P_-z(sqrt(target)). That is the complex field the SLM *should* emit (what DPAC starts from too).
The CNN then only has a local job: turn this complex field (whose amplitude varies) into a
phase-only, quantised pattern. Think of it as a learned 4-bit DPAC.

Output heads (the main ablation)
--------------------------------
Both heads start from the same prior, the phase of u, and the CNN learns a correction.
  "ste"   : phase = angle(u) + CNN residual, rounded to the nearest level. Gradient: straight-through
            estimator (pretend rounding is the identity), as in holo/slm.py.
  "round" : same as "ste" but trained with *continuous* phase and rounded only at test time.
            This is the usual practice and the key baseline: it never sees the quantiser in training.
  "mix"   : same scores as "gumbel", but training uses the plain softmax mix of the level fields with a temperature
            annealed towards 0 (no noise, no hard pick); test time takes the top level. See
            experiments/phase4_steprule.anneal: this relaxation beats straight-through rules at 1-2 bits.
  "gumbel": 16 scores (logits) per pixel, one per allowed level; the pixel shows the level with the
            highest score. logits_k = kappa * cos(level_k - angle(u)) + CNN_k, so at init the winner is
            the level nearest angle(u). Training uses straight-through Gumbel-softmax (Choi et al. 2022):
            the forward pass is a hard one-hot pick, the backward pass uses the gradient of a noisy
            softmax. This head matches a 16-level device natively.

The model returns both the phase (radians, exactly on the level grid unless head="round" in
training) and the SLM field exp(i*phase). The loss propagates the field, because for the gumbel
head the field is the differentiable sum_k y_k exp(i*level_k), which avoids the 2*pi wrap problem
of averaging angles.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from holo.propagation import propagate_asm
from holo.slm import quantize, quantize_ste


def _block(cin, cout, stride=1):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, stride, 1), nn.ReLU(inplace=True), nn.Conv2d(cout, cout, 3, 1, 1), nn.ReLU(inplace=True)
    )


class TinyHoloNet(nn.Module):
    """target amplitude (B, 1, H, W), H and W divisible by 4 -> (phase, slm_field), both (B, 1, H, W).

    width sets the size: ~7k params at 4, ~30k at 8, ~118k at 16, ~470k at 32 (a 3-level U-Net).
    """

    def __init__(self, cfg, width=8, head="ste", bits=4, tau=1.0):
        super().__init__()
        assert head in ("ste", "round", "gumbel", "mix", "cont")  # "cont": never rounded (input to UnrolledHoloNet)
        self.cfg, self.head, self.bits, self.tau = cfg, head, bits, tau
        c, L = width, 2**bits
        out_ch = L if head in ("gumbel", "mix") else 1
        self.e1, self.e2, self.e3 = _block(2, c), _block(c, 2 * c, 2), _block(2 * c, 4 * c, 2)
        self.d2, self.d1 = _block(6 * c, 2 * c), _block(3 * c, c)
        self.out = nn.Conv2d(c, out_ch, 1)
        nn.init.zeros_(self.out.weight)  # start exactly at the physics prior
        nn.init.zeros_(self.out.bias)
        self.register_buffer("levels", torch.arange(-L // 2, L // 2) * (2 * math.pi / L))  # same grid as slm.quantize
        self.kappa = nn.Parameter(torch.tensor(4.0))  # how sharply the gumbel prior prefers the nearest level
        # Scale on the Gumbel noise in training. At 1.0 the hard sample is a random, often wrong level at ~70% of
        # pixels (measured), so the image the loss sees is mostly noise. The trainer anneals it 1 -> 0; at 0 the
        # training forward pass equals the test-time argmax, and only the soft gradient path remains.
        self.noise_scale = 1.0

    def forward(self, target_amp):
        cfg = self.cfg
        u = propagate_asm(target_amp.to(torch.complex64), -cfg.distance_m, cfg.wavelength_m, cfg.pixel_pitch_m)
        u = u / (u.abs().pow(2).mean((-2, -1), keepdim=True).sqrt() + 1e-8)  # unit RMS: brightness-independent input
        x = torch.cat([u.real, u.imag], 1)
        e1 = self.e1(x)
        e2 = self.e2(e1)
        e3 = self.e3(e2)
        d2 = self.d2(torch.cat([F.interpolate(e3, scale_factor=2), e2], 1))
        d1 = self.d1(torch.cat([F.interpolate(d2, scale_factor=2), e1], 1))
        out, prior = self.out(d1), u.angle()

        if self.head in ("gumbel", "mix"):
            logits = self.kappa * torch.cos(self.levels[:, None, None] - prior) + out  # (B, L, H, W)
            if self.training and self.head == "mix":
                # Deterministic chord relaxation: the field is the softmax-weighted mix of the level fields, which
                # lies inside the polygon of levels (on chords, not the unit circle). The trainer anneals tau
                # towards 0, so by the end of training the mix is almost one level per pixel, as at test time.
                y = (logits / self.tau).softmax(1)
            elif self.training:
                # Straight-through Gumbel-softmax with scaled noise (F.gumbel_softmax has no noise scale).
                # tau only shapes the backward pass; the hard forward pick depends on the noise alone.
                g = -torch.empty_like(logits).exponential_().log()  # standard Gumbel samples
                soft = ((logits + self.noise_scale * g) / self.tau).softmax(1)
                hard = F.one_hot(soft.argmax(1), len(self.levels)).permute(0, 3, 1, 2).to(soft.dtype)
                y = hard - soft.detach() + soft
            else:
                y = F.one_hot(logits.argmax(1), len(self.levels)).permute(0, 3, 1, 2).to(logits.dtype)
            phase = (y * self.levels[:, None, None]).sum(1, keepdim=True)
            field = (y * torch.exp(1j * self.levels[:, None, None])).sum(1, keepdim=True)
            return phase, field

        phase = prior + out
        if self.head == "ste":
            phase = quantize_ste(phase, self.bits)
        elif self.head == "round" and not self.training:  # "round": continuous in training, rounded at test time
            phase = quantize(phase, self.bits)
        return phase, torch.exp(1j * phase)


class UnrolledHoloNet(nn.Module):
    """Network start + K built-in quantisation-aware gradient steps, trained end to end ("unrolled optimisation").

    Why: SGD-STE from the network's output improves the image, but only after 10-20 steps; 1-2 steps barely
    help, and larger Adam steps scramble the image (results/2026-12-04_phase4-refine-b2-lr*). Here the K
    steps are part of the model during training, so the network learns a start that is good *after* K
    steps, and each step's size is learned too.

    Each step: phi <- phi - alpha_k * g / rms(g), where g is the gradient of the image loss (computed with
    the rounded phase, straight-through) with respect to phi. Dividing by rms(g) makes alpha_k a step in
    radians, independent of image brightness. Training backpropagates through these gradient steps, which
    needs second derivatives of the propagation (create_graph=True); PyTorch's FFT supports that.
    At test time the steps still run (each is one forward + one backward propagation).

    scale="pixel" (default) instead divides each pixel's gradient by its own size, g / |g|, so every pixel
    moves by about alpha_k, like Adam's first steps. scale="rms" (one size for the whole image) failed:
    pixels with small gradients barely move, almost none change level, and training shrank alpha towards 0
    (results/2026-12-06_phase4-unrolled2-w8-b2-c512).

    second_order=False treats each step's direction as a constant in training (no backprop through the
    gradient itself; the network still learns a start that is good after the steps, and alpha_k still
    trains). Reason: with per-pixel scaling, g / |g| is almost a sign function, whose derivative is huge
    near g = 0, so second-order training gradients are dominated by noise and the training loss *rose*
    (results/2026-12-07_phase4-unrolled*-tuned-*).

    soft sets how sign-like the per-pixel step is: g / (|g| + soft * rms(g)). At 1e-3 every pixel moves by
    ~alpha_k, even pixels whose gradient is ~0, so those flip levels at random. At 0.3, pixels with small
    gradients take small steps and only clearly wrong pixels move fully: +1.2 dB at 5 steps
    (results/2026-12-07_phase4-unrolled5-soft-lr5e-6-*). Training drift (test PSNR peaking early, then
    sliding) came mainly from the step-size learning rate: with the network frozen, alpha alone drifted at
    alpha-lr 1e-2 (results/2026-12-07_phase4-u5diag-alphaonly). Stable recipe: soft 0.3, first-order,
    lr 5e-6, alpha-lr 1e-3.
    """

    def __init__(self, cfg, width=8, bits=2, steps=2, alpha=0.1, scale="pixel", second_order=True, soft=1e-3):
        super().__init__()
        assert scale in ("pixel", "rms")
        self.cfg, self.bits, self.scale, self.second_order, self.soft = cfg, bits, scale, second_order, soft
        self.net = TinyHoloNet(cfg, width, "cont", bits)
        self.log_alpha = nn.Parameter(torch.full((steps,), math.log(alpha)))

    def forward(self, target_amp):
        phi = self.net(target_amp)[0]
        with torch.enable_grad():  # the inner gradient steps need autograd even at test time
            if not phi.requires_grad:
                phi = phi.detach().requires_grad_()
            for alpha in self.log_alpha.exp():
                loss = holo_loss(recon_amp(torch.exp(1j * quantize_ste(phi, self.bits)), self.cfg), target_amp)
                (g,) = torch.autograd.grad(loss, phi, create_graph=self.training and self.second_order)
                rms = g.pow(2).mean((1, 2, 3), keepdim=True).sqrt() + 1e-12
                phi = phi - alpha * (g / (g.abs() + self.soft * rms) if self.scale == "pixel" else g / rms)
        phase = quantize_ste(phi, self.bits) if self.training else quantize(phi.detach(), self.bits)
        return phase, torch.exp(1j * phase)


def recon_amp(field, cfg):
    """Amplitude at the image plane for an SLM field."""
    return propagate_asm(field, cfg.distance_m, cfg.wavelength_m, cfg.pixel_pitch_m).abs()


def holo_loss(amp, target_amp):
    """MSE after the per-image least-squares brightness fit (same idea as holo/algorithms/sgd.py, per image)."""
    s = (amp * target_amp).sum((1, 2, 3), keepdim=True) / ((amp * amp).sum((1, 2, 3), keepdim=True) + 1e-12)
    return F.mse_loss(s.detach() * amp, target_amp)

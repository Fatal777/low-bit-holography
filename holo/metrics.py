"""Image-quality metrics. Inputs are (B, C, H, W) float tensors in [0, 1].

We evaluate in *intensity* (what a viewer sees), after fitting one global
brightness scale. Why the scale: a phase-only hologram can't choose its total
brightness (that's set by the laser power and how much light is lost outside the
image), so we compare shapes, not absolute levels. The scale is the least-squares
fit in amplitude, the same quantity the SGD loss uses.
"""

import torch
import torch.nn.functional as F


def fit_scale(amp, target_amp):
    """Least-squares s minimising ||s*amp - target_amp||^2: s = <amp, target> / <amp, amp>."""
    return (amp * target_amp).sum() / (amp * amp).sum()


def psnr(x, y, data_range=1.0):
    """Peak signal-to-noise ratio in dB: 10 log10(range^2 / MSE). +6 dB = half the RMS error."""
    mse = F.mse_loss(x, y)
    return 10 * torch.log10(data_range**2 / mse)


def ssim(x, y, data_range=1.0, window=11, sigma=1.5):
    """Structural similarity (Wang et al. 2004) with the standard 11x11 Gaussian window, sigma 1.5.

    Compares local mean (brightness), local variance (contrast) and local correlation
    (structure) in each window; 1 = identical. Averaged over the image ('valid' windows only).
    """
    c = x.shape[1]
    g = torch.exp(-((torch.arange(window, dtype=x.dtype, device=x.device) - window // 2) ** 2) / (2 * sigma**2))
    g = g / g.sum()
    w = (g[:, None] * g[None, :]).expand(c, 1, window, window)
    blur = lambda t: F.conv2d(t, w, groups=c)
    mx, my = blur(x), blur(y)
    vx, vy, cxy = blur(x * x) - mx**2, blur(y * y) - my**2, blur(x * y) - mx * my
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    s = ((2 * mx * my + c1) * (2 * cxy + c2)) / ((mx**2 + my**2 + c1) * (vx + vy + c2))
    return s.mean()

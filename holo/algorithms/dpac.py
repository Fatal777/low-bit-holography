"""Double-phase amplitude coding (DPAC): one-shot, no iterations.

Step 1: back-propagate the target (amplitude a_t, phase 0) from the image plane to the
SLM: u = P_-z(a_t). That's the exact complex field the SLM *should* emit. Problem:
it has varying amplitude |u|, and our SLM can only set phase.

Step 2: the trick. Any complex number with magnitude a <= 1 is the average of two
unit phasors:
    a * e^{i phi} = ( e^{i(phi - arccos a)} + e^{i(phi + arccos a)} ) / 2
(check: e^{i(phi-t)} + e^{i(phi+t)} = 2 cos(t) e^{i phi}, and cos(arccos a) = a).
So normalise a = |u| / max|u|, compute the two phases, and put them on alternating
pixels in a checkerboard. Neighbouring pixels then average to the wanted field.

Where does the error go? The checkerboard is the finest pattern the grid can hold
(period 2 px, the Nyquist frequency 1/(2*pitch)), so the mismatch between the two
sub-pixels is sent off at the steepest angle the SLM can produce. Real setups block
it with a filter in a Fourier plane. In our simulation the band-limited ASM already
drops angles that leave the window, which acts as that filter.

Cost: dividing by max|u| wastes light (most pixels have a << 1), and the filtered-out
light is lost too.
"""

import torch

from holo.propagation import propagate_asm


def dpac(target_amp, cfg):
    u = propagate_asm(target_amp.to(torch.complex64), -cfg.distance_m, cfg.wavelength_m, cfg.pixel_pitch_m)
    a = u.abs() / u.abs().max()
    phi, delta = u.angle(), torch.arccos(a)
    h, w = target_amp.shape[-2:]
    checker = (torch.arange(h)[:, None] + torch.arange(w)[None, :]) % 2 == 0
    return torch.where(checker.to(phi.device), phi - delta, phi + delta)

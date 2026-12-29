"""Analytic frequency-domain point responses for the PAPER07/09 extensions."""
import math

import numpy as np
from scipy.fft import next_fast_len
import torch

import pixel_table as pixel
import special


COMPONENTS = pixel.COMPONENTS
BAND = math.ceil(5.6 / (math.pi * min(min(c[3:]) for c in COMPONENTS)))


def prepare_axis(pixels, basis, device):
    padding = math.ceil(max(abs(c[i])+7*c[i+2] for c in COMPONENTS for i in (1,2)))
    period = next_fast_len(pixels + padding)
    f = torch.fft.fftfreq(period * BAND, d=1 / BAND, device=device, dtype=torch.float64)
    values = torch.as_tensor(basis, device=device, dtype=torch.float64)
    cells = values.shape[-1]
    centers = (torch.arange(cells, device=device, dtype=f.dtype) + .5) / cells - .5
    phase = 2j * math.pi * f
    # The pixel integral is a correlation with the response, giving the positive sign.
    transfer = (values.to(torch.complex128) @ torch.exp(centers[:, None] * phase))
    transfer *= torch.sinc(f / cells) / cells
    spectra = {sigma: transfer * torch.exp(-2 * (math.pi * sigma * f)**2)
               for sigma in {c[i] for c in COMPONENTS for i in (3, 4)}}

    def integrate(position, sigma):
        shift = torch.exp((.5 - position[..., None]) * phase)
        weighted = shift.unsqueeze(-2) * spectra[sigma]
        folded = weighted.unflatten(-1, (BAND, period)).sum(-2)
        return torch.fft.ifft(folded).real[..., :pixels]

    return integrate


def pixel_renderer(fixture, device):
    h, w = pixel.SHAPE
    coefficients = torch.as_tensor(fixture.coefficients, device=device)

    def render(stars):
        gx = prepare_axis(w, fixture.x_basis, device)
        gy = prepare_axis(h, fixture.y_basis, device)
        x, y, flux = stars.unbind(1)
        result = sum(weight * (pixel.base._outer(gx(x+dx, sx), gy(y+dy, sy))
                              * coefficients).sum(-3)
                     for weight, dx, dy, sx, sy in COMPONENTS)
        return result * flux[:, None, None]

    return render


def special_axis_factory(method, pixels, axis, rank, config, device, uniform=False):
    if method != "fft_xy":
        return special.prepare_axis(method, pixels, axis, rank, config, device, uniform)
    assert uniform and rank == 1
    return prepare_axis(pixels, np.ones((1, 1)), device)

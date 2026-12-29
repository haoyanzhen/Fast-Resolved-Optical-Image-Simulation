"""Analytic spectra folded to the pixel rate before inversion."""
import math

import torch
from scipy.fft import next_fast_len

from .psf import GaussianPSF


def prepare_spectral(method, psf, shape, device, dtype, bandwidth, period):
    h, w = shape
    components = psf.components if isinstance(psf, GaussianPSF) else ()
    if components:
        # Truncate each Gaussian beyond 5.6 standard deviations in angular frequency.
        default_band = math.ceil(5.6 / (math.pi * min(min(c[3:]) for c in components)))
        padx, pady = (math.ceil(max(abs(c[i]) + 7*c[i+2] for c in components)) for i in (1, 2))
    else:
        alpha = psf.alpha
        default_band = math.ceil(18 / (math.pi * alpha))
        # Algebraically decaying wings need a larger period than Gaussian profiles.
        padx = pady = math.ceil(60 * alpha)

    n = bandwidth or default_band
    py = px = period or max(next_fast_len(h+pady), next_fast_len(w+padx))

    def invert_axis(shift, axis, period, pixels):
        folded = (shift * axis).reshape(-1, n, period).sum(1)
        return torch.fft.ifft(folded).real[:, :pixels]

    def render(stars):
        fy, fx = (torch.fft.fftfreq(p*n, d=1/n, device=device, dtype=dtype) for p in (py, px))
        ky, kx = -2j*math.pi*fy, -2j*math.pi*fx
        if components:
            axes = []
            for weight, dx, dy, sx, sy in components:
                def transfer(f, k, sigma, offset):
                    return torch.sinc(f) * torch.exp(-2*(math.pi*sigma*f)**2 + k*offset)
                axes.append((weight, transfer(fx, kx, sx, dx), transfer(fy, ky, sy, dy)))
            if method == "fft_2d":
                spectrum = sum(weight * ay[:, None] * ax for weight, ax, ay in axes)
        else:
            q = 2*math.pi*alpha*torch.hypot(fy[:, None], fx)
            spectrum = (1+q)*torch.exp(-q) * torch.sinc(fx) * torch.sinc(fy)[:, None]

        x, y, flux = stars.unbind(1)
        # Evaluate at pixel centres; the analytic transforms use cycles per pixel.
        ex = torch.exp((x[:, None] - .5) * kx)
        ey = torch.exp((y[:, None] - .5) * ky)
        if method == "fft_xy":
            result = sum(weight * invert_axis(ey, ay, py, h)[:, :, None]
                         * invert_axis(ex, ax, px, w)[:, None, :] for weight, ax, ay in axes)
        else:
            # Fold aliases at pixel spacing before the inverse. Its 1/(px*py)
            # normalization supplies the two frequency quadrature weights.
            folded = (spectrum * ex[:, None, :]).reshape(len(x), n*py, n, px).sum(2)
            folded = (folded * ey[:, :, None]).reshape(len(x), n, py, px).sum(1)
            result = torch.fft.ifft2(folded).real[:, :h, :w]
        return result * flux[:, None, None]

    render.grid = (py, px, n)
    return render

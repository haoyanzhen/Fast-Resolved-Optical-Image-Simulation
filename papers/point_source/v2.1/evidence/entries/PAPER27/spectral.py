"""Batched FFT pixel integrals on the PAPER06 edge-origin coordinate system."""
import math

import torch
from scipy.fft import next_fast_len

import kernels as legacy
from paper_benchmark import methods as base


def prepare(method, psf, shape, device, dtype=torch.float64, subdivisions=None, fwhm=1.5, period=None):
    """Prepare a renderer for stars centred inside the stamp (x, y, total flux).

    subdivisions is the frequency bandwidth in cycles/pixel (both signs combined).
    None selects the analytic bandwidth, or the PAPER11 numerical PSF setting.
    """
    if method not in ("fft_xy", "fft_2d") or not legacy.supports(method, psf):
        raise ValueError(f"Unsupported FFT and PSF combination: {method}, {psf}")
    if len(shape) != 2 or any(type(n) is not int or n < 1 for n in shape):
        raise ValueError("Expected positive integer height and width")
    if dtype not in (torch.float32, torch.float64) or not math.isfinite(fwhm) or fwhm <= 0:
        raise ValueError("Expected float64 and positive finite FWHM")
    if subdivisions is not None and (type(subdivisions) is not int or subdivisions < 1):
        raise ValueError("Expected positive integer bandwidth")
    if psf == "numeric":
        def render_numeric(stars):
            return legacy.prepare(method, psf, shape, device, dtype, subdivisions or 256, fwhm)(stars)
        return render_numeric
    h, w = shape
    components = base.gaussian_components(psf, fwhm) if psf in base.GAUSSIAN_PSFS else ()
    if components:
        # Truncate each Gaussian beyond 5.6 standard deviations in angular frequency.
        bandwidth = math.ceil(5.6 / (math.pi * min(min(c[3:]) for c in components)))
        padx, pady = (math.ceil(max(abs(c[i]) + 7*c[i+2] for c in components)) for i in (1, 2))
    else:
        if base.MOFFAT_BETA != 2.5:
            raise ValueError("This Fourier transform assumes Moffat beta=2.5")
        alpha = base.moffat_alpha(fwhm)
        bandwidth = math.ceil(18 / (math.pi * alpha))
        # Algebraically decaying wings need a larger period than Gaussian profiles.
        padx = pady = math.ceil(60 * alpha)

    n = subdivisions or bandwidth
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

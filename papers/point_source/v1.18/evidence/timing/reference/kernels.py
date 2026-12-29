"""Pixel integration on the same subpixel midpoint lattice as PAPER01."""

import math

import torch
import torch.nn.functional as F

from paper_benchmark import methods as base

METHODS = ("fft_2d", "fft_xy", "midpoint_2d", "midpoint_xy")
LABELS = dict(zip(METHODS, ("2D FFT", "Two-axis FFT", "2D midpoint", "Two-axis midpoint")))


def supports(method, psf):
    return (method in METHODS and psf in base.PSFS
            and (not method.endswith("_xy") or psf in base.GAUSSIAN_PSFS))


def _axis_fft(pixels, subdivisions, device, dtype):
    """Prepare a 1D box convolution with the same phase as the 2D FFT box."""
    length = pixels * subdivisions
    box = torch.zeros(length, device=device, dtype=dtype)
    left = length // 2 - subdivisions // 2
    box[left:left + subdivisions] = 1 / subdivisions
    spectrum = torch.fft.fft(torch.fft.ifftshift(box))
    first = (subdivisions - 1) // 2

    def integrate(samples):
        convolved = torch.fft.ifft(torch.fft.fft(samples) * spectrum).real
        return convolved[..., first::subdivisions]

    return integrate


def _midpoint_2d(samples, height, width, subdivisions):
    blocks = samples.unflatten(-2, (height, subdivisions)).unflatten(-1, (width, subdivisions))
    return blocks.mean(dim=(-3, -1))


def prepare(method, psf, shape, device, dtype, subdivisions=32, fwhm=1.5):
    """Return a batched renderer [x, y, flux] -> [star, y, x]."""
    if not supports(method, psf):
        raise ValueError(f"{method!r} does not support {psf!r}")
    if dtype not in (torch.float32, torch.float64):
        raise ValueError("Expected float32 or float64")
    if len(shape) != 2 or any(type(n) is not int or n < 1 for n in shape):
        raise ValueError("Expected positive integer (height, width)")
    if type(subdivisions) is not int or subdivisions < 1:
        raise ValueError("Expected a positive integer subdivision count")
    if not math.isfinite(fwhm) or fwhm <= 0:
        raise ValueError("Expected a positive finite FWHM")
    if method in ("fft_2d", "midpoint_xy"):
        original = {"fft_2d": "fft", "midpoint_xy": "fft_separable"}[method]
        return base.prepare(original, psf, shape, device, dtype, oversample=subdivisions, fwhm=fwhm)

    height, width = shape
    x_grid = base._sample_grid(width, subdivisions, device, dtype)
    y_grid = base._sample_grid(height, subdivisions, device, dtype)
    if method == "fft_xy":
        integrate_x = _axis_fft(width, subdivisions, device, dtype)
        integrate_y = _axis_fft(height, subdivisions, device, dtype)

        def gaussian(zx, zy, sx, sy):
            px = integrate_x(base._gaussian_axis(zx, sx, 0)[0])
            py = integrate_y(base._gaussian_axis(zy, sy, 0)[0])
            return base._outer(px, py)

    else:
        def gaussian(zx, zy, sx, sy):
            samples = base._taylor_gaussian(zx.unsqueeze(-2), zy.unsqueeze(-1), sx, sy, 0, 0)
            return _midpoint_2d(samples, height, width, subdivisions)

    if psf in base.GAUSSIAN_PSFS:
        components = base.gaussian_components(psf, fwhm)

        def pixels(x, y):
            return sum(
                weight * gaussian((x_grid - (x + dx)) / sx, (y_grid - (y + dy)) / sy, sx, sy)
                for weight, dx, dy, sx, sy in components
            )

    elif psf == "moffat":
        alpha = base.moffat_alpha(fwhm)

        def pixels(x, y):
            samples = base._moffat_density((x_grid - x).unsqueeze(-2), (y_grid - y).unsqueeze(-1),
                                           alpha, 0, 0)
            return _midpoint_2d(samples, height, width, subdivisions)

    else:
        axes_x, axes_y, values = base.numeric_table(fwhm)
        table = torch.tensor(values, dtype=dtype, device=device)[None, None]
        half_x, half_y = float(axes_x[-1]), float(axes_y[-1])

        def pixels(x, y):
            xx = ((x_grid - x) / half_x).unsqueeze(-2)
            yy = ((y_grid - y) / half_y).unsqueeze(-1)
            grid = torch.stack(torch.broadcast_tensors(xx, yy), dim=-1)
            samples = F.grid_sample(table.expand(x.shape[0], -1, -1, -1), grid, mode="bilinear",
                                    padding_mode="border", align_corners=True).squeeze(1)
            samples = samples * ((xx.abs() <= 1) & (yy.abs() <= 1))
            return _midpoint_2d(samples, height, width, subdivisions)

    def render(stars):
        x, y, flux = stars.unbind(dim=1)
        return pixels(x[:, None], y[:, None]) * flux[:, None, None]

    return render

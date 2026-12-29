"""Pixel integrals on aligned subcells and Gaussian edge differences."""
import math

import torch
import torch.nn.functional as F

from .psf import GaussianPSF, MoffatPSF, SampledPSF


def _sample_grid(size, oversample, device, dtype):
    return (torch.arange(size * oversample, device=device, dtype=dtype) + 0.5) / oversample


def _gaussian_axis(z, sigma, order):
    value = torch.exp(-0.5 * z.square()) / (math.sqrt(2 * math.pi) * sigma)
    if order == 0:
        return (value,)
    z2 = z.square()
    second = value * (z2 - 1) / sigma**2
    if order == 2:
        return value, second
    return value, second, value * (z2.square() - 6 * z2 + 3) / sigma**4


def _outer(x, y):
    return y.unsqueeze(-1) * x.unsqueeze(-2)


def _taylor_gaussian(zx, zy, sx, sy, step, order):
    z2x = zx.square()
    z2y = zy.square()
    value = torch.exp(-0.5 * (z2x + z2y)) / (2 * math.pi * sx * sy)
    if order == 0:
        return value
    second_x = (z2x - 1) / sx**2
    second_y = (z2y - 1) / sy**2
    result = value * (1 + (step**2 / 24) * (second_x + second_y))
    if order == 2:
        return result
    fourth_x = (z2x.square() - 6 * z2x + 3) / sx**4
    fourth_y = (z2y.square() - 6 * z2y + 3) / sy**4
    return result + value * step**4 * (
        (fourth_x + fourth_y) / 1920 + second_x * second_y / 576
    )


def _moffat_density(x, y, alpha, step, order):
    r2 = x**2 + y**2
    u = 1 + r2 / alpha**2
    b = 2.5
    value = (b - 1) / (math.pi * alpha**2) * u**(-b)
    if order == 0:
        return value
    lap_over_value = -4 * b / (alpha**2 * u) + 4 * b * (b + 1) * r2 / (alpha**4 * u**2)
    return value * (1 + step**2 / 24 * lap_over_value)


def _prepared_fft_box(height, width, s, device, dtype):
    box = torch.zeros((height * s, width * s), device=device, dtype=dtype)
    cy = height * s // 2
    cx = width * s // 2
    half = s // 2
    box[cy - half:cy - half + s, cx - half:cx - half + s] = 1
    return torch.fft.fft2(torch.fft.ifftshift(box))


def prepare_spatial(method, psf, shape, device, dtype, oversample, order):
    height, width = shape
    components = psf.components if isinstance(psf, GaussianPSF) else ()
    if method == "erf":
        x_edges = torch.arange(width + 1, device=device, dtype=dtype)
        y_edges = torch.arange(height + 1, device=device, dtype=dtype)

        def component(x, y, x0, y0, sx, sy):
            xx = (x_edges - (x + x0)) / (math.sqrt(2) * sx)
            yy = (y_edges - (y + y0)) / (math.sqrt(2) * sy)
            return _outer(torch.diff(torch.erf(xx)) / 2, torch.diff(torch.erf(yy)) / 2)

    else:
        s = oversample
        step = 1 / s
        x_grid = _sample_grid(width, s, device, dtype)
        y_grid = _sample_grid(height, s, device, dtype)

        def axis_pixel_means(axis_values, pixels):
            return tuple(value.unflatten(-1, (pixels, s)).mean(dim=-1) for value in axis_values)

        if method in ("midpoint_xy", "taylor_xy"):
            degree = 0 if method == "midpoint_xy" else order

            def component(x, y, x0, y0, sx, sy):
                zx = (x_grid - (x + x0)) / sx
                zy = (y_grid - (y + y0)) / sy
                xx = axis_pixel_means(_gaussian_axis(zx, sx, degree), width)
                yy = axis_pixel_means(_gaussian_axis(zy, sy, degree), height)
                pixel = _outer(xx[0], yy[0])
                if degree >= 2:
                    pixel = pixel + step**2 / 24 * (_outer(xx[1], yy[0]) + _outer(xx[0], yy[1]))
                if degree == 4:
                    pixel = pixel + step**4 * (
                        (_outer(xx[2], yy[0]) + _outer(xx[0], yy[2])) / 1920
                        + _outer(xx[1], yy[1]) / 576
                    )
                return pixel

        else:
            degree = order if method == "taylor_2d" else 0
            if method == "fft_sampled":
                box_spectrum = _prepared_fft_box(height, width, s, device, dtype)
                start = (s - 1) // 2

                def reduce_pixels(sample):
                    # 选取采样区内互不重叠的完整方窗，避免循环卷积折返影响有效输出
                    convolution = torch.fft.ifft2(torch.fft.fft2(sample) * box_spectrum).real
                    return (convolution[..., start::s, start::s] * step**2).contiguous()

            else:
                def reduce_pixels(sample):
                    return sample.unflatten(-2, (height, s)).unflatten(-1, (width, s)).mean(dim=(-3, -1))

            def component(x, y, x0, y0, sx, sy):
                zx = (x_grid - (x + x0)) / sx
                zy = (y_grid - (y + y0)) / sy
                return reduce_pixels(_taylor_gaussian(zx.unsqueeze(-2), zy.unsqueeze(-1), sx, sy, step, degree))

            if isinstance(psf, MoffatPSF):
                alpha = psf.alpha

                def non_gaussian(x, y):
                    xx = x_grid - x
                    yy = y_grid - y
                    return reduce_pixels(_moffat_density(xx.unsqueeze(-2), yy.unsqueeze(-1), alpha, step, degree))

            if isinstance(psf, SampledPSF):
                values_t = psf.values.to(dtype=dtype, device=device)[None, None]
                half_x, half_y = psf.half_x, psf.half_y

                def non_gaussian(x, y):
                    xx = ((x_grid - x) / half_x).unsqueeze(-2)
                    yy = ((y_grid - y) / half_y).unsqueeze(-1)
                    xy_grid = torch.stack(torch.broadcast_tensors(xx, yy), dim=-1)
                    samples = F.grid_sample(
                        values_t.expand(x.shape[0], -1, -1, -1), xy_grid,
                        mode="bilinear", padding_mode="border", align_corners=True,
                    ).squeeze(1)
                    samples = samples * ((xx.abs() <= 1) & (yy.abs() <= 1))
                    return reduce_pixels(samples)

    def render(stars):
        x, y, flux = stars.unbind(dim=1)
        x, y = x.unsqueeze(-1), y.unsqueeze(-1)
        if components:
            image = sum(w * component(x, y, x0, y0, sx, sy) for w, x0, y0, sx, sy in components)
        else:
            image = non_gaussian(x, y)
        return image * flux[:, None, None]

    return render

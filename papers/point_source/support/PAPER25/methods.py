"""Prepared pixel integrators for the paper benchmark.

Inputs are [batch, 3] tensors of (x, y, total flux), in stamp-local pixel-edge
coordinates. Outputs are [batch, height, width], with matching dtype and device.
Preparation moves invariant grids, interpolation tables and the FFT box spectrum
outside the measured workload. The dynamic PSF evaluation still uses each star's
continuous position. All comparisons use the same normalized optical brightness
profile and the same unit-width, uniform detector pixel response.
"""

from functools import lru_cache
import math

import numpy as np
from scipy.integrate import dblquad, trapezoid
from scipy.interpolate import RectBivariateSpline
from scipy.special import j1
import torch
import torch.nn.functional as F


METHODS = (
    "taylor", "fft", "taylor_separable", "fft_separable", "erf",
    "scipy", "galsim_fft", "galsim_real",
)
PSFS = {
    "gaussian": "circular Gaussian",
    "elliptical_gaussian": "axis-aligned elliptical Gaussian, sigma_y/sigma_x=1.8",
    "triple_gaussian": "synthetic mixture of three offset axis-aligned Gaussians",
    "project_triple_gaussian": "user-supplied native project fit, optically normalized for the benchmark",
    "moffat": "circular Moffat, beta=2.5",
    "numeric": "sampled synthetic obscured Airy intensity with a displaced halo",
}
GAUSSIAN_PSFS = frozenset((
    "gaussian", "elliptical_gaussian", "triple_gaussian", "project_triple_gaussian",
))
MOFFAT_BETA = 2.5
PROJECT_FIT_SHA256 = "781607966b28298f7f5830747283395332fc074d71cee14bea767dc18e6c02c0"
# Values in data/gaussian_fitting/psf_gaussian_fit.npy of crowdedfield_solving.
# Order: peak amplitude, fitted position x/y, native sigma x/y. We copy the
# values here to keep the operator benchmark runnable without that checkout.
PROJECT_FIT = (
    (0.00600333071, 128.540416, 128.730768, 2.09374373, 2.22970413),
    (0.0146332571, 127.197647, 128.374657, 0.712081524, 1.10529758),
    (0.176940799, 128.601516, 128.500604, 0.780378605, 0.796142562),
)

DEFAULT_OVERSAMPLE = {"taylor": 5, "fft": 32, "taylor_separable": 5, "fft_separable": 64}


def supports(method, psf_name):
    """Whether a method implements this profile (independent of backend)."""
    if method not in METHODS or psf_name not in PSFS:
        return False
    if psf_name in GAUSSIAN_PSFS:
        return True
    if psf_name == "moffat":
        return method in ("taylor", "fft", "scipy", "galsim_fft", "galsim_real")
    return method in ("fft", "scipy")


def gaussian_components(psf_name, fwhm):
    """Return (flux fraction, dx, dy, sigma_x, sigma_y) per component.

    For an ellipse, fwhm is the geometric mean of the axial FWHM values. For
    the mixture, it is the geometric-mean FWHM of the dominant component.
    Component offsets and widths are scaled with fwhm, except for the
    project fit, which uses the original widths and the origin convention
    fitted position minus 128.5. Flux fractions sum to one in the benchmark.
    """
    s = fwhm / math.sqrt(8 * math.log(2))
    if psf_name == "gaussian":
        return ((1.0, 0.0, 0.0, s, s),)
    if psf_name == "elliptical_gaussian":
        return ((1.0, 0.0, 0.0, s / math.sqrt(1.8), s * math.sqrt(1.8)),)
    if psf_name == "triple_gaussian":
        return (
            (0.78, 0.05 * s, -0.08 * s, 0.90 * s, s / 0.90),
            (0.16, 0.25 * s, 0.31 * s, 2.20 * s, 2.60 * s),
            (0.06, -1.19 * s, 0.40 * s, 0.72 * s, 1.23 * s),
        )
    if psf_name == "project_triple_gaussian":
        total = math.fsum(a * sx * sy for a, _, _, sx, sy in PROJECT_FIT)
        return tuple(
            (a * sx * sy / total, x - 128.5, y - 128.5, sx, sy)
            for a, x, y, sx, sy in PROJECT_FIT
        )
    raise ValueError(f"No Gaussian components for {psf_name!r}")


def moffat_alpha(fwhm):
    return fwhm / (2 * math.sqrt(2 ** (1 / MOFFAT_BETA) - 1))


@lru_cache(maxsize=16)
def numeric_table(fwhm):
    """Uniform nodes and unit-flux nodal density for the bilinear interpolant.

    Tabulate the square of the annular-pupil amplitude plus a positive,
    scaled, displaced halo. The nominal fwhm labels the unobscured central
    Airy peak's FWHM. Finite support is part of the selected numerical PSF,
    and no interpolation is performed outside the tabulated support.
    """
    axes = np.linspace(-8 * fwhm, 8 * fwhm, 129)
    x, y = np.meshgrid(axes, axes)
    obstruction = 0.28

    def annular_intensity(q):
        amplitude = np.ones_like(q)
        numerator = 2 * (j1(q) - obstruction * j1(obstruction * q))
        np.divide(numerator, (1 - obstruction**2) * q, out=amplitude, where=q != 0)
        return amplitude**2

    radial_scale = 2 * 1.616339948310703 / fwhm
    core = annular_intensity(radial_scale * np.hypot(x, y))
    halo = annular_intensity(
        (radial_scale / 1.55) * np.hypot(x - 0.71 * fwhm, y + 0.33 * fwhm)
    )
    values = core + 0.035 * halo
    flux = trapezoid(trapezoid(values, x=axes, axis=-1), x=axes)
    values /= flux
    axes.setflags(write=False)
    values.setflags(write=False)
    return axes, axes, values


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
    b = MOFFAT_BETA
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


def _prepared_torch(method, psf_name, shape, device, dtype, oversample, order, fwhm):
    height, width = shape
    components = gaussian_components(psf_name, fwhm) if psf_name in GAUSSIAN_PSFS else ()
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

        if method in ("fft_separable", "taylor_separable"):
            degree = 0 if method == "fft_separable" else order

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
            degree = 0 if method == "fft" else order
            if method == "fft":
                box_spectrum = _prepared_fft_box(height, width, s, device, dtype)
                start = (s - 1) // 2

                def reduce_pixels(sample):
                    # Chosen outputs use disjoint full boxes lying inside the
                    # sample. Circular wrap never enters these valid outputs.
                    convolution = torch.fft.ifft2(torch.fft.fft2(sample) * box_spectrum).real
                    return (convolution[..., start::s, start::s] * step**2).contiguous()

            else:
                def reduce_pixels(sample):
                    return sample.unflatten(-2, (height, s)).unflatten(-1, (width, s)).mean(dim=(-3, -1))

            def component(x, y, x0, y0, sx, sy):
                zx = (x_grid - (x + x0)) / sx
                zy = (y_grid - (y + y0)) / sy
                return reduce_pixels(_taylor_gaussian(zx.unsqueeze(-2), zy.unsqueeze(-1), sx, sy, step, degree))

            if psf_name == "moffat":
                alpha = moffat_alpha(fwhm)

                def non_gaussian(x, y):
                    xx = x_grid - x
                    yy = y_grid - y
                    return reduce_pixels(_moffat_density(xx.unsqueeze(-2), yy.unsqueeze(-1), alpha, step, degree))

            if psf_name == "numeric":
                axis_x, axis_y, values = numeric_table(fwhm)
                values_t = torch.tensor(values, dtype=dtype, device=device)[None, None]
                half_x, half_y = float(axis_x[-1]), float(axis_y[-1])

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


def _prepared_scipy(psf_name, shape, dtype, fwhm):
    h, w = shape
    if psf_name == "numeric":
        x, y, values = numeric_table(fwhm)
        spline = RectBivariateSpline(y, x, values, kx=1, ky=1)

        def pixel(x, y, left, bottom):
            return spline.integral(bottom - y, bottom + 1 - y, left - x, left + 1 - x)

    else:
        if psf_name == "moffat":
            alpha = moffat_alpha(fwhm)

            def density(y, x):
                return _moffat_density(x, y, alpha, 0, 0)

        else:
            components = gaussian_components(psf_name, fwhm)

            def density(y, x):
                return sum(
                    frac / (2 * math.pi * sx * sy) * math.exp(
                        -0.5 * (((x - x0) / sx)**2 + ((y - y0) / sy)**2)
                    )
                    for frac, x0, y0, sx, sy in components
                )

        def pixel(x, y, left, bottom):
            lower, upper = bottom - y, bottom + 1 - y
            return dblquad(
                density, left - x, left + 1 - x, lambda _: lower, lambda _: upper,
                epsabs=1e-12, epsrel=1e-11,
            )[0]

    def render(stars):
        image = np.empty((len(stars), h, w), dtype=np.float64)
        for i, (x, y, flux) in enumerate(stars.detach().numpy()):
            for row in range(h):
                for col in range(w):
                    image[i, row, col] = float(flux) * pixel(float(x), float(y), col, row)
        return torch.from_numpy(image).to(dtype)

    return render


def _prepared_galsim(method, psf_name, shape, dtype, fwhm):
    import galsim

    h, w = shape
    settings = galsim.GSParams(
        folding_threshold=1e-5, maxk_threshold=1e-5,
        kvalue_accuracy=1e-7, xvalue_accuracy=1e-7,
        realspace_relerr=1e-7, realspace_abserr=1e-9,
        maximum_fft_size=8192,
    )
    if psf_name == "moffat":
        profile = galsim.Moffat(beta=MOFFAT_BETA, fwhm=fwhm, gsparams=settings)
    else:
        profiles = []
        for weight, dx, dy, sx, sy in gaussian_components(psf_name, fwhm):
            component = galsim.Gaussian(sigma=math.sqrt(sx * sy), flux=weight, gsparams=settings)
            if sx != sy:
                component = component.shear(q=min(sx, sy) / max(sx, sy), beta=(90 if sy > sx else 0) * galsim.degrees)
            profiles.append(component.shift(dx, dy))
        profile = profiles[0] if len(profiles) == 1 else galsim.Add(profiles)
    draw_method = "fft" if method == "galsim_fft" else "real_space"
    image_dtype = np.float32 if dtype == torch.float32 else np.float64

    def render(stars):
        images = np.empty((len(stars), h, w), dtype=image_dtype)
        for i, (x, y, flux) in enumerate(stars.detach().numpy()):
            offset = (float(x) - w / 2, float(y) - h / 2)
            image = galsim.Image(images[i], scale=1)
            profile.withFlux(float(flux)).drawImage(
                image=image, method=draw_method, offset=offset, use_true_center=True,
            )
        return torch.from_numpy(images)

    return render


def prepare(method, psf_name, shape, device, dtype, oversample=None, order=2, fwhm=1.5):
    """Prepare the operators, keeping one-time setup outside a batch call.

    The name FFT-separable denotes a direct pair of midpoint sums and an
    outer product, with no FFT computation. At identical midpoint counts it
    is mathematically equivalent to the full FFT box sum for separable PSFs.
    The default second-order Taylor separable implementation reorganizes the
    full total-degree-2 approximation. It excludes the fourth-order product
    of the x and y second-order terms.
    """
    if not supports(method, psf_name):
        raise ValueError(f"{method!r} does not support {psf_name!r}")
    if dtype not in (torch.float32, torch.float64):
        raise ValueError("Expected float32 or float64")
    if len(shape) != 2 or any(not isinstance(n, int) or n < 1 for n in shape):
        raise ValueError("Expected positive integer (height, width)")
    if not math.isfinite(fwhm) or fwhm <= 0:
        raise ValueError("Expected a positive finite FWHM")
    if method in ("taylor", "taylor_separable"):
        if order not in (0, 2, 4) or (order == 4 and psf_name == "moffat"):
            raise ValueError("Taylor order must be 0 or 2, or 4 for a Gaussian profile")
    device = torch.device(device)
    if method in ("scipy", "galsim_fft", "galsim_real"):
        if device.type != "cpu":
            raise ValueError(f"{method} is a CPU baseline")
        if method == "scipy":
            return _prepared_scipy(psf_name, shape, dtype, fwhm)
        return _prepared_galsim(method, psf_name, shape, dtype, fwhm)
    if oversample is None:
        oversample = DEFAULT_OVERSAMPLE.get(method)
    elif not isinstance(oversample, int) or oversample < 1:
        raise ValueError("Expected a positive integer oversampling factor")
    return _prepared_torch(method, psf_name, shape, device, dtype, oversample, order, fwhm)

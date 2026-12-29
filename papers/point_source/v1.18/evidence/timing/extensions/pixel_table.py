"""Render a 10x10 piecewise constant detector response with a separable PSF."""
from dataclasses import dataclass

import numpy as np
from scipy.special import ndtr
import torch

from paper_benchmark import methods as base

SHAPE = (16, 16)
METHODS = ("fft_xy", "taylor_xy", "midpoint_xy")
SCENES = ("pixel_shared_separable", "pixel_shared_coupled", "pixel_varying_coupled")
COMPONENTS = base.gaussian_components("project_triple_gaussian", 1.5)


@dataclass(frozen=True)
class Response:
    x_basis: np.ndarray
    y_basis: np.ndarray
    coefficients: np.ndarray
    full: np.ndarray


def fixtures(path):
    table = np.loadtxt(path, delimiter=",")
    if table.shape != (10, 10) or not np.isfinite(table).all():
        raise ValueError("Expected a finite 10x10 response matrix")
    coordinate = (2 * np.arange(10) - 9) / 20
    gaussian = np.exp(-0.5 * (coordinate / .24)**2)
    basis = np.stack((np.ones(10), gaussian))
    norm = (.62 + .38 * np.outer(gaussian, gaussian)).mean()
    floor, peak = .62 / norm, .38 / norm
    np.testing.assert_allclose(table, floor + peak * np.outer(gaussian, gaussian),
                               rtol=0, atol=5.1e-11)
    y, x = np.indices(SHAPE)
    strength = 1 + .25 * np.sin(.83 * (x - 8) + .47 * (y - 8))
    shared = np.stack((np.full(SHAPE, floor), np.full(SHAPE, peak)))
    varying = np.stack((1 + strength * (floor - 1), strength * peak))
    marginal_x, marginal_y = table.mean(axis=0), table.mean(axis=1)
    separable = np.outer(marginal_y, marginal_x)
    fixtures = (
        Response(marginal_x[None], marginal_y[None], np.ones((1, *SHAPE)),
                 np.broadcast_to(separable, (*SHAPE, 10, 10))),
        Response(basis, basis, shared, np.broadcast_to(table, (*SHAPE, 10, 10))),
        Response(basis, basis, varying, 1 + strength[..., None, None] * (table - 1)),
    )
    for fixture in fixtures:
        assert fixture.full.min() > 0
        np.testing.assert_allclose(fixture.full.mean(axis=(-2,-1)), 1, rtol=0, atol=1e-9)
        np.testing.assert_allclose(
            np.einsum("rij,ru,rv->ijuv", fixture.coefficients, fixture.y_basis, fixture.x_basis),
            fixture.full, rtol=0, atol=6.5e-11,
        )
    assert np.linalg.matrix_rank(separable) == 1
    assert np.linalg.svd(table, compute_uv=False)[1] > .01
    assert not np.allclose(fixtures[2].full[0,0], fixtures[2].full[8,8])
    np.testing.assert_array_equal(fixtures[2].full[8,8], table)
    return dict(zip(SCENES, fixtures))


def axis_kernel(method, pixels, subdivisions, basis, device):
    n = subdivisions
    grid = base._sample_grid(pixels, n, device, torch.float64)
    weights = torch.as_tensor(np.repeat(basis, n // 10, axis=-1) / n, device=device)
    if method == "fft_xy":
        length = pixels * n
        first = (n - 1) // 2
        window = torch.zeros((len(basis), length), dtype=grid.dtype, device=device)
        window[:, (first - torch.arange(n, device=device)) % length] = weights
        spectrum = torch.fft.rfft(window)

        def integrate(z, sigma):
            density = base._gaussian_axis(z, sigma, 0)[0]
            transformed = torch.fft.rfft(density)
            return torch.stack([torch.fft.irfft(transformed * term, n=length)[..., first::n]
                                for term in spectrum], dim=-2)

    elif method == "midpoint_xy":
        def integrate(z, sigma):
            density = base._gaussian_axis(z, sigma, 0)[0]
            return (density.unflatten(-1, (pixels, n)) @ weights.T).transpose(-1, -2)

    else:
        def integrate(z, sigma):
            value, second, fourth = base._gaussian_axis(z, sigma, 4)
            avg = value + second / (24 * n**2) + fourth / (1920 * n**4)
            return (avg.unflatten(-1, (pixels, n)) @ weights.T).transpose(-1, -2)

    def run(position, sigma):
        return integrate((grid - position[:, None]) / sigma, sigma)

    return run


def prepare(method, n, fixture, device):
    height, width = SHAPE
    integrate_x = axis_kernel(method, width, n, fixture.x_basis, device)
    integrate_y = axis_kernel(method, height, n, fixture.y_basis, device)
    coefficients = torch.as_tensor(fixture.coefficients, device=device)

    def render(stars):
        x, y, flux = stars.unbind(dim=1)
        images = sum(weight * (base._outer(integrate_x(x + dx, sx), integrate_y(y + dy, sy))
                               * coefficients).sum(dim=1)
                     for weight, dx, dy, sx, sy in COMPONENTS)
        return images * flux[:, None, None]

    return render


def reference(stars, fixture):
    x, y, flux = stars.T
    height, width = SHAPE
    offsets = np.linspace(0, 1, 11)
    ex, ey = np.arange(width)[:, None] + offsets, np.arange(height)[:, None] + offsets
    images = np.zeros((len(stars), *SHAPE))
    for weight, dx, dy, sx, sy in COMPONENTS:
        px = np.diff(ndtr((ex - (x + dx)[:, None, None]) / sx), axis=-1)
        py = np.diff(ndtr((ey - (y + dy)[:, None, None]) / sy), axis=-1)
        images += weight * np.einsum("bja,bic,jiac->bji", py, px, fixture.full, optimize=True)
    return images * flux[:, None, None]

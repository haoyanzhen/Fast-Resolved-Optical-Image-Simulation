"""Separable Gaussian component integration for PAPER07."""
import math

from numpy.polynomial.legendre import leggauss
import numpy as np
from scipy.special import ndtr
import torch

from paper_benchmark import methods as base


FIT = "project_triple_gaussian"
METHODS = ("fft_xy", "taylor_xy", "midpoint_xy")
PIXELS = ("pixel_shared_separable", "pixel_shared_coupled", "pixel_varying_coupled")


def polynomial(k, u, axis):
    z = 2 * u
    if k == 0:
        return 1 + (0.24 if axis == "x" else -0.20) * z
    if k == 1:
        return z
    return z**2 - 1 / 3


def pixel_coefficients(scene, shape):
    if scene == PIXELS[0]:
        return np.ones((1, 1, 1))
    if scene == PIXELS[1]:
        return np.array([1., .28, .16])[:, None, None]
    y, x = np.indices(shape)
    return np.stack([np.ones(shape), .28 + .10 * np.sin(.83 * x + .47 * y),
                     .16 + .06 * np.cos(.41 * x - .73 * y)])


def extended_kernel(k, config):
    span = config["kernel_span_pixels"]
    offsets = (np.arange(k) + .5) * (span / k) - span / 2
    y, x = np.meshgrid(offsets, offsets, indexing="ij")
    theta = math.radians(config["kernel_angle_deg"])
    major = x * math.cos(theta) + y * math.sin(theta)
    minor = y * math.cos(theta) - x * math.sin(theta)
    radius = np.hypot(major, minor / config["kernel_axis_ratio"])
    brightness = np.exp(-radius / config["kernel_scale_pixels"])
    return offsets, brightness / brightness.sum()


def prepare_axis(method, pixels, axis, rank, config, device, uniform=False):
    n = config["taylor_subdivisions"] if method == "taylor_xy" else config["fft_midpoint_subdivisions"]
    width = pixels * n
    grid = base._sample_grid(pixels, n, device, torch.float64)
    centers = (np.arange(n) + .5) / n - .5

    def response(k, u):
        return np.ones_like(u) if uniform else polynomial(k, u, axis)

    weights = torch.as_tensor(np.stack([response(k, centers) for k in range(rank)]),
                              device=device) / n

    if method == "fft_xy":
        first = (n - 1) // 2
        box = torch.zeros((rank, width), dtype=grid.dtype, device=device)
        box[:, (first - torch.arange(n, device=device)) % width] = weights
        spectrum = torch.fft.rfft(box)

        def integrate(z, sigma):
            density = base._gaussian_axis(z, sigma, 0)[0]
            transformed = torch.fft.rfft(density)
            return torch.stack([
                torch.fft.irfft(transformed * wave, n=width)[..., first::n]
                for wave in spectrum
            ], dim=-2)

    elif method == "midpoint_xy":
        def integrate(z, sigma):
            density = base._gaussian_axis(z, sigma, 0)[0]
            return density.unflatten(-1, (pixels, n)) @ weights.T

        def run(position, sigma):
            z = (grid - position[..., None]) / sigma
            return integrate(z, sigma).transpose(-1, -2)

        return run

    else:
        nodes, w = leggauss(4)
        local = nodes / (2 * n)
        center_nodes = centers[:, None] + local
        moments = np.stack([
            np.stack([
                (response(k, center_nodes) * (w * local**degree)).sum(axis=-1)
                / (2 * n * math.factorial(degree))
                for degree in range(config["taylor_order"] + 1)
            ], axis=-1)
            for k in range(rank)
        ])
        moments = torch.as_tensor(moments.reshape(rank, -1).T.copy(), device=device)

        def integrate(z, sigma):
            density, second, fourth = base._gaussian_axis(z, sigma, 4)
            first = -density * z / sigma
            third = density * z * (3 - z.square()) / sigma**3
            derivatives = torch.stack((density, first, second, third, fourth), dim=-1)
            values = derivatives.reshape(*z.shape[:-1], pixels, -1) @ moments
            return values.transpose(-1, -2)

    def run(position, sigma):
        return integrate((grid - position[..., None]) / sigma, sigma)

    return run


def prepare(method, scene, config, device, axis_factory=prepare_axis):
    height, width = shape = tuple(config["shape_yx"])
    components = base.gaussian_components(FIT, 1.5)
    if scene in PIXELS:
        coefficients = torch.as_tensor(pixel_coefficients(scene, shape), device=device)
        rank = len(coefficients)
        integrate_x = prepare_axis(method, width, "x", rank, config, device)
        integrate_y = prepare_axis(method, height, "y", rank, config, device)

        def component(x, y, sx, sy):
            gx, gy = integrate_x(x, sx), integrate_y(y, sy)
            return (base._outer(gx, gy) * coefficients).sum(dim=-3)

        chunk = None
    else:
        k = int(scene.removeprefix("extended_k"))
        offsets, weights = extended_kernel(k, config)
        span = config["kernel_span_pixels"]
        phases = k // span
        pad = span - 1
        initial_offsets = torch.as_tensor(offsets[:phases], device=device)
        kernel = torch.as_tensor(weights, device=device)

        def prepare_shifted(pixels, axis):
            integrate = axis_factory(method, pixels + pad, axis, 1, config, device, uniform=True)
            entries = torch.arange(k, device=device)
            indices = ((entries % phases)[:, None] * (pixels + pad) + pad
                       + torch.arange(pixels, device=device) - (entries // phases)[:, None])

            def run(position, sigma):
                phase_positions = position[:, None] + pad + initial_offsets
                integrated = integrate(phase_positions, sigma).flatten(start_dim=1)
                return integrated[:, indices].transpose(-1, -2)

            return run

        integrate_x = integrate_y = None
        if method != "fft_xy":
            integrate_x = prepare_shifted(width, "x")
            integrate_y = prepare_shifted(height, "y")

        def component(x, y, sx, sy):
            gx, gy = integrate_x(x, sx), integrate_y(y, sy)
            return (gy @ kernel) @ gx.transpose(-1, -2)

        n = config["fft_midpoint_subdivisions"]
        chunk = config["fft_axis_sample_limit"] // (phases * (max(shape) + pad) * n)
        if method == "taylor_xy" or (method == "fft_xy" and axis_factory is not prepare_axis):
            chunk = None

    def one_block(stars):
        x, y, flux = stars.unbind(dim=1)
        image = sum(weight * component(x + dx, y + dy, sx, sy)
                    for weight, dx, dy, sx, sy in components)
        return image * flux[:, None, None]

    def render(stars):
        nonlocal integrate_x, integrate_y
        if scene not in PIXELS and method == "fft_xy":
            integrate_x = prepare_shifted(width, "x")
            integrate_y = prepare_shifted(height, "y")
        if chunk is None or len(stars) <= chunk:
            return one_block(stars)
        return torch.cat([one_block(block) for block in stars.split(chunk)])

    return render, chunk


def reference(stars, scene, config, components):
    """Independent quadrature or analytic point-grid superposition."""
    height, width = shape = tuple(config["shape_yx"])
    x, y, flux = stars.T
    result = np.zeros((len(stars), height, width))
    if scene in PIXELS:
        nodes, weights = leggauss(24)
        u = nodes / 2
        wx, wy = np.arange(width)[:, None] + .5 + u, np.arange(height)[:, None] + .5 + u
        coefficients = pixel_coefficients(scene, shape)
        response_x = np.stack([polynomial(k, u, "x") for k in range(len(coefficients))])
        response_y = np.stack([polynomial(k, u, "y") for k in range(len(coefficients))])
        response = np.einsum("rji,ra,rb->jiab", np.broadcast_to(coefficients, (len(coefficients), *shape)),
                             response_y, response_x)
        response *= weights[None, None, :, None] * weights[None, None, None, :] / 4
        for weight, dx, dy, sx, sy in components:
            gx = np.exp(-.5 * ((wx - x[:, None, None] - dx) / sx)**2) / (math.sqrt(2 * math.pi) * sx)
            gy = np.exp(-.5 * ((wy - y[:, None, None] - dy) / sy)**2) / (math.sqrt(2 * math.pi) * sy)
            result += weight * np.einsum("bja,bic,jiac->bji", gy, gx, response, optimize=True)
    else:
        offsets, kernel = extended_kernel(int(scene.removeprefix("extended_k")), config)
        x_centers = x[:, None] + offsets
        y_centers = y[:, None] + offsets
        for weight, dx, dy, sx, sy in components:
            gx = np.diff(ndtr((np.arange(width + 1) - x_centers[..., None] - dx) / sx), axis=-1)
            gy = np.diff(ndtr((np.arange(height + 1) - y_centers[..., None] - dy) / sy), axis=-1)
            for row in range(len(stars)):
                # Sum each grid cell's shifted point-source image on a small validation batch.
                result[row] += weight * np.einsum("ab,ai,bj->ij", kernel, gy[row], gx[row],
                                                   optimize=True)
    return result * flux[:, None, None]

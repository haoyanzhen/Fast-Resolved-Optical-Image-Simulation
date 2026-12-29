"""Check noiseless three-Gaussian pixel integration on CPU.

From the repository root, run
python -m test.benchmark.accuracy --psf-fit /path/to/fit.npy

Default engineering limits apply to every case. Relative pixel error is
normalized by the reference peak in each stamp per image. Flux and centroid
use the portion of the image inside that stamp, including for edge cases.
"""

import argparse
from hashlib import sha256
from itertools import cycle, product
from pathlib import Path

import numpy as np
import torch
from numpy.polynomial.legendre import leggauss

from frois._utils import Stamp
from frois.object import Star, StarList
from frois.optics import TelescopeOptics


SIZE = 16
ORIGINS = {"local": (0, 0), "translated": (19, 31)}
METRIC_NAMES = ("peak-relative pixel error", "relative stamp flux error", "centroid error (px)")


def reference_integrals(params, psf, shape, origin, order):
    """用 float64 Gauss–Legendre 求积逐个积分可分离高斯分量。"""
    nodes, weights = leggauss(order)
    height, width = shape
    x = origin[0] + np.arange(width)[:, None] + (nodes + 1) / 2
    y = origin[1] + np.arange(height)[:, None] + (nodes + 1) / 2
    images = np.zeros((len(params), height, width))
    for amplitude, mu_x, mu_y, sigma_x, sigma_y in psf:
        center_x = (params[:, 0] - 128.5 + mu_x)[:, None, None]
        center_y = (params[:, 1] - 128.5 + mu_y)[:, None, None]
        integral_x = np.exp(-0.5 * ((x - center_x) / sigma_x) ** 2) @ (weights / 2)
        integral_y = np.exp(-0.5 * ((y - center_y) / sigma_y) ** 2) @ (weights / 2)
        images += amplitude * integral_y[:, :, None] * integral_x[:, None, :]
    return images


def reference_images(params, psf, origin, order):
    # 用像素中心处 18 等星的像素积分独立恢复项目的星等零点
    calibration = reference_integrals(np.array([[0.5, 0.5]]), psf, (1, 1), (0, 0), order)
    flux_scale = 65535.0 / calibration.item() * 10 ** (-0.4 * (params[:, 2] - 18))
    return reference_integrals(params, psf, (SIZE, SIZE), origin, order) * flux_scale[:, None, None]


def make_cases(origin):
    anchors = [(7, 7), (0, 7), (15, 7), (7, 0), (7, 15), (0, 0), (15, 15)]
    phases = (0.0, 0.25, 0.5, 0.75)
    positions = product(anchors, phases, phases)
    return np.array([
        (origin[0] + x + dx, origin[1] + y + dy, mag)
        for ((x, y), dx, dy), mag in zip(positions, cycle((18.0, 22.0, 26.0)))
    ])


def galsim_images(galsim, params, psf, origin, standard_flux):
    image_center = np.array(origin) + SIZE / 2
    images = []
    for x, y, mag in params:
        components = []
        for amplitude, mu_x, mu_y, sigma_x, sigma_y in psf:
            flux = 2 * np.pi * amplitude * sigma_x * sigma_y * standard_flux / 10 ** (mag / 2.5)
            profile = galsim.Gaussian(sigma=np.sqrt(sigma_x * sigma_y), flux=flux)
            profile = profile.shear(g1=(sigma_x - sigma_y) / (sigma_x + sigma_y), g2=0)
            dx, dy = np.array([x + mu_x - 128.5, y + mu_y - 128.5]) - image_center
            components.append(profile.shift(dx, dy))
        image = galsim.ImageD(SIZE, SIZE, scale=1)
        galsim.Add(components).drawImage(image=image, method="fft")
        images.append(image.array.copy())
    return np.stack(images)


@torch.inference_mode()
def project_images(optics, params, stamp, method, dtype):
    previous_dtype = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        psf = optics.goptsT.to(dtype)
        rows = torch.tensor(params, dtype=dtype, device="cpu")
        if method == "scipy":
            images = [
                optics.pixel_integrator_trible(
                    Star(row[:2], row[2]), stamp, method=method, opts=psf, output_value=True
                ).numpy()
                for row in rows
            ]
            return np.stack(images)
        return np.concatenate([
            optics.pixel_integrator_trible(
                StarList(chunk), stamp, method=method, opts=psf, output_value=True
            ).numpy()
            for chunk in rows.split(8)
        ])
    finally:
        torch.set_default_dtype(previous_dtype)


def measure_errors(images, reference):
    if images.shape != reference.shape:
        raise ValueError(f"Output shape {images.shape} differs from reference {reference.shape}")
    images = images.astype(np.float64, copy=False)
    ref_flux = reference.sum(axis=(1, 2))
    image_flux = images.sum(axis=(1, 2))
    finite = np.isfinite(images).all(axis=(1, 2)) & np.isfinite(image_flux)
    errors = np.full((len(images), len(METRIC_NAMES)), np.inf)
    residual = images[finite] - reference[finite]
    errors[finite, 0] = np.max(np.abs(residual), axis=(1, 2)) / reference[finite].max(axis=(1, 2))
    errors[finite, 1] = np.abs(image_flux[finite] - ref_flux[finite]) / ref_flux[finite]

    valid = finite & (image_flux > 0)
    if not valid.any():
        return errors
    # 计算质心误差时 stamp 原点相消，使用局部像素中心坐标即可
    yy, xx = np.indices(reference.shape[-2:], dtype=np.float64) + 0.5
    weight_difference = (
        images[valid] / image_flux[valid, None, None]
        - reference[valid] / ref_flux[valid, None, None]
    )
    dx = (weight_difference * xx).sum(axis=(1, 2))
    dy = (weight_difference * yy).sum(axis=(1, 2))
    errors[valid, 2] = np.hypot(dx, dy)
    return errors


def report(label, errors, params, limits):
    passed = (errors <= limits).all(axis=1)
    print(f"{label}: {passed.sum()}/{len(passed)} passed", flush=True)
    for index, name in enumerate(METRIC_NAMES):
        worst = int(np.argmax(errors[:, index]))
        x, y, mag = params[worst]
        print(f"  {name}: {errors[worst, index]:.3g} "
              f"(limit {limits[index]:.3g}, x={x:g}, y={y:g}, mag={mag:g})", flush=True)
    return bool(passed.all())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--psf-fit", required=True, type=Path, help="15-parameter NumPy PSF fit")
    parser.add_argument("--method", action="append",
                        choices=("erf", "taylor", "fft", "fft_separable", "taylor_separable",
                                 "galsim", "scipy", "midpoint_separable", "separable"),
                        help="Repeat to select methods. Default: erf, Taylor, FFT.")
    parser.add_argument("--geometry", action="append", choices=ORIGINS,
                        help="Repeat to select stamp geometries. Default: local and translated.")
    parser.add_argument("--pixel-tol", type=float, default=1e-4)
    parser.add_argument("--flux-tol", type=float, default=1e-4)
    parser.add_argument("--centroid-tol", type=float, default=1e-3)
    args = parser.parse_args(argv)
    limits = np.array([args.pixel_tol, args.flux_tol, args.centroid_tol])
    if not (np.isfinite(limits) & (limits > 0)).all():
        parser.error("tolerances must be finite and positive")

    path = args.psf_fit.resolve()
    if not path.is_file() or path.suffix != ".npy":
        parser.error("--psf-fit must point to an existing .npy file")
    try:
        psf = np.load(path, allow_pickle=False)
    except (OSError, ValueError) as error:
        parser.error(f"could not read PSF fit: {error}")
    if psf.shape != (15,) or not np.issubdtype(psf.dtype, np.floating) or not np.isfinite(psf).all():
        parser.error("the PSF fit must contain 15 finite floating-point parameters")
    psf = psf.astype(np.float64).reshape(3, 5)
    if np.any(psf[:, 3:] <= 0) or np.any(psf[:, 0] < 0) or not np.any(psf[:, 0] > 0):
        parser.error("the PSF requires positive widths and nonnegative amplitudes with positive total flux")
    methods = args.method or ("erf", "taylor", "fft")
    if "galsim" in methods:
        try:
            import galsim
        except ImportError:
            parser.error("--method galsim requires GalSim")

    torch.set_num_threads(1)
    optics = TelescopeOptics(device="cpu")
    optics.initial_psf(opts_file=str(path), read_fit_file=True, trible_gaussian=True,
                       require_mse=False, auto_save=False)
    print(f"PSF {path} (sha256 {sha256(path.read_bytes()).hexdigest()})", flush=True)
    print(f"CPU, PyTorch {torch.__version__}, NumPy {np.__version__}", flush=True)
    passed = True
    for geometry in args.geometry or ORIGINS:
        origin = ORIGINS[geometry]
        params = make_cases(origin)
        stamp = Stamp((SIZE, SIZE), *origin)
        reference = reference_images(params, psf, origin, order=24)
        lower_order = reference_images(params, psf, origin, order=12)
        print(f"\n{geometry} stamp, origin={origin}", flush=True)
        if not np.isfinite(reference).all() or np.any(reference.sum(axis=(1, 2)) <= 0):
            print("Reference quadrature produced invalid stamp flux", flush=True)
            return 2
        if not report("Reference quadrature (12 vs 24)", measure_errors(lower_order, reference),
                      params, limits / 100):
            return 2

        for method in methods:
            if method == "galsim":
                images = galsim_images(galsim, params, psf, origin, optics.standard_flux)
                passed &= report(method, measure_errors(images, reference), params, limits)
            elif method == "scipy":
                # 分别对一个中心样例和一个边缘样例做独立标量积分核验
                sample = [6, 24]
                images = project_images(optics, params[sample], stamp, method, torch.float64)
                passed &= report("scipy float64 (sample)", measure_errors(images, reference[sample]),
                                 params[sample], limits)
            else:
                for dtype in (torch.float32, torch.float64):
                    images = project_images(optics, params, stamp, method, dtype)
                    passed &= report(f"{method} {dtype}", measure_errors(images, reference), params, limits)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

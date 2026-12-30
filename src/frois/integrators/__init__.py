"""Prepared PyTorch operators for independent point-source stamps."""
import torch

from .psf import GaussianPSF, MoffatPSF, SampledPSF
from .spatial import prepare_spatial
from .spectral import prepare_spectral


def prepare(method, psf, shape, device="cpu", dtype=torch.float32, *,
            subdivisions=None, order=2, bandwidth=None, period=None, backend='torch'):
    """Return render(stars, out=None) for [x, y, flux] rows in local edge coordinates.

    backend='cuda' selects the optional sm_80 Gaussian forward kernels.
    Shape is (height, width). Bandwidth is the total two-sided frequency span
    in cycles per pixel. Period is the square transform period in pixels.
    Subdivisions denotes samples per pixel per axis for spatial methods.
    """
    if len(shape) != 2 or any(type(i) is not int or i < 1 for i in shape):
        raise ValueError("Expected positive integer (height, width)")
    shape = tuple(shape)
    if dtype not in (torch.float32, torch.float64):
        raise ValueError("Expected float32 or float64")
    if not isinstance(psf, (GaussianPSF, MoffatPSF, SampledPSF)):
        raise TypeError("Expected a GaussianPSF, MoffatPSF or SampledPSF")
    if method in ('erf', 'midpoint_xy', 'taylor_xy', 'fft_xy') and not isinstance(psf, GaussianPSF):
        raise ValueError("This method requires an axis-aligned Gaussian mixture")
    if isinstance(psf, SampledPSF) and method not in ('midpoint_2d', 'fft_sampled'):
        raise ValueError("Sampled PSFs support midpoint_2d and fft_sampled")
    for size in (subdivisions, bandwidth, period):
        if size is not None and (type(size) is not int or size < 1):
            raise ValueError("Grid parameters must be positive integers")
    if order not in (2, 4) or (order == 4 and
            (not isinstance(psf, GaussianPSF) or method not in ('taylor_xy', 'taylor_2d'))):
        raise ValueError("Fourth order is only available for Gaussian Taylor integration")
    if backend not in ('torch', 'cuda'):
        raise ValueError("Expected backend='torch' or 'cuda'")
    target = torch.empty(0, device=device).device
    if backend == 'cuda':
        from .cuda import prepare_cuda
        op = prepare_cuda(method, psf, shape, target, dtype, subdivisions, order, bandwidth, period)
    elif method in ('fft_xy', 'fft_2d'):
        if subdivisions is not None or (period is not None and period < max(shape)):
            raise ValueError("Use bandwidth for analytic FFT and a period covering the stamp")
        op = prepare_spectral(method, psf, shape, target, dtype, bandwidth, period)
    else:
        defaults = dict(erf=1, midpoint_2d=64, midpoint_xy=64, taylor_xy=5,
                        taylor_2d=5, fft_sampled=32)
        if method not in defaults or bandwidth is not None or period is not None:
            raise ValueError("Unknown method or incompatible FFT parameters")
        if method == 'erf' and subdivisions is not None:
            raise ValueError("erf has no subpixel grid")
        op = prepare_spatial(method, psf, shape, target, dtype, subdivisions or defaults[method], order)

    def render(stars, out=None):
        if stars.ndim != 2 or stars.shape[1] != 3 or stars.dtype != dtype or stars.device != target:
            raise ValueError("Expected [N,3] stars matching the prepared dtype and device")
        size = (stars.shape[0], *shape)
        if out is not None and (out.shape != size or out.dtype != dtype):
            raise ValueError("Invalid output shape or dtype")
        result = op(stars) if len(stars) else stars.new_empty(size)
        return result if out is None else out.copy_(result)

    render.backend = backend
    render.grid = getattr(op, 'grid', None)
    render.device, render.dtype, render.shape = target, dtype, shape
    return render

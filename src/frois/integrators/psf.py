"""PSFs in local pixel units. Positive offsets shift light towards +x or +y."""
import math

import torch


class GaussianPSF:
    """Axis-aligned (weight, dx, dy, sigma_x, sigma_y) rows, normalized by flux."""

    def __init__(self, components):
        rows = [tuple(map(float, c)) for c in components]
        for weight, dx, dy, sx, sy in rows:
            if not all(map(math.isfinite, (weight, dx, dy, sx, sy))) or min(sx, sy) <= 0 or weight < 0:
                raise ValueError("Expected finite offsets, positive sigmas and nonnegative weights")
        total = math.fsum(c[0] for c in rows)
        if not total:
            raise ValueError("Empty or zero-flux PSF")
        self.components = tuple((w / total, *rest) for w, *rest in rows if w)

    @classmethod
    def from_fit(cls, rows, center=128.5):
        """Convert project peak-amplitude fits to relative flux weights."""
        return cls((a*sx*sy, x-center, y-center, sx, sy)
                   for a, x, y, sx, sy in (map(float, row) for row in rows))


class MoffatPSF:
    """Circular Moffat profile with beta = 2.5."""

    def __init__(self, fwhm):
        if not math.isfinite(fwhm) or fwhm <= 0:
            raise ValueError("Expected a finite positive FWHM")
        self.alpha = fwhm / (2 * math.sqrt(2 ** (1 / 2.5) - 1))


class SampledPSF:
    """Centered uniform density grid [y,x], bilinear within bounds and zero outside."""

    def __init__(self, values, half_width, half_height):
        if not all(math.isfinite(v) and v > 0 for v in (half_width, half_height)):
            raise ValueError("Expected positive finite half extents")
        z = (values.to(dtype=torch.float64) if torch.is_tensor(values)
             else torch.tensor(values, dtype=torch.float64))
        if z.ndim != 2 or min(z.shape) < 2 or not torch.isfinite(z).all() or (z < 0).any():
            raise ValueError("Expected a finite nonnegative 2-D density")
        h, w = z.shape
        total = torch.trapezoid(torch.trapezoid(z, dx=2*half_width/(w-1)), dx=2*half_height/(h-1))
        if total <= 0 or not torch.isfinite(total):
            raise ValueError("Invalid integrated flux")
        self.values = z / total
        self.half_x, self.half_y = float(half_width), float(half_height)

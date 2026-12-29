"""验证非方形 stamp 的 FFT 像素积分。"""

import unittest

import torch

from frois._utils import Stamp
from frois.object import Star, StarList
from frois.optics import TelescopeOptics


def midpoint_reference(position, shape, origin, opts, oversample):
    height, width = shape
    x = origin[0] + (torch.arange(width * oversample) + 0.5) / oversample
    y = origin[1] + (torch.arange(height * oversample) + 0.5) / oversample
    amplitude, mu_x, mu_y, sigma_x, sigma_y = opts
    dx = (x - (position[0] + mu_x - 128.5)) / sigma_x
    dy = (y - (position[1] + mu_y - 128.5)) / sigma_y
    samples = amplitude * torch.exp(-0.5 * (dy[:, None] ** 2 + dx[None, :] ** 2))
    return samples.reshape(height, oversample, width, oversample).mean(dim=(1, 3))


class FFTStampTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_default_dtype, torch.get_default_dtype())
        torch.set_default_dtype(torch.float64)
        self.optics = TelescopeOptics()
        self.opts = torch.tensor([
            [0.7, 128.75, 128.25, 0.7, 1.3],
            [0.2, 128.25, 128.6, 1.2, 0.55],
            [0.1, 128.1, 128.9, 1.5, 1.1],
        ])

    def test_single_gaussian_preserves_shape_origin_and_pixel_axes(self):
        opts = self.opts[0]
        for shape in ((4, 6), (6, 4)):
            height, width = shape
            for origin in ((0, 0), (-19, 31)):
                position = torch.tensor([origin[0] + width - 0.75, origin[1] + height - 0.25])
                stamp = Stamp(shape, *origin)
                for oversample in (3, 32):
                    with self.subTest(shape=shape, origin=origin, oversample=oversample):
                        result = self.optics.pixel_fft_integrator(
                            Star(position, 20), stamp, opts=opts, oversample=oversample, withmag=False
                        )
                        self.assertEqual(result.loc, origin)
                        self.assertEqual(tuple(result.value.shape), shape)
                        expected = midpoint_reference(position, shape, origin, opts, oversample)
                        torch.testing.assert_close(result.value, expected, rtol=1e-12, atol=1e-14)

    def test_three_gaussian_batch_preserves_rectangular_shape(self):
        shape = (4, 6)
        origin = (19, -31)
        params = torch.tensor([[24.25, -29.75, 20.0], [20.75, -27.25, 22.0]])
        result = self.optics.pixel_integrator_trible(
            StarList(params), Stamp(shape, *origin), method="fft",
            opts=self.opts.flatten(), withmag=False, output_value=True,
        )
        self.assertEqual(tuple(result.shape), (len(params), *shape))
        expected = torch.stack([
            sum(midpoint_reference(row[:2], shape, origin, opts, 32) for opts in self.opts)
            for row in params
        ])
        torch.testing.assert_close(result, expected, rtol=1e-12, atol=1e-14)

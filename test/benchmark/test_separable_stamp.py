"""以直接求和为参考，验证分轴积分接口。"""

import unittest

import torch

from frois._utils import Stamp
from frois.object import Star, StarBatch
from frois.optics import TelescopeOptics


def direct_component(params, shape, origin, opts, oversample, second_order):
    height, width = shape
    a, mu_x, mu_y, sigma_x, sigma_y = opts
    x = origin[0] + (torch.arange(width * oversample, dtype=params.dtype) + 0.5) / oversample
    y = origin[1] + (torch.arange(height * oversample, dtype=params.dtype) + 0.5) / oversample
    dx = (x - (params[0] + mu_x - 128.5)) / sigma_x
    dy = (y - (params[1] + mu_y - 128.5)) / sigma_y
    samples = a * torch.exp(-0.5 * (dy[:, None].square() + dx[None, :].square()))
    if second_order:
        curvature = (dx.square() - 1) / sigma_x.square() + (dy[:, None].square() - 1) / sigma_y.square()
        samples = samples + samples * curvature / (24 * oversample**2)
    return samples.reshape(height, oversample, width, oversample).mean(dim=(1, 3))


class SeparableStampTests(unittest.TestCase):
    def test_single_and_batched_rectangular_images(self):
        optics = TelescopeOptics()
        optics.standard_flux = 65535
        optics.goptsT = torch.tensor([
            [0.7, 128.75, 128.25, 0.7, 1.3],
            [0.2, 128.25, 128.6, 1.2, 0.55],
            [0.1, 128.1, 128.9, 1.5, 1.1],
        ], dtype=torch.float64).flatten()
        origin = (-19, 31)
        params = torch.tensor([
            [-16.75, 32.5, 18.0], [-15.25, 34.75, 22.0],
            [-18.25, 32.75, 20.0], [-16.0, 33.25, 24.0],
        ], dtype=torch.float64)
        for shape in ((4, 6), (6, 4)):
            stamp = Stamp(shape, *origin)
            for method, oversample, second_order in (
                ("fft_separable", 64, False), ("taylor_separable", 5, True),
                ("midpoint_separable", 64, False), ("separable", 64, False),
            ):
                with self.subTest(shape=shape, method=method):
                    reference = torch.stack([
                        sum(direct_component(row, shape, origin, opts, oversample, second_order)
                            for opts in optics.goptsT.reshape(3, 5))
                        * (optics.standard_flux / 10 ** (row[2] / 2.5))
                        for row in params
                    ])
                    stars = StarBatch(params.reshape(2, 2, 3))
                    images = optics.pixel_integrator_trible(
                        stars, stamp, method=method, output_value=True, obj_load_stamp=True,
                    )
                    self.assertEqual(tuple(images.shape), (2, 2, *shape))
                    self.assertEqual(stars.stamp.loc, origin)
                    self.assertIs(stars.stamp.value, images)
                    torch.testing.assert_close(images, reference.reshape(2, 2, *shape),
                                               rtol=1e-12, atol=1e-15)
                    star = Star(params[0, :2], params[0, 2])
                    single = optics.pixel_integrator_trible(star, stamp, method=method)
                    self.assertEqual(single.loc, origin)
                    torch.testing.assert_close(single.value, reference[0], rtol=1e-12, atol=1e-15)

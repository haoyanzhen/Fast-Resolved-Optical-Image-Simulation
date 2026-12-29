import unittest

import torch

from frois import (CCDchip, GaussianPSF, MoffatPSF, PhaseArchive, SampledPSF, Stamp,
                   Star, StarBatch, StarList, TelescopeOptics, prepare)


class OperatorTests(unittest.TestCase):
    def setUp(self):
        self.psf = GaussianPSF([(2., 0., .2, .8, .65), (1., -.1, .1, 1.1, .8)])
        self.stars = torch.tensor([[3.2, 4.7, 2.5], [.1, 6.95, 1.]], dtype=torch.float64)
        self.shape = (7, 9)

    def model(self, method, **kw):
        return prepare(method, self.psf, self.shape, dtype=torch.float64, **kw)

    def test_rectangular_fft(self):
        expected = self.model('erf')(self.stars)
        for method in ('fft_xy', 'fft_2d'):
            op = self.model(method, period=23, bandwidth=5)
            out = torch.empty_like(expected)
            self.assertIs(op(self.stars, out), out)
            self.assertEqual(op.grid, (23, 23, 5))
            torch.testing.assert_close(out, expected, atol=1e-12, rtol=1e-11)
            self.assertEqual(op(self.stars[:0]).shape, (0, 7, 9))

    def test_spatial_pairs(self):
        for n in (3, 4):
            expected = self.model('midpoint_xy', subdivisions=n)(self.stars)
            for method in ('midpoint_2d', 'fft_sampled'):
                torch.testing.assert_close(self.model(method, subdivisions=n)(self.stars), expected)
            for order in (2, 4):
                a = self.model('taylor_xy', subdivisions=n, order=order)
                b = self.model('taylor_2d', subdivisions=n, order=order)
                torch.testing.assert_close(a(self.stars), b(self.stars))

    def test_phase_centers_and_flux(self):
        op = self.model('erf')
        archive = PhaseArchive(op, 4, batch_size=3)
        stars = torch.tensor([[-.01, 1., 3.], [3.5, 2.49, .25]], dtype=torch.float64)
        expected = torch.tensor([[4.875, 3.125, 3.], [4.625, 3.375, .25]], dtype=torch.float64)
        out = torch.empty((2, 7, 9), dtype=torch.float64)
        self.assertIs(archive(stars, out), out)
        torch.testing.assert_close(out, op(expected))

    def test_legacy_flux_and_coordinates(self):
        opt = TelescopeOptics()
        opt.standard_flux = 100.
        opt.goptsT = torch.tensor([[.6, 128.65, 128.4, .8, .7], [.2, 128.5, 128.5, .9, 1.],
                                   [.1, 128.4, 128.5, .7, .8]], dtype=torch.float64).flatten()
        stamp = Stamp(self.shape, 4096, -2048)
        self.assertIs(stamp.to(device='cpu'), stamp.value)
        coords = self.stars.clone()
        coords[:, :2] += coords.new_tensor(stamp.loc)
        for obj in [StarList(coords), Star(coords[0, :2], coords[0, 2])]:
            expected = opt.pixel_integrator_trible(obj, stamp, method='erf', output_value=True)
            for name in ('fft_xy', 'fft_2d'):
                op = opt.prepare_batch(name, self.shape, dtype=torch.float64, bandwidth=5, period=26)
                image = opt.render_batch(op, obj, stamp, obj_load_stamp=True)
                self.assertIs(image, obj.stamp)
                torch.testing.assert_close(image.value, expected, rtol=1e-10, atol=1e-10)
                result = opt.pixel_integrator_trible(obj, stamp, method=name, output_value=True)
                torch.testing.assert_close(result, expected, rtol=1e-5, atol=1e-5)

    def test_multiple_images_preserve_groups(self):
        optics = TelescopeOptics()
        optics.standard_flux = 100.
        optics.goptsT = torch.tensor([1., 128.5, 128.5, .9, .7], dtype=torch.float64)
        params = torch.stack([self.stars, self.stars.flip(0), self.stars * .75])
        obj = StarBatch(params)
        stamp = Stamp(self.shape)
        image = optics.pixel_integrator_trible(obj, stamp, method='fft_xy', obj_load_stamp=True)
        self.assertIs(image, obj.stamp)
        self.assertEqual(image.value.shape, (3, 2, *self.shape))
        singles = [optics.pixel_integrator_trible(StarList(row), stamp, method='fft_xy',
                                                 output_value=True) for row in params]
        torch.testing.assert_close(image.value, torch.stack(singles))
        torch.testing.assert_close(obj.cal_images(), torch.stack(singles).sum(1))

    def test_operator_only_import(self):
        import subprocess
        import sys
        subprocess.run([sys.executable, '-c', """
import sys, os
sys.modules.update(dict.fromkeys(('astropy', 'h5py', 'pandas')))
os.environ.pop('KMP_DUPLICATE_LIB_OK', None)
import frois
assert 'KMP_DUPLICATE_LIB_OK' not in os.environ
assert frois.prepare('erf', frois.GaussianPSF([(1,0,0,1,1)]), (4,4)).shape == (4,4)
"""], check=True)

    def test_ccd_composition(self):
        from frois.config import EFF_OPTIONS
        options = {key: False for key in EFF_OPTIONS}
        stars = StarList(self.stars)
        pixels = torch.ones((2, 2, 3))
        stars.load_stamp(Stamp(pixels, 1, 2))
        chip = CCDchip(shape=(6, 7), eff_options=options, random=False)
        expected = torch.zeros((6, 7), dtype=torch.int32)
        expected[2:4, 1:4] = 2
        torch.testing.assert_close(chip.run(stars).value, expected)
        star = Star(self.stars[0, :2], 2.)
        star.load_stamp(Stamp(pixels[0], 1, 2))
        chip = CCDchip(shape=(6, 7), eff_options=options, random=False)
        torch.testing.assert_close(chip.run(star).value, expected // 2)

    def test_validation(self):
        for kw in (dict(period=8), dict(bandwidth=0), dict(subdivisions=3)):
            with self.assertRaises(ValueError):
                self.model('fft_xy', **kw)
        with self.assertRaises(ValueError):
            prepare('fft_xy', MoffatPSF(2), self.shape)
        with self.assertRaises(ValueError):
            SampledPSF([[0, 0], [0, 0]], 1, 1)
        with self.assertRaises(ValueError):
            self.model('erf')(self.stars.float())
        with self.assertRaises(ValueError):
            PhaseArchive(self.model('erf'), 0)

"""Installed package tests. Native cases require an A100 and nvcc."""
import unittest

import torch

from frois import GaussianPSF, MoffatPSF, Stamp, StarBatch, TelescopeOptics, prepare

METHODS = ("erf", "taylor_xy", "midpoint_xy", "fft_xy", "taylor_2d", "midpoint_2d", "fft_2d")
SINGLE = GaussianPSF([(1., 0., 0., .9, .8)])


class BackendTests(unittest.TestCase):
    def test_default_and_invalid_requests(self):
        self.assertEqual(prepare("erf", SINGLE, (16, 16)).backend, "torch")
        with self.assertRaises(ValueError):
            prepare("erf", SINGLE, (16, 16), backend="unknown")
        for method, psf, size, opts in [
            ("erf", SINGLE, 16, {}),
            ("erf", SINGLE, 32, dict(dtype=torch.float64)),
            ("erf", SINGLE, 64, {}),
            ("fft_xy", SINGLE, 16, dict(period=26)),
            ("taylor_xy", SINGLE, 16, dict(order=4)),
            ("midpoint_xy", SINGLE, 16, dict(subdivisions=64)),
            ("fft_2d", MoffatPSF(2.), 16, {}),
            ("erf", GaussianPSF([(1, 0, 0, 1, 1)] * 4), 16, {}),
        ]:
            with self.subTest(method=method, opts=opts), self.assertRaises(ValueError):
                prepare(method, psf, (size, size), backend="cuda", **opts)


@unittest.skipUnless(torch.cuda.is_available() and torch.cuda.get_device_capability() == (8, 0),
                     "requires sm_80")
class NativeTests(unittest.TestCase):
    def test_forward(self):
        for n in (16, 32):
            stars = torch.tensor([[n/2+.2, n/2-.3, 1.], [.1, 7.3, 1000.],
                                  [n-.1, .2, 1e6]], device="cuda")
            for psf in [SINGLE, GaussianPSF([(2, .1, 0, .9, .8), (1, 0, -.2, 1, 1.1),
                                            (1, .3, 0, 1.2, 1.3)])]:
                ref = prepare("erf", psf, (n, n), dtype=torch.float64)(stars.cpu().double())
                for name in METHODS:
                    with self.subTest(size=n, name=name):
                        op = prepare(name, psf, (n, n), "cuda", backend="cuda")
                        self.assertEqual(op(stars[:0]).shape, (0, n, n))
                        with self.assertRaises(ValueError):
                            op(stars.detach().requires_grad_())
                        stream = torch.cuda.Stream()
                        stream.wait_stream(torch.cuda.current_stream())
                        with torch.cuda.stream(stream):
                            y = op(stars.T.contiguous().T)
                            snapshot = y.clone()
                            out = torch.empty_like(y, device="cpu")
                            self.assertIs(op(stars.flip(0), out), out)
                            self.assertTrue(torch.equal(y, snapshot))
                            # The packed FFT pairs different stars when the batch is reversed.
                            # Assess each ordering against the same independent FP64 image.
                            for actual in (y.cpu(), out.flip(0)):
                                diff = actual.double() - ref
                                peak = diff.abs().amax((1, 2)) / ref.amax((1, 2))
                                flux = diff.sum((1, 2)).abs() / ref.sum((1, 2))
                                self.assertLessEqual(peak.max(), 1e-5)
                                self.assertLessEqual(flux.max(), 1e-5)

    def test_batch(self):
        optics = TelescopeOptics(device="cuda")
        optics.standard_flux = 100.
        fit = [[.7, 128.5, 128.5, .9, .8]]
        obj = StarBatch(torch.tensor([[[8., 8., 2.]], [[7., 7., 1.]]]))
        def render(backend):
            op = optics.prepare_batch("erf", (16, 16), opts=fit, backend=backend)
            return optics.render_batch(op, obj, Stamp((16, 16))).value
        self.assertEqual(render("cuda").shape, (2, 1, 16, 16))
        torch.testing.assert_close(render("cuda"), render("torch"))

    def test_ellipse(self):
        psf = GaussianPSF([(1, 0, 0, .475, .855)])
        x = torch.tensor([[7.5, 7.5, 1.], [0., 7., 1.]], device="cuda")
        ref = prepare("erf", psf, (16, 16), "cuda", torch.float64)(x.double())
        for name in ("midpoint_xy", "midpoint_2d"):
            y = prepare(name, psf, (16, 16), "cuda", backend="cuda", subdivisions=160)(x)
            self.assertLessEqual(((y-ref).abs().amax((1, 2))/ref.amax((1, 2))).max(), 1e-5)

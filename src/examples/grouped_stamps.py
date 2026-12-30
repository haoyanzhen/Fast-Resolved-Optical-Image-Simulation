"""Render two images with two stars each from a fitted Gaussian mixture."""
import argparse

import torch

from frois import Stamp, StarBatch, TelescopeOptics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["torch", "cuda"], default="torch")
    args = parser.parse_args()
    device = "cuda" if args.backend == "cuda" else "cpu"
    optics = TelescopeOptics(device=device)
    optics.standard_flux = 1000.
    # Each fit row holds peak amplitude, fitted center x/y and sigma x/y.
    fit = [[1., 128.5, 128.5, .8, .9], [.15, 128.6, 128.4, 1.2, 1.1],
           [.03, 128.4, 128.6, 1.6, 1.5]]
    renderer = optics.prepare_batch("erf", (16, 16), opts=fit, backend=args.backend)
    # StarBatch uses global coordinates and magnitudes, unlike prepare's flux rows.
    catalog = torch.tensor([[[4104.2, 2055.9, 2.], [4105.1, 2056.3, 3.]],
                            [[4103.8, 2056.5, 1.], [4104.4, 2055.7, 4.]]],
                           dtype=torch.float64)
    stars = StarBatch(catalog)
    result = optics.render_batch(renderer, stars, Stamp((16, 16), 4096, 2048))
    assert result.value.shape == (2, 2, 16, 16)
    images = result.value.sum(dim=1)
    assert torch.isfinite(images).all() and (images.sum((1, 2)) > 0).all()
    print("Image shape", tuple(images.shape), "window fluxes", images.sum((1, 2)).cpu())


if __name__ == "__main__":
    main()

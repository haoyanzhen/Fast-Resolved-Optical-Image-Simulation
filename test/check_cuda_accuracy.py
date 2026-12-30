"""Validate a FROIS wheel against the archived Gaussian reference inputs."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from frois import GaussianPSF, prepare

METHODS = ("erf", "taylor_xy", "midpoint_xy", "fft_xy", "taylor_2d", "midpoint_2d", "fft_2d")


def load(path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Unexpected reference file {path}")
    return np.load(path, allow_pickle=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fit", type=Path)
    parser.add_argument("reference", type=Path)
    args = parser.parse_args()
    fit = load(args.fit, "781607966b28298f7f5830747283395332fc074d71cee14bea767dc18e6c02c0")
    data = load(args.reference, "b15ecb54364e3ac6404a1dc03b6b3a80dc9fa745c03080629baf7ac5902965be")
    s = 1.5 / np.sqrt(8 * np.log(2))
    profiles = {"triple": GaussianPSF.from_fit(fit.reshape(3, 5)),
                "ellipse": GaussianPSF([(1, 0, 0, s / np.sqrt(1.8), s * np.sqrt(1.8))])}
    results = []
    for group, psf in profiles.items():
        stars = torch.from_numpy(data["stars"][:1054 if group == "triple" else 39])
        ref = (data["reference"] if group == "triple" else
               prepare("erf", psf, (16, 16), dtype=torch.float64)(stars).numpy())
        for name in METHODS:
            opts = {"subdivisions": 160} if group == "ellipse" and name.startswith("midpoint") else {}
            op = prepare(name, psf, (16, 16), "cuda", backend="cuda", **opts)
            diff = op(stars.float().cuda()).cpu().numpy() - ref
            peak = abs(diff).max((1, 2)) / ref.max((1, 2))
            flux = abs(diff.sum((1, 2))) / ref.sum((1, 2))
            results.append(dict(group=group, method=name, count=len(peak),
                                peak=float(peak.max()), flux=float(flux.max())))
    print(json.dumps(results, indent=2))
    if not all(r["peak"] <= 1e-5 and r["flux"] <= 1e-5 for r in results):
        raise SystemExit("Accuracy threshold exceeded")


if __name__ == "__main__":
    main()

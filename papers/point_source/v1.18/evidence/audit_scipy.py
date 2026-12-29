"""Compare PAPER11 reference images with SciPy quadrature at the same test points."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import scipy
from scipy.integrate import fixed_quad


def scipy_image(rows, fixture, reference, methods, order):
    if fixture.psf == "numeric":
        return reference.numeric_reference(rows, fixture)

    height, width = fixture.shape
    xs, ys = np.arange(width), np.arange(height)
    images = []
    for x, y, flux in rows:
        if fixture.psf == "moffat":
            def integrate_y(v):
                return fixed_quad(
                    lambda u: reference.moffat_density(
                        xs[None, :, None, None] + u[None, None, None, :] - x,
                        ys[:, None, None, None] + v[None, None, :, None] - y,
                        fixture.width,
                    ),
                    0, 1, n=order,
                )[0]
            img = fixed_quad(integrate_y, 0, 1, n=order)[0]
        else:
            img = np.zeros((height, width))
            for weight, dx, dy, sx, sy in methods.gaussian_components(fixture.psf, fixture.width):
                def axis(offsets, center, sigma):
                    return fixed_quad(
                        lambda u: np.exp(-0.5 * ((offsets[:, None] + u - center) / sigma) ** 2)
                        / (np.sqrt(2 * np.pi) * sigma),
                        0, 1, n=order,
                    )[0]
                img += weight * np.outer(axis(ys, y + dy, sy), axis(xs, x + dx, sx))
        images.append(flux * img)
    return np.stack(images)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paper06", type=Path)
    parser.add_argument("paper11", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    sys.path[:0] = [str(args.paper06 / "reference"), str(args.paper11 / "methods")]
    from paper_benchmark import accuracy, methods
    from retest_pixel_accuracy import cases

    runs = []
    for path in sorted((args.paper11 / "configs").glob("paper11_*.json")):
        cfg = json.loads(path.read_text())
        for fixture in accuracy.FIXTURES:
            if fixture.name not in cfg["fixture_names"]:
                continue
            for stage, rows in cases(fixture, cfg).items():
                previous = accuracy.reference(rows, fixture, cfg["reference_order"])
                current = scipy_image(rows, fixture, accuracy, methods, cfg["reference_order"])
                diff = current - previous
                ep = float(np.max(np.abs(diff).max(axis=(1, 2)) / previous.max(axis=(1, 2))))
                ef = float(np.max(np.abs(diff.sum(axis=(1, 2))) / previous.sum(axis=(1, 2))))
                assert max(ep, ef) < cfg["reference_audit_limit_each"]
                runs.append(dict(config=path.name, fixture=fixture.name, stage=stage, cases=len(rows),
                                 peak_normalized_disagreement=ep, relative_flux_disagreement=ef))
    args.output.write_text(json.dumps({"scipy": scipy.__version__, "checks": runs}, indent=2) + "\n")
    print(sum(c["cases"] for c in runs), max(max(c["peak_normalized_disagreement"], c["relative_flux_disagreement"]) for c in runs))


if __name__ == "__main__":
    main()

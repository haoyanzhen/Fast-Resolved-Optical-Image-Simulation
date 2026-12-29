"""Reproduce the fixed-FWHM sensitivity test using the paper's original CPU kernels."""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import scipy
from scipy.optimize import brentq, minimize
from scipy.special import ndtr
import torch


def widths(model):
    weight, x, y, sx, sy = model.T
    amplitude = weight / (2 * np.pi * sx * sy)

    def density(pos):
        dx, dy = pos[0] - x, pos[1] - y
        terms = amplitude * np.exp(-0.5 * ((dx / sx)**2 + (dy / sy)**2))
        return terms.sum(), np.array([(-dx * terms / sx**2).sum(), (-dy * terms / sy**2).sum()])

    def objective(pos):
        value, grad = density(pos)
        return -value, -grad

    fits = [minimize(objective, c, jac=True, method='BFGS', options={'gtol': 1e-12})
            for c in model[:, 1:3]]
    peak = min(fits, key=lambda r: r.fun)
    center = peak.x
    assert np.linalg.norm(peak.jac) < 1e-8
    out = []
    for unit in np.eye(2):
        def cut(delta):
            return density(center + delta * unit)[0] + peak.fun / 2
        edges = [brentq(cut, -32, 0), brentq(cut, 0, 32)]
        lo, hi = edges
        test = np.linspace(-16, 16, 513)
        assert all((cut(t) > 0) == (lo < t < hi) for t in test)
        out.append(hi - lo)
    return np.array(out), center


def variants(base):
    yield 'native', base.copy()
    for label, component, factor in [('wing_weight', 0, 0.5), ('wing_weight', 0, 2.0),
                                     ('offset_weight', 1, 0.5), ('offset_weight', 1, 2.0)]:
        model = base.copy()
        model[component, 0] *= factor
        model[:, 0] /= model[:, 0].sum()
        yield f'{label}_{factor:g}', model
    for factor in (0.5, 1.5):
        model = base.copy()
        model[1, 1:3] = model[2, 1:3] + factor * (model[1, 1:3] - model[2, 1:3])
        yield f'offset_displacement_{factor:g}', model
    for factor in (0.75, 1.25):
        model = base.copy()
        model[1, 3:5] *= factor
        yield f'offset_sigma_{factor:g}', model
    for sigma in (0.8, 0.4, 0.2, 0.15):
        model = base.copy()
        model[[0, 2], 0] *= 0.99 / (model[0, 0] + model[2, 0])
        model[1] = [0.01, *model[2, 1:3], sigma, sigma]
        yield f'stress_1pct_core_sigma_{sigma:g}', model


def catalog():
    rng = np.random.default_rng(2026112604)
    fixed = [[0, 0], [0.5, 0.5], [0.125, 0.75], [0.9375, 0.25],
             [1 - 2**-14, 2**-14]]
    groups = []
    for pos in [(7, 7), (0, 7), (15, 0)]:
        xy = np.vstack((fixed, rng.integers(0, 2**14, (32, 2)) / 2**14)) + pos
        groups.append(np.column_stack((xy, np.resize([1, 1e3, 1e6], len(xy)))))
    return np.concatenate(groups)


def reference(model, stars, quadrature=False):
    images = np.zeros((len(stars), 16, 16))
    nodes, weights = np.polynomial.legendre.leggauss(32)
    for w, dx, dy, sx, sy in model:
        def axis(position, shift, width):
            d = np.arange(17)[None, :] - position[:, None] - shift
            if quadrature:
                z = (d[:, :-1, None] + (nodes + 1) / 2) / width
                return (np.exp(-z**2 / 2) @ (weights / 2)) / (np.sqrt(2*np.pi)*width)
            return np.diff(ndtr(d / width), axis=1)
        px, py = axis(stars[:, 0], dx, sx), axis(stars[:, 1], dy, sy)
        images += w * py[:, :, None] * px[:, None, :]
    return images * stars[:, 2, None, None]


def save_csv(path, rows):
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('paper06_reference', type=Path)
    cli.add_argument('output', type=Path)
    args = cli.parse_args()
    sys.path.insert(0, str(args.paper06_reference.resolve()))
    from paper_benchmark import methods
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    psf = 'project_triple_gaussian'
    base = np.array(methods.gaussian_components(psf, 1.5))
    target, _ = widths(base)
    stars = catalog()
    rows, summaries, data = [], [], {}
    for name, model in variants(base):
        fwhm, center = widths(model)
        scale = target / fwhm
        model[:, 1:3] = (model[:, 1:3] - center) * scale
        model[:, 3:5] *= scale
        matched, mode = widths(model)
        assert np.max(abs(matched - target)) < 1e-8
        assert np.linalg.norm(mode) < 1e-8
        assert abs(model[:, 0].sum() - 1) < 1e-14
        ref = reference(model, stars)
        audit_indices = [0, 38, 78]
        diff = reference(model, stars[audit_indices], True) - ref[audit_indices]
        audit_peak = float((abs(diff).max(axis=(1,2)) / ref[audit_indices].max(axis=(1,2))).max())
        audit_flux = float((abs(diff.sum(axis=(1,2))) / ref[audit_indices].sum(axis=(1,2))).max())
        assert max(audit_peak, audit_flux) < 1e-12
        data[name] = dict(components=model.tolist(), fwhm_xy=matched.tolist(),
                          match_scale_xy=scale.tolist(), reference_audit=[audit_peak, audit_flux])
        with patch.object(methods, 'gaussian_components', return_value=model.tolist()):
            for method, dtype in [('taylor', torch.float32), ('taylor', torch.float64), ('erf', torch.float32)]:
                render = methods.prepare(method, psf, (16, 16), 'cpu', dtype, oversample=5, order=4)
                images = np.concatenate([render(torch.tensor(block, dtype=dtype)).numpy()
                                         for block in np.array_split(stars, 6)])
                delta = images.astype(float) - ref
                peak = abs(delta).max(axis=(1,2)) / ref.max(axis=(1,2))
                flux = abs(delta.sum(axis=(1,2))) / ref.sum(axis=(1,2))
                for i, (ep, ef) in enumerate(zip(peak, flux)):
                    rows.append(dict(model=name, method=method, dtype=str(dtype), case=i,
                                     x=stars[i,0], y=stars[i,1], flux=stars[i,2],
                                     peak_normalized_error=ep, fractional_flux_error=ef))
                summaries.append(dict(model=name, method=method, dtype=str(dtype), n=len(stars),
                                      max_peak=peak.max(), median_peak=np.median(peak), max_flux=flux.max(),
                                      failures=int(((peak > 1e-5) | (flux > 1e-5)).sum())))
    metadata = dict(seed=2026112604, shape_yx=[16, 16], target_fwhm_xy=target.tolist(),
                    components_columns=['flux_fraction', 'dx', 'dy', 'sigma_x', 'sigma_y'],
                    fwhm_tolerance_pix=1e-8, torch=torch.__version__, numpy=np.__version__, scipy=scipy.__version__,
                    methods_sha256=hashlib.sha256(Path(methods.__file__).read_bytes()).hexdigest(), models=data)
    (out / 'models.json').write_text(json.dumps(metadata, indent=2) + '\n')
    save_csv(out / 'summary.csv', summaries)
    save_csv(out / 'per_star.csv', rows)


if __name__ == '__main__':
    main()

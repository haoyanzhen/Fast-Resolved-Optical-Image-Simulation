"""Compare production kernels with the archived PSFs and independent reference images."""
import csv
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch

from frois.integrators import GaussianPSF, MoffatPSF, SampledPSF, prepare
from prepare import ROOT, prepare as stage

EVIDENCE = ROOT / 'v1.18/evidence'
CODE = EVIDENCE / 'accuracy-code'
sys.path.insert(0, str(CODE))
from paper_benchmark import accuracy, methods
from retest_pixel_accuracy import cases


def check(label, image, ref):
    diff = image.astype(np.float64) - ref
    peak = (abs(diff).max((1, 2)) / ref.max((1, 2))).max()
    flux = (abs(diff.sum((1, 2))) / ref.sum((1, 2))).max()
    print(label, len(image), 'peak', peak, 'flux', flux, flush=True)
    if not (peak <= 1e-5 and flux <= 1e-5):
        raise ValueError(label)


def holdout(device):
    with (EVIDENCE / 'accuracy-validated-settings.csv').open() as f:
        settings = list(csv.DictReader(f))
    for fixture in accuracy.FIXTURES:
        rows = [r for r in settings if r['fixture'] == fixture.name and r['backend'] == 'cpu'
                and r['result'] == 'pass' and r['stage'] != 'full']
        if not rows:
            continue
        name = 'paper11_accuracy.json'
        if fixture.psf == 'numeric':
            name = 'paper11_numeric_confirmation.json'
            x, y, z = methods.numeric_table(fixture.width)
            psf = SampledPSF(z, x[-1], y[-1])
        elif fixture.psf == 'moffat':
            psf = MoffatPSF(fixture.width)
        else:
            psf = GaussianPSF(methods.gaussian_components(fixture.psf, fixture.width))
        inputs = cases(fixture, json.loads((CODE / name).read_text()))['holdout']
        ref = accuracy.reference(inputs, fixture, 24)
        stars = torch.tensor(inputs, dtype=torch.float32, device=device)
        for row in rows:
            method = {'taylor': 'taylor_2d', 'taylor_separable': 'taylor_xy'}.get(row['method'], row['method'])
            if fixture.psf == 'numeric' and method == 'fft_2d':
                method = 'fft_sampled'
            render = prepare(method, psf, fixture.shape, device,
                             subdivisions=int(row['n_per_axis'] or 0) or None,
                             order=int(row['taylor_order'] or 2))
            result = torch.cat([render(batch) for batch in stars.split(1)])
            check((fixture.name, method), result.cpu().numpy(), ref)


def extended(device, path):
    stage('27', path)
    os.chdir(path)
    sys.path.insert(0, str(path))
    import common
    import spectral
    stars = torch.tensor(common.d, dtype=torch.float32, device=device)
    psf = GaussianPSF.from_fit(common.fit)
    for method in ('fft_xy', 'fft_2d'):
        op = prepare(method, psf, (16, 16), device, bandwidth=3, period=26)
        original = spectral.prepare(method, 'project_triple_gaussian', (16, 16),
                                    device, torch.float32, subdivisions=3, period=26)
        result = op(stars)
        torch.testing.assert_close(result, original(stars), rtol=0, atol=0)
        check(method, result.cpu().numpy(), common.reference)


if __name__ == '__main__':
    target = sys.argv[1] if len(sys.argv) > 1 else 'cpu'
    torch.set_num_threads(2)
    with torch.inference_mode(), TemporaryDirectory() as tmp:
        holdout(target)
        cwd = Path.cwd()
        try:
            extended(target, Path(tmp) / 'run')
        finally:
            os.chdir(cwd)

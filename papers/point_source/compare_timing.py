"""Paired steady-state wall times, including host copies. No archive is modified."""
import argparse
import json
import platform
from pathlib import Path
import statistics
import sys
import time

import numpy as np
import torch

from frois import GaussianPSF, prepare
from prepare import ROOT

sys.path.insert(0, str(ROOT / 'v2.1/evidence/entries/PAPER27'))
import spectral
from paper_benchmark import methods


@torch.inference_mode()
def main(device, batch):
    torch.set_num_threads(1)
    rng = np.random.default_rng(20261118)
    a = rng.random((batch, 3))
    stars = torch.from_numpy(np.column_stack((7.5+a[:, 0], 7.5+a[:, 1], 10**(2+3*a[:, 2]))).astype('float32'))
    fit = np.load(ROOT / 'v1.18/evidence/timing/main/psf_gaussian_fit.npy').reshape(-1, 5)
    psf = GaussianPSF.from_fit(fit)
    model = 'project_triple_gaussian'
    print(json.dumps(dict(torch=torch.__version__, python=platform.python_version(), batch=batch,
                          device=torch.cuda.get_device_name() if device == 'cuda' else 'cpu')))
    for name in ('fft_xy', 'fft_2d', 'erf'):
        kwargs = {} if name == 'erf' else dict(period=26, bandwidth=3)
        new = prepare(name, psf, (16, 16), device, **kwargs)
        if name == 'erf':
            old = methods.prepare(name, model, (16, 16), device, torch.float32)
        else:
            old = spectral.prepare(name, model, (16, 16), device, torch.float32,
                                   subdivisions=3, period=26)
        buffers = [torch.empty(batch, 16, 16) for _ in range(2)]

        def call(i):
            if i:
                return new(stars.to(device), out=buffers[1])
            return buffers[0].copy_(old(stars.to(device)))

        for i in (0, 1, 1, 0):
            call(i)
        torch.testing.assert_close(*buffers, rtol=0, atol=0)
        samples = [[], []]
        for r in range(5):
            for i in (r % 2, 1 - r % 2):
                times = []
                for _ in range(7):
                    start = time.perf_counter_ns()
                    call(i)
                    times.append((time.perf_counter_ns()-start)/1000/batch)
                samples[i].append(statistics.median(times))
        print(json.dumps(dict(method=name, archived_us=statistics.median(samples[0]),
                              integrated_us=statistics.median(samples[1]), samples_us=samples)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('device', choices=('cpu', 'cuda'))
    parser.add_argument('--batch', type=int, default=16384)
    args = parser.parse_args()
    if args.batch < 1:
        parser.error('batch must be positive')
    main(args.device, args.batch)

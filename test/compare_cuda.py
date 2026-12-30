"""Compare FROIS backends on one A100 with matched grids and host transfers."""
import json
import sys
from time import perf_counter_ns

import numpy as np
import torch

import frois
from check_cuda_accuracy import METHODS, load


def main():
    import pathlib
    fit = load(pathlib.Path(sys.argv[1]), "781607966b28298f7f5830747283395332fc074d71cee14bea767dc18e6c02c0")
    psf = frois.GaussianPSF.from_fit(fit.reshape(3, 5))
    torch.cuda.set_per_process_memory_fraction(38 * 2**30 / torch.cuda.mem_get_info()[1])
    print(json.dumps(dict(version=frois.__version__, torch=torch.__version__,
                          gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda)), flush=True)
    for method in METHODS:
        b = 256 if method == "midpoint_2d" else 16384
        u = np.random.default_rng(20261118).random((b, 3))
        h = torch.from_numpy(np.column_stack((7.5+u[:, 0], 7.5+u[:, 1], 10**(2+3*u[:, 2]))).astype("f"))
        inputs = (h, h.flip(0))
        x = torch.empty_like(h, device="cuda")
        dst = torch.zeros((b, 16, 16))
        ref = frois.prepare("erf", psf, (16, 16), dtype=torch.float64)(h.double())
        opts = {}
        if method.startswith("fft"):
            opts.update(period=40, bandwidth=3)
        elif method.startswith("midpoint"):
            opts.update(subdivisions=128)
        elif method.startswith("taylor"):
            opts.update(subdivisions=8, order=2)
        ops = {k: frois.prepare(method, psf, (16, 16), "cuda", backend=k, **opts)
               for k in ("torch", "cuda")}
        for trial in range(5):
            for k in (list(ops) if trial % 2 == 0 else reversed(ops)):
                op = ops[k]
                torch.cuda.reset_peak_memory_stats()
                for src in inputs:
                    op(x.copy_(src), dst)
                samples = []
                for i in range(7):
                    src = inputs[i % 2]
                    start = perf_counter_ns()
                    op(x.copy_(src), dst)
                    samples.append((perf_counter_ns() - start) / 1000 / b)
                diff = dst.double() - ref
                peak = (diff.abs().amax((1, 2))/ref.amax((1, 2))).max().item()
                flux = (diff.sum((1, 2)).abs()/ref.sum((1, 2))).max().item()
                print(json.dumps(dict(method=method, backend=k, batch=b, trial=trial, options=opts,
                                      us=samples, peak=peak, flux=flux,
                                      allocated=torch.cuda.max_memory_allocated())), flush=True)
                assert peak <= 1e-5 and flux <= 1e-5


if __name__ == "__main__":
    main()

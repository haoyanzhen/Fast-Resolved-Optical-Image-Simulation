"""Time FROIS backends with shared pageable and pinned CPU outputs on A100."""
import json
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np
import torch

import frois
from check_cuda_accuracy import METHODS, load


def options(method):
    if method.startswith("fft"):
        return dict(period=40, bandwidth=3)
    if method.startswith("midpoint"):
        return dict(subdivisions=128)
    if method.startswith("taylor"):
        return dict(subdivisions=8, order=2)
    return {}


def emit(**values):
    print(json.dumps(values, allow_nan=False), flush=True)


def main():
    fit = load(Path(sys.argv[1]), "781607966b28298f7f5830747283395332fc074d71cee14bea767dc18e6c02c0")
    psf = frois.GaussianPSF.from_fit(fit.reshape(3, 5))
    torch.cuda.set_per_process_memory_fraction(38 * 2**30 / torch.cuda.mem_get_info()[1])
    emit(version=frois.__version__, torch=torch.__version__, gpu=torch.cuda.get_device_name(),
         cuda=torch.version.cuda, seed=20261118, warmups=2, trials=7, samples=7)

    n = 16384
    u = np.random.default_rng(20261118).random((n, 3))
    h = torch.from_numpy(np.column_stack((7.5+u[:, 0], 7.5+u[:, 1], 10**(2+3*u[:, 2]))).astype("f"))
    x = torch.empty_like(h, device="cuda")
    outputs = {"pageable": torch.zeros((n, 16, 16)),
               "pinned": torch.zeros((n, 16, 16), pin_memory=True)}
    ref = frois.prepare("erf", psf, (16, 16), dtype=torch.float64)(h.double())
    ops = {(m, k): frois.prepare(m, psf, (16, 16), "cuda", backend=k, **options(m))
           for m in METHODS for k in ("torch", "cuda")}
    image = ops["erf", "cuda"](x.copy_(h))
    inputs = {b: (h[:b], h[:b].flip(0)) for b in (256, n)}

    def measure(method, backend, b, memory, trial):
        dst = outputs[memory][:b]
        op = ops.get((method, backend))
        buf = x[:b]
        torch.cuda.reset_peak_memory_stats()
        for src in inputs[b]:
            if op is None:
                dst.copy_(image[:b])
            else:
                op(buf.copy_(src), dst)
        samples = []
        for i in range(7):
            src = inputs[b][i % 2]
            start = perf_counter_ns()
            if op is None:
                dst.copy_(image[:b])
            else:
                op(buf.copy_(src), dst)
            samples.append((perf_counter_ns() - start) / 1000 / b)
        diff = dst.double() - ref[:b]
        peak = (diff.abs().amax((1, 2)) / ref[:b].amax((1, 2))).max().item()
        flux = (diff.sum((1, 2)).abs() / ref[:b].sum((1, 2))).max().item()
        emit(method=method, backend=backend, batch=b, memory=memory, trial=trial,
             options=options(method), us=samples, peak=peak, flux=flux,
             allocated=torch.cuda.max_memory_allocated())
        if max(peak, flux) > 1e-5:
            raise ValueError("Accuracy threshold exceeded")

    for trial in range(7):
        order = METHODS[trial:] + METHODS[:trial]
        for method in order:
            # Limit the dense PyTorch midpoint grid. Also run native at full size.
            b = 256 if method == "midpoint_2d" else n
            jobs = [("torch", b), ("cuda", b)]
            if b != n:
                jobs.append(("cuda", n))
            for backend, size in jobs[::(-1 if trial % 2 else 1)]:
                for memory in list(outputs)[::(-1 if (trial + METHODS.index(method)) % 2 else 1)]:
                    measure(method, backend, size, memory, trial)
        for size in (256, n):
            for memory in outputs:
                measure("copy", "d2h", size, memory, trial)


if __name__ == "__main__":
    main()

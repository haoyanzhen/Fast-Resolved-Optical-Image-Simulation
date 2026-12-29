"""Peak allocator use or process RSS at a selected fastest measured PAPER10 batch."""
import argparse
import importlib.metadata
import json
import os
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import platform
import resource
from time import perf_counter_ns

import numpy as np

PSF = "project_triple_gaussian"
SHAPE = (16, 16)
CPU = {
    "fft_2d": 1, "fft_xy": 128, "midpoint_2d": 1, "midpoint_xy": 32,
    "taylor": 128, "taylor_separable": 1000, "erf": 5000,
    "galsim_fft": 128, "galsim_real": 128, "jax": 1,
}
GPU = {
    "fft_2d": 32, "fft_xy": 1100, "midpoint_2d": 128, "midpoint_xy": 2500,
    "taylor": 5000, "taylor_separable": 5000, "erf": 5000, "jax": 5000,
}
FIT_HASH = "781607966b28298f7f5830747283395332fc074d71cee14bea767dc18e6c02c0"


def now():
    return datetime.now(timezone.utc).isoformat()


def rss():
    return int(next(line.split()[1] for line in Path("/proc/self/status").read_text().splitlines()
                    if line.startswith("VmRSS:"))) * 1024


def peak_rss():
    # Linux getrusage reports kilobytes.
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


def stats_ints(mapping):
    return {key: int(value) for key, value in (mapping or {}).items()}


def result_torch(method, device, batch):
    import torch
    from paper_benchmark import accuracy, methods, performance
    import kernels

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    n = 128 if method in kernels.METHODS else 5 if method.startswith("taylor") else None
    gpu = device == "cuda"
    target = torch.device("cuda:0" if gpu else "cpu")
    if gpu:
        free, total = torch.cuda.mem_get_info(target)
        assert free > 10 * 2**30, "Insufficient free GPU memory for this diagnostic"
        torch.cuda.set_per_process_memory_fraction(min(40 * 2**30, int(.8 * free)) / total, target)
    if method.startswith("galsim"):
        import galsim
        implementation = galsim.__version__
    else:
        implementation = str(torch.__version__)
    baseline_rss, baseline_peak_rss = rss(), peak_rss()
    host = performance.inputs_for(SHAPE, batch, torch.float32)
    alternate = host.flip(0)
    prepare = kernels.prepare(method, PSF, SHAPE, target, torch.float32, n) if method in kernels.METHODS else (
        methods.prepare(method, PSF, SHAPE, target, torch.float32, oversample=n, order=4 if n == 5 else 2)
    )
    output = torch.zeros((batch, *SHAPE), dtype=torch.float32) if gpu else None

    def wall(source):
        return output.copy_(prepare(source.to(target))) if gpu else prepare(source)

    if gpu:
        torch.cuda.synchronize(target)
        baseline_alloc = torch.cuda.memory_allocated(target)
        baseline_reserved = torch.cuda.memory_reserved(target)
        torch.cuda.reset_peak_memory_stats(target)
    with torch.inference_mode():
        for i in range(2):
            wall((alternate, host)[i])
        samples = []
        final = None
        for i in range(3):
            started = perf_counter_ns()
            final = wall((host, alternate)[i % 2])
            if gpu:
                torch.cuda.synchronize(target)
            samples.append((perf_counter_ns() - started) / 1e6)
            assert tuple(final.shape) == (batch, *SHAPE)
            if i != 2:
                del final
        peak = peak_rss()
        gpu_stats = dict(peak_allocated_bytes=torch.cuda.max_memory_allocated(target),
                         peak_reserved_bytes=torch.cuda.max_memory_reserved(target),
                         prepared_allocated_bytes=baseline_alloc,
                         prepared_reserved_bytes=baseline_reserved) if gpu else {}
        ids = sorted({0, len(host) // 2, len(host) - 1})
        expected = methods.prepare("erf", PSF, SHAPE, "cpu", torch.float64)
        errors = accuracy.error_metrics(final[ids].numpy(), expected(host[ids].double()).numpy())
        assert accuracy.screen(errors)["all_pass"], errors
    return dict(oversample=n, taylor_order=4 if n == 5 else None, wall_ms=samples,
                versions={method if method.startswith("galsim") else "torch": implementation},
                baseline_rss_bytes=baseline_rss, baseline_peak_rss_bytes=baseline_peak_rss, peak_rss_bytes=peak,
                error_peak=float(errors[:, 1].max()), error_flux=float(errors[:, 3].max()), **gpu_stats)


def result_jax(device, batch):
    if device == "cuda":
        import jax_paper05 as prior
    else:
        import jax_paper10 as prior
    gpu = device == "cuda"
    target = prior.gpu
    baseline_rss, baseline_peak_rss = rss(), peak_rss()
    runtime_memory = stats_ints(target.memory_stats()) if gpu else {}
    stars = prior.stars(*SHAPE, batch, np.float32)
    alternate = stars[::-1].copy()
    model, fft_n = prior.build(*SHAPE, np.float32, 2)
    model = model.lower(prior.jax.ShapeDtypeStruct(stars.shape, stars.dtype)).compile()
    mem = model.memory_analysis()
    keys = ("temp_size_in_bytes", "output_size_in_bytes", "argument_size_in_bytes")
    compiled = {key: int(getattr(mem, key)) for key in keys}
    assert sum(compiled.values()) < 4 * 2**30
    prepared_memory = stats_ints(target.memory_stats()) if gpu else {}

    def wall(source):
        return np.asarray(model(prior.jax.device_put(source, target)))

    for i in range(2):
        wall((alternate, stars)[i])
    samples = []
    final = None
    for i in range(3):
        started = perf_counter_ns()
        final = wall((stars, alternate)[i % 2])
        samples.append((perf_counter_ns() - started) / 1e6)
        assert final.shape == (batch, *SHAPE)
        if i != 2:
            del final
    peak = peak_rss()
    final_memory = stats_ints(target.memory_stats()) if gpu else {}
    ids = sorted({0, len(stars) // 2, len(stars) - 1})
    errors = prior.accuracy(final[ids], stars[ids], *SHAPE)
    assert max(errors) <= 1e-5, errors
    versions = {name: importlib.metadata.version(name) for name in ("jax", "jaxlib", "jax-galsim", "galsim")}
    return dict(oversample=2, fft_size=fft_n, wall_ms=samples, versions=versions, baseline_rss_bytes=baseline_rss,
                baseline_peak_rss_bytes=baseline_peak_rss, peak_rss_bytes=peak, compiled_bytes=compiled,
                allocator_runtime=runtime_memory, allocator_prepared=prepared_memory, allocator_final=final_memory,
                error_peak=float(errors[0]), error_flux=float(errors[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device", choices=("cpu", "cuda"))
    parser.add_argument("method")
    parser.add_argument("output", type=Path)
    parser.add_argument("--batch", type=int, required=True)
    args = parser.parse_args()
    assert platform.system() == "Linux"
    assert sha256(Path("psf_gaussian_fit.npy").read_bytes()).hexdigest() == FIT_HASH
    assert len(os.sched_getaffinity(0)) == 1
    batch = args.batch
    started = now()
    measure = result_jax(args.device, batch) if args.method == "jax" else (
        result_torch(args.method, args.device, batch)
    )
    row = dict(method=args.method, device=args.device, batch=batch, dtype="float32", shape=SHAPE, seed=20261118,
               started=started, ended=now(), host=platform.node(), affinity=list(os.sched_getaffinity(0)),
               fit_sha256=FIT_HASH, script_sha256=sha256(Path(__file__).read_bytes()).hexdigest(), **measure)
    args.output.write_text(json.dumps(row, indent=2, allow_nan=False) + "\n")
    print(args.device, args.method, batch, "ok", flush=True)


if __name__ == "__main__":
    main()

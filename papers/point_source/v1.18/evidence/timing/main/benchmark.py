"""PAPER17 extension of PAPER10 using the PAPER08 matched-accuracy star list."""
import argparse
import contextlib
import ctypes
from hashlib import sha256
import importlib.metadata
import json
import os
import resource
from pathlib import Path
from platform import node
from time import perf_counter_ns

import numpy as np

FIT = "project_triple_gaussian"
SHAPE = (16, 16)
SEED = 20261118
N_WARMUP = 2
N_SAMPLES = 7
GIB = 2**30
FITHASH = "781607966b28298f7f5830747283395332fc074d71cee14bea767dc18e6c02c0"
TORCH_METHODS = ("fft_2d", "fft_xy", "midpoint_2d", "midpoint_xy", "taylor", "taylor_separable", "erf")


def settings(mode, method):
    if method == "jax":
        return (1 if mode == "fixed" else 2), None
    if method.startswith("taylor"):
        return 5, (2 if mode == "fixed" else 4)
    if method == "erf":
        return None, None
    return (128 if mode == "matched" else 64 if method.endswith("_xy") else 32), None


FFT_BATCHES = (1, 8, 32, 128, 512, 1000, 2500, 5000, 8192, 10000, 16384)
FFT_METHODS = ("fft_2d", "fft_xy")
CUDA_EXTRA = {
    "midpoint_2d": (1, 8),
    "midpoint_xy": (1, 512, 16384),
    "taylor": (1, 512, 16384),
    "taylor_separable": (1, 512, 2500, 16384),
    "erf": (1, 512, 2500, 16384),
}


def planned(backend, engine, subset, cell):
    if engine != "torch":
        raise ValueError("PAPER17 measures the proposed PyTorch operators.")
    if cell:
        method, batch = cell.split(":", 1)
        batches = {method: (int(batch),)}
    elif subset == "fft":
        batches = dict.fromkeys(FFT_METHODS, FFT_BATCHES)
    elif subset == "extra" and backend == "cuda":
        batches = CUDA_EXTRA
    else:
        raise ValueError("The control extension is CUDA-only.")
    for method, sizes in batches.items():
        n, order = settings("matched", method)
        for batch in sizes:
            yield {"backend": backend, "mode": "matched", "method": method, "batch": batch,
                   "oversample": None if method in FFT_METHODS else n,
                   "taylor_order": order, "dtype": "float32"}


def guard(row):
    b, n = row["batch"], row["oversample"]
    item = np.dtype(row["dtype"]).itemsize
    if row["method"] == "midpoint_2d":
        budget = 40 * GIB if row["backend"] == "cuda" else 8 * GIB
        if b * 256 * n*n * item * 8 > budget:
            return f"estimated working set exceeds {budget // GIB} GiB benchmark budget"
    if row["backend"] == "cpu" and row["method"] == "jax" and b > 1000:
        return "Xeon baseline benchmark caps serial work at 1000 sources per batch"
    return None


def timed(render):
    start = perf_counter_ns()
    result = render()
    return result, (perf_counter_ns() - start) / 1_000_000


class Nvtx:
    def __init__(self, enabled):
        self.lib = ctypes.CDLL("./libpaper10nvtx.so") if enabled else None
        if self.lib:
            self.lib.paper_range_push.argtypes = [ctypes.c_char_p]
            self.lib.paper_range_push.restype = ctypes.c_int
            self.lib.paper_range_pop.restype = ctypes.c_int

    @contextlib.contextmanager
    def range(self, name):
        if self.lib:
            self.lib.paper_range_push(name.encode("ascii"))
        try:
            yield
        finally:
            if self.lib:
                self.lib.paper_range_pop()


def setup_torch(device):
    import torch
    import kernels
    from paper_benchmark import accuracy, methods, performance

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cuda = device == "cuda"
    target = torch.device("cuda:0" if cuda else "cpu")
    if cuda:
        free, total = torch.cuda.mem_get_info(target)
        torch.cuda.set_per_process_memory_fraction(min(60 * GIB, int(.8 * free)) / total, target)
    return torch, kernels, accuracy, methods, performance, target


def setup_jax(device):
    import jax
    import jax_galsim

    jax.config.update("jax_enable_x64", True)
    target = jax.devices("gpu" if device == "cuda" else "cpu")[0]
    return jax, jax_galsim, target


def measure(row, ctx, nvtx, nvtx_enabled):
    device, method, b = row["backend"], row["method"], row["batch"]
    n, order = row["oversample"], row["taylor_order"]
    cuda = device == "cuda"
    label = f"paper17:{row['mode']}:{method}:{b}"
    if method == "jax":
        jax, gs, target = ctx
        import jax_paper10 as jprior

        dtype = np.dtype(row["dtype"]).type
        hosts = jprior.stars(*SHAPE, b, dtype)
        alternate = hosts[::-1].copy()
        model, _ = jprior.build(*SHAPE, dtype, n)
        start = perf_counter_ns()
        model = model.lower(jax.ShapeDtypeStruct(hosts.shape, hosts.dtype)).compile()
        compile_ms = (perf_counter_ns() - start) / 1e6
        mem = model.memory_analysis()
        memory = sum(int(getattr(mem, key)) for key in ("temp_size_in_bytes", "output_size_in_bytes", "argument_size_in_bytes"))
        if memory > (38 if cuda else 8) * GIB:
            return {"status": "skipped", "reason": "compiled memory estimate exceeds configured budget"}
        resident = jax.device_put(hosts, target).block_until_ready()

        def wall(source):
            return np.asarray(model(jax.device_put(source, target)))

        def device_only():
            return model(resident).block_until_ready()

        ids = sorted({0, b//2, b-1})
        result = wall(hosts)
        err = jprior.accuracy(result[ids], hosts[ids], *SHAPE)
        del result
        if row["mode"] == "matched":
            assert max(err) <= 1e-5, (row, err)
        payload = {"peak_error": err[0], "flux_error": err[1],
                   "compiled_bytes": memory, "compile_ms": compile_ms}
    else:
        torch, kernels, accuracy, methods, performance, target = ctx
        dtype = getattr(torch, row["dtype"])
        hosts = performance.inputs_for(SHAPE, b, dtype)
        alternate = hosts.flip(0)
        if method in FFT_METHODS:
            import spectral
            model = spectral.prepare(method, FIT, SHAPE, target, dtype)
        elif method in kernels.METHODS:
            model = kernels.prepare(method, FIT, SHAPE, target, dtype, n)
        else:
            model = methods.prepare(method, FIT, SHAPE, target, dtype, oversample=n, order=order or 2)
        resident = hosts.to(target) if nvtx_enabled else None
        output = torch.zeros((b, *SHAPE), dtype=dtype) if cuda else None

        def wall(source):
            return output.copy_(model(source.to(target))) if cuda else model(source)

        def device_only():
            result = model(resident)
            torch.cuda.synchronize(target)
            return result

        ids = sorted({0, b//2, b-1})
        observed = wall(hosts)[ids].numpy()
        direct = methods.prepare("erf", FIT, SHAPE, "cpu", torch.float64)(hosts[ids].double()).numpy()
        errors = accuracy.error_metrics(observed, direct)
        if row["mode"] == "matched":
            assert accuracy.screen(errors)["all_pass"], (row, errors)
        payload = {"peak_error": float(errors[:, 1].max()), "flux_error": float(errors[:, 3].max())}
        if method in FFT_METHODS:
            payload["grid"] = list(model.grid)
    if cuda:
        ctx[0].cuda.reset_peak_memory_stats(target)
    for i in range(N_WARMUP):
        wall((hosts, alternate)[i % 2])
        if cuda and nvtx_enabled:
            device_only()
    wall_ms = [timed(lambda: wall((hosts, alternate)[i % 2]))[1] for i in range(N_SAMPLES)]
    if cuda:
        payload["peak_allocated_bytes"] = ctx[0].cuda.max_memory_allocated(target)
        payload["peak_reserved_bytes"] = ctx[0].cuda.max_memory_reserved(target)
    else:
        payload["peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    if cuda and nvtx_enabled:
        for i in range(N_SAMPLES):
            with nvtx.range(f"{label}:{i}"):
                device_only()
    return dict(status="ok", wall_ms=wall_ms, **payload)


def save(path, payload):
    draft = path.with_suffix(".tmp")
    draft.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    draft.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("cpu", "cuda"))
    parser.add_argument("engine", choices=("torch", "jax"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--nvtx", action="store_true")
    parser.add_argument("--subset", choices=("fft", "extra"), default="fft")
    parser.add_argument("--cell", help="Rerun one method:batch in a fresh process.")
    args = parser.parse_args()
    assert sha256(Path("psf_gaussian_fit.npy").read_bytes()).hexdigest() == FITHASH
    cuda = args.backend == "cuda"
    nvtx = Nvtx(args.nvtx)
    context = (setup_torch if args.engine == "torch" else setup_jax)(args.backend)
    engine_version = context[0].__version__
    report = dict(backend=args.backend, engine=args.engine, engine_version=engine_version, host=node(),
                  affinity=sorted(os.sched_getaffinity(0)), seed=SEED, fit_sha256=FITHASH, shape=SHAPE,
                  warmups=N_WARMUP, samples=N_SAMPLES, nvtx=args.nvtx, rows=[])
    if args.engine == "jax":
        report["jax_galsim"] = importlib.metadata.version("jax-galsim")
    context_manager = context[0].inference_mode() if args.engine == "torch" else contextlib.nullcontext()
    with context_manager:
        for row in planned(args.backend, args.engine, args.subset, args.cell):
            reason = guard(row)
            if reason:
                row.update(status="skipped", reason=reason)
            else:
                try:
                    row.update(measure(row, context, nvtx, args.nvtx))
                except (RuntimeError, MemoryError) as exc:
                    if not any(s in str(exc).lower() for s in ("out of memory", "resource_exhausted", "cannot allocate memory")):
                        raise
                    row.update(status="oom", reason=str(exc))
                finally:
                    if args.engine == "jax":
                        context[0].clear_caches()
                    elif cuda:
                        context[0].cuda.empty_cache()
            report["rows"].append(row)
            print(row["backend"], row["mode"], row["method"], row["batch"], row["status"], flush=True)
            save(args.output, report)
    report["status"] = "ok"
    save(args.output, report)


if __name__ == "__main__":
    main()

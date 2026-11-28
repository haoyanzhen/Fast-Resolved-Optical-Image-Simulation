"""Time the fitted project three-Gaussian PSF on CPU and A100."""
import argparse
from hashlib import sha256
from pathlib import Path
import time

import numpy as np
import torch

from .methods import METHODS, PROJECT_FIT, PROJECT_FIT_SHA256, prepare
from .performance import (
    collect_environment, cuda_memory, inputs_for, measure_latency, memory_estimate,
    skip_for_budget, write_json,
)

PSF = "project_triple_gaussian"
SHAPE = (16, 16)
OPERATORS = ("taylor", "fft", "taylor_separable", "fft_separable", "erf")
STRICT = {"taylor": (5, 4), "taylor_separable": (5, 4),
          "fft": (128, 2), "fft_separable": (128, 2)}
SHAPES = ((16, 32), (32, 16), (32, 32), (32, 64), (64, 64), (128, 128))
LARGE_ERF = (50000, 100000, 150000, 200000, 300000, 400000, 600000, 1000000)


def plans(mode, device):
    if mode == "fixed":
        batches = (1, 8, 32, 128, 512, 1000, 2500, 5000, 10000, 20000)
        for b in batches if device.type == "cuda" else batches[:-2]:
            yield "batch", "float64", SHAPE, b, OPERATORS if device.type == "cuda" else METHODS
        for shape in SHAPES:
            for batch in ((32, 1000) if device.type == "cuda" else (1, 32)):
                yield "shape", "float64", shape, batch, OPERATORS if device.type == "cuda" else METHODS
    elif mode == "matched":
        for b in (1, 32, 128, 512, 1000, 2500, 5000):
            yield "batch", "float32", SHAPE, b, (
                OPERATORS if device.type == "cuda" else (*OPERATORS, "galsim_fft", "galsim_real"))
    elif mode in ("erf_scale", "production"):
        for precision in ("float32", "float64"):
            for b in (128, 512, 1000, 5000, 20000, *LARGE_ERF):
                yield "batch", precision, SHAPE, b, ("erf",)
        if mode == "production":
            for b in (128, 1000, 5000):
                yield "batch", "float64", SHAPE, b, ("taylor", "fft")


def build_production(method, shape, device, dtype, raw_fit):
    from frois._utils import Stamp
    from frois.object import StarList
    from frois.optics import TelescopeOptics

    optic = TelescopeOptics(device=str(device))
    fit = torch.as_tensor(raw_fit.copy(), dtype=dtype, device=device)
    scale = (2 * torch.pi * fit[:, 0] * fit[:, 3] * fit[:, 4]).sum()
    fit[:, 0] /= scale
    optic.goptsT = fit.flatten()
    stamp = Stamp(torch.zeros(shape, dtype=dtype, device=device))

    def render(stars):
        rows = torch.cat((stars[:, :2], torch.zeros_like(stars[:, 2:3])), dim=1)
        image = optic.pixel_integrator_trible(StarList(rows), stamp, method=method,
                                             withmag=False, output_value=True)
        return image * stars[:, 2, None, None]

    return render


def accuracy(core, truth, data, device):
    residuals = []
    flux_errors = []
    for sample in data.split(4):
        sample = sample.to(device)
        output = core(sample).double()
        expected = truth(sample.double())
        if output.shape != expected.shape or not torch.isfinite(output).all():
            raise RuntimeError("invalid output in timing accuracy check")
        delta = output - expected
        residuals.extend((delta.abs().amax((-2, -1)) / expected.amax((-2, -1))).tolist())
        flux_errors.extend((delta.sum((-2, -1)).abs() / expected.sum((-2, -1))).tolist())
    result = {"samples": len(data), "max_peak_relative": max(residuals),
              "max_stamp_flux_relative": max(flux_errors)}
    result["passes_dual_1e-5"] = max(max(residuals), max(flux_errors)) <= 1e-5
    return result


def run_case(row, args, device, raw_fit, sample):
    method = row["method"]
    dtype = getattr(torch, row["dtype"])
    shape = row["shape"]
    oversample, order = STRICT.get(method, (None, 2)) if args.mode == "matched" else (None, 2)
    row["settings"] = {"oversample": oversample, "taylor_order": order}
    row["estimated_temp_guard_bytes"] = memory_estimate(row)
    if method == "fft" and oversample == 128:
        row["estimated_temp_guard_bytes"] *= 16
    reason = skip_for_budget(row, args, device)
    if row["estimated_temp_guard_bytes"] > args.memory_budget_bytes:
        reason = "estimated temporary arrays exceed run memory guard"
    if reason:
        row.update(status="skipped", reason=reason)
        return
    start = time.perf_counter()
    if args.mode == "production":
        core = build_production(method, shape, device, dtype, raw_fit)
    else:
        core = prepare(method, PSF, shape, device, dtype, oversample=oversample, order=order)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    row["one_time_prepare_host_ms"] = (time.perf_counter() - start) * 1000
    truth = prepare("erf", PSF, shape, device, torch.float64)
    row["accuracy"] = accuracy(core, truth, sample[: min(len(sample), 16 if args.mode == "matched" else 3)], device)
    if args.mode == "matched" and not row["accuracy"]["passes_dual_1e-5"]:
        row.update(status="skipped", reason="actual timing input spot check did not pass both precision thresholds")
        return
    warmup = min(args.warmup, 2) if row["batch"] >= 50000 or method in ("galsim_fft", "galsim_real", "scipy") else args.warmup
    reps = min(args.repetitions, 5) if row["batch"] >= 50000 else args.repetitions
    row["warmup_per_timer"] = warmup
    row.update(measure_latency(core, sample, device, warmup, reps, args.seconds_budget))
    if device.type == "cuda":
        row["cuda_memory_wall"] = cuda_memory(core, sample, device, wall=True)
    row["status"] = "ok"


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("fixed", "matched", "erf_scale", "production"), required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--memory-budget-gib", type=float)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repetitions", type=int, default=9)
    parser.add_argument("--seconds-budget", type=float, default=5)
    args = parser.parse_args()
    device = torch.device("cuda:0" if args.device == "cuda" else "cpu")
    if args.mode in ("erf_scale", "production") and device.type != "cuda":
        parser.error("extended profiles use CUDA")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    args.galsim_real_pixel_budget = 65536
    args.galsim_fft_pixel_budget = 4194304
    args.scipy_pixel_budget = 512
    if device.type == "cuda":
        cap = min(48.0, 0.70 * torch.cuda.mem_get_info(device)[0] / 2**30)
    else:
        cap = 4.5
    args.memory_budget_bytes = int((args.memory_budget_gib or cap) * 2**30)
    # 核对三高斯拟合文件的哈希和参数
    raw_hash = sha256(args.fit.read_bytes()).hexdigest()
    raw_fit = np.load(args.fit, allow_pickle=False).reshape(3, 5)
    if raw_hash != PROJECT_FIT_SHA256 or not np.array_equal(raw_fit, np.array(PROJECT_FIT)):
        raise ValueError("PSF is not the recorded native project fit")
    args.output.mkdir(parents=True, exist_ok=False)
    output_path = args.output / "performance.json"
    payload = {
        "mode": args.mode, "psf": PSF, "source_fit_sha256": raw_hash,
        "input": "shared seeded total-flux star list; fits' native sigma, offsets and relative weights",
        "environment": collect_environment(device, args), "rows": [],
    }
    for group, precision, shape, batch, methods in plans(args.mode, device):
        dtype = getattr(torch, precision)
        if args.mode == "production":
            torch.set_default_dtype(dtype)
            torch.set_default_device(device)
        sample = inputs_for(shape, batch, dtype)
        for method in methods:
            row = {"method": method, "batch": batch, "shape": shape, "dtype": precision,
                   "psf": PSF, "serial": False, "groups": [group]}
            try:
                run_case(row, args, device, raw_fit, sample)
            except (RuntimeError, ImportError, ValueError, MemoryError) as error:
                row.update(status="oom" if isinstance(error, torch.OutOfMemoryError) else "error",
                           reason=str(error))
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            payload["rows"].append(row)
            write_json(output_path, payload)
            print(args.mode, args.device, method, shape, batch, precision, row["status"], flush=True)
    if not any(row["status"] == "ok" for row in payload["rows"]):
        raise SystemExit("No successful timing rows")


if __name__ == "__main__":
    main()

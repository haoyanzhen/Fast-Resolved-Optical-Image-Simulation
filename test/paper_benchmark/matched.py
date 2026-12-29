"""Screen operating points at a common accuracy, then time passing configurations."""
import argparse
import json
import math
import statistics
import time
from pathlib import Path

import numpy as np
import torch

from .methods import prepare

SHAPE = (16, 16)
LIMIT = 1e-5
SCREEN_SEED = 283168
CONFIRM_SEED = 192839
SPECS = {
    "erf": [(None, 2)],
    "taylor": [(5, 2), (5, 4), (10, 2), (10, 4), (20, 2)],
    "taylor_separable": [(5, 2), (5, 4), (10, 2), (10, 4), (20, 2)],
    "fft": [(32, 2), (64, 2), (96, 2), (128, 2)],
    "fft_separable": [(32, 2), (64, 2), (96, 2), (128, 2)],
    "galsim_fft": [(None, 2)],
    "galsim_real": [(None, 2)],
}
EXTERNAL = ("galsim_fft", "galsim_real")


def stars_grid(n, seed, random_count):
    phase = np.arange(n) / n
    xx, yy = np.meshgrid(phase, phase)
    phases = np.concatenate((np.column_stack((xx.ravel(), yy.ravel())),
                             np.random.default_rng(seed).random((random_count, 2))))
    flux = np.geomspace(1, 1e5, len(phases))
    return np.column_stack((phases + 8, flux))


def metrics(render, rows, reference, chunk_size):
    out = torch.cat([render(chunk).to(device="cpu", dtype=torch.float64)
                     for chunk in rows.split(chunk_size)])
    delta = (out - reference).abs().amax(dim=(-2, -1)) / reference.amax(dim=(-2, -1))
    flux_error = (out.sum((-2, -1)) - reference.sum((-2, -1))).abs()
    flux_error /= reference.sum((-2, -1))
    peak, flux = float(delta.max()), float(flux_error.max())
    passed = math.isfinite(peak) and math.isfinite(flux) and max(peak, flux) <= LIMIT
    return {
        "maximum_peak_normalized": peak if math.isfinite(peak) else None,
        "maximum_relative_stamp_flux": flux if math.isfinite(flux) else None,
        "pass": passed,
    }


def elapsed(render, rows, device):
    def synchronize():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    for _ in range(5):
        render(rows)
    synchronize()
    samples = []
    for _ in range(15):
        start = time.perf_counter_ns()
        render(rows)
        synchronize()
        samples.append((time.perf_counter_ns() - start) / 1e6)
    return samples


@torch.inference_mode()
def run(args):
    torch.set_num_threads(1)
    main_device = torch.device(args.device)
    cpu = torch.device("cpu")
    dtype = getattr(torch, args.dtype)
    sample_bytes = torch.finfo(dtype).bits // 8
    generation = 2 if args.fixed_fft_oversample is not None else int(args.refined_fft)
    screen_side, confirm_side = [(7, 13), (11, 17), (19, 23)][generation]
    screen_seed = SCREEN_SEED + generation
    confirm_seed = CONFIRM_SEED + generation
    screen_np = stars_grid(screen_side, screen_seed, 16)
    confirm_np = stars_grid(confirm_side, confirm_seed, 64)
    # 唯一共用的网格点 (0,0) 恰好是像素角点，随机样本独立抽取
    confirm_np = confirm_np[1:]
    results = {
        "schema": 1, "stamp_yx": SHAPE, "dtype": args.dtype, "device": str(main_device),
        "gpu": torch.cuda.get_device_name(main_device) if main_device.type == "cuda" else None,
        "max_error_threshold_each": LIMIT,
        "truth": "float64 integrated Gaussian pixels via normal CDF/erf; independent quadrature in accuracy suite",
        "selection": "first configured point passing screen, selection frozen before holdout; no retune on holdout",
        "peak_metric": "max |error| divided by max reference pixel in each stamp",
        "flux_metric": "absolute error in stamp sum divided by reference stamp sum",
        "screen": {"phase_grid_side": screen_side, "iid_uniform": 16, "seed": screen_seed},
        "holdout": {"phase_grid_side": confirm_side, "removed_shared_corner": True,
                    "iid_uniform": 64, "seed": confirm_seed},
        "refined_fft": args.refined_fft,
        "fixed_fft_oversample": args.fixed_fft_oversample,
        "fft_refinement_memory_guard": "17 temporary real arrays; max 40 GiB or 55% of free CUDA memory"
        if args.refined_fft else None,
        "timing": "synchronized resident wall time, 5 warmups, 15 measurements, 1 CPU thread",
        "records": [],
    }
    for psf in args.psfs:
        truth = prepare("erf", psf, SHAPE, cpu, torch.float64)
        screen_ref = truth(torch.as_tensor(screen_np))
        confirm_ref = truth(torch.as_tensor(confirm_np))
        for method in args.methods:
            device = cpu if method in EXTERNAL else main_device
            screen = torch.as_tensor(screen_np, dtype=dtype, device=device)
            confirm = torch.as_tensor(confirm_np, dtype=dtype, device=device)
            entry = {"psf": psf, "method": method, "device": str(device), "screen": [],
                     "selected": None}
            chunk_size = (2 if device.type == "cpu" else 8) if method == "fft" else 32
            settings = SPECS[method]
            if args.refined_fft and method in ("fft", "fft_separable"):
                settings = settings + [(160, 2), (192, 2)]
            if args.fixed_fft_oversample is not None:
                settings = [(args.fixed_fft_oversample, 2)]
            for oversample, order in settings:
                row = {"oversample": oversample, "order": order}
                entry["screen"].append(row)
                try:
                    render = prepare(method, psf, SHAPE, device, dtype,
                                     oversample=oversample, order=order)
                    row.update(metrics(render, screen, screen_ref, chunk_size))
                except (ImportError, NotImplementedError, ValueError, RuntimeError) as error:
                    row.update({"pass": False, "error": f"{type(error).__name__}: {error}"})
                    continue
                if row["pass"]:
                    row = dict(row)
                    row["holdout"] = metrics(render, confirm, confirm_ref, chunk_size)
                    entry["selected"] = row
                    if row["holdout"]["pass"]:
                        row["timings"] = []
                        for size in args.batches:
                            # 按尺寸限制完整二维 FFT 的测试点，筛选时不使用其结果
                            fft_work = size * SHAPE[0] * SHAPE[1] * (oversample or 32)**2
                            if method == "fft":
                                if args.refined_fft and device.type == "cuda":
                                    free, _ = torch.cuda.mem_get_info(device)
                                    guard_bytes = min(40 * 2**30, int(0.55 * free))
                                    estimate = fft_work * sample_bytes * 17
                                    over_budget = estimate > guard_bytes
                                else:
                                    guard = 96_000_000 if device.type == "cuda" else 24_000_000
                                    over_budget = fft_work > guard
                                if over_budget:
                                    row["timings"].append({"batch": size, "status": "skipped_memory_budget"})
                                    continue
                            try:
                                samples = elapsed(render, confirm[:size], device)
                            except torch.OutOfMemoryError as error:
                                row["timings"].append({"batch": size, "status": "oom", "reason": str(error)})
                                if device.type == "cuda":
                                    torch.cuda.empty_cache()
                            else:
                                row["timings"].append({"batch": size, "status": "ok", "raw_ms": samples,
                                                       "median_ms_per_star": statistics.median(samples) / size})
                    break
            results["records"].append(entry)
            print(psf, method, "selected" if entry["selected"] else "no pass", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "matched.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    parser.add_argument("--psfs", nargs="+", default=("gaussian", "triple_gaussian"))
    parser.add_argument("--methods", nargs="+", choices=SPECS, default=list(SPECS))
    parser.add_argument("--batches", nargs="+", type=int, default=[1, 32, 128])
    parser.add_argument("--refined-fft", action="store_true",
                        help="Use independent phase sets and extend the FFT sampling grid.")
    parser.add_argument("--fixed-fft-oversample", type=int,
                        help="Test a fixed FFT grid on a new pair of independent phase sets.")
    args = parser.parse_args()
    if args.fixed_fft_oversample is not None and (
        args.fixed_fft_oversample < 1 or any(method not in ("fft", "fft_separable") for method in args.methods)
    ):
        parser.error("--fixed-fft-oversample requires a positive grid and FFT methods only")
    if min(args.batches) < 1 or max(args.batches) > 232:
        parser.error("batch sizes must use between 1 and 232 holdout stars")
    run(args)


if __name__ == "__main__":
    main()

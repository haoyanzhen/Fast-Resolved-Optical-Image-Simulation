"""Benchmark phase-template caching against the same direct erf integrator."""
import argparse
import csv
import json
import math
import statistics
import time
from pathlib import Path

import numpy as np
import torch

from methods import prepare

SHAPE = (16, 16)
SEED = 20261118


def make_table(render, grid, device, dtype):
    phases = (torch.arange(grid, device=device, dtype=dtype) + 0.5) / grid
    y, x = torch.meshgrid(phases, phases, indexing="ij")
    pos = torch.stack((x.flatten() + SHAPE[1] // 2, y.flatten() + SHAPE[0] // 2,
                       torch.ones_like(x.flatten())), dim=1)
    bank = torch.empty((grid * grid, *SHAPE), device=device, dtype=dtype)
    for start in range(0, len(pos), 1024):
        stop = min(start + 1024, len(pos))
        bank[start:stop] = render(pos[start:stop])
    return bank


def query(bank, grid, batch):
    cells = ((batch[:, :2] - batch[:, :2].floor()) * grid).long().clamp(0, grid - 1)
    indices = cells[:, 1] * grid + cells[:, 0]
    return bank[indices] * batch[:, 2, None, None]


def measurements(fn, device, repeats, calls=1):
    def synchronize():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    for _ in range(3):
        fn()
    synchronize()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter_ns()
        for _ in range(calls):
            fn()
        synchronize()
        samples.append((time.perf_counter_ns() - start) / (calls * 1e6))
    return {"median_ms": statistics.median(samples), "samples_ms": samples}


def phase_errors(reference, candidate):
    delta = (candidate - reference).abs()
    yy, xx = torch.meshgrid(
        torch.arange(SHAPE[0], device=delta.device, dtype=reference.dtype) + 0.5,
        torch.arange(SHAPE[1], device=delta.device, dtype=reference.dtype) + 0.5,
        indexing="ij",
    )
    sum_ref = reference.sum((-2, -1))
    sum_candidate = candidate.sum((-2, -1))
    cx = (candidate * xx).sum((-2, -1)) / sum_candidate - (reference * xx).sum((-2, -1)) / sum_ref
    cy = (candidate * yy).sum((-2, -1)) / sum_candidate - (reference * yy).sum((-2, -1)) / sum_ref
    metrics = {
        "max_abs_per_unit_flux": delta.amax((-2, -1)),
        "peak_normalized_max": delta.amax((-2, -1)) / reference.amax((-2, -1)),
        "abs_relative_stamp_flux": (sum_candidate - sum_ref).abs() / sum_ref,
        "centroid_displacement_pix": torch.hypot(cx, cy),
    }
    return {
        name: {"maximum": float(values.max()), "p99": float(values.quantile(0.99))}
        for name, values in metrics.items()
    }


def audit_large_grids(truth, device):
    """Evaluate quantization only, at near-extreme offsets in sampled phase cells."""
    reports = []
    for grid in (500, 1000, 2500, 5000):
        cells = np.unique(np.linspace(0, grid - 1, 33, dtype=int))
        x, y = np.meshgrid(cells, cells, indexing="xy")
        bases = np.column_stack((x.ravel(), y.ravel()))
        offsets = np.tile([[1e-6, 1e-6], [1e-6, 1 - 1e-6],
                           [1 - 1e-6, 1e-6], [1 - 1e-6, 1 - 1e-6]], (len(bases), 1))
        bases = np.repeat(bases, 4, axis=0)
        pair = [bases + offsets, bases + 0.5]
        rendered = []
        for numerators in pair:
            phases = numerators / grid + np.array(SHAPE[::-1]) // 2
            rows = torch.as_tensor(np.column_stack((phases, np.ones(len(phases)))), device=device)
            rendered.append(torch.cat([truth(chunk) for chunk in rows.split(512)]))
        errors = phase_errors(*rendered)
        reports.append({
            "grid": grid, "tested_phase_count": len(offsets), "tested_cells_each_axis": len(cells),
            "errors": errors, "worst_pixel_adu_if_reference_peak_is_65535":
                65535 * errors["peak_normalized_max"]["maximum"],
        })
    return reports


@torch.inference_mode()
def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    device = torch.device(args.device)
    dtype = getattr(torch, args.dtype)
    rng = np.random.default_rng(SEED)
    phase_lin = np.arange(65) / 65
    x, y = np.meshgrid(phase_lin, phase_lin, indexing="xy")
    phase = np.concatenate((np.column_stack((x.ravel(), y.ravel())), rng.random((8192, 2)),
                            np.array([[0.5, 0.5], [0.5, 0.0], [0.0, 0.5], [0.0, 0.0]])))
    if max(args.batches) > len(phase):
        raise ValueError("Largest performance batch exceeds the shared phase sample")
    phase_np = np.column_stack((phase + np.array(SHAPE[::-1]) // 2, np.ones(len(phase))))
    batch64 = torch.as_tensor(phase_np, device=device, dtype=torch.float64)
    batch = batch64.to(dtype)
    payload = {
        "seed": SEED, "shape_yx": SHAPE, "device": str(device), "dtype": args.dtype,
        "torch": torch.__version__, "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "sample_count": len(phase), "phase_design": "65x65 grid + 8192 IID uniform + four landmarks",
        "bound_to_center_pixel": True,
        "timing_scope": "synchronized wall time for pre-resident inputs and table; renders device output; 1 CPU thread; timed build includes template generation and writes, excludes prepare",
        "table_layout": "[phase_y*grid+phase_x, stamp_y, stamp_x], flux multiplier at query",
        "table_bytes_at_grid_5000": {name: 5000**2 * SHAPE[0] * SHAPE[1] * width
                                     for name, width in (("float32", 4), ("float64", 8))},
        "results": [], "quantization_only_no_materialized_table": {},
    }
    for profile in args.psfs:
        direct = prepare("erf", profile, SHAPE, device, dtype)
        truth = prepare("erf", profile, SHAPE, device, torch.float64)
        reference = torch.cat([truth(chunk) for chunk in batch64.split(512)])
        payload["quantization_only_no_materialized_table"][profile] = audit_large_grids(truth, device)
        for grid in args.grids:
            build = measurements(lambda: make_table(direct, grid, device, dtype), device, 5)
            bank = make_table(direct, grid, device, dtype)
            candidate = torch.cat([query(bank, grid, chunk) for chunk in batch.split(512)])
            errors = phase_errors(reference, candidate.to(torch.float64))
            timings = []
            for size in args.batches:
                stars = batch[-size:]
                lookup_ms = measurements(lambda: query(bank, grid, stars), device, 11, 10)
                direct_ms = measurements(lambda: direct(stars), device, 11, 10)
                savings = direct_ms["median_ms"] - lookup_ms["median_ms"]
                batches = math.ceil(build["median_ms"] / savings) if savings > 0 else None
                timings.append({"batch": size, "cache": lookup_ms, "direct": direct_ms,
                                "break_even_batches": batches,
                                "break_even_stars": batches * size if batches is not None else None})
            payload["results"].append(
                {"psf": profile, "grid": grid, "step_pix": 1 / grid,
                 "storage_bytes": bank.numel() * bank.element_size(),
                 "build": build, "errors": errors, "timings": timings})
            del bank
    (args.output / "archiver.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    write_table(args.output, payload)
    plot(args.output, payload)


def write_table(out, payload):
    with (out / "archiver.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("psf", "grid", "batch", "build_ms", "lookup_ms", "erf_ms",
                         "table_bytes", "break_even_stars", "max_peak_rel", "max_centroid_px"))
        for row in payload["results"]:
            for timing in row["timings"]:
                writer.writerow((row["psf"], row["grid"], timing["batch"],
                                 row["build"]["median_ms"], timing["cache"]["median_ms"],
                                 timing["direct"]["median_ms"], row["storage_bytes"],
                                 timing["break_even_stars"],
                                 row["errors"]["peak_normalized_max"]["maximum"],
                                 row["errors"]["centroid_displacement_pix"]["maximum"]))


def plot(out, payload):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (error_ax, throughput_ax) = plt.subplots(1, 2, figsize=(10, 4))
    for psf in dict.fromkeys(row["psf"] for row in payload["results"]):
        rows = sorted((row for row in payload["results"] if row["psf"] == psf),
                      key=lambda row: row["grid"])
        error_ax.loglog([row["storage_bytes"] / 1e6 for row in rows],
                        [row["errors"]["peak_normalized_max"]["maximum"] for row in rows],
                        "o-", label=psf)
        timings = rows[-1]["timings"]
        for key in ("cache", "direct"):
            throughput_ax.loglog([item["batch"] for item in timings],
                                 [1e3 * item[key]["median_ms"] / item["batch"] for item in timings],
                                 "o-" if key == "cache" else "s--", label=f"{psf} {key}")
    error_ax.set(xlabel="Template storage (MB)", ylabel="Worst peak-normalized pixel error")
    throughput_ax.set(xlabel="Batch size", ylabel="Synchronized wall time (µs/star)")
    for ax in (error_ax, throughput_ax):
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "archiver.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--dtype", default="float32", choices=("float32", "float64"))
    parser.add_argument("--grids", type=int, nargs="+", default=[8, 16, 32, 64, 128, 256])
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 32, 256, 1024, 4096])
    parser.add_argument("--psfs", nargs="+", default=["gaussian", "triple_gaussian"])
    args = parser.parse_args()
    if min(*args.grids, *args.batches) < 1:
        parser.error("grid and batch dimensions must be positive")
    run(args)


if __name__ == "__main__":
    main()

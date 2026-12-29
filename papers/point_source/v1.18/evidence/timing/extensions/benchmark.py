"""Validate, time, and archive special-case PSF image simulations."""
import argparse
import csv
from datetime import datetime, timezone
from hashlib import file_digest
import json
import os
from pathlib import Path
import platform
import socket
import subprocess
import sys
from time import perf_counter

import numpy as np
import scipy
import torch

import special


def digest(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def utc():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def write_csv(path, rows):
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, rows[0])
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def errors(images, expected, limit):
    if images.shape != expected.shape or not np.isfinite(images).all():
        raise ValueError("Unexpected shape or nonfinite image")
    peak = np.max(np.abs(images - expected), axis=(1, 2)) / expected.max(axis=(1, 2))
    flux = np.abs(images.sum(axis=(1, 2)) / expected.sum(axis=(1, 2)) - 1)
    metrics = dict(max_peak_error=float(peak.max()), max_flux_error=float(flux.max()))
    if max(metrics.values()) > limit:
        raise ValueError(f"Accuracy gate failed: {metrics}")
    return metrics


def make_sources(config, count):
    h, w = config["shape_yx"]
    values = np.random.default_rng(config["seed"]).random((count, 3))
    values[:, 0] += w / 2 - .5
    values[:, 1] += h / 2 - .5
    values[:, 2] = 10 ** (2 + 3 * values[:, 2])
    return values


def gpu_status():
    return subprocess.check_output(
        ["nvidia-smi", "-i", "0", "--query-gpu=name,uuid,driver_version,memory.free,"
         "utilization.gpu,temperature.gpu,clocks.current.sm", "--format=csv"], text=True).strip()


def check_gpu():
    pids = subprocess.check_output(
        ["nvidia-smi", "-i", "0", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
        text=True).split()
    if any(pid != str(os.getpid()) for pid in pids):
        raise RuntimeError(f"GPU 0 has competing processes: {pids}")


def time_batch(render, host, device, config):
    resident = host.to(device)
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    repeats = config["repetitions"]
    warmups = config["warmups"]
    times = []
    images = None
    for index in range(warmups + repeats):
        order = ("device", "host") if index % 2 == 0 else ("host", "device")
        for scope in order:
            torch.cuda.synchronize(device)
            if scope == "device":
                events[0].record()
                output = render(resident)
                events[1].record()
                events[1].synchronize()
                elapsed = events[0].elapsed_time(events[1])
                del output
            else:
                started = perf_counter()
                output = render(host.to(device)).cpu()
                torch.cuda.synchronize(device)
                elapsed = 1000 * (perf_counter() - started)
                if index == warmups + repeats - 1:
                    images = output.numpy()
                del output
            if index >= warmups:
                times.append(dict(scope=scope, sample=index - warmups + 1, milliseconds=elapsed))
    return times, images, torch.cuda.max_memory_allocated(device)


def fixture_arrays(scenes, config):
    shape = tuple(config["shape_yx"])
    arrays = {}
    diagnostics = {}
    for scene in scenes:
        if scene in special.PIXELS:
            coefficients = special.pixel_coefficients(scene, shape)
            arrays[f"{scene}_coefficients"] = coefficients
            grid = (np.arange(128) + .5) / 128 - .5
            x = [special.polynomial(r, grid, "x") for r in range(len(coefficients))]
            y = [special.polynomial(r, grid, "y") for r in range(len(coefficients))]
            response = np.einsum("rij,ra,rb->ijab", coefficients, y, x)
            matrices = [response[0, 0], response[-1, -1]]
            lower_bound = .76 * .80
            if len(coefficients) > 1:
                lower_bound -= np.max(np.abs(coefficients[1])) + (4 / 9) * np.max(np.abs(coefficients[2]))
            assert lower_bound > 0
            diagnostics[scene] = dict(
                min_sampled_response=float(response.min()),
                analytic_response_lower_bound=lower_bound,
                selected_pixel_max_difference=float(np.max(np.abs(matrices[0] - matrices[1]))),
            )
        else:
            k = int(scene.removeprefix("extended_k"))
            offsets, kernel = special.extended_kernel(k, config)
            arrays[f"{scene}_offsets_pixels"] = offsets
            arrays[f"{scene}_kernel"] = kernel
            matrices = [kernel]
            assert np.isclose(kernel.sum(), 1, rtol=0, atol=1e-14)
            diagnostics[scene] = dict(sum_kernel=float(kernel.sum()))
        ratios = []
        for matrix in matrices:
            singular = np.linalg.svd(matrix, compute_uv=False)
            ratios.append(float(singular[1] / singular[0]))
        diagnostics[scene]["second_to_first_singular_ratio"] = ratios
        if scene == special.PIXELS[0]:
            assert max(ratios) < 1e-12
        else:
            assert min(ratios) > 1e-3
        if scene == special.PIXELS[2]:
            assert diagnostics[scene]["selected_pixel_max_difference"] > .01
    return arrays, diagnostics


@torch.inference_mode()
def run(args, config, results, manifest):
    device = torch.device(args.device)
    torch.set_num_threads(1)
    if not args.validate_only:
        check_gpu()
        manifest["gpu_before"] = gpu_status()
        free, total = torch.cuda.mem_get_info(device)
        torch.cuda.set_per_process_memory_fraction(min(30 * 2**30, int(.75 * free)) / total, device)
    scenes = (*special.PIXELS, *(f"extended_k{k}" for k in config["kernel_sizes"]))
    shape = tuple(config["shape_yx"])
    limit = config["error_limit"]
    components = special.base.gaussian_components(special.FIT, 1.5)
    data = None
    if not args.validate_only:
        data = args.data_root / args.series
        data.mkdir(parents=True, exist_ok=False)
        write_json(data / "series.json", dict(
            experiment="PAPER07", run_id=args.run_dir.name,
            axes=["batch", "y", "x"], sources_columns=["x", "y", "incident_flux"],
            optical_expectation=True, seed=config["seed"], config=config,
        ))
    fixture, diagnostics = fixture_arrays(scenes, config)
    expected_sources = make_sources(config, config["validation_cases"])
    h, w = shape
    expected_sources[-4:, :2] = [[.04, .91], [w - .07, .12], [.22, h - .16], [w - .09, h - .31]]
    fitting = torch.as_tensor(expected_sources, device=device)
    source = make_sources(config, max(config["batches"]))
    if data is not None:
        np.save(data / "sources_xy_flux.npy", source, allow_pickle=False)
        np.savez(data / "model_inputs.npz", **fixture)
    audit = []
    for scene in scenes:
        expected = special.reference(expected_sources, scene, config, components)
        for method in special.METHODS:
            try:
                render, _ = special.prepare(method, scene, config, device)
                metrics = errors(render(fitting).cpu().numpy(), expected, limit)
            except ValueError as error:
                raise ValueError(f"{scene} {method}: {error}") from error
            audit.append(dict(scene=scene, method=method, **metrics))
            print("validation", audit[-1], flush=True)
    write_json(results / "validation.json", dict(rows=audit, cases=len(fitting), diagnostics=diagnostics))
    if args.validate_only:
        return

    raw = []
    summaries = []
    samples = []
    files = []
    for scene in scenes:
        targets = {method: special.prepare(method, scene, config, device) for method in special.METHODS}
        (data / scene).mkdir()
        previous = {}
        for size in config["batches"]:
            host = torch.from_numpy(source[:size])
            ids = sorted({0, size // 2, size - 1})
            expected = special.reference(source[ids], scene, config, components)
            for method, (render, chunk) in targets.items():
                check_gpu()
                times, images, peak = time_batch(render, host, device, config)
                check_gpu()
                if images.shape != (size, *shape) or not np.isfinite(images).all():
                    raise ValueError(f"Invalid images: {scene} {method} {size}")
                metrics = errors(images[ids], expected, limit)
                if method in previous:
                    small = previous[method]
                    np.testing.assert_allclose(images[:len(small)], small, rtol=2e-12, atol=1e-10)
                previous[method] = images
                destination = data / scene / f"{method}_b{size:05d}.npy"
                np.save(destination, images, allow_pickle=False)
                files.append(dict(path=str(destination.relative_to(data)), sha256=digest(destination),
                                  bytes=destination.stat().st_size, shape=images.shape, dtype=str(images.dtype)))
                group = dict(scene=scene, method=method, batch_size=size, chunk_size=min(size, chunk or size))
                samples.append(dict(**group, image_indices=ids, **metrics))
                raw.extend(dict(**group, **timing) for timing in times)
                for scope in ("device", "host"):
                    values = [t["milliseconds"] for t in times if t["scope"] == scope]
                    q1, median, q3 = (float(x) for x in np.percentile(values, [25, 50, 75]))
                    summaries.append(dict(**group, scope=scope, median_ms=median, p25_ms=q1, p75_ms=q3,
                                          images_per_second=size * 1000 / median, peak_torch_bytes=peak))
                print(f"{scene} {method} B={size}: {summaries[-2]['median_ms']:.4f} ms device, "
                      f"{summaries[-1]['median_ms']:.4f} ms host", flush=True)
                write_csv(results / "timings.csv", raw)
                write_csv(results / "summary.csv", summaries)
                write_json(results / "batch_validation.json", samples)
                write_json(data / "image_manifest.json", files)
    for path in (data / "sources_xy_flux.npy", data / "model_inputs.npz", data / "series.json"):
        files.append(dict(path=path.name, sha256=digest(path), bytes=path.stat().st_size))
    write_json(data / "image_manifest.json", files)
    manifest["images_manifest_sha256"] = digest(data / "image_manifest.json")
    manifest["data_path_on_run_host"] = str(data)
    manifest["gpu_after"] = gpu_status()
    manifest["completed_cells"] = len(summaries) // 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--fit", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), required=True)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    if not args.validate_only and args.device != "cuda:0":
        parser.error("Performance measurements require CUDA")
    if not args.validate_only:
        args.data_root = Path(os.environ["CROWDEDFIELD_DATA_ROOT"]).resolve()
        args.series = os.environ["CROWDEDFIELD_DATA_SERIES"]
        if not args.series or Path(args.series).name != args.series or args.series == "..":
            parser.error("Expected a simple CROWDEDFIELD_DATA_SERIES name")
    if digest(args.fit) != special.base.PROJECT_FIT_SHA256:
        parser.error("PSF file does not match the PAPER06 preset")
    config = json.loads(args.config.read_text())
    args.run_dir.mkdir(parents=True, exist_ok=False)
    results = args.run_dir / "results"
    results.mkdir()
    snapshots = args.run_dir / "config"
    snapshots.mkdir()
    write_json(snapshots / "effective.json", config)
    script_paths = (Path(__file__).resolve(), Path(special.__file__), Path(special.base.__file__))
    manifest = dict(
        experiment="PAPER07", run_id=args.run_dir.name, protocol="PAPER07 v1",
        state="running", started_utc=utc(), timezone="Asia/Shanghai", seed=config["seed"],
        command=[sys.executable, *sys.argv], cwd=os.getcwd(), host=socket.gethostname(),
        platform=platform.platform(), python=platform.python_version(), numpy=np.__version__,
        scipy=scipy.__version__, torch=str(torch.__version__), cuda=torch.version.cuda, device=args.device,
        cpu_affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        fit_file=str(args.fit), fit_sha256=digest(args.fit),
        source_sha256={path.name: digest(path) for path in script_paths},
        config_sha256=digest(snapshots / "effective.json"),
    )
    path = args.run_dir / "manifest.json"
    write_json(path, manifest)
    try:
        run(args, config, results, manifest)
        manifest["state"] = "complete"
    except BaseException as error:
        manifest.update(state="failed", error=repr(error))
        raise
    finally:
        manifest["ended_utc"] = utc()
        write_json(path, manifest)


if __name__ == "__main__":
    main()

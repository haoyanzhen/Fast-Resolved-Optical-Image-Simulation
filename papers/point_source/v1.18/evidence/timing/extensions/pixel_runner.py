"""Run the PAPER09 accuracy gate, then measure only settings that passed it."""
import argparse
import json
import os
from pathlib import Path
import platform
import socket
import sys

import numpy as np
import scipy
import torch

from paper_benchmark import accuracy
from benchmark import (check_gpu, digest, errors, gpu_status, make_sources, time_batch,
                       utc, write_csv, write_json)
import benchmark
import pixel_table as pixel


def accuracy_cases(config):
    rows, table = accuracy.make_cases(accuracy.Fixture("paper09", config["psf"]), 8, 16)
    extras = []
    for geometry, (x, y) in (("interior", (7, 7)), ("left_edge", (0, 7)), ("corner", (15, 0))):
        for seam in np.arange(1, 10) / 10:
            for epsilon in (-1e-8, 0, 1e-8):
                for px, py in ((x + seam + epsilon, y + .37), (x + .63, y + seam + epsilon)):
                    extras.append((px, py, 1e3))
                    table.append(dict(index=len(table), geometry=geometry, kind="subcell_seam",
                                      local_xy=[px, py], absolute_xy=[px, py],
                                      phase_xy=[px % 1, py % 1], flux=1e3))
    return np.concatenate((rows, extras)), table


def accuracy_gate(fixtures, config, device, results):
    sources, cases = accuracy_cases(config)
    write_json(results / "accuracy_cases.json", cases)
    tensor = torch.as_tensor(sources, device=device)
    limit = config["error_limit"]
    summary, all_errors = [], []
    for scene, fixture in fixtures.items():
        truth = pixel.reference(sources, fixture)
        for method in pixel.METHODS:
            candidates = config["taylor_candidates" if method == "taylor_xy" else "sampling_candidates"]
            for n in candidates:
                render = pixel.prepare(method, n, fixture, device)
                computed = render(tensor).cpu().numpy()
                measurements = accuracy.error_metrics(computed, truth)
                passes = (measurements[:, 1] <= limit) & (measurements[:, 3] <= limit)
                arm = dict(scene=scene, method=method, samples_per_axis=n)
                summary.append(dict(**arm, passed=int(passes.sum()), cases=len(cases),
                                    **dict(zip(accuracy.METRICS, measurements.max(axis=0)))))
                all_errors.extend(dict(**arm, case_id=i, passed=bool(ok),
                                       **dict(zip(accuracy.METRICS, values)))
                                  for i, (ok, values) in enumerate(zip(passes, measurements)))
    write_csv(results / "accuracy_summary.csv", summary)
    write_csv(results / "accuracy_per_case.csv", all_errors)
    selected = {}
    for method in pixel.METHODS:
        passing = {row["samples_per_axis"] for row in summary if row["method"] == method}
        selected[method] = min(n for n in passing
                               if all(row["passed"] == row["cases"] for row in summary
                                      if (row["method"], row["samples_per_axis"]) == (method, n)))
    gate = dict(selected_samples_per_axis=selected, cases_per_scene=len(cases), limits=limit,
                candidates=len(summary), evaluated_images=len(all_errors),
                selected_rows=[row for row in summary
                               if row["samples_per_axis"] == selected[row["method"]]])
    assert len(gate["selected_rows"]) == len(fixtures) * len(pixel.METHODS)
    assert all(row["passed"] == len(cases) for row in gate["selected_rows"])
    write_json(results / "gate.json", gate)
    print(f"Accuracy gate {device}: {selected}; {len(cases)} cases per scene", flush=True)
    return selected


def performance(fixtures, selected, config, device, results, data, run_id):
    check_gpu()
    data.mkdir(parents=True, exist_ok=False)
    source = make_sources(config, max(config["batches"]))
    np.save(data / "sources_xy_flux.npy", source, allow_pickle=False)
    np.savez(data / "responses_yx_suby_subx.npz", **{s: f.full for s, f in fixtures.items()})
    write_json(data / "series.json", dict(experiment="PAPER09", run_id=run_id, seed=config["seed"],
                                        axes=["batch", "y", "x"], source_columns=["x","y","flux"],
                                        selected_samples_per_axis=selected))
    summary, raw, checks, images = [], [], [], []
    for scene, fixture in fixtures.items():
        (data / scene).mkdir()
        renderers = {m: pixel.prepare(m, selected[m], fixture, device) for m in pixel.METHODS}
        previous = {}
        for batch in config["batches"]:
            inputs = torch.from_numpy(source[:batch])
            ids = sorted({0, batch // 2, batch - 1})
            truth = pixel.reference(source[ids], fixture)
            for method, render in renderers.items():
                check_gpu()
                times, output, peak = time_batch(render, inputs, device, config)
                check_gpu()
                if output.shape != (batch, *pixel.SHAPE) or not np.isfinite(output).all():
                    raise ValueError(f"Invalid output: {scene}, {method}, {batch}")
                result = errors(output[ids], truth, config["error_limit"])
                if method in previous:
                    prior = previous[method]
                    np.testing.assert_allclose(output[:len(prior)], prior, rtol=2e-12, atol=1e-10)
                previous[method] = output
                name = f"{scene}/{method}_b{batch:05d}.npy"
                path = data / name
                np.save(path, output, allow_pickle=False)
                images.append(dict(path=name, sha256=digest(path), bytes=path.stat().st_size,
                                   shape=output.shape, dtype=str(output.dtype)))
                group = dict(scene=scene, method=method, batch_size=batch,
                             samples_per_axis=selected[method])
                checks.append(dict(**group, image_indices=ids, **result))
                raw.extend(dict(**group, **time) for time in times)
                for scope in ("device", "host"):
                    q1, med, q3 = np.percentile([t["milliseconds"] for t in times
                                                if t["scope"] == scope], (25,50,75))
                    summary.append(dict(**group, scope=scope, median_ms=med, p25_ms=q1, p75_ms=q3,
                                        images_per_second=batch * 1000 / med, peak_torch_bytes=peak))
                print(scene, method, batch, f"{summary[-2]['median_ms']:.4f} ms", flush=True)
                write_csv(results / "timings.csv", raw)
                write_csv(results / "summary.csv", summary)
                write_json(results / "batch_validation.json", checks)
                write_json(data / "image_manifest.json", images)
    for name in ("sources_xy_flux.npy", "responses_yx_suby_subx.npz", "series.json"):
        path = data / name
        images.append(dict(path=name, sha256=digest(path), bytes=path.stat().st_size))
    write_json(data / "image_manifest.json", images)
    return dict(completed_cells=len(checks), images_manifest_sha256=digest(data / "image_manifest.json"),
                data_path_on_run_host=str(data), gpu_after=gpu_status())


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("config", "template", "fit", "run-dir"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), required=True)
    parser.add_argument("--cpu-gate", type=Path)
    args = parser.parse_args()
    if args.device == "cuda:0" and args.cpu_gate is None:
        parser.error("CUDA performance requires a completed CPU gate")
    config = json.loads(args.config.read_text())
    if digest(args.fit) != pixel.base.PROJECT_FIT_SHA256:
        parser.error("Unexpected PSF fit hash")
    device = torch.device(args.device)
    torch.set_num_threads(1)
    results = args.run_dir / "results"
    results.mkdir(parents=True, exist_ok=False)
    (args.run_dir / "config").mkdir()
    write_json(args.run_dir / "config/effective.json", config)
    paths = [Path(__file__), Path(pixel.__file__), Path(pixel.base.__file__),
             Path(accuracy.__file__), Path(benchmark.__file__)]
    manifest = dict(experiment="PAPER09", protocol="PAPER09 v1", state="running", started_utc=utc(),
                    run_id=args.run_dir.name, host=socket.gethostname(), cwd=os.getcwd(),
                    command=[sys.executable, *sys.argv], device=args.device,
                    python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                    torch=str(torch.__version__), cuda=torch.version.cuda,
                    cpu_affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
                    fit_sha256=digest(args.fit), template_sha256=digest(args.template),
                    config_sha256=digest(args.run_dir / "config/effective.json"),
                    source_sha256={p.name: digest(p) for p in paths})
    path = args.run_dir / "manifest.json"
    write_json(path, manifest)
    try:
        if device.type == "cuda":
            check_gpu()
            manifest["gpu_before"] = gpu_status()
            free, total = torch.cuda.mem_get_info(device)
            torch.cuda.set_per_process_memory_fraction(min(30 * 2**30, int(.75 * free)) / total, device)
        fixtures = pixel.fixtures(args.template)
        selected = accuracy_gate(fixtures, config, device, results)
        if device.type == "cuda":
            cpu = json.loads(args.cpu_gate.read_text())
            assert selected == cpu["selected_samples_per_axis"]
            assert all(r["passed"] == r["cases"] for r in cpu["selected_rows"])
            manifest["cpu_gate_sha256"] = digest(args.cpu_gate)
            root = Path(os.environ["CROWDEDFIELD_DATA_ROOT"])
            series = os.environ["CROWDEDFIELD_DATA_SERIES"]
            if not series or Path(series).name != series or series == "..":
                raise ValueError("Invalid series")
            manifest.update(performance(fixtures, selected, config, device, results,
                                        root / series, args.run_dir.name))
        manifest["state"] = "complete"
    except BaseException as error:
        manifest.update(state="failed", error=repr(error))
        raise
    finally:
        manifest["ended_utc"] = utc()
        write_json(path, manifest)


if __name__ == "__main__":
    main()

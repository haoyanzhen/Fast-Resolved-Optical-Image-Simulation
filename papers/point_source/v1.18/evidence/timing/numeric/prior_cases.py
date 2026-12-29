"""Test equal-accuracy configurations of four PSFs with frozen PAPER06 code."""
import argparse
from collections import Counter
import csv
from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np
import scipy
import torch


METHODS = (
    "fft_2d", "fft_xy", "midpoint_2d", "midpoint_xy",
    "taylor", "taylor_separable", "erf",
)


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def table(path, rows):
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def cases(fixture, config):
    height, width = fixture.shape
    locations = ((width // 2 - 1, height // 2 - 1), (0, height // 2 - 1), (width - 1, 0))
    rng = np.random.default_rng(config["holdout_seed"])
    return {
        part: np.asarray([
            [x + dx, y + dy, config["flux_levels"][i % len(config["flux_levels"])]]
            for x, y in locations
            for i, (dx, dy) in enumerate(
                config["screen_phases_xy"] if part == "screen" else rng.random((config["holdout_per_position"], 2))
            )
        ])
        for part in ("screen", "holdout")
    }


def candidate_parameters(method, fixture, config):
    if method == "erf":
        return [(None, None)]
    if method.startswith("taylor"):
        key = "taylor_moffat_candidates" if fixture.psf == "moffat" else "taylor_gaussian_candidates"
        return [tuple(p) for p in config[key]]
    return [(n, None) for n in config["quadrature_candidates"]]


def make_renderer(method, fixture, n, order, config, kernels, base):
    dtype = getattr(torch, config["dtype"])
    opt = {"fwhm": fixture.width}
    if method in kernels.METHODS:
        model = kernels.prepare(method, fixture.psf, fixture.shape, "cpu", dtype, n, **opt)
    else:
        if n is not None:
            opt.update(oversample=n, order=order)
        model = base.prepare(method, fixture.psf, fixture.shape, "cpu", dtype, **opt)
    is_2d = method.endswith("_2d") or method == "taylor"
    chunk = max(1, min(24, 2**20 // (np.prod(fixture.shape) * n**2))) if is_2d else 24

    def render(rows):
        with torch.inference_mode():
            values = torch.as_tensor(rows, device="cpu", dtype=dtype)
            return torch.cat([model(batch) for batch in values.split(chunk)]).numpy()

    return render


def evaluate(method, fixture, n, order, stage, truth, model, config, accuracy, detail):
    start = time.perf_counter()
    rows, ref = truth
    values = accuracy.error_metrics(model(rows), ref)
    peak, flux = values[:, 1], values[:, 3]
    accepted = (peak <= config["limit_each"]) & (flux <= config["limit_each"])
    meta = {
        "fixture": fixture.name, "method": method,
        "n_per_axis": n, "taylor_order": order, "stage": stage,
    }
    detail.extend({
        **meta, "case_index": i, "rel_pixel_peak": float(peak[i]),
        "rel_image_flux": float(flux[i]), "passed": bool(accepted[i]),
    } for i in range(len(ref)))
    return {
        **meta, "count": len(ref), "count_passed": int(accepted.sum()),
        "worst_rel_pixel_peak": float(peak.max()), "worst_rel_image_flux": float(flux.max()),
        "result": "pass" if accepted.all() else "fail", "wall_s": round(time.perf_counter() - start, 3),
    }


def run(config, root, run_path, manifest, kernels, accuracy, base):
    summaries, detail, selections, audits = [], [], [], []
    for fixture in accuracy.FIXTURES:
        if fixture.name not in config["fixture_names"]:
            continue
        assert tuple(config["shape_yx"]) == fixture.shape
        truth = {}
        for phase, rows in cases(fixture, config).items():
            ref = accuracy.reference(rows, fixture, order=config["reference_order"])
            independent = (
                accuracy.numeric_audit(rows, fixture) if fixture.psf == "numeric" else
                accuracy.reference(rows, fixture, order=config["reference_audit_order"])
            )
            audit = accuracy.error_metrics(independent, ref)[:, [1, 3]].max(axis=0)
            assert max(audit) <= config["reference_audit_limit_each"]
            audits.append({
                "fixture": fixture.name, "stage": phase, "max_peak": float(audit[0]), "max_flux": float(audit[1]),
            })
            truth[phase] = (rows, ref)

        for method in METHODS:
            supported = kernels.supports(method, fixture.psf) if method in kernels.METHODS else base.supports(
                method, fixture.psf
            )
            if not supported:
                selections.append({
                    "fixture": fixture.name, "method": method,
                    "n_per_axis": None, "taylor_order": None, "stage": "holdout",
                    "result": "not_implemented" if method == "taylor" and fixture.psf == "numeric"
                    else "not_applicable",
                })
                continue
            chosen = None
            for n, order in candidate_parameters(method, fixture, config):
                model = make_renderer(method, fixture, n, order, config, kernels, base)
                row = evaluate(method, fixture, n, order, "screen", truth["screen"], model, config, accuracy, detail)
                print(f"{fixture.name:24s} {method:17s} {str(n):4s} {str(order):4s} screen {row['result']:4s} "
                      f"{row['worst_rel_pixel_peak']:.3e} {row['worst_rel_image_flux']:.3e} {row['wall_s']} s", flush=True)
                summaries.append(row)
                if row["result"] == "pass":
                    chosen = evaluate(method, fixture, n, order, "holdout", truth["holdout"], model, config, accuracy, detail)
                    print(f"{fixture.name:24s} {method:17s} {str(n):4s} {str(order):4s} HOLDOUT {chosen['result']:4s} "
                          f"{chosen['worst_rel_pixel_peak']:.3e} {chosen['worst_rel_image_flux']:.3e} {chosen['wall_s']} s", flush=True)
                    summaries.append(chosen)
                    break
            selections.append(chosen or {
                "fixture": fixture.name, "method": method,
                "n_per_axis": None, "taylor_order": None, "stage": "screen", "result": "no_candidate_passed",
            })
    result = run_path / "results"
    result.mkdir()
    table(result / "accuracy_sweep.csv", summaries)
    table(result / "accuracy_per_case.csv", detail)
    write(result / "selected_parameters.json", selections)

    validation = run_path / "validation"
    validation.mkdir()
    assert len(selections) == len(METHODS) * len(config["fixture_names"])
    result_counts = dict(Counter(r["result"] for r in selections))
    write(validation / "metrics.json", {
        "reference_audit": audits, "tested_parameter_combinations": len(summaries),
        "tested_case_results": len(detail), "selections": result_counts,
    })
    manifest["results"] = result_counts


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper06", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    root, config_path, run_path = (p.resolve() for p in (args.paper06, args.config, args.run))
    sys.path[:0] = [str(root / "methods"), str(root / "reference")]
    import kernels
    from paper_benchmark import accuracy
    from paper_benchmark import methods as base

    config = json.loads(config_path.read_text())
    run_path.mkdir(parents=True, exist_ok=False)
    snapshot = run_path / "config"
    snapshot.mkdir()
    (snapshot / config_path.name).write_bytes(config_path.read_bytes())
    torch.set_num_threads(config["threads"])
    torch.set_num_interop_threads(1)
    paths = {
        "driver": Path(__file__).resolve(), "config": config_path,
        "paper06_kernels": Path(kernels.__file__), "reference_accuracy": Path(accuracy.__file__),
        "reference_methods": Path(base.__file__),
    }
    manifest = {
        "experiment_id": config["experiment_id"], "run_id": run_path.name,
        "standard": "PAPER11 accuracy protocol, PAPER06 pixel and flux metrics",
        "state": "running", "started_utc": utc_now(), "command": [sys.executable, *sys.argv],
        "cwd": os.getcwd(), "environment": {"python": platform.python_version(), "system": platform.platform(),
            "numpy": np.__version__, "scipy": scipy.__version__, "torch": torch.__version__,
            "device": "CPU", "threads": config["threads"]},
        "source": {k: {"path": str(v), "sha256": digest(v)} for k, v in paths.items()},
        "fixture_settings": [asdict(f) for f in accuracy.FIXTURES if f.name in config["fixture_names"]],
        "triple_gaussian_source_sha256": base.PROJECT_FIT_SHA256,
        "holdout_seed": config["holdout_seed"], "limits": {"error_each": config["limit_each"], "runtime_s": 600},
        "output": str(run_path), "data_record": "Ideal star images generated in memory; no science files persisted",
    }
    record = run_path / "manifest.json"
    write(record, manifest)
    try:
        run(config, root, run_path, manifest, kernels, accuracy, base)
    except Exception as exc:
        manifest["state"] = "failed"
        manifest["reason"] = repr(exc)
        raise
    else:
        manifest["state"] = "complete"
    finally:
        manifest["ended_utc"] = utc_now()
        write(record, manifest)


if __name__ == "__main__":
    main()

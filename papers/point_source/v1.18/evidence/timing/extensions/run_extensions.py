"""Validate and time the updated FFT in the PAPER07/09 appendix tasks."""
import argparse
from functools import partial
import json
import os
from pathlib import Path
import socket
import sys

import numpy as np
import torch

from benchmark import check_gpu, digest, errors, gpu_status, make_sources, time_batch, utc, write_csv, write_json
from pixel_runner import accuracy_cases
import pixel_table as pixel
import special
import spectral_extensions as spectral


def plans(device):
    pixel_config = json.loads(Path("pixel.json").read_text())
    original_cases, _ = accuracy_cases(pixel_config)
    for scene, fixture in pixel.fixtures(Path("pixel_response_10x10.csv")).items():
        reference = partial(pixel.reference, fixture=fixture)
        yield scene, pixel_config, original_cases, reference, {
            "fft_xy": (spectral.pixel_renderer(fixture, device), spectral.BAND),
            "midpoint_xy": (pixel.prepare("midpoint_xy", 120, fixture, device), 120),
            "taylor_xy": (pixel.prepare("taylor_xy", 10, fixture, device), 10),
        }
    config = json.loads(Path("extended.json").read_text())
    cases = make_sources(config, config["validation_cases"])
    h, w = config["shape_yx"]
    cases[-4:, :2] = [[.04, .91], [w - .07, .12], [.22, h - .16], [w - .09, h - .31]]
    for k in config["kernel_sizes"]:
        scene = f"extended_k{k}"
        reference = partial(special.reference, scene=scene, config=config, components=spectral.COMPONENTS)
        renderers = {
            method: special.prepare(method, scene, config, device, axis_factory=spectral.special_axis_factory if method=="fft_xy" else special.prepare_axis)
            for method in special.METHODS
        }
        yield scene, config, cases, reference, renderers


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device", choices=("cpu", "cuda"))
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir()
    device = torch.device(args.device)
    torch.set_num_threads(1)
    manifest = dict(started_utc=utc(), host=socket.gethostname(), device=args.device,
                    torch=str(torch.__version__), cuda=torch.version.cuda, argv=sys.argv,
                    source_sha256={p.name:digest(p) for p in Path.cwd().iterdir() if p.suffix in (".py", ".csv", ".json")},
                    affinity=sorted(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else None)
    if device.type == "cuda":
        check_gpu()
        manifest["gpu_before"] = gpu_status()
        free,total = torch.cuda.mem_get_info()
        torch.cuda.set_per_process_memory_fraction(min(30 * 2**30, int(.75*free))/total)
    checks, detail, summary, raw_timing = [], [], [], []
    for scene, config, cases, ref, renderers in plans(device):
        expected = ref(cases)
        limit = config["error_limit"]
        inputs = torch.as_tensor(cases, device=device)
        for name, (render, parameter) in renderers.items():
            result = errors(render(inputs).cpu().numpy(), expected, limit)
            checks.append(dict(scene=scene, method=name, cases=len(cases), **result))
        print(scene, checks[-3:], flush=True)
        write_json(args.out/"accuracy.json", checks)
        if device.type == "cpu":
            continue
        source = make_sources(config, max(config["batches"]))
        for batch in config["batches"]:
            images = torch.from_numpy(source[:batch])
            ids = sorted({0, batch//2, batch-1})
            truth = ref(source[ids])
            for name, (render, parameter) in renderers.items():
                check_gpu()
                times, result, peak = time_batch(render, images, device, config)
                group = dict(scene=scene, method=name, batch_size=batch,
                             fft_variant="analytic" if name=="fft_xy" else "")
                if scene.startswith("pixel"):
                    group["samples_per_axis"] = parameter
                else:
                    group["chunk_size"] = min(batch, parameter or batch)
                detail.append(dict(**group, **errors(result[ids], truth, limit)))
                raw_timing.extend(dict(scene=scene, method=name, batch_size=batch, **record)
                                  for record in times)
                for scope in ("device", "host"):
                    q1, med, q3 = np.percentile([r["milliseconds"] for r in times
                                                if r["scope"] == scope], (25,50,75))
                    summary.append(dict(**group, scope=scope, median_ms=med, p25_ms=q1, p75_ms=q3,
                                        images_per_second=batch*1000/med, peak_torch_bytes=peak))
        for kind in ("pixel", "extended"):
            rows = [row for row in summary if row["scene"].startswith(kind)]
            if rows:
                write_csv(args.out/f"{kind}-summary.csv", rows)
        write_json(args.out/"batch-accuracy.json", detail)
        write_csv(args.out/"raw-timing.csv", raw_timing)
    manifest.update(ended_utc=utc(), accuracy_groups=len(checks), timing_groups=len(detail), state="complete")
    write_json(args.out/"manifest.json", manifest)


if __name__ == "__main__":
    main()

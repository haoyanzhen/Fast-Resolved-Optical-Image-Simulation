"""Summarize verified size trials and list any statuses without performance data."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

NUMERIC = ("backend","method","side","batch","chunk","chunks","dtype","status","reason",
           "p10_us_per_star","median_us_per_star","p90_us_per_star", "repetitions","warmups",
           "validation_stars","peak_error","flux_error","peak_allocated_bytes",
           "peak_reserved_bytes","peak_process_rss_bytes_highwater","projected_wall_s",
           "config_json")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    rows=[]
    for file in sorted(args.raw.glob("*_torch.json")) + sorted(args.raw.glob("*_galsim.json")) + sorted(args.raw.glob("*_jax.json")):
        entries=json.loads(file.read_text())["rows"]
        for entry in entries:
            row = {field: entry[field] for field in NUMERIC if field in entry}
            if entry["status"]=="ok":
                if entry["batch"]!=16_384 or entry["batch"] != entry["chunk"]*entry["chunks"]:
                    raise ValueError(entry)
                if max(entry["peak_error"],entry["flux_error"]) > 1e-5:
                    raise ValueError(entry)
                observed=np.asarray(entry["wall_ms"],dtype=float)
                assert np.isfinite(observed).all() and (observed>0).all()
                q=np.percentile(observed*1000/entry["batch"],[10,50,90])
                row.update(p10_us_per_star=f"{q[0]:.6f}",median_us_per_star=f"{q[1]:.6f}",
                           p90_us_per_star=f"{q[2]:.6f}",repetitions=len(observed))
            if "config" in entry:
                row["config_json"]=json.dumps(entry["config"],sort_keys=True)
            rows.append(row)
    # Series deadlines can leave cells without output; retain them explicitly.
    methods = {
        "cpu": ("fft_2d", "fft_xy", "midpoint_2d", "midpoint_xy", "taylor",
                "taylor_separable", "erf", "galsim_fft", "galsim_real", "jax"),
        "cuda": ("fft_2d", "fft_xy", "midpoint_2d", "midpoint_xy", "taylor",
                 "taylor_separable", "erf", "jax"),
    }
    actual = {(r["backend"], r["method"], r["side"]) for r in rows}
    assert len(actual) == len(rows)
    for backend, names in methods.items():
        for name in names:
            for side in (16,32,64,128):
                if (backend, name, side) not in actual:
                    rows.append(dict(backend=backend, method=name, side=side, batch=16_384, dtype="float32",
                                     status="series_budget", reason="series deadline before a completed point"))
    with args.output.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=NUMERIC)
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    main()

"""Extract per-call Nsight kernel sums and write the PAPER17 comparison table."""
from collections import Counter
import csv
import json
from math import floor, ceil, isfinite
from pathlib import Path
import sqlite3
from statistics import median
import sys

KEY = ("backend", "mode", "method", "batch")
FIELDS = (*KEY, "oversample", "taylor_order", "dtype", "status", "reason",
          "timing_environment", "cpu_affinity", "wall_p10_us_per_star", "wall_median_us_per_star",
          "wall_p90_us_per_star", "kernel_p10_us_per_star", "kernel_median_us_per_star",
          "kernel_p90_us_per_star", "kernel_count_median", "inter_stream_overlap_samples",
          "observed_peak_error", "observed_flux_error", "source")


def quantile(samples, probability):
    idx = probability * (len(samples) - 1)
    lo, hi = floor(idx), ceil(idx)
    return samples[lo] * (hi - idx) + samples[hi] * (idx - lo) if lo != hi else samples[lo]


def summarize(samples, batch):
    samples = sorted(float(x) for x in samples)
    assert len(samples) == 7 and all(isfinite(x) and x > 0 for x in samples), samples
    return tuple(quantile(samples, probability) * 1e3 / batch for probability in (.1, .5, .9))


def trace_ranges(path):
    with sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True) as db:
        markers = db.execute(
            "select start,end,text from NVTX_EVENTS where text like 'paper17:%' order by start"
        ).fetchall()
        one_engine = {}
        previous_end = 0
        for begin, end, name in markers:
            assert previous_end <= begin < end
            previous_end = end
            _, mode, method, batch, sample = name.split(":")
            key = (mode, method, int(batch))
            samples = one_engine.setdefault(key, [])
            assert len(samples) == int(sample)
            kernels = db.execute("""
                select start, end, streamId, demangledName
                from CUPTI_ACTIVITY_KIND_KERNEL
                where start < ? and end > ?
                order by start
            """, (end, begin)).fetchall()
            assert kernels and all(begin <= a < b <= end for a, b, _, _ in kernels), (name, kernels)
            counts = Counter(stream for _, _, stream, _ in kernels)
            sum_ns = sum(b - a for a, b, _, _ in kernels)
            span_ns = 0
            span_end = begin
            for a, b, _, _ in kernels:
                span_ns += max(0, b - max(a, span_end))
                span_end = max(b, span_end)
            assert 0 < span_ns <= end - begin
            samples.append(dict(sample=int(sample), kernel_sum_ms=sum_ns / 1e6, kernel_count=len(kernels),
                                stream_count=len(counts), union_ns=span_ns, kernel_overlap=sum_ns > span_ns,
                                range_start_ns=begin, range_end_ns=end))
        assert len(markers) == 7 * len(one_engine)
        return one_engine


def main():
    raw = Path(sys.argv[1])
    target = Path(sys.argv[2])
    tracing = {}
    rows = []
    peak_results = [json.loads(path.read_text()) for path in raw.glob("peak_*.json")]
    peaks = {(p["method"], p["batch"]): p["peak_allocated_bytes"] for p in peak_results}
    for name in ("cpu", "wall_fft", "wall_extra", "kernel_fft", "kernel_extra"):
        path = raw / f"{name}.json"
        if not path.exists():
            continue
        report = json.loads(path.read_text())
        is_kernel = name.startswith("kernel_")
        if is_kernel:
            trace_path = path.with_suffix(".sqlite")
            if not trace_path.exists():
                continue
            tracing.update(trace_ranges(trace_path))
        else:
            for row in report["rows"]:
                values = {k: row.get(k) for k in FIELDS}
                values.update(source="PAPER17", timing_environment="unprofiled",
                              cpu_affinity=";".join(map(str, report["affinity"])),
                              plotted_wall="yes" if row["status"] == "ok" else "",
                              stamp_shape="16×16", star_list_seed=report["seed"])
                if row["status"] == "ok":
                    values["peak_allocated_bytes"] = row.get("peak_allocated_bytes", "")
                    p10, med, p90 = summarize(row["wall_ms"], row["batch"])
                    assert max(row["peak_error"], row["flux_error"]) <= 1e-5
                    values.update(wall_p10_us_per_star=p10, wall_median_us_per_star=med,
                                  wall_p90_us_per_star=p90, observed_peak_error=row["peak_error"],
                                  observed_flux_error=row["flux_error"])
                rows.append(values)
    keys = [(r["backend"], r["mode"], r["method"], r["batch"]) for r in rows]
    assert len(keys) == len(set(keys)), "Repeated results would give a misleading chart"
    for row in rows:
        if row["backend"] != "cuda" or row["status"] != "ok":
            continue
        key = (row["mode"], row["method"], row["batch"])
        samples = tracing.get(key)
        if not samples:
            continue
        p10, med, p90 = summarize([x["kernel_sum_ms"] for x in samples], row["batch"])
        row.update(kernel_p10_us_per_star=p10, kernel_median_us_per_star=med,
                   kernel_p90_us_per_star=p90, kernel_count_median=median([x["kernel_count"] for x in samples]),
                   inter_stream_overlap_samples=sum(x["kernel_overlap"] for x in samples))
    with target.open("w", newline="") as file:
        writer = csv.DictWriter(file, (*FIELDS, "plotted_wall", "stamp_shape", "star_list_seed", "peak_allocated_bytes"))
        writer.writeheader()
        writer.writerows(rows)
    target.with_name("kernel_samples.json").write_text(json.dumps({
        ":".join(map(str, k)): samples for k, samples in tracing.items()
    }, indent=2) + "\n")
    peak_csv = target.with_name("peak_fastest.csv")
    cols = ("device", "method", "batch", "peak_allocated_bytes", "peak_reserved_bytes", "error_peak", "error_flux")
    with peak_csv.open("w", newline="") as file:
        writer = csv.DictWriter(file, cols)
        writer.writeheader()
        for p in sorted(peak_results, key=lambda p: p["method"]):
            assert max(p["error_peak"], p["error_flux"]) <= 1e-5
            writer.writerow({k:p[k] for k in cols})
    print(len(rows), "rows", Counter((r["backend"], r["status"]) for r in rows))
    print(len(tracing), "kernel cells")


if __name__ == "__main__":
    main()

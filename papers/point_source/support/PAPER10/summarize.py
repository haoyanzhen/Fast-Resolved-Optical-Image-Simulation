"""Extract per-call Nsight kernel sums and write the PAPER10 comparison table."""
from collections import Counter
import csv
import json
from math import floor, ceil, isfinite
from pathlib import Path
import sqlite3
from statistics import median
import sys

KEY = ("backend", "mode", "method", "batch")
FIELDS = (*KEY, "oversample", "dtype", "status", "reason",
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
            "select start,end,text from NVTX_EVENTS where text like 'paper10:%' order by start"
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
    trace_detail = {}
    rows = {}
    for file in ("cpu_torch", "cpu_jax", "gpu_torch", "gpu_jax", "cpu_anchor", "cpu_axis", "cpu_midpoint"):
        source = raw / f"{file}.json"
        if not source.exists():
            continue
        report = json.loads(source.read_text())
        if "--partial" not in sys.argv and file not in ("cpu_torch", "cpu_anchor"):
            assert report.get("status") == "ok", source
        profiled = file.startswith("gpu")
        timings = trace_ranges(source.with_suffix(".sqlite")) if profiled else {}
        keys_ok = set()
        for row in report["rows"]:
            key = tuple(row[k] for k in KEY)
            out = {k: row.get(k) for k in FIELDS}
            out.update(source=source.name, timing_environment="nsys_cuda_trace" if profiled else "unprofiled",
                       cpu_affinity=";".join(map(str, report["affinity"])))
            if row["status"] == "ok":
                p10, med, p90 = summarize(row["wall_ms"], row["batch"])
                out.update(wall_p10_us_per_star=p10, wall_median_us_per_star=med, wall_p90_us_per_star=p90,
                           observed_peak_error=row["peak_error"], observed_flux_error=row["flux_error"])
                if row["mode"] == "matched":
                    assert max(row["peak_error"], row["flux_error"]) <= 1e-5, row
                if profiled:
                    keys_ok.add(key[1:])
                    samples = timings[key[1:]]
                    p10, med, p90 = summarize([x["kernel_sum_ms"] for x in samples], row["batch"])
                    out.update(kernel_p10_us_per_star=p10, kernel_median_us_per_star=med,
                               kernel_p90_us_per_star=p90,
                               kernel_count_median=median([x["kernel_count"] for x in samples]),
                               inter_stream_overlap_samples=sum(x["kernel_overlap"] for x in samples))
                    trace_detail[":".join(map(str, key))] = samples
            previous = rows.get(key)
            if previous is not None:
                assert file in ("cpu_axis", "cpu_anchor", "cpu_midpoint"), (file, previous, key)
                if previous["status"] == "ok":
                    continue
                assert previous["status"] == "skipped", (file, previous, key)
            rows[key] = out
        assert keys_ok == timings.keys(), (source, keys_ok, timings.keys())
    if "--partial" not in sys.argv:
        required = [
            ("cpu", mode, method, batch)
            for mode in ("fixed", "matched")
            for method, batches in (
                ("fft_xy", (1, 32, 128, 1000, 5000)),
                ("midpoint_2d", (1, 32, 128)),
                ("jax", (1, 32, 128, 1000)),
            )
            for batch in batches
        ]
        assert all(rows[key]["status"] == "ok" for key in required)
        assert len(trace_detail) == 46 and all(len(v) == 7 for v in trace_detail.values())
    with target.open("w", newline="") as file:
        writer = csv.DictWriter(file, FIELDS)
        writer.writeheader()
        writer.writerows(rows.values())
    target.with_name("kernel_samples.json").write_text(json.dumps(trace_detail, indent=2) + "\n")
    print(len(rows), "rows", Counter((r["backend"], r["status"]) for r in rows.values()))


if __name__ == "__main__":
    main()

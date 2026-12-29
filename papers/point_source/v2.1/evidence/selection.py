"""Shared data selection for the paper's timing and memory figures and tables."""
import csv

BATCH_LIMIT = 16_384
FFT_METHODS = {"fft_2d", "fft_xy"}


def read_csv(path):
    with path.open() as handle:
        return list(csv.DictReader(handle))


def timing_records(evidence):
    for name in ("performance-matrix.csv", "paper13.csv", "paper17.csv", "paper22.csv"):
        for row in read_csv(evidence / name):
            if (row["mode"] == "matched" and row["status"] == "ok"
                and 1 <= int(row["batch"]) <= BATCH_LIMIT
                and (name == "paper22.csv" or row["method"] not in FFT_METHODS)):
                yield row


def memory_records(evidence):
    peaks = {}

    def add(device, method, batch, value):
        batch = int(batch)
        if value and 1 <= batch <= BATCH_LIMIT:
            peaks[device, method, batch] = int(float(value))

    for r in read_csv(evidence / "fastest-memory.csv"):
        if r["method"] not in FFT_METHODS:
            add(r["device"], r["method"], r["batch"], r["peak_rss_bytes"] if r["device"] == "cpu"
                else r["jax_peak_in_use_bytes"] if r["method"] == "jax" else r["peak_allocated_bytes"])
    for r in timing_records(evidence):
        if r["backend"] == "cuda":
            add("cuda", r["method"], r["batch"], r.get("peak_allocated_bytes"))
    for name in ("paper13-peak-fastest.csv", "paper17-peaks.csv", "paper22-peaks.csv"):
        for r in read_csv(evidence / name):
            if name != "paper22-peaks.csv" and r["method"] in FFT_METHODS:
                continue
            add(r["device"], r["method"], r["batch"], r.get("peak_rss_bytes")
                if r["device"] == "cpu" else r["peak_allocated_bytes"])
    for r in read_csv(evidence / "library-memory.csv"):
        add(r["backend"], "jax" if r["method"] == "jax_galsim" else r["method"], r["batch"],
            r["rss_peak_bytes"] if r["backend"] == "cpu" else r["peak_allocated_bytes"])
    return peaks


def least_per_star(peaks):
    best = {}
    for (dev, method, batch), num_bytes in peaks.items():
        candidate = num_bytes / (batch * 1024), batch
        key = dev, method
        if key not in best or candidate < best[key]:
            best[key] = candidate
    return best


def library_tail_slopes(evidence):
    """Fit memory = intercept + slope * batch on each library's last three points."""
    from collections import defaultdict
    from statistics import linear_regression

    points = defaultdict(list)
    for row in read_csv(evidence / "library-memory.csv"):
        backend = row["backend"]
        method = "jax" if row["method"] == "jax_galsim" else row["method"]
        peak = row["rss_peak_bytes"] if backend == "cpu" else row["peak_allocated_bytes"]
        batch = int(row["batch"])
        if peak and 1 <= batch <= BATCH_LIMIT:
            points[backend, method].append((batch, int(peak)))
    slopes = {}
    for key, values in points.items():
        assert len(values) >= 3
        batches, peaks = zip(*sorted(values)[-3:])
        slopes[key] = linear_regression(batches, peaks).slope / 1024
    return slopes

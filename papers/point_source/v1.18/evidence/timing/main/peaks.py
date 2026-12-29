"""Extract independent CPU peaks and A100 allocator peaks from the PAPER17 runs."""
from pathlib import Path
from statistics import median
import csv
import json

raw = Path("raw")

def successful(path):
    with path.open() as file:
        report = json.load(file)
    return (row for row in report["rows"] if row["status"] == "ok")

gpu = {}
cpu = {}
for p in sorted(raw.glob("wall_*.json")) + sorted(raw.glob("cuda_peak_*.json")):
    for row in successful(p):
        gpu[row["method"], row["batch"]] = row
for p in sorted(raw.glob("cpu_peak_*.json")):
    for row in successful(p):
        cpu[row["method"], row["batch"]] = row

columns = ["device", "method", "batch", "peak_allocated_bytes", "peak_reserved_bytes",
           "peak_rss_bytes", "error_peak", "error_flux"]

def flatten(source):
    for (method, batch), row in sorted(source.items()):
        point = {column: row.get(column) for column in columns}
        point.update(device=row["backend"], method=method, batch=batch,
                     error_peak=row["peak_error"], error_flux=row["flux_error"])
        assert max(point["error_peak"], point["error_flux"]) <= 1e-5
        yield point

def save(name, rows):
    with Path(name).open("w", newline="") as file:
        writer = csv.DictWriter(file, columns)
        writer.writeheader()
        writer.writerows(rows)

# CPU peaks are scoped to one new process for each measured configuration.
# The GPU allocation highwater mark is reset separately at every configuration.
points = [*flatten(cpu), *flatten(gpu)]
save("peaks.csv", points)
save("peak_batch1000.csv", [row for row in points if row["batch"] == 1000])

# Identify the fastest within this run. The paper also compares the existing
# controls, so their final minima should be looked up by device/method/batch.
best = {}
for path in (raw / "cpu.json", raw / "wall_fft.json", raw / "wall_extra.json"):
    for row in successful(path):
        key = row["backend"], row["method"]
        score = median(row["wall_ms"]) / row["batch"]
        if key not in best or score < best[key][0]:
            best[key] = score, row["batch"]
save("peak_fastest.csv", [r for r in points if r["batch"] == best[r["device"], r["method"]][1]])

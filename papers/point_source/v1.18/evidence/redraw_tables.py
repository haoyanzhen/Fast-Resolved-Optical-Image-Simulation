import csv
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from selection import memory_records, timing_records

manuscript = Path(__file__).resolve().parent.parent
evidence = manuscript / "evidence"
line_end = chr(92) * 2
methods = (
    ("fft_2d", "二维 FFT", "$(32,1.5)$"), ("fft_xy", "双轴 FFT", "$(32,1.5)$"),
    ("midpoint_2d", "二维数值积分", "128"), ("midpoint_xy", "双轴数值积分", "128"),
    ("taylor", "二维泰勒积分", "$(5,4)$"), ("taylor_separable", "双轴泰勒积分", "$(5,4)$"),
    ("erf", "erf 积分", "—"), ("galsim_fft", "GalSim FFT", "—"),
    ("galsim_real", "GalSim 实空间", "—"), ("jax", "JAX-GalSim", "2"),
)


def best_wall():
    points = {}
    for row in timing_records(evidence):
        if row["plotted_wall"] == "yes" and row["wall_median_us_per_star"]:
            points[row["backend"], row["method"], int(row["batch"])] = row
    best = {}
    for (backend, method, batch), row in points.items():
        time = float(row["wall_median_us_per_star"])
        key = backend, method
        if key not in best or time < best[key][0]:
            best[key] = time, batch
    return best


def format_best(best, backend, method):
    if (backend,method) not in best:
        return ["—", "—"]
    t, batch = best[backend,method]
    decimals = 2 if backend == "cuda" else 1
    return [f"{t:,.{decimals}f}", f"{batch:,}"]


def performance_table(best):
    p = manuscript/"tables/performance-main.tex"
    t = p.read_text()
    a = t.index(r"\hline"+chr(10)+"二维 FFT")
    b = t.index(r"\hline"+chr(10)+r"\end{tabular}",a+len(r"\hline"))
    rows = []
    for key,label,setting in methods:
        rows.append(" & ".join([label,setting]+format_best(best,"cpu",key)+format_best(best,"cuda",key))+" "+line_end)
    p.write_text(t[:a]+r"\hline"+chr(10)+chr(10).join(rows)+chr(10)+t[b:])


def peak_table(best):
    source = memory_records(evidence)
    rows = []
    for key, label, setting in methods:
        fields = [label, setting]
        for device in ("cpu", "cuda"):
            time, _ = format_best(best, device, key)
            if time == "—":
                fields.extend(["—", "—", "—"])
                continue
            batch = best[device, key][1]
            peak_count = 1 if key in ("galsim_fft", "galsim_real") else batch
            peak_bytes = source.get((device, key, peak_count))
            precision = 0 if device == "cuda" else 1
            peak = f"{int(float(peak_bytes)) / 2**20:,.{precision}f}" if peak_bytes else "—"
            count = f"{(peak_count + 500) // 1000}k" if peak_count > 1000 else str(peak_count)
            fields.extend([time, count, peak])
        rows.append(" & ".join(fields) + " " + line_end)

    path = manuscript / "tables/memory-appendix.tex"
    table = path.read_text()
    first = table.index("二维 FFT &")
    last = table.index(r"\hline", first)
    path.write_text(table[:first] + "\n".join(rows) + "\n" + table[last:])


def two_significant(value):
    value = Decimal(value)
    rounded = value.quantize(Decimal(1).scaleb(value.adjusted() - 1), rounding=ROUND_HALF_UP)
    if rounded >= 100:
        exponent = rounded.adjusted()
        return rf"\({rounded.scaleb(-exponent):.1f}\times10^{{{exponent}}}\)"
    return f"{rounded:f}"


def archiver_table():
    with (evidence / "archiver-performance.csv").open(newline="") as stream:
        rows = []
        for record in csv.DictReader(stream):
            exponent = f"{float(record['worst_peak_relative']):.2e}".split("e")
            residual = rf"\({exponent[0]}\times10^{{{int(exponent[1])}}}\)"
            templates = int(record["templates"])
            fields = [
                f"{int(record['phases_per_axis']):,}", residual,
                two_significant(Decimal(record["build_ms"]) / 1000),
                two_significant(Decimal(templates * 16 * 16 * 4) / 2**30),
                f"{float(record['stars_per_template']):.2f}",
            ]
            rows.append(" & ".join(fields) + " " + line_end)
    path = manuscript / "tables/archiver-appendix.tex"
    table = path.read_text()
    first = table.index("128 &")
    last = table.index(r"\hline", first)
    path.write_text(table[:first] + "\n".join(rows) + "\n" + table[last:])


if __name__ == "__main__":
    best = best_wall()
    performance_table(best)
    peak_table(best)
    archiver_table()
    for key in sorted(best):
        print(*key,*best[key])

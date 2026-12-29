"""Redraw manuscript timing plots from the archived evidence CSVs."""

import argparse
import csv
from pathlib import Path
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import LogFormatterMathtext, LogLocator, NullFormatter, NullLocator
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evidence"))
from selection import BATCH_LIMIT, least_per_star, library_tail_slopes, memory_records, timing_records


STYLES = {
    "fft_2d": ("2D FFT", "#224b8f", "s", "--"),
    "fft_xy": ("Two-axis FFT", "#224b8f", "o", "-"),
    "midpoint_2d": ("2D midpoint", "#a33b79", "s", "--"),
    "midpoint_xy": ("Two-axis midpoint", "#a33b79", "o", "-"),
    "taylor": ("2D Taylor", "#a35c11", "s", "--"),
    "taylor_separable": ("Two-axis Taylor", "#a35c11", "o", "-"),
    "erf": ("erf", "#087b60", "o", "-"),
    "galsim_fft": ("GalSim FFT", "#555960", "D", "-"),
    "galsim_real": ("GalSim real-space", "#555960", "D", "--"),
    "jax": ("JAX-GalSim FFT", "#555960", "D", "-."),
}
DISPLAY_ORDER = (
    "fft_2d", "midpoint_2d", "taylor", "galsim_fft", "galsim_real",
    "fft_xy", "midpoint_xy", "taylor_separable", "erf", "jax",
)
OUR_2D = ("fft_2d", "midpoint_2d", "taylor")
OUR_TWO_AXIS = ("fft_xy", "midpoint_xy", "taylor_separable", "erf")
EXTENSION_STYLES = {
    method: (label, *STYLES[base][1:])
    for method, label, base in (
        ("fft_xy", "FFT", "fft_xy"),
        ("midpoint_xy", "Midpoint", "midpoint_xy"),
        ("taylor_xy", "Taylor", "taylor_separable"),
    )
}
PIXEL_SCENES = (
    ("pixel_shared_separable", "(a) Shared, separable"),
    ("pixel_shared_coupled", "(b) Shared, coupled"),
    ("pixel_varying_coupled", "(c) Pixel-varying, coupled"),
)
EXTENDED_SCENES = tuple(
    (f"extended_k{side}", f"({letter}) $K={side}$")
    for letter, side in zip("abcd", (16, 32, 64, 128))
)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "pdf.fonttype": 42,
    "axes.linewidth": 0.7,
    "grid.linewidth": 0.55,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
})


def read_csv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def draw_curve(ax, rows, prefix, style, spread=True, open_marker=False):
    _, color, marker, linestyle = style
    rows = sorted(rows, key=lambda row: int(row["batch"]))
    batches = [int(row["batch"]) for row in rows]
    assert len(batches) == len(set(batches)), prefix
    values = [float(row[f"{prefix}_median"]) for row in rows]
    ax.loglog(batches, values, color=color, marker=marker, linestyle=linestyle,
              ms=5.3 if open_marker else 4.0, lw=1.0 if open_marker else 1.35,
              mfc="none" if open_marker else color, alpha=0.56 if open_marker else 1.0)
    if spread:
        ax.fill_between(batches, [float(row[f"{prefix}_low"]) for row in rows],
                        [float(row[f"{prefix}_high"]) for row in rows],
                        color=color, alpha=0.15, linewidth=0)


def timing_rows(rows, backend, method, metric):
    by_batch = {}
    for row in rows:
        if (row["backend"], row["method"]) != (backend, method):
            continue
        if metric == "wall" and row["plotted_wall"] != "yes":
            continue
        median = row.get(f"{metric}_median_us_per_star")
        if median and math.isfinite(float(median)) and float(median) > 0:
            # Input files are ordered from historical to latest runs.
            by_batch[int(row["batch"])] = {
                "batch": row["batch"],
                f"{metric}_median": median,
                f"{metric}_low": row.get(f"{metric}_p10_us_per_star") or median,
                f"{metric}_high": row.get(f"{metric}_p90_us_per_star") or median,
            }
    return list(by_batch.values())


def batch_ticks(ax, exponents):
    exponents = (*exponents, int(math.log2(BATCH_LIMIT)))
    ticks = [2**power for power in exponents]
    ax.set_xscale("log", base=2)
    ax.set_xticks(ticks, [rf"$2^{{{power}}}$" for power in exponents])


def axis_format(ax, ylabel=None, xlabel=None, exponents=(0, 4, 8, 11)):
    batch_ticks(ax, exponents)
    ax.set_xlim(.85, 20480)
    ax.tick_params(axis="x", labelsize=8.2)
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_major_locator(LogLocator(base=10, numticks=8))
    ax.grid(which="major", color=".88")
    ax.set_axisbelow(True)
    if ylabel:
        ax.set_ylabel(ylabel)
    if xlabel:
        ax.set_xlabel(xlabel)


def legend_items(styles, methods, force_line=None):
    handles = []
    for method in methods:
        label, color, marker, line = styles[method]
        handles.append(Line2D([], [], color=color, marker=marker,
                              linestyle=force_line or line, ms=4.4, lw=1.25,
                              label=label))
    return handles


def minimum_time_plot(ax, minima):
    short_labels = {
        "fft_2d": "2D FFT", "midpoint_2d": "2D mid.", "taylor": "2D Taylor",
        "galsim_fft": "GalSim FFT", "galsim_real": "GalSim real",
        "fft_xy": "2-axis FFT", "midpoint_xy": "2-axis mid.",
        "taylor_separable": "2-axis Taylor", "erf": "erf", "jax": "JAX-GalSim",
    }
    methods = [method for method in DISPLAY_ORDER if method in minima]
    values = [minima[method] for method in methods]
    floor = 10 ** math.floor(math.log10(min(values)) - .18)
    ax.bar(range(len(methods)), [value - floor for value in values], bottom=floor,
           color=[STYLES[method][1] for method in methods], width=.67)
    ax.set_yscale("log")
    ax.set_ylim(floor, max(values) * 3.7)
    ax.set_xlim(-.75, len(methods) + .55)
    ax.yaxis.set_major_locator(LogLocator(base=10, numticks=7))
    ax.yaxis.set_ticks_position("right")
    ax.tick_params(axis="y", labelsize=8.2)
    ax.set_xticks(range(len(methods)), [short_labels[method] for method in methods],
                  rotation=55, ha="right", rotation_mode="anchor", fontsize=7.3)
    for index, value in enumerate(values):
        # Round before switching to plain integers for three-digit labels.
        shown = format(value, "#.2g").removesuffix(".")
        if 100 <= float(shown) < 1000:
            shown = f"{float(shown):.0f}"
        offset = (0, 3)
        if "e" in shown:
            mantissa, exponent = shown.split("e")
            shown = rf"${mantissa}\times10^{{{int(exponent)}}}$"
            offset = (-3, 3)
        ax.annotate(shown, (index, value), xytext=offset, textcoords="offset points",
                    ha="center", va="bottom", fontsize=7.6)
    ax.grid(axis="y", which="major", color=".88")
    ax.set_axisbelow(True)
    ax.set_title(r"Minimum ($\mu$s/star)", fontsize=10, pad=6)


def performance_plot(rows, out):
    fig, axes = plt.subplots(2, 2, figsize=(7.55, 7.6), width_ratios=(1.8, 1))
    fig.subplots_adjust(left=.108, right=.94, bottom=.19, top=.95, wspace=.17, hspace=.53)
    for (ax, bar_ax), backend, title in zip(axes, ("cpu", "cuda"), ("(a) Xeon CPU", "(b) A100 CUDA")):
        minima = {}
        for method, style in STYLES.items():
            observed = timing_rows(rows, backend, method, "wall")
            if not observed:
                continue
            draw_curve(ax, observed, "wall", style)
            minima[method] = min(float(row["wall_median"]) for row in observed)
        ax.set_title(title, loc="left", pad=6, fontweight="bold")
        axis_format(ax, ylabel=r"Wall time ($\mu$s/star)", xlabel="Stars per batch",
                    exponents=(0, 2, 4, 6, 8, 10, 12))
        minimum_time_plot(bar_ax, minima)
    fig.legend(handles=legend_items(STYLES, DISPLAY_ORDER), loc="lower center",
               bbox_to_anchor=(.51, .02), ncols=5, fontsize=8.4, frameon=False,
               columnspacing=1.0, handletextpad=.45, handlelength=1.9)
    fig.savefig(out / "revision-performance.pdf")
    plt.close(fig)


def kernel_plot(rows, out):
    fig, axes = plt.subplots(1, 2, figsize=(7.55, 3.72))
    fig.subplots_adjust(left=.12, right=.956, bottom=.32, top=.86, wspace=.36)
    for ax, methods, title in zip(
        axes, (OUR_2D, OUR_TWO_AXIS), ("(a) Two-dimensional", "(b) Two-axis")
    ):
        for method in methods:
            walls = timing_rows(rows, "cuda", method, "wall")
            kernels = timing_rows(rows, "cuda", method, "kernel")
            common = {int(row["batch"]) for row in walls} & {int(row["batch"]) for row in kernels}
            assert common, method
            for metric, data in (("wall", walls), ("kernel", kernels)):
                selected = [row for row in data if int(row["batch"]) in common]
                draw_curve(ax, selected, metric, STYLES[method], spread=False,
                           open_marker=metric == "kernel")
        ax.set_title(title, loc="left", pad=6, fontweight="bold")
        axis_format(ax, ylabel=r"Time ($\mu$s/star)",
                    xlabel="Stars per batch")
    method_handles = [
        Line2D([], [], color=STYLES[key][1], lw=2.0, label=label)
        for key, label in (("fft_2d", "FFT"), ("midpoint_2d", "Midpoint"),
                           ("taylor", "Taylor"), ("erf", "erf"))
    ]
    timing_handles = [
        Line2D([], [], color=".25", marker="o", linestyle="none", mfc=fill,
               ms=5.1, label=label)
        for fill, label in ((".25", "Host-to-host wall"), ("none", "Kernel sum"))
    ]
    fig.legend(handles=method_handles + timing_handles, loc="lower center",
               bbox_to_anchor=(.55, .035), ncols=3, fontsize=8.7, frameon=False,
               columnspacing=1.35, handletextpad=.5, handlelength=1.8)
    fig.savefig(out / "revision-timing-kernel.pdf")
    plt.close(fig)


def extension_plot(rows, scenes, out, filename, one_row):
    grid = (1, 3) if one_row else (2, 2)
    height = 3.27 if one_row else 5.28
    fig, axes = plt.subplots(*grid, figsize=(7.55, height), sharey=True)
    fig.subplots_adjust(left=.11, right=.975, bottom=.285 if one_row else .165, top=.88,
                        wspace=.25, hspace=.5)
    for index, (ax, (scene, title)) in enumerate(zip(axes.flat, scenes)):
        for method, style in EXTENSION_STYLES.items():
            selected = [r for r in rows if r["scene"] == scene
                        and r["method"] == method and r["scope"] == "device"]
            assert len(selected) == (10 if one_row else 8), (scene, method)
            data = []
            for row in selected:
                batch = int(row["batch_size"])
                data.append({
                    "batch": batch,
                    "time_median": float(row["median_ms"]) * 1000 / batch,
                    "time_low": float(row["p25_ms"]) * 1000 / batch,
                    "time_high": float(row["p75_ms"]) * 1000 / batch,
                })
            draw_curve(ax, data, "time", style)
        ax.set_title(title, loc="left", pad=6, fontsize=9.3, fontweight="bold")
        axis_format(ax,
                    ylabel=r"CUDA event time ($\mu$s/source)" if index % grid[1] == 0 else None,
                    xlabel="Sources per batch" if one_row or index >= grid[1] else None)
        ax.tick_params(axis="x", labelsize=8.2)
    fig.legend(handles=legend_items(EXTENSION_STYLES, EXTENSION_STYLES), loc="lower center",
               bbox_to_anchor=(.545, .018), ncols=3, fontsize=9, frameon=False,
               handletextpad=.5, handlelength=2.2)
    fig.savefig(out / filename)
    plt.close(fig)


def memory_plot(evidence, out):
    values = {key: value for key, (value, _) in least_per_star(memory_records(evidence)).items()}
    values.update(library_tail_slopes(evidence))
    fig, axes = plt.subplots(1, 2, figsize=(7.55, 4.00))
    fig.subplots_adjust(left=.20, right=.95, bottom=.15, top=.92, wspace=.84)
    for ax, dev, title, label in zip(
        axes, ("cpu", "cuda"), ("(a) Xeon CPU", "(b) A100 CUDA"), ("Host memory (KiB/star)", "GPU memory (KiB/star)")
    ):
        keys = [m for m in STYLES if (dev, m) in values]
        measured = [values[dev, m] for m in keys]
        left = 10 ** math.floor(math.log10(min(measured)) - .15)
        ax.barh(range(len(keys)), [value-left for value in measured], left=left,
                color=[STYLES[m][1] for m in keys], height=.58)
        ax.set_yticks(range(len(keys)), [STYLES[m][0] for m in keys], fontsize=7.5)
        ax.invert_yaxis()
        ax.set_xscale("log")
        ax.set_xlim(left, max(measured)*3.8)
        ax.xaxis.set_major_locator(LogLocator(base=10, numticks=5))
        ax.xaxis.set_major_formatter(LogFormatterMathtext())
        ax.xaxis.set_minor_locator(NullLocator())
        ax.grid(axis="x", which="major", color=".88")
        ax.set_axisbelow(True)
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_xlabel(label, fontsize=8.5)
        for i, m in enumerate(keys):
            val = values[dev, m]
            inside = val > max(measured) / 2
            ax.annotate(f"{val:,.1f}", (val, i), xytext=(-3 if inside else 3, 0),
                        textcoords="offset points", ha="right" if inside else "left",
                        va="center", color="white" if inside else "black", fontsize=7.1)
    fig.savefig(out / "revision-memory.pdf")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    records = list(timing_records(args.evidence))
    memory_plot(args.evidence, args.output)
    performance_plot(records, args.output)
    kernel_plot(records, args.output)
    extension_plot(read_csv(args.evidence / "pixel-response-performance.csv"),
                   PIXEL_SCENES, args.output, "revision-pixel-response.pdf", one_row=True)
    extension_plot(read_csv(args.evidence / "extended-source-performance.csv"),
                   EXTENDED_SCENES, args.output, "revision-extended-source.pdf", one_row=False)

"""Plot measured CUDA batch and stamp scaling from JSON benchmark results.

Run from the repository root, with the current shape sweep and matched controls:
python -m test.benchmark.plot_cuda_scaling \
    shape-sweep-results.json control-results.json --output-dir figures
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter


METHODS = {
    "fft32": ("FFT · 32×", "#25856d", "^", "--"),
    "taylor": ("Original Taylor", "#5368a6", "v", "--"),
    "erf": ("erf", "#b24c49", "D", "--"),
    "separable64": ("Separable sum · 64×", "#056589", "o", "-"),
    "taylor_separable": ("Separable Taylor · 2nd order", "#883f90", "s", "-"),
}
SQUARES = ((16, 16), (32, 32), (64, 64), (128, 128))
RECTANGLES = ((16, 64), (64, 16))
SHAPES = SQUARES + RECTANGLES
FIXED_BATCHES = (32, 8192)


def load_results(paths):
    records = {}
    identity = None
    for path in paths:
        payload = json.loads(path.read_text())
        meta = payload["metadata"]
        current = tuple(meta[k] for k in ("gpu", "torch", "cuda", "psf_sha256"))
        if identity is not None and current != identity:
            raise ValueError(f"{path} uses a different GPU, runtime or PSF")
        identity = current
        for row in payload["performance"]:
            method = row["method"]
            if method not in METHODS:
                continue
            shape, batch = tuple(row["shape"]), row["batch"]
            key = (method, shape, batch)
            if key in records:
                raise ValueError(f"Duplicate timing point: {key}")
            records[key] = row
    return records, identity[0]


def latency_us(row):
    return 1000 * row["wall_median_ms"] / row["batch"]


def allocated_mib(row):
    return (row["allocated_peak_bytes"] - row["allocated_baseline_bytes"]) / 2**20


def style(method):
    label, color, marker, pattern = METHODS[method]
    return dict(label=label, color=color, marker=marker, linestyle=pattern,
                linewidth=1.75, markersize=4.5)


def legend(fig, records):
    present = {method for method, _, _ in records}
    handles = [Line2D([], [], **style(method)) for method in METHODS if method in present]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.89),
               ncol=len(handles), frameon=False, handletextpad=0.45, columnspacing=1.3)


def decorate(fig, title, detail, note):
    fig.text(0.075, 0.966, title, size=23, weight="bold", va="top")
    fig.text(0.075, 0.911, detail, size=10.5, color="#435264", va="top")
    fig.text(0.075, 0.025, note, size=9, color="#435264", va="bottom")


def axis_base(ax):
    ax.set_yscale("log")
    ax.grid(axis="y", which="major", color="#dce4eb", linewidth=0.75)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=3, color="#91a1b3")
    ax.set_axisbelow(True)


def batch_figure(records, gpu):
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))
    fig.subplots_adjust(left=0.085, right=0.98, bottom=0.17, top=0.765, wspace=0.26)
    decorate(fig, "CUDA scaling by batch size",
             f"{gpu}  |  float32  |  16 × 16 stamps  |  three-Gaussian PSF",
             "Time per star = median synchronized batch wall time ÷ batch size. "
             "Memory is peak PyTorch allocation above baseline. Curves end at the last measured batch.")
    legend(fig, records)
    for method in METHODS:
        rows = sorted((row for (name, shape, _), row in records.items()
                       if name == method and shape == (16, 16)), key=lambda row: row["batch"])
        if not rows:
            continue
        for ax, metric in zip(axes, (latency_us, allocated_mib)):
            ax.plot([row["batch"] for row in rows], [metric(row) for row in rows], **style(method))
    for ax, title, ylabel in zip(axes, ("Per-star time", "Peak allocation"),
                                 ("Time per star (µs)", "Extra allocated (MiB)")):
        axis_base(ax)
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(FuncFormatter(format_batch))
        ax.set(xlabel="Stars per batch", ylabel=ylabel)
        ax.set_title(title, loc="left", weight="bold", pad=9)
    return fig


def format_batch(value, _):
    if value >= 1_000_000:
        return f"{value / 1_000_000:g}M"
    if value >= 1_000:
        return f"{value / 1_000:g}k"
    return f"{value:g}"


def shape_figure(records, gpu):
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 7.2), sharex=True, sharey="row")
    fig.subplots_adjust(left=0.085, right=0.98, bottom=0.125, top=0.79, wspace=0.12, hspace=0.23)
    decorate(fig, "CUDA scaling by stamp dimensions",
             f"{gpu}  |  float32  |  two fixed batch sizes  |  three-Gaussian PSF",
             "Missing points exceed the control run's memory budget or use an unsupported rectangular axis order.\n"
             "Time uses synchronized wall-clock medians. Memory is peak PyTorch allocation above baseline.")
    legend(fig, records)
    labels = [f"{height}×{width}" for height, width in SHAPES]
    for column, batch in enumerate(FIXED_BATCHES):
        axes[0, column].set_title(f"{batch:,} stars per batch", loc="left", weight="bold", pad=9)
        for ax, metric in zip(axes[:, column], (latency_us, allocated_mib)):
            axis_base(ax)
            for method in METHODS:
                points = [records.get((method, shape, batch)) for shape in SHAPES]
                values = [metric(row) if row is not None else float("nan") for row in points]
                ax.plot(range(len(SQUARES)), values[:len(SQUARES)], **style(method))
                markers = {**style(method), "linestyle": "none"}
                ax.plot(range(len(SQUARES), len(SHAPES)), values[len(SQUARES):], **markers)
            ax.axvline(len(SQUARES) - 0.5, color="#bac6cf", linestyle=":", linewidth=0.9)
            ax.set_xticks(range(len(SHAPES)), labels)
        axes[1, column].set_xlabel("Stamp dimensions (height × width)")
    axes[0, 0].set_ylabel("Time per star (µs)")
    axes[1, 0].set_ylabel("Extra allocated (MiB)")
    return fig


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="+", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    records, gpu = load_results(args.results)
    if not records:
        parser.error("no supported performance records found")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    # 分别绘制批量和 stamp 尺寸的性能曲线
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10,
                         "text.color": "#152437", "axes.labelcolor": "#24354a",
                         "xtick.color": "#435264", "ytick.color": "#435264",
                         "axes.edgecolor": "#aab8c4", "figure.facecolor": "white"}):
        for name, draw in (("cuda-batchsize", batch_figure), ("cuda-stamp-shape", shape_figure)):
            figure = draw(records, gpu)
            output = args.output_dir / f"{name}.png"
            figure.savefig(output, dpi=200)
            plt.close(figure)
            print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

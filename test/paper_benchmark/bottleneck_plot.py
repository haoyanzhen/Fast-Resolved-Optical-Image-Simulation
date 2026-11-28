"""Render latency and transfer controls from bottleneck.py JSON outputs."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


STYLES = {
    "taylor": ("2D Taylor", "#1f77b4"),
    "fft_separable": ("FFT separable sum", "#d62728"),
    "taylor_separable": ("Taylor separable", "#2ca02c"),
    "erf": ("erf", "#9467bd"),
}


def median(section, key):
    return section[key]["median_us"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("timing", type=Path)
    parser.add_argument("graph", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    timing = json.loads(args.timing.read_text())
    graph = json.loads(args.graph.read_text())
    rows = [row for row in timing["rows"] if row["status"] == "ok"]
    fig, ((latency, transfers), (outputs, replay)) = plt.subplots(
        2, 2, figsize=(12, 7.7), layout="constrained",
    )
    for method, (label, color) in STYLES.items():
        series = sorted((r for r in rows if r["method"] == method), key=lambda r: r["batch"])
        n = [r["batch"] for r in series]
        latency.loglog(n, [median(r["wall"], "original_pageable_wall") / r["batch"] for r in series],
                       "o-", color=color, label=label)
        latency.loglog(n, [median(r["events"], "resident_event") / r["batch"] for r in series],
                       "o--", color=color, alpha=0.8)
    latency.set(title="Original wall (solid) and resident event (dashed)",
                xlabel="Stars per batch", ylabel="µs per star")
    latency.legend(fontsize=8)

    # 分开绘制主机操作和传输对照
    controls = (
        ("d2h_original_cpu_materialize_wall", "D2H materialize with .cpu()", "#c65136"),
        ("d2h_pageable_preallocated_wall", "D2H reused pageable", "#8d6c5d"),
        ("d2h_pinned_preallocated_wall", "D2H reused pinned", "#25649b"),
        ("host_anon_map_touch_unmap", "Anonymous map + first touch + unmap", "#b58026"),
        ("h2d_pageable_preallocated_wall", "H2D reused device destination", "#43956a"),
        ("host_allocator_pageable_warm", "Warm host tensor allocation", "#7661a5"),
        ("idle_device_synchronize", "Idle device synchronization", "#41464c"),
    )
    batches = sorted(map(int, timing["transfers"]))
    for key, label, color in controls:
        points = [median(timing["transfers"][str(batch)]["wall"], key) for batch in batches]
        transfers.loglog(batches, points, "o-", label=label, color=color)
    transfers.set(title="Isolated transfer and host controls", xlabel="Stars per batch", ylabel="µs per batch")
    transfers.legend(fontsize=7)

    x = np.arange(len(STYLES))
    subset = {row["method"]: row for row in rows if row["batch"] == 5000}
    groups = (
        ("original_pageable_wall", "Original .cpu()", "#385d81"),
        ("roundtrip_reused_pageable_out_wall", "Reused pageable", "#7493ae"),
        ("roundtrip_reused_pinned_out_wall", "Reused pinned", "#579f91"),
        ("resident_wall", "GPU resident", "#d1a471"),
    )
    for index, (key, label, color) in enumerate(groups):
        values = [median(subset[method]["wall"], key) for method in STYLES]
        outputs.bar(x + (index - 1.5) * 0.20, values, width=0.18, label=label, color=color)
    outputs.set(xticks=x, xticklabels=[label for label, _ in STYLES.values()],
                title="Whole-task output placement, 5,000 stars", ylabel="µs per batch")
    outputs.tick_params(axis="x", labelrotation=12)
    outputs.legend(fontsize=8)

    for method, (label, color) in STYLES.items():
        series = sorted((row for row in graph["rows"] if row["method"] == method), key=lambda r: r["batch"])
        speedup = [median(row["events"], "eager") / median(row["events"], "graph_replay") for row in series]
        replay.semilogx([r["batch"] for r in series], speedup, "o-", color=color, label=label)
    replay.axhline(1.0, color="0.4", linewidth=1)
    replay.set(title="CUDA Graph replay, fixed resident input", xlabel="Stars per batch",
               ylabel="Eager / graph event time")
    replay.legend(fontsize=8)
    for axis in (latency, transfers, outputs, replay):
        axis.grid(axis="y", alpha=0.24)
    fig.suptitle("A100 80 GB PCIe | Gaussian FWHM 1.5 px, 16×16, float64")
    fig.savefig(args.output, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()

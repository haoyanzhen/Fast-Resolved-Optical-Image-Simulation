"""Summarize same-host CPU/CUDA PSF benchmark results and quantify batching."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


KEY_FIELDS = ("method", "psf", "shape", "batch", "dtype", "fwhm", "serial")
FAST_METHODS = ("taylor", "fft", "taylor_separable", "fft_separable", "erf")


def index_rows(payload):
    rows = {}
    for row in payload["rows"]:
        key = tuple(tuple(row[name]) if name == "shape" else row[name] for name in KEY_FIELDS)
        if key in rows:
            raise ValueError(f"duplicated performance cell: {key}")
        rows[key] = row
    return rows


def wall_per_star(row):
    if row and row["status"] == "ok":
        return row["wall"]["median_ms_per_star"]
    return None


def relative_error(row):
    if row and row["status"] == "ok":
        return row.get("sampled_error", {}).get("max_abs_pixel_over_reference_peak")
    return None


def ratio(numerator, denominator):
    if numerator is None or denominator is None or denominator <= 0:
        return None
    return numerator / denominator


def merge(cpu_rows, cuda_rows):
    pairs = []
    for key in dict.fromkeys([*cpu_rows, *cuda_rows]):
        cpu = cpu_rows.get(key)
        cuda = cuda_rows.get(key)
        cpu_wall = wall_per_star(cpu)
        cuda_wall = wall_per_star(cuda)
        events = cuda.get("device_events", {}) if cuda and cuda_wall is not None else {}
        kernel = cuda.get("cuda_kernels_profile", {}) if cuda and cuda_wall is not None else {}
        memory = cuda.get("cuda_memory_wall", {}) if cuda and cuda_wall is not None else {}
        pairs.append({
            **dict(zip(KEY_FIELDS, key)),
            "cpu_status": cpu["status"] if cpu else "absent",
            "cpu_reason": cpu.get("reason") if cpu else None,
            "cuda_status": cuda["status"] if cuda else "absent",
            "cuda_reason": cuda.get("reason") if cuda else None,
            "cpu_wall_median_ms_per_star": cpu_wall,
            "cuda_wall_median_ms_per_star": cuda_wall,
            "cpu_wall_over_cuda_wall": ratio(cpu_wall, cuda_wall),
            "cuda_event_median_ms_per_star": events.get("median_ms_per_star"),
            "cuda_event_over_cuda_wall": ratio(events.get("median_ms_per_star"), cuda_wall),
            "cuda_mean_kernel_sum_ms_per_batch": kernel.get("mean_kernel_sum_ms_per_call"),
            "cuda_wall_peak_allocated_bytes": memory.get("peak_allocated_bytes"),
            "cuda_wall_peak_reserved_bytes": memory.get("peak_reserved_bytes"),
            "cpu_sample_peak_relative_error": relative_error(cpu),
            "cuda_sample_peak_relative_error": relative_error(cuda),
        })
    return pairs


def contributions(cpu_rows, cuda_rows):
    comparisons = []
    for method in FAST_METHODS:
        key = (method, "gaussian", (16, 16), 32, "float64", 1.5)
        cpu_serial = wall_per_star(cpu_rows.get((*key, True)))
        cpu_batch = wall_per_star(cpu_rows.get((*key, False)))
        cuda_serial = wall_per_star(cuda_rows.get((*key, True)))
        cuda_batch = wall_per_star(cuda_rows.get((*key, False)))
        comparisons.append({
            "method": method,
            "cpu_serial_wall_ms_per_star": cpu_serial,
            "cpu_batch_wall_ms_per_star": cpu_batch,
            "cuda_serial_wall_ms_per_star": cuda_serial,
            "cuda_batch_wall_ms_per_star": cuda_batch,
            "cpu_batching_speedup": ratio(cpu_serial, cpu_batch),
            "cuda_batching_speedup": ratio(cuda_serial, cuda_batch),
            "device_change_after_batching_speedup": ratio(cpu_batch, cuda_batch),
            "cpu_serial_to_cuda_batch_speedup": ratio(cpu_serial, cuda_batch),
        })
    return comparisons


def separability(cpu_rows, cuda_rows):
    """比较各类方法在固定默认配置下的相对耗时。"""
    comparisons = []
    for device, rows in (("cpu", cpu_rows), ("cuda", cuda_rows)):
        for method in ("taylor", "fft"):
            other = f"{method}_separable"
            for batch in (1, 32, 1000):
                suffix = ("gaussian", (16, 16), batch, "float64", 1.5, False)
                full = rows.get((method, *suffix))
                reduced = rows.get((other, *suffix))
                original = wall_per_star(full)
                updated = wall_per_star(reduced)
                comparisons.append({
                    "device": device,
                    "family": method,
                    "batch": batch,
                    "two_dimensional_method": method,
                    "separable_method": other,
                    "two_dimensional_wall_ms_per_star": original,
                    "separable_wall_ms_per_star": updated,
                    "ratio_full_over_separable": ratio(original, updated),
                    "two_dimensional_sample_peak_relative_error": relative_error(full),
                    "separable_sample_peak_relative_error": relative_error(reduced),
                })
    return comparisons


def fmt(value, digits=4):
    return "—" if value is None else f"{value:.{digits}g}"


def write_report(output, result):
    lines = [
        "# 同机 CPU / CUDA 性能比较",
        "",
        f"CPU 为 {result['cpu_label']}，CUDA 为 {result['cuda_label']}。"
        "同一行的比值使用相同 PSF、星表、尺寸、dtype、算法和批次配置的墙钟中位数。",
        "",
        "CUDA 墙钟包含输入转到设备与结果返回主机。设备事件区间使用设备驻留输入输出。"
        "两者之差还受主机提交、等待和计时口径影响，原始 JSON 保留设备驻留主机墙钟和抽测 kernel 时长。",
        "",
        "## 圆高斯 16×16、float64 的代表点",
        "",
        "| 批量 | 方法 | CPU 墙钟 ms/星 | CUDA 墙钟 ms/星 | CPU / CUDA | CUDA 事件 / 墙钟 | CUDA 峰值 allocated MiB |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    anchors = [
        row for row in result["paired_cells"] if row["psf"] == "gaussian"
        and tuple(row["shape"]) == (16, 16) and row["dtype"] == "float64"
        and row["batch"] in (1, 32, 1000) and not row["serial"]
        and (row["cpu_status"] == "ok" or row["cuda_status"] == "ok")
    ]
    for row in sorted(anchors, key=lambda row: (row["batch"], row["method"])):
        peak = row["cuda_wall_peak_allocated_bytes"]
        lines.append(
            f"| {row['batch']} | {row['method']} | {fmt(row['cpu_wall_median_ms_per_star'])} | "
            f"{fmt(row['cuda_wall_median_ms_per_star'])} | {fmt(row['cpu_wall_over_cuda_wall'])} | "
            f"{fmt(row['cuda_event_over_cuda_wall'])} | {fmt(peak / 2**20 if peak is not None else None)} |"
        )

    lines += [
        "", "## 批处理和设备的收益", "",
        "串行臂将 32 颗相同的星逐颗调用并组装，批处理臂一次提交同一批输入。"
        "CUDA 串行臂一次上传输入、一次取回组装的结果，因此比值刻画批处理运算和提交收益。",
        "",
        "| 方法 | CPU 串行 / 批处理 | CUDA 串行 / 批处理 | CPU 批处理 / CUDA 批处理 | CPU 串行 / CUDA 批处理 |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in result["batching_contributions"]:
        lines.append(
            f"| {row['method']} | {fmt(row['cpu_batching_speedup'])} | {fmt(row['cuda_batching_speedup'])} | "
            f"{fmt(row['device_change_after_batching_speedup'])} | {fmt(row['cpu_serial_to_cuda_batch_speedup'])} |"
        )

    lines += [
        "", "## 二维和分轴算法", "",
        "下表保留各方法默认参数和对应输入的峰值归一化残差。FFT 路径默认超采样为 32，"
        "FFT 分轴求和为 64，速度比对应这两套固定配置。精度门槛匹配另行评估。",
        "",
        "| 设备 | 方法族 | 批量 | 二维 / 分轴墙钟 | 二维抽样最大误差 | 分轴抽样最大误差 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in result["separable_comparisons"]:
        lines.append(
            f"| {row['device']} | {row['family']} | {row['batch']} | {fmt(row['ratio_full_over_separable'])} | "
            f"{fmt(row['two_dimensional_sample_peak_relative_error'])} | "
            f"{fmt(row['separable_sample_peak_relative_error'])} |"
        )
    (output / "README.md").write_text("\n".join(lines) + "\n")


def plot_comparison(output, rows, cpu_label, cuda_label):
    gaussian = [
        row for row in rows if row["psf"] == "gaussian" and tuple(row["shape"]) == (16, 16)
        and row["dtype"] == "float64" and not row["serial"] and row["cpu_wall_over_cuda_wall"] is not None
    ]
    if not gaussian:
        return
    fig, axis = plt.subplots(figsize=(8, 5), layout="constrained")
    for method in FAST_METHODS:
        points = sorted((row for row in gaussian if row["method"] == method), key=lambda row: row["batch"])
        if points:
            axis.plot([row["batch"] for row in points], [row["cpu_wall_over_cuda_wall"] for row in points],
                      marker="o", label=method)
    axis.axhline(1, color="0.4", linewidth=1, linestyle="--")
    axis.set(
        xscale="log", yscale="log", xlabel="Stars per batch", ylabel="CPU / CUDA wall time",
        title=f"{cpu_label} vs {cuda_label} | Gaussian, 16×16, float64",
    )
    axis.legend()
    axis.grid(True, alpha=0.25)
    fig.savefig(output / "cpu_cuda_wall_speedup.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", type=Path, required=True)
    parser.add_argument("--cuda", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cpu-label")
    parser.add_argument("--cuda-label")
    args = parser.parse_args()
    cpu = json.loads(args.cpu.read_text())
    cuda = json.loads(args.cuda.read_text())
    cpu_env, cuda_env = cpu["environment"], cuda["environment"]
    if cpu_env["host"] != cuda_env["host"]:
        parser.error("CPU and CUDA measurements must come from the same host")
    if cpu_env["device"] != "cpu" or not cuda_env["device"].startswith("cuda"):
        parser.error("CPU and CUDA inputs must have the corresponding device types")
    for field in ("seed", "torch_num_threads", "torch_num_interop_threads", "packages"):
        if cpu_env.get(field) != cuda_env.get(field):
            parser.error(f"mismatched CPU/CUDA comparison metadata: {field}")
    cpu_rows, cuda_rows = index_rows(cpu), index_rows(cuda)
    result = {
        "cpu_label": args.cpu_label or cpu_env.get("cpu_model", "CPU"),
        "cuda_label": args.cuda_label or cuda_env["cuda_device"]["name"],
        "host": cpu_env["host"],
        "paired_cells": merge(cpu_rows, cuda_rows),
        "batching_contributions": contributions(cpu_rows, cuda_rows),
        "separable_comparisons": separability(cpu_rows, cuda_rows),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "performance_comparison.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    write_report(args.output, result)
    plot_comparison(args.output, result["paired_cells"], result["cpu_label"], result["cuda_label"])


if __name__ == "__main__":
    main()

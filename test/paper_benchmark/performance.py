"""Reproducible single-process latency and throughput benchmark for PSF stamps."""

import argparse
import gc
import importlib.metadata
import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.special import ndtr

from .methods import METHODS, prepare, supports


BASELINES = ("galsim_fft", "galsim_real", "scipy")
SHAPES = ((16, 16), (16, 32), (32, 16), (32, 32), (32, 64), (64, 64), (128, 128))
BATCHES = (1, 8, 32, 128, 512, 1000, 5000)
SEED = 20261118
RUNNER_VERSION = 2


def benchmark_plan(profile):
    """使用共同的基准配置，分别比较批量、尺寸和实现方式。"""
    cases = {}

    def add(group, psf, shape, batch, dtype="float64", serial=False):
        key = (psf, shape, batch, dtype, serial)
        cases.setdefault(key, []).append(group)

    if profile == "shape_small":
        for shape in SHAPES:
            add("shape", "gaussian", shape, 1)
        add("batch", "gaussian", (16, 16), 1)
    elif profile == "kernel_shape":
        for shape in SHAPES:
            add("shape", "gaussian", shape, 1000)
            add("profile_kernels", "gaussian", shape, 1000)
        add("batch", "gaussian", (16, 16), 1000)
    elif profile == "native":
        for batch in (1, 32):
            add("native_fit", "project_triple_gaussian", (16, 16), batch)
            add("batch", "project_triple_gaussian", (16, 16), batch)
    elif profile == "smoke":
        for batch in (1, 8):
            add("batch", "gaussian", (16, 16), batch)
        add("shape", "gaussian", (16, 16), 8)
        add("shape", "gaussian", (16, 32), 8)
        add("serial", "gaussian", (16, 16), 8, serial=True)
        add("psf", "triple_gaussian", (16, 16), 8)
    else:
        for batch in BATCHES:
            add("batch", "gaussian", (16, 16), batch)
        for batch in (32, 1000):
            for shape in SHAPES:
                add("shape", "gaussian", shape, batch)
        for batch in (1, 8, 32, 128, 1000):
            add("batch", "triple_gaussian", (16, 16), batch)
        for dtype in ("float32", "float64"):
            for batch in (1, 32, 1000):
                add("dtype", "gaussian", (16, 16), batch, dtype)
        for psf in ("elliptical_gaussian", "moffat", "numeric"):
            add("psf", psf, (16, 16), 32)
            add("psf", psf, (16, 16), 1)
        add("serial", "gaussian", (16, 16), 32, serial=True)
    return cases


def inputs_for(shape, batch, dtype):
    """各方法共用同一批星坐标和通量，小批量取大批量的前缀，坐标以像素边缘为原点。"""
    height, width = shape
    generator = np.random.default_rng(SEED)
    phase_and_flux = generator.random((batch, 3))
    values = np.empty_like(phase_and_flux)
    values[:, 0] = width / 2 + phase_and_flux[:, 0] - 0.5
    values[:, 1] = height / 2 + phase_and_flux[:, 1] - 0.5
    values[:, 2] = 10 ** (2 + 3 * phase_and_flux[:, 2])
    return torch.tensor(values, dtype=dtype, device="cpu")


def sampled_error(operation, source, args, device):
    """抽查计时所用输入的计算误差。"""
    height, width = args["shape"]
    sample = source[: min(3, len(source))]
    actual = operation(sample.to(device)).detach().cpu().double().numpy()
    if actual.shape != (len(sample), height, width):
        raise RuntimeError(f"output shape mismatch: {actual.shape}")
    if not np.all(np.isfinite(actual)):
        raise RuntimeError("non-finite output")
    if args["psf"] == "gaussian":
        x, y, flux = sample.double().numpy().T
        sigma = args["fwhm"] / math.sqrt(8 * math.log(2))
        gx = np.diff(ndtr((np.arange(width + 1) - x[:, None]) / sigma))
        gy = np.diff(ndtr((np.arange(height + 1) - y[:, None]) / sigma))
        truth = flux[:, None, None] * gy[:, :, None] * gx[:, None, :]
        reference = "scipy.special.ndtr float64 normal-CDF differences"
    elif supports("erf", args["psf"]):
        reference_op = prepare("erf", args["psf"], args["shape"], "cpu", torch.float64, fwhm=args["fwhm"] or 1.5)
        truth = reference_op(sample.double()).double().numpy()
        reference = "float64 separable Gaussian erf"
    else:
        return {"status": "finite_shapes_checked", "samples": len(sample)}
    residual = actual - truth
    peaks = truth.max(axis=(1, 2))
    return {
        "status": "reference_compared",
        "reference": reference,
        "samples": len(sample),
        "max_abs_pixel_over_reference_peak": float(np.max(np.abs(residual) / peaks[:, None, None])),
        "max_abs_in_stamp_flux_relative_error": float(np.max(np.abs(residual.sum(axis=(1, 2))) / truth.sum(axis=(1, 2)))),
    }


def summarize(values_ms, batch):
    values = np.asarray(values_ms, dtype=np.float64)
    low, middle, high = np.quantile(values, [0.1, 0.5, 0.9])
    return {
        "samples_ms": values.tolist(),
        "p10_ms": float(low),
        "median_ms": float(middle),
        "p90_ms": float(high),
        "mean_ms": float(values.mean()),
        "standard_deviation_ms": float(values.std(ddof=1)) if len(values) > 1 else None,
        "median_ms_per_star": float(middle / batch),
        "median_stars_per_second": float(batch * 1000 / middle) if middle > 0 else None,
    }


def make_runner(operation, serial):
    if serial:
        return lambda rows: torch.cat([operation(row.unsqueeze(0)) for row in rows], dim=0)
    return operation


def measure_latency(runner, host_sample, device, warmup, repetitions, seconds_budget):
    batch = len(host_sample)
    is_cuda = device.type == "cuda"
    device_sample = host_sample.to(device)

    def wall_call():
        if is_cuda:
            torch.cuda.synchronize(device)
            start = time.perf_counter()
            result = runner(host_sample.to(device)).cpu()
            torch.cuda.synchronize(device)
        else:
            start = time.perf_counter()
            result = runner(host_sample)
        elapsed = (time.perf_counter() - start) * 1000
        del result
        return elapsed

    if is_cuda:
        start_event = torch.cuda.Event(enable_timing=True)
        stop_event = torch.cuda.Event(enable_timing=True)

        def device_call():
            torch.cuda.synchronize(device)
            wall_start = time.perf_counter()
            start_event.record()
            result = runner(device_sample)
            stop_event.record()
            stop_event.synchronize()
            elapsed = start_event.elapsed_time(stop_event)
            wall_elapsed = (time.perf_counter() - wall_start) * 1000
            del result
            return elapsed, wall_elapsed

    for _ in range(warmup):
        wall_call()
        if is_cuda:
            device_call()

    wall, device_elapsed = [], []
    timer_start = time.monotonic()
    for index in range(repetitions):
        # 交替采集顺序，避免热身后的计时始终偏向同一组
        if is_cuda and index % 2 == 0:
            device_elapsed.append(device_call())
        wall.append(wall_call())
        if is_cuda and index % 2 == 1:
            device_elapsed.append(device_call())
        if len(wall) >= 3 and time.monotonic() - timer_start > seconds_budget:
            break

    result = {"wall": summarize(wall, batch), "repetitions_completed": len(wall)}
    if is_cuda:
        device_events, resident_wall = map(list, zip(*device_elapsed))
        result["device_events"] = summarize(device_events, batch)
        result["device_resident_host_wall_with_event_instrumentation"] = summarize(resident_wall, batch)
        gap = [end - core for end, core in zip(wall, device_events)]
        result["wall_minus_device_median_ms"] = float(np.median(gap))
        result["wall_minus_device_resident_host_wall_median_ms"] = float(np.median(np.subtract(wall, resident_wall)))
        result["device_to_wall_ratio_of_medians"] = (
            result["device_events"]["median_ms"] / result["wall"]["median_ms"]
        )
    return result


def cuda_memory(runner, sample, device, wall):
    """保留预计算网格，测量单次调用相对其自身基线的额外显存。"""
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    base_allocated = torch.cuda.memory_allocated(device)
    base_reserved = torch.cuda.memory_reserved(device)
    prepared_sample = sample.to(device) if wall else sample
    result = runner(prepared_sample)
    if wall:
        result = result.cpu()
    torch.cuda.synchronize(device)
    peak_allocated = torch.cuda.max_memory_allocated(device)
    peak_reserved = torch.cuda.max_memory_reserved(device)
    return {
        "baseline_allocated_bytes": base_allocated,
        "baseline_reserved_bytes": base_reserved,
        "peak_allocated_bytes": peak_allocated,
        "peak_reserved_bytes": peak_reserved,
        "peak_delta_allocated_bytes": peak_allocated - base_allocated,
        "peak_delta_reserved_bytes": peak_reserved - base_reserved,
    }


def profile_device_kernels(runner, device_sample, device):
    """可用时通过 CUPTI/Kineto 累计 GPU 内核耗时，排除内存复制和初始化。"""
    try:
        calls = 5
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        ) as profiler:
            for _ in range(calls):
                result = runner(device_sample)
                torch.cuda.synchronize(device)
                del result
        kernels = [
            event for event in profiler.events()
            if str(event.device_type).split(".")[-1] == "CUDA"
            and not event.name.lower().startswith(("memcpy", "memset", "[memory]"))
        ]
        if not kernels:
            return {"status": "unavailable", "reason": "no CUDA kernels returned by Kineto"}
        durations = [event.time_range.elapsed_us() for event in kernels]
        total_ms = float(sum(durations) / 1000)
        return {
            "status": "ok", "calls": calls, "kernel_count": len(durations),
            "total_kernel_sum_ms": total_ms, "mean_kernel_sum_ms_per_call": total_ms / calls,
        }
    except (RuntimeError, ValueError, AttributeError) as exc:
        return {"status": "unavailable", "reason": str(exc)}


def memory_estimate(row):
    """在实测峰值前，按临时数组估算容量余量。"""
    height, width = row["shape"]
    batch = 1 if row["serial"] else row["batch"]
    sample_bytes = 8 if row["dtype"] == "float64" else 4
    method = row["method"]
    if method == "fft":
        return batch * height * width * 32**2 * sample_bytes * 17
    if method == "taylor":
        return batch * height * width * 5**2 * sample_bytes * 12
    if method == "fft_separable":
        return batch * (height + width) * 64 * sample_bytes * 14
    if method == "taylor_separable":
        return batch * (height + width) * 5 * sample_bytes * 12
    return batch * height * width * sample_bytes * 6


def skip_for_budget(row, args, device):
    method = row["method"]
    height, width = row["shape"]
    if method in BASELINES and device.type == "cuda":
        return "CPU-only baseline; see CPU matrix on the same host"
    if not supports(method, row["psf"]):
        return "method does not support this PSF"
    if method == "scipy":
        if device.type == "cpu" and row["batch"] * height * width > args.scipy_pixel_budget:
            return "SciPy scalar quadrature work guard (star-pixels); measured cells are reported separately"
    if method == "galsim_real" and row["batch"] * height * width > args.galsim_real_pixel_budget:
        return "GalSim real-space work guard (star-pixels)"
    if method == "galsim_fft" and row["batch"] * height * width > args.galsim_fft_pixel_budget:
        return "GalSim FFT work guard (star-pixels)"
    if row["serial"] and method in BASELINES:
        return "baseline adapter already processes the batch by successive single-star calls"
    if method not in BASELINES and memory_estimate(row) > args.memory_budget_bytes:
        return "estimated temporary arrays exceed run memory guard"
    return None


def collect_environment(device, args):
    packages = {}
    for name in ("torch", "numpy", "scipy", "matplotlib", "galsim"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    data = {
        "host": platform.node(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_logical_cores": os.cpu_count(),
        "python": sys.version,
        "packages": packages,
        "torch_num_threads": torch.get_num_threads(),
        "torch_num_interop_threads": torch.get_num_interop_threads(),
        "cpu_threads_environment": {
            name: os.environ.get(name) for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
        },
        "device": str(device),
        "torch_cuda_runtime": torch.version.cuda,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "warmup_per_timer": args.warmup,
        "repetitions_target": args.repetitions,
        "seconds_budget_per_row": args.seconds_budget,
        "memory_guard_bytes": args.memory_budget_bytes,
        "scipy_pixel_budget": args.scipy_pixel_budget,
        "galsim_real_pixel_budget": args.galsim_real_pixel_budget,
        "galsim_fft_pixel_budget": args.galsim_fft_pixel_budget,
        "seed": SEED,
    }
    if sys.platform == "linux":
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                data["cpu_model"] = line.partition(":")[2].strip()
                break
    elif sys.platform == "darwin":
        try:
            data["cpu_model"] = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True, stderr=subprocess.DEVNULL, timeout=5
            ).strip()
        except (OSError, subprocess.SubprocessError):
            data["cpu_model"] = platform.processor() or platform.machine()
    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        data["cuda_device"] = {
            "name": properties.name,
            "capability": list(torch.cuda.get_device_capability(device)),
            "total_memory_bytes": properties.total_memory,
            "multiprocessors": properties.multi_processor_count,
        }
        try:
            data["nvidia_gpus_before"] = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=index,uuid,name,driver_version,memory.used,memory.free,utilization.gpu", "--format=csv"],
                text=True, timeout=5,
            ).strip()
        except (OSError, subprocess.SubprocessError):
            pass
    return data


def collect_row(row, host_sample, args, device):
    method_name = row["method"]
    dtype = getattr(torch, row["dtype"])
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    setup_start = time.perf_counter()
    core = prepare(method_name, row["psf"], row["shape"], device, dtype, fwhm=row["fwhm"] or 1.5)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    row["one_time_prepare_host_ms"] = (time.perf_counter() - setup_start) * 1000
    runner = make_runner(core, row["serial"])
    row["sampled_error"] = sampled_error(core, host_sample, row, device)
    row.update(measure_latency(runner, host_sample, device, args.warmup, args.repetitions, args.seconds_budget))
    if device.type == "cuda":
        device_sample = host_sample.to(device)
        row["cuda_memory_device"] = cuda_memory(runner, device_sample, device, wall=False)
        del device_sample
        row["cuda_memory_wall"] = cuda_memory(runner, host_sample, device, wall=True)
        anchor = (
            row["psf"] == "gaussian" and row["shape"] == (16, 16)
            and row["batch"] in (1, 32) and row["dtype"] == "float64" and not row["serial"]
        )
        if not args.no_profiler and (anchor or "profile_kernels" in row["groups"]):
            row["cuda_kernels_profile"] = profile_device_kernels(runner, host_sample.to(device), device)
    row["status"] = "ok"


def write_json(path, payload):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    pending.replace(path)


def plot_results(output, rows, device, fixture):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    gaussian = [
        row for row in rows if row["psf"] == fixture and not row["serial"]
        and row["dtype"] == "float64" and row["status"] == "ok"
    ]
    by_batch = [row for row in gaussian if row["shape"] == (16, 16) and "batch" in row["groups"]]
    if not by_batch:
        return
    figure, axes = plt.subplots(1, 2, figsize=(14, 5.0), layout="constrained")
    for method in METHODS:
        points = sorted((row for row in by_batch if row["method"] == method), key=lambda row: row["batch"])
        if not points:
            continue
        x = [row["batch"] for row in points]
        wall = [row["wall"]["median_ms_per_star"] for row in points]
        line, = axes[0].plot(x, wall, marker="o", label=method)
        if device.type == "cuda":
            core = [row["device_events"]["median_ms_per_star"] for row in points]
            axes[0].plot(x, core, linestyle=":", color=line.get_color())
            axes[1].plot(x, [row["cuda_memory_wall"]["peak_allocated_bytes"] / 2**20 for row in points],
                         marker="o", color=line.get_color(), label=method)
        else:
            axes[1].plot(x, [row["wall"]["median_ms"] for row in points],
                         marker="o", color=line.get_color(), label=method)
    for axis in axes:
        axis.set(xscale="log", yscale="log", xlabel="Stars per batch")
        axis.grid(True, alpha=0.25)
    axes[0].set_ylabel("Median ms / star")
    axes[0].set_title("Wall time (solid), CUDA event time (dotted)" if device.type == "cuda" else "Wall time per star")
    axes[1].set_ylabel("Peak PyTorch allocation (MiB)" if device.type == "cuda" else "Median ms / batch")
    axes[1].set_title("Wall-task peak allocated memory" if device.type == "cuda" else "Wall time per batch")
    axes[0].legend(fontsize=8)
    figure.suptitle(f"{device.type.upper()} | {fixture}, 16 × 16, float64")
    figure.savefig(output / "batch_sweep.png", dpi=180)
    plt.close(figure)

    shaped = [row for row in gaussian if "shape" in row["groups"]]
    if not shaped:
        return
    batch_sizes = sorted({row["batch"] for row in shaped})
    figure, axes = plt.subplots(1, len(batch_sizes), figsize=(7 * len(batch_sizes), 5),
                                layout="constrained", squeeze=False)
    position = {shape: index for index, shape in enumerate(SHAPES)}
    for axis, batch in zip(axes[0], batch_sizes):
        for method in METHODS:
            points = sorted((row for row in shaped if row["batch"] == batch and row["method"] == method),
                            key=lambda row: position[tuple(row["shape"])])
            if not points:
                continue
            axis.plot([position[tuple(row["shape"])] for row in points],
                      [row["wall"]["median_ms_per_star"] for row in points], marker="o", label=method)
        axis.set(yscale="log", xlabel="Stamp (height × width)", ylabel="Median wall ms / star",
                 title=f"{batch} stars per batch")
        axis.set_xticks(range(len(SHAPES)), [f"{h}×{w}" for h, w in SHAPES], rotation=30, ha="right")
        axis.grid(True, alpha=0.25)
        axis.legend(fontsize=8)
    figure.suptitle(f"{device.type.upper()} | {fixture}, float64")
    figure.savefig(output / "stamp_sweep.png", dpi=180)
    plt.close(figure)


def write_summary(output, payload):
    rows = payload["rows"]
    counts = {}
    for row in rows:
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    device = payload["environment"]["device"]
    fixture = "project_triple_gaussian" if payload["profile"] == "native" else "gaussian"
    lines = [
        "# 像素积分算子性能基准",
        "",
        f"设备为 `{device}`，测试档位为 `{payload['profile']}`。",
        "",
        "每行使用相同种子产生的星表前缀。光斑位置采用像素边界坐标，通量单位一致。"
        "输入张量、可复用坐标网格和 FFT 核频谱的准备发生在定时前。",
        "",
        "CPU 用进程内单调时钟计时。CUDA 墙钟区间包含从普通 CPU 内存上传输入、运算并取回 CPU 结果。"
        "CUDA events 区间使用预先放在设备上的输入并将输出保留在设备，涵盖同一流上的运算与等待。"
        "每次设备事件测量同时记录设备驻留路径的主机墙钟，包含事件记录和等待。"
        "部分代表点另外用 Kineto 在连续五次调用中统计 CUDA kernel 时长之和并给出单次平均。"
        "整批墙钟与设备事件区间的差包含主机、传输、提交及同步等开销。计时臂交替测量。",
        "",
        "CUDA 显存分别测 device-only 与墙钟路径，先清理 PyTorch 空闲分配器缓存再重置峰值。"
        "结果记录峰值 allocated / reserved 及各自相对基线的增量。库内部工作区和驱动开销可能超出 PyTorch 统计。",
        "",
        "输出 JSON 逐行给出原始毫秒值、十分位数与逐星摊销。超出预算或不适用的单元保留原因。",
        "",
        "| 状态 | 单元数 |",
        "|---|---:|",
    ]
    lines.extend(f"| {status} | {count} |" for status, count in sorted(counts.items()))
    anchor = [
        row for row in rows if row["status"] == "ok" and row["psf"] == fixture
        and row["shape"] == (16, 16) and row["dtype"] == "float64"
        and row["batch"] in (1, 32, 1000) and not row["serial"]
    ]
    lines += [
        "", f"## {fixture} 16×16、float64 的代表点", "",
        "| 方法 | 星数 | 墙钟中位数 ms/星 | 设备事件中位数 ms/星 | kernel 累计均值 ms/批 | 设备事件 / 墙钟 | 峰值已分配 MiB |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in sorted(anchor, key=lambda item: (item["batch"], item["method"])):
        wall = row["wall"]["median_ms_per_star"]
        event = row.get("device_events", {}).get("median_ms_per_star")
        event_label = f"{event:.6g}" if event is not None else "—"
        kernels = row.get("cuda_kernels_profile", {}).get("mean_kernel_sum_ms_per_call")
        kernel_label = f"{kernels:.6g}" if kernels is not None else "—"
        ratio = row.get("device_to_wall_ratio_of_medians")
        ratio_label = f"{ratio:.1%}" if ratio is not None else "—"
        peak = row.get("cuda_memory_wall", {}).get("peak_allocated_bytes")
        peak_label = f"{peak / 2**20:.3f}" if peak is not None else "—"
        lines.append(f"| {row['method']} | {row['batch']} | {wall:.6g} | {event_label} | {kernel_label} | {ratio_label} | {peak_label} |")
    shape_profile = [row for row in rows if row["status"] == "ok" and "profile_kernels" in row["groups"]]
    if shape_profile:
        lines += [
            "", "## 固定 1000 星的尺寸剖析", "",
            "| 方法 | 底片 | 墙钟 ms/批 | 设备事件 ms/批 | kernel 累计均值 ms/批 |",
            "|---|---|---:|---:|---:|",
        ]
        for row in sorted(shape_profile, key=lambda item: (item["method"], item["shape"])):
            height, width = row["shape"]
            wall = row["wall"]["median_ms"]
            event = row.get("device_events", {}).get("median_ms")
            kernels = row.get("cuda_kernels_profile", {}).get("mean_kernel_sum_ms_per_call")
            event_label = f"{event:.6g}" if event is not None else "—"
            kernel_label = f"{kernels:.6g}" if kernels is not None else "—"
            lines.append(f"| {row['method']} | {height}×{width} | {wall:.6g} | {event_label} | {kernel_label} |")
    (output / "README.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--profile", choices=("smoke", "full", "shape_small", "native", "kernel_shape"), default="full")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--warmup", type=int)
    parser.add_argument("--repetitions", type=int)
    parser.add_argument("--seconds-budget", type=float, default=7)
    parser.add_argument("--memory-budget-gib", type=float)
    parser.add_argument("--scipy-pixel-budget", type=int, default=2048)
    parser.add_argument("--galsim-real-pixel-budget", type=int, default=65536)
    parser.add_argument("--galsim-fft-pixel-budget", type=int, default=4194304)
    parser.add_argument("--no-profiler", action="store_true")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    args = parser.parse_args()
    defaults = {
        "smoke": (2, 5), "full": (5, 15), "shape_small": (3, 9),
        "native": (5, 15), "kernel_shape": (5, 15),
    }
    default_warmup, default_repetitions = defaults[args.profile]
    args.warmup = default_warmup if args.warmup is None else args.warmup
    args.repetitions = default_repetitions if args.repetitions is None else args.repetitions
    if min(args.warmup, args.repetitions, args.threads) < 1 or args.seconds_budget <= 0:
        parser.error("warm-up count, repetition count, thread count, and time budget must be positive")
    device = torch.device(args.device)
    if device.type not in ("cpu", "cuda") or (device.type == "cuda" and not torch.cuda.is_available()):
        parser.error(f"device not available or supported: {device}")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    if device.type == "cuda":
        if device.index is not None:
            torch.cuda.set_device(device)
        device = torch.device("cuda", torch.cuda.current_device())
        free_bytes, _ = torch.cuda.mem_get_info(device)
        auto_gib = min(48.0, 0.70 * free_bytes / 2**30)
    else:
        auto_gib = 1.0
    args.memory_budget_bytes = int((args.memory_budget_gib or auto_gib) * 2**30)

    args.output.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": RUNNER_VERSION,
        "profile": args.profile,
        "environment": collect_environment(device, args),
        "rows": [],
    }
    dest = args.output / "performance.json"
    with torch.inference_mode():
        for (psf, shape, batch, dtype, serial), groups in benchmark_plan(args.profile).items():
            host_inputs = inputs_for(shape, batch, getattr(torch, dtype))
            for method in args.methods:
                row = {
                    "method": method, "psf": psf, "shape": shape, "batch": batch,
                    "dtype": dtype, "fwhm": None if psf == "project_triple_gaussian" else 1.5,
                    "serial": serial, "groups": groups,
                }
                row["estimated_temp_guard_bytes"] = memory_estimate(row)
                reason = skip_for_budget(row, args, device)
                if reason:
                    row.update(status="skipped", reason=reason)
                else:
                    try:
                        collect_row(row, host_inputs, args, device)
                    except (RuntimeError, ValueError, ImportError, NotImplementedError, MemoryError) as exc:
                        message = str(exc)
                        status = "oom" if isinstance(exc, (torch.OutOfMemoryError, MemoryError)) or "out of memory" in message.lower() else "error"
                        row.update(status=status, reason=message)
                    if row["status"] != "ok":
                        gc.collect()
                        if device.type == "cuda":
                            torch.cuda.empty_cache()
                payload["rows"].append(row)
                print(f"{row['status']:<7} {method:<18} {psf:<20} {shape!s:<11} B={batch:<5} {dtype:<7} serial={serial}", flush=True)
                write_json(dest, payload)
    write_summary(args.output, payload)
    fixture = "project_triple_gaussian" if args.profile == "native" else "gaussian"
    plot_results(args.output, payload["rows"], device, fixture)
    if not any(row["status"] == "ok" for row in payload["rows"]):
        raise SystemExit("no measurements completed; inspect performance.json")


if __name__ == "__main__":
    main()

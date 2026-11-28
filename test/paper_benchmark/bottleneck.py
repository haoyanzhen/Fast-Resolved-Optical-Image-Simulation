"""Decompose large-batch CUDA stamp latency and retain per-kernel CUPTI activities."""
import argparse
from collections import defaultdict
import gc
import gzip
import hashlib
import json
import mmap
from pathlib import Path
import platform
import random
import resource
import shutil
import statistics
import time

import numpy as np
import torch

from .methods import prepare
from .performance import inputs_for

SHAPE = (16, 16)
DTYPE = torch.float64
METHODS = ("taylor", "fft", "taylor_separable", "fft_separable", "erf")
BATCHES = (512, 1000, 2500, 5000, 10000, 20000)


def summary(values):
    low, middle, high = np.quantile(values, (0.1, 0.5, 0.9))
    return {"p10_us": float(low), "median_us": float(middle), "p90_us": float(high),
            "sample_us": values}


def timing(calls, repeats, warmup, seed):
    """交替运行各组，每次计时前等待 GPU 空闲。"""
    rng = random.Random(seed)
    names = list(calls)
    values = {name: [] for name in names}
    for trial in range(warmup + repeats):
        rng.shuffle(names)
        for name in names:
            torch.cuda.synchronize()
            start = time.perf_counter_ns()
            result = calls[name]()
            elapsed = (time.perf_counter_ns() - start) / 1000
            del result
            if trial >= warmup:
                values[name].append(elapsed)
    return {name: summary(times) for name, times in values.items()}


def measure_events(calls, repeats, warmup):
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    values = {name: [] for name in calls}
    for trial in range(warmup + repeats):
        for name, call in calls.items():
            torch.cuda.synchronize()
            start.record()
            result = call()
            end.record()
            end.synchronize()
            if trial >= warmup:
                values[name].append(start.elapsed_time(end) * 1000)
            del result
    return {name: summary(times) for name, times in values.items()}


def fresh_pages(size, touch):
    with mmap.mmap(-1, size) as region:
        if touch:
            np.frombuffer(region, dtype=np.uint8)[::mmap.PAGESIZE] = 1


def sync_call(call):
    result = call()
    torch.cuda.synchronize()
    return result


def sync_copy(target, source, async_copy=False):
    target.copy_(source, non_blocking=async_copy)
    torch.cuda.synchronize()


def setup_copy_buffers(host, sample, shape):
    host_pinned_in = host.pin_memory()
    device_in = torch.empty_like(sample)
    cpu_out = torch.empty(shape, dtype=host.dtype)
    pin_out = torch.empty(shape, dtype=host.dtype, pin_memory=True)
    cpu_out.zero_()
    pin_out.zero_()
    return host_pinned_in, device_in, cpu_out, pin_out


def transfer_control(host, device_sample, reference, repeats, warmup, seed):
    pin_in, dev_in, page_out, pin_out = setup_copy_buffers(host, device_sample, reference.shape)
    size = reference.numel() * reference.element_size()
    calls = {
        "idle_device_synchronize": torch.cuda.synchronize,
        "host_allocator_pageable_warm": lambda: torch.empty(reference.shape, dtype=DTYPE),
        "host_allocator_pinned_warm": lambda: torch.empty(reference.shape, dtype=DTYPE, pin_memory=True),
        "host_anon_map_unmap": lambda: fresh_pages(size, False),
        "host_anon_map_touch_unmap": lambda: fresh_pages(size, True),
        "h2d_pageable_preallocated_wall": lambda: sync_copy(dev_in, host),
        "h2d_pinned_preallocated_wall": lambda: sync_copy(dev_in, pin_in, True),
        "d2h_pageable_preallocated_wall": lambda: sync_copy(page_out, reference),
        "d2h_pinned_preallocated_wall": lambda: sync_copy(pin_out, reference, True),
        "d2h_original_cpu_materialize_wall": lambda: reference.cpu(),
    }
    wall = timing(calls, repeats, warmup, seed)
    events = measure_events({
        "h2d_pinned_preallocated_event": lambda: dev_in.copy_(pin_in, non_blocking=True),
        "d2h_pinned_preallocated_event": lambda: pin_out.copy_(reference, non_blocking=True),
    }, repeats, warmup)
    reference_cpu = reference.cpu()
    assert torch.equal(dev_in.cpu(), host) and torch.equal(page_out, reference_cpu)
    assert torch.equal(pin_out, reference_cpu)
    return {"input_bytes": host.numel() * host.element_size(), "output_bytes": size,
            "wall": wall, "events": events}


def page_fault_control(host, sample, reference, args):
    _, _, page, pinned = setup_copy_buffers(host, sample, reference.shape)
    size = reference.numel() * reference.element_size()
    calls = {
        "torch_empty": lambda: torch.empty(reference.shape, dtype=DTYPE),
        "mmap_no_touch": lambda: fresh_pages(size, False),
        "mmap_first_touch": lambda: fresh_pages(size, True),
        "d2h_cpu_materialize": lambda: reference.cpu(),
        "d2h_reused_pageable": lambda: sync_copy(page, reference),
        "d2h_reused_pinned": lambda: sync_copy(pinned, reference, True),
    }
    rng = random.Random(len(host))
    names = list(calls)
    by_arm = {name: [] for name in names}
    for trial in range(args.warmup + args.repeats):
        rng.shuffle(names)
        for name in names:
            torch.cuda.synchronize()
            before = resource.getrusage(resource.RUSAGE_SELF)
            start = time.perf_counter_ns()
            result = calls[name]()
            elapsed = (time.perf_counter_ns() - start) / 1000
            after = resource.getrusage(resource.RUSAGE_SELF)
            del result
            if trial >= args.warmup:
                by_arm[name].append({
                    "elapsed_us": elapsed, "minor_faults": after.ru_minflt - before.ru_minflt,
                    "major_faults": after.ru_majflt - before.ru_majflt,
                })
    assert torch.equal(page, pinned)
    return {"batch": len(host), "output_bytes": size, "page_size": mmap.PAGESIZE, "arms": by_arm}


def overlap_union(ranges):
    total = 0.0
    right = None
    for start, end in sorted(ranges):
        total += max(0, end - (max(right, start) if right is not None else start))
        right = end if right is None else max(right, end)
    return total


def summarize_trace(events, calls):
    """按跟踪记录类别筛选，CUDA 标注也带有 CUDA 设备类型。"""
    categories = {"kernel": "kernel", "gpu_memcpy": "copy", "gpu_memset": "memset"}
    launch_keys = ("grid", "block", "registers per thread", "shared memory",
                   "blocks per SM", "est. achieved occupancy %", "occupancy", "bytes",
                   "memory bandwidth (GB/s)")
    grouped = defaultdict(list)
    host = defaultdict(list)
    spans = defaultdict(list)
    for event in events:
        if event.get("ph") != "X":
            continue
        name, duration = event["name"], event["dur"]
        category = categories.get(event.get("cat"))
        if category:
            attributes = {key: event["args"][key] for key in launch_keys if key in event["args"]}
            grouped[(category, name, json.dumps(attributes, sort_keys=True))].append(duration)
            spans[category].append((event["ts"], event["ts"] + duration))
        elif event.get("cat") in ("cuda_runtime", "cpu_op") and name.startswith((
            "cudaMemcpy", "cudaStreamSynchronize", "cudaDeviceSynchronize",
            "cudaEventSynchronize", "cudaLaunchKernel", "aten::empty",
        )):
            host[name].append(duration)
    if not spans["kernel"]:
        raise RuntimeError("No CUDA kernel activities returned by CUPTI")
    return {
        "calls": calls,
        "device_union_us_per_call": {kind: overlap_union(values) / calls
                                     for kind, values in spans.items()},
        "device": [
            {"category": category, "name": name, "calls": len(values),
             "sum_us_per_call": sum(values) / calls, "max_us": max(values),
             "launch": json.loads(attributes)}
            for (category, name, attributes), values in sorted(grouped.items(), key=lambda item: -sum(item[1]))
        ],
        "host_inclusive": [
            {"name": name, "calls": len(values), "sum_us_per_call": sum(values) / calls}
            for name, values in sorted(host.items())
        ],
    }


def activity_profile(call, path, calls=3):
    torch.cuda.synchronize()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
    ) as profiler:
        for _ in range(calls):
            with torch.profiler.record_function("stamp_inference"):
                result = call()
                torch.cuda.synchronize()
                del result
    path = Path(path)
    profiler.export_chrome_trace(str(path))
    result = summarize_trace(json.loads(path.read_text())["traceEvents"], calls)
    with path.open("rb") as source, gzip.open(path.with_suffix(".json.gz"), "wb") as dest:
        shutil.copyfileobj(source, dest)
    path.unlink()
    result["trace"] = path.with_suffix(".json.gz").name
    return result


def bench(method, host, device_stars, args):
    renderer = prepare(method, "gaussian", SHAPE, device_stars.device, DTYPE)
    probe_shape = (len(host), *SHAPE)
    _, _, cpu_out, pin_out = setup_copy_buffers(host, device_stars, probe_shape)

    def reusable(target, non_blocking):
        result = renderer(host.to("cuda"))
        return sync_copy(target, result, non_blocking)

    def queued_fence():
        result = renderer(device_stars)
        start = time.perf_counter_ns()
        torch.cuda.synchronize()
        return (time.perf_counter_ns() - start) / 1000, result

    calls = {
        "original_pageable_wall": lambda: sync_call(lambda: renderer(host.to("cuda")).cpu()),
        "resident_wall": lambda: sync_call(lambda: renderer(device_stars)),
        "roundtrip_reused_pageable_out_wall": lambda: reusable(cpu_out, False),
        "roundtrip_reused_pinned_out_wall": lambda: reusable(pin_out, True),
    }
    for call in calls.values():
        call()
    assert cpu_out.shape == probe_shape and torch.equal(cpu_out, pin_out)
    assert torch.equal(cpu_out, calls["original_pageable_wall"]())
    stats = timing(calls, args.repeats, args.warmup, len(host))
    events = measure_events({"resident_event": lambda: renderer(device_stars)},
                            args.repeats, args.warmup)
    fence_samples = []
    for _ in range(args.repeats):
        torch.cuda.synchronize()
        wait, result = queued_fence()
        fence_samples.append(wait)
        del result
    row = {"method": method, "batch": len(host), "wall": stats, "events": events,
           "busy_device_fence_wait": summary(fence_samples)}
    if not args.no_trace and len(host) in (1000, 5000, 20000):
        row["activity"] = {
            mode: activity_profile(calls[mode], args.output / f"{method}_{len(host)}_{mode}.json")
            for mode in ("resident_wall", "original_pageable_wall")
        }
    return row


def graph_control(method, sample, args):
    renderer = prepare(method, "gaussian", SHAPE, sample.device, DTYPE)
    eager = lambda: renderer(sample)
    expected = sync_call(eager)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            renderer(sample)
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=side):
        replay_output = renderer(sample)

    def replay():
        graph.replay()
        return replay_output

    result = sync_call(replay)
    if not torch.equal(expected, result):
        raise RuntimeError("Graph and eager samples differ")
    arms = {"eager": eager, "graph_replay": replay}
    return {
        "method": method, "batch": len(sample), "status": "ok",
        "wall": timing({key: lambda fn=fn: sync_call(fn) for key, fn in arms.items()},
                       args.repeats, args.warmup, len(sample)),
        "events": measure_events(arms, args.repeats, args.warmup),
        "outputs_bitwise_equal": True,
    }


def save(path, payload):
    pending = path.with_suffix(".pending")
    pending.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batches", type=int, nargs="+", default=BATCHES)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--warmup", default=6, type=int)
    parser.add_argument("--repeats", default=21, type=int)
    parser.add_argument("--no-trace", action="store_true")
    control = parser.add_mutually_exclusive_group()
    control.add_argument("--graph-control", action="store_true")
    control.add_argument("--page-fault-control", action="store_true")
    args = parser.parse_args()
    if min(*args.batches, args.repeats, args.warmup) < 1:
        parser.error("batches, repeats and warmup must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.cuda.set_device(0)
    dev = torch.device("cuda:0")
    sources = (Path(__file__), Path(__file__).with_name("methods.py"), Path(__file__).with_name("performance.py"))
    payload = {
        "environment": {
            "platform": platform.platform(), "gpu": torch.cuda.get_device_name(dev),
            "torch": torch.__version__, "cuda": torch.version.cuda, "numpy": np.__version__,
            "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        },
        "config": {"shape_yx": SHAPE, "dtype": str(DTYPE), "profile": "gaussian",
                   "fwhm": 1.5, "repeats": args.repeats, "warmup": args.warmup,
                   "batches": args.batches, "methods": args.methods, "page_size": mmap.PAGESIZE},
        "transfers": {}, "rows": [], "graph_control": args.graph_control,
        "page_fault_control": args.page_fault_control,
    }
    for batch in args.batches:
        host = inputs_for(SHAPE, batch, DTYPE)
        sample = host.to(dev)
        if not args.graph_control:
            reference = prepare("erf", "gaussian", SHAPE, dev, DTYPE)(sample)
            if args.page_fault_control:
                payload["rows"].append(page_fault_control(host, sample, reference, args))
                save(args.output / "bottleneck.json", payload)
                print("host faults", batch, "ok", flush=True)
                continue
            payload["transfers"][str(batch)] = transfer_control(host, sample, reference, args.repeats,
                                                               args.warmup, batch)
        for method in args.methods:
            if method == "fft" and batch > 1000:
                row = {"method": method, "batch": batch, "status": "skipped",
                       "reason": "2D FFT outside previous matrix envelope and resource guard"}
            else:
                gc.collect()
                torch.cuda.empty_cache()
                row = graph_control(method, sample, args) if args.graph_control else bench(method, host, sample, args)
                row["status"] = "ok"
            payload["rows"].append(row)
            save(args.output / "bottleneck.json", payload)
            print(method, batch, row["status"], flush=True)


if __name__ == "__main__":
    main()

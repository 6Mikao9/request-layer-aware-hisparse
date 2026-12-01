"""CPU-only paired synthetic benchmark for MiniMax main-KV run copies."""

import argparse
import json
import os
from pathlib import Path
import re
from statistics import median
from time import perf_counter_ns

import torch

from benchmarks.minimax_arrival_cpu_runs import plan_cpu_main_copy, try_copy_cpu_main


def row_map(rows, runs):
    # Unequal tail lengths and descending physical intervals exercise source
    # order independently of physical order. Keep a gap around each interval.
    sizes = [rows // runs + (i < rows % runs) for i in range(runs)]
    parts = []
    offset = 1
    for size in sizes:
        parts.append(torch.arange(offset, offset + size, dtype=torch.int64))
        offset += size + 1
    return torch.cat(parts[::-1]), offset


def locality():
    process = Path("/proc/self")
    info = {"rss_bytes": None, "peak_rss_bytes": None, "cpu_affinity": None,
            "allowed_memory_nodes": None, "mapped_numa_bytes": None}
    if hasattr(os, "sched_getaffinity"):
        info["cpu_affinity"] = sorted(os.sched_getaffinity(0))
    if (process / "status").is_file():
        status = dict(line.split(":", 1) for line in (process / "status").read_text().splitlines()
                      if ":" in line)
        for name, field in (("VmRSS", "rss_bytes"), ("VmHWM", "peak_rss_bytes")):
            if name in status:
                info[field] = int(status[name].split()[0]) * 1024
        info["allowed_memory_nodes"] = status.get("Mems_allowed_list", "").strip() or None
    if (process / "numa_maps").is_file():
        mapped = {}
        for line in (process / "numa_maps").read_text().splitlines():
            page = re.search(r"\bkernelpagesize_kB=(\d+)\b", line)
            if page:
                for node, count in re.findall(r"\bN(\d+)=(\d+)\b", line):
                    mapped[node] = mapped.get(node, 0) + int(count) * int(page[1]) * 1024
        info["mapped_numa_bytes"] = mapped
    return info


def _timed(call):
    start = perf_counter_ns()
    call()
    return (perf_counter_ns() - start) / 1_000_000


def _stats(values):
    return dict(median=median(values), min=min(values), max=max(values))


def benchmark(rows, layers, repeats):
    if min(rows, layers, repeats) <= 0:
        raise ValueError("rows, layers and repeats must be positive")
    run_counts = sorted({min(rows, n) for n in (1, 4, 16, 64, 220)})
    # The index slot of the source layout is deliberately untouched because
    # this benchmark exercises only CPU main KV.
    src = torch.empty((layers, 3, rows, 1, 128), dtype=torch.bfloat16, device="cpu")
    pattern = (torch.arange(rows * 128, dtype=torch.int32) % 251).view(rows, 1, 128)
    for layer in range(layers):
        for part in range(2):
            src[layer, part].copy_(pattern + (3 * layer + part) % 7)
    del pattern
    _, max_capacity = row_map(rows, run_counts[-1])
    dst = torch.empty((2, layers, max_capacity, 1, 128), dtype=torch.bfloat16, device="cpu")
    guard = -1024
    cases = []
    for number in run_counts:
        indices, capacity = row_map(rows, number)
        dst.fill_(guard)

        def make_plan():
            return plan_cpu_main_copy(indices, target_rows=capacity, max_runs=number)

        plan = make_plan()
        if plan is None or len(plan.runs) != number:
            raise RuntimeError("synthetic allocation did not produce the declared run count")
        reference = torch.empty_like(dst[0, 0])
        for part in range(2):
            for layer in range(layers):
                reference.fill_(guard).index_copy_(0, indices, src[layer, part])
                if not try_copy_cpu_main(plan, dst[part, layer], src[layer, part]):
                    raise RuntimeError("run copy rejected a dense benchmark tensor")
                if not torch.equal(reference.view(torch.uint8), dst[part, layer].view(torch.uint8)):
                    raise RuntimeError("run copy differs from scatter or modified a guard row")
        del reference

        def scatter():
            for layer in range(layers):
                for part in range(2):
                    dst[part, layer].index_copy_(0, indices, src[layer, part])

        def coalesced():
            for layer in range(layers):
                for part in range(2):
                    if not try_copy_cpu_main(plan, dst[part, layer], src[layer, part]):
                        raise RuntimeError("run copy unexpectedly rejected benchmark geometry")

        plan_ms = [_timed(make_plan) for _ in range(repeats)]
        scatter()
        coalesced()
        order = (scatter, coalesced)
        timings = ([], [])
        paired_ratios = []
        for repetition in range(repeats):
            permutation = (0, 1, 1, 0) if repetition % 2 == 0 else (1, 0, 0, 1)
            pair = ([], [])
            for index in permutation:
                elapsed = _timed(order[index])
                timings[index].append(elapsed)
                pair[index].append(elapsed)
            paired_ratios.append(median(pair[0]) / median(pair[1]))
        cases.append(dict(runs=number, usable_destination_rows=capacity, plan_ms=_stats(plan_ms),
                          index_copy_ms=_stats(timings[0]), ordered_copy_ms=_stats(timings[1]),
                          paired_scatter_over_ordered_copy=_stats(paired_ratios)))
    return dict(schema="minimax-cpu-main-kv-runs-bench-v1",
                scope="synthetic pageable CPU only; no model, pinned memory, or GPU initialization",
                rows=rows, layers=layers, rows_per_tensor_shape=[rows, 1, 128], dtype="bfloat16",
                main_payload_bytes=2 * layers * rows * 128 * 2, torch_threads=torch.get_num_threads(),
                process=locality(), repeats_abba=repeats, cases=cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=28_000)
    parser.add_argument("--layers", type=int, default=60)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(benchmark(args.rows, args.layers, args.repeats), indent=2))


if __name__ == "__main__":
    main()

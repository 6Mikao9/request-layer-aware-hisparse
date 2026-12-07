"""Single-SM80 synthetic pinned-host resident KV ingress microbenchmark."""

import argparse
import json
import os
from random import Random
from statistics import median
from time import perf_counter_ns


LAYERS = 60
DIM = 128
PAGE = 128
QUOTAS = (2, 8, 16)
WARPS = 32
GUARD = -1024


def _rows(count, seed):
    """Shuffle contiguous page runs, retaining exact token order within each run."""
    full, tail = divmod(count, PAGE)
    runs = min(full, 16)
    offset = PAGE
    intervals = []
    for i in range(runs):
        pages = full // runs + (i < full % runs)
        intervals.append((offset, pages * PAGE))
        offset += (pages + 1) * PAGE
    tail_start = offset
    rng = Random(seed)
    rng.shuffle(intervals)
    mapping = [row for first, size in intervals for row in range(first, first + size)]
    mapping.extend(range(tail_start, tail_start + tail))
    return mapping, tail_start + PAGE


def _stats(values):
    return dict(median=median(values), min=min(values), max=max(values))


def _verify(torch, stream, launch, host, device, source_rows, target_rows, selected):
    with torch.cuda.stream(stream):
        device.fill_(GUARD)
        launch()
    stream.synchronize()
    pattern = (source_rows[:, None] * DIM + torch.arange(DIM)).remainder_(223).unsqueeze(1)
    for part in range(2):
        for layer in range(LAYERS):
            expected = torch.full(device[part, layer].shape, GUARD, dtype=torch.bfloat16)
            if layer in selected:
                source = (pattern + 3 * layer + 5 * part).to(torch.bfloat16)
                expected[target_rows] = source
                if not torch.equal(host[part, layer][source_rows].view(torch.uint8), source.view(torch.uint8)):
                    raise ValueError("native ingress changed its host source bytes")
            actual = device[part, layer].cpu()
            if not torch.equal(actual.view(torch.uint8), expected.view(torch.uint8)):
                raise ValueError(f"native ingress disagrees with BF16 byte oracle at part {part}, layer {layer}")


def _timed(torch, stream, begin, end, call):
    with torch.cuda.stream(stream):
        begin.record(stream)
        started = perf_counter_ns()
        call()
        enqueued = perf_counter_ns()
        end.record(stream)
    end.synchronize()
    return dict(stream_ms=begin.elapsed_time(end), host_enqueue_ms=(enqueued - started) / 1e6,
                host_completion_ms=(perf_counter_ns() - started) / 1e6)


def _compare(torch, stream, begin, end, baseline, alternative, repeats):
    observations = ([], [])
    paired = []
    calls = (baseline, alternative)
    for i in range(repeats):
        order = (0, 1, 1, 0) if i % 2 == 0 else (1, 0, 0, 1)
        trial = ([], [])
        for route in order:
            row = _timed(torch, stream, begin, end, calls[route])
            observations[route].append(row)
            trial[route].append(row["stream_ms"])
        paired.append(median(trial[0]) / median(trial[1]))

    def summarize(samples):
        return {key: _stats([row[key] for row in samples]) for key in samples[0]}

    return dict(baseline_quota2_per_layer=summarize(observations[0]),
                candidate=summarize(observations[1]), paired_stream_speedup=_stats(paired),
                raw_observations={"baseline": observations[0], "candidate": observations[1]},
                raw_paired_stream_speedup=paired)


def benchmark(rows, resident_counts, repeats, include_all_layer):
    if rows <= 0 or repeats <= 0 or not resident_counts or any(not 0 < n < LAYERS for n in resident_counts):
        raise ValueError("positive rows/repeats and mixed resident layer counts are required")
    import torch

    torch.set_num_threads(1)
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability(0) != (8, 0):
        raise RuntimeError("exactly one visible SM80 CUDA device is required")
    from sgl_kernel.kvcacheio import transfer_kv_all_layer, transfer_kv_per_layer
    from sglang.srt.mem_cache.pool_host.common import make_kernel_ptr_table

    a, capacity = _rows(rows, 17)
    b, output_rows = _rows(rows, 71)
    host_bytes = 2 * LAYERS * capacity * DIM * 2
    device_bytes = 2 * LAYERS * output_rows * DIM * 2
    if max(host_bytes, device_bytes) >= 2 * 1024**3:
        raise ValueError("probe pools must each fit below 2 GiB")
    device = torch.device("cuda", 0)
    host = torch.empty((2, LAYERS, capacity, 1, DIM), dtype=torch.bfloat16, pin_memory=True)
    dst = torch.empty((2, LAYERS, output_rows, 1, DIM), dtype=torch.bfloat16, device=device)
    pattern = torch.arange(capacity * DIM, dtype=torch.int32).view(capacity, 1, DIM).remainder_(223)
    for part in range(2):
        for layer in range(LAYERS):
            host[part, layer].copy_(pattern + 3 * layer + 5 * part)
    del pattern
    source_rows, target_rows = torch.tensor(a, dtype=torch.long), torch.tensor(b, dtype=torch.long)
    gpu_src_rows, gpu_dst_rows = source_rows.to(device), target_rows.to(device)
    stream = torch.cuda.Stream(device=device)
    begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    results = []
    for count in resident_counts:
        selected = tuple(sorted((i * 7) % LAYERS for i in range(count)))

        def per_layer(quota):
            for layer in selected:
                transfer_kv_per_layer(
                    src_k=host[0, layer], dst_k=dst[0, layer], src_v=host[1, layer], dst_v=dst[1, layer],
                    src_indices=gpu_src_rows, dst_indices=gpu_dst_rows, item_size=DIM * 2,
                    block_quota=quota, num_warps_per_block=WARPS,
                )

        variants = [("per_layer", quota, lambda quota=quota: per_layer(quota)) for quota in QUOTAS]
        if include_all_layer:
            src_k, src_v = [make_kernel_ptr_table([host[part, layer] for layer in selected], device,
                                                  host_memory_registered=True) for part in range(2)]
            dst_k, dst_v = [make_kernel_ptr_table([dst[part, layer] for layer in selected], device,
                                                  host_memory_registered=False) for part in range(2)]

            def all_layer(quota):
                transfer_kv_all_layer(
                    src_k_layers=src_k, dst_k_layers=dst_k, src_v_layers=src_v, dst_v_layers=dst_v,
                    src_indices=gpu_src_rows, dst_indices=gpu_dst_rows, item_size=DIM * 2, num_layers=count,
                    block_quota=quota, num_warps_per_block=WARPS,
                )

            variants.extend(("all_layer", quota, lambda quota=quota: all_layer(quota)) for quota in QUOTAS)
        stream.wait_stream(torch.cuda.current_stream(device))
        for mode, quota, call in variants:
            _verify(torch, stream, call, host, dst, source_rows, target_rows, selected)
        baseline = variants[0][2]
        # Prime reused events and complete the untimed transfers before ABBA.
        _timed(torch, stream, begin, end, baseline)
        for mode, quota, call in variants[1:]:
            result = _compare(torch, stream, begin, end, baseline, call, repeats)
            results.append(dict(resident_layers=count, transfer_mode=mode, block_quota=quota,
                                expected_transfer_launches=count if mode == "per_layer" else 1,
                                payload_bytes=2 * count * rows * DIM * 2, **result))
    return dict(schema="minimax-resident-ingress-probe-v1",
                scope="synthetic pinned-host KV transfer; no model, decode, or TP contention",
                rows=rows, page_rows=PAGE, tail_rows=rows % PAGE,
                dtype="bfloat16", dim=DIM, warps_per_block=WARPS, repeats_abba=repeats,
                device_name=torch.cuda.get_device_name(0),
                capability=list(torch.cuda.get_device_capability(0)),
                torch_version=torch.__version__, cuda_version=torch.version.cuda,
                cpu_intraop_threads=torch.get_num_threads(),
                cpu_affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
                pinned_host_pool_bytes=host_bytes, device_pool_bytes=device_bytes,
                stream_timing_scope="CUDA event span including launch gaps on the staging stream",
                cases=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=28_000)
    parser.add_argument("--resident-layers", type=int, nargs="+", default=[28, 36])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--include-all-layer", action="store_true")
    args = parser.parse_args()
    print(json.dumps(benchmark(args.rows, args.resident_layers, args.repeats, args.include_all_layer), indent=2))


if __name__ == "__main__":
    main()
